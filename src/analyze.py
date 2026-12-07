"""What drives used-car prices in Germany?

Two complementary lenses:
  A) Hedonic regression (OLS on log price, robust SEs) -> *controlled* effect sizes:
     "holding age, mileage, power and brand constant, an automatic costs X% more".
  B) Gradient boosting -> best predictive accuracy, permutation importance and
     partial-dependence curves (non-linear effects), plus a 'deal finder' on held-out listings.
Outputs: reports/*.csv|json and reports/dashboard_data.json (consumed by the dashboard).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "cars_clean.csv"
R = ROOT / "reports"
SEED = 7
MIN_MODEL_N = 30
KNOTS = [5, 20, 50, 100, 150, 200]  # mileage spline knots, thousand km


# ----------------------------------------------------------------- design matrix
def design(df: pd.DataFrame, models: list[str] | None = None, interactions=True, ref=None):
    """Build the OLS design matrix. Reference levels: VW, Petrol, Manual, black, age 0."""
    X = {}
    X["const"] = np.ones(len(df))
    age = df["age_years"].clip(upper=20)
    for a in range(1, 21):  # age dummies -> non-parametric, controlled depreciation curve
        X[f"age_{a}"] = (np.floor(age) == a).astype(float)
    km = df["mileage_km"].values
    X["km_lin"] = km / 1e4                       # piecewise-linear mileage spline (per 10,000 km)
    for k in KNOTS:
        X[f"km_k{k}"] = np.clip(km - k * 1000, 0, None) / 1e4
    X["log_ps"] = np.log(df["power_ps"])
    for f in ["Diesel", "Hybrid", "Electric", "Gas (LPG/CNG)", "Other"]:
        X[f"fuel_{f}"] = (df["fuel"] == f).astype(float)
    X["automatic"] = (df["transmission"] == "Automatic").astype(float)
    for c in ref["colors"]:
        X[f"color_{c}"] = (df["color"] == c).astype(float)
    for b in ref["brands"]:
        X[f"brand_{b}"] = (df["brand"] == b).astype(float)
    if interactions:
        X["age_x_premium"] = age * (df["segment"] == "Premium")
        X["age_x_electric"] = age * (df["fuel"] == "Electric")
    if models:
        key = (df["brand"] + "|" + df["model"]).values
        for m in models:
            X[f"model_{m}"] = (key == m).astype(float)
    return pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in X.items()}, index=df.index)


def ols(X: pd.DataFrame, y: np.ndarray):
    """OLS with HC1 robust standard errors (pseudo-inverse handles brand/model collinearity)."""
    A = X.values
    XtX_inv = np.linalg.pinv(A.T @ A)
    beta = XtX_inv @ A.T @ y
    e = y - A @ beta
    n, k = A.shape
    meat = (A * e[:, None] ** 2).T @ A
    cov = XtX_inv @ meat @ XtX_inv * n / (n - k)
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    out = pd.DataFrame({"coef": beta, "se": se}, index=X.columns)
    out.attrs["cov"] = pd.DataFrame(cov, index=X.columns, columns=X.columns)
    return out, e


def pct(b):
    return (np.exp(b) - 1) * 100


def effect_row(name, coef, se, scale=1.0):
    b = coef * scale
    return {"factor": name, "effect_pct": round(pct(b), 1),
            "ci_low": round(pct(b - 1.96 * se * abs(scale)), 1),
            "ci_high": round(pct(b + 1.96 * se * abs(scale)), 1)}


# ----------------------------------------------------------------- main
def main():
    df = pd.read_csv(DATA)
    df = df[df["fuel"] != "Other"].reset_index(drop=True)
    y = np.log(df["price"].values)

    top_brands = df["brand"].value_counts()
    brands = [b for b in top_brands[top_brands >= 100].index if b != "Volkswagen"]
    df.loc[~df["brand"].isin(brands + ["Volkswagen"]), "brand"] = "Other brands"
    brands = brands + ["Other brands"]
    colors = [c for c in df["color"].value_counts().index if c not in ("black",) and (df["color"] == c).sum() >= 100]
    ref = {"brands": brands, "colors": colors}

    tr, te = train_test_split(df.index, test_size=0.2, random_state=SEED)
    dtr, dte = df.loc[tr], df.loc[te]

    # ---------- A) hedonic regression on full data for effect sizes
    XA = design(df, ref=ref)
    coefA, _ = ols(XA, y)
    c = coefA["coef"]; s = coefA["se"]
    seg = ["km_lin", "km_k5", "km_k20", "km_k50"]          # slope between 50k and 100k km
    km_slope = c[seg].sum()
    km_se = float(np.sqrt(coefA.attrs["cov"].loc[seg, seg].values.sum()))
    km_curve = [{"km": k, "index": round(100 * float(np.exp(c["km_lin"] * k / 10 + sum(c[f"km_k{kn}"] * max(0, k - kn) / 10 for kn in KNOTS))), 1)}
                for k in range(0, 301, 10)]
    med_km = df.groupby(np.floor(df["age_years"].clip(upper=20)).astype(int))["mileage_km"].median()
    def km_term(kmv):
        return c["km_lin"] * kmv / 1e4 + sum(c[f"km_k{kn}"] * max(0, kmv - kn * 1000) / 1e4 for kn in KNOTS)
    effects = [
        effect_row("Automatic vs manual", c["automatic"], s["automatic"]),
        effect_row("+10% horsepower", c["log_ps"], s["log_ps"], np.log(1.1)),
        effect_row("+10,000 km (at 60,000 km)", km_slope, km_se),
        effect_row("Diesel vs petrol", c["fuel_Diesel"], s["fuel_Diesel"]),
        effect_row("Hybrid vs petrol", c["fuel_Hybrid"], s["fuel_Hybrid"]),
        effect_row("Electric vs petrol (new)", c["fuel_Electric"], s["fuel_Electric"]),
        effect_row("Premium brand, per year of age", c["age_x_premium"], s["age_x_premium"]),
        effect_row("Electric, per year of age", c["age_x_electric"], s["age_x_electric"]),
    ]
    color_fx = sorted([effect_row(col, c[f"color_{col}"], s[f"color_{col}"]) for col in colors],
                      key=lambda r: r["effect_pct"])
    big = df["brand"].value_counts()
    brand_fx = sorted([{**effect_row(b, c[f"brand_{b}"], s[f"brand_{b}"]), "n": int(big[b])}
                       for b in brands if b != "Other brands" and big[b] >= 300],
                      key=lambda r: r["effect_pct"])
    # controlled depreciation curve for a volume-brand petrol car (value index, age 0 = 100)
    dep = [{"age": 0, "index": 100.0, "lo": 100.0, "hi": 100.0}] + [
        {"age": a, "index": round(100 * np.exp(c[f"age_{a}"]), 1),
         "lo": round(100 * np.exp(c[f"age_{a}"] - 1.96 * s[f"age_{a}"]), 1),
         "hi": round(100 * np.exp(c[f"age_{a}"] + 1.96 * s[f"age_{a}"]), 1)} for a in range(1, 16)]
    # 'typical life' curve: age effect + the mileage a typical car of that age has accumulated
    dep_life = [{"age": d["age"], "index": round(d["index"] * float(np.exp(km_term(med_km[d["age"]]) - km_term(med_km[0]))), 1),
                 "km": int(med_km[d["age"]])} for d in dep]
    # premium curve = base + age*interaction
    dep_prem = [{"age": d["age"], "index": round(d["index"] * np.exp(c["age_x_premium"] * d["age"]), 1)} for d in dep]
    dep_ev = [{"age": d["age"], "index": round(d["index"] * np.exp(c["age_x_electric"] * d["age"]), 1)} for d in dep[:9]]

    # ---------- B) predictive models on train/test split
    models_list = (df.loc[tr, "brand"] + "|" + df.loc[tr, "model"]).value_counts()
    models_list = models_list[models_list >= MIN_MODEL_N].index.tolist()

    # B1 baseline: median price of same brand & age year
    key = lambda d: d["brand"] + "|" + np.floor(d["age_years"].clip(upper=20)).astype(int).astype(str)
    med = dtr.groupby(key(dtr))["price"].median()
    p_base = key(dte).map(med).fillna(dtr["price"].median()).values

    # B2 hedonic OLS with model fixed effects (also powers the in-browser estimator)
    XB_tr = design(dtr, models_list, ref=ref); XB_te = design(dte, models_list, ref=ref)
    coefB, resid = ols(XB_tr, np.log(dtr["price"].values))
    smear = np.mean(np.exp(resid))  # Duan smearing for log retransformation
    p_ols = np.exp(XB_te.values @ coefB["coef"].values) * smear

    # B3 gradient boosting (native categorical handling)
    cat_cols = ["brand", "model_key", "fuel", "transmission", "color", "segment"]
    num_cols = ["age_years", "mileage_km", "power_ps"]

    def gb_frame(d, cats=None):
        d = d.assign(model_key=np.where((d["brand"] + "|" + d["model"]).isin(models_list[:250]),
                                        d["brand"] + "|" + d["model"], "other"))
        F = d[num_cols].copy()
        cats = cats or {cc: sorted(d[cc].unique()) for cc in cat_cols}
        for cc in cat_cols:
            F[cc] = pd.Categorical(d[cc], categories=cats[cc]).codes.astype(float)
            F.loc[F[cc] < 0, cc] = np.nan
        return F, cats

    Ftr, cats = gb_frame(dtr); Fte, _ = gb_frame(dte, cats)
    gb = HistGradientBoostingRegressor(max_iter=800, learning_rate=0.06, max_leaf_nodes=63, min_samples_leaf=20,
                                       l2_regularization=1.0, categorical_features=[Ftr.columns.get_loc(cc) for cc in cat_cols],
                                       random_state=SEED).fit(Ftr, np.log(dtr["price"]))
    p_gb = np.exp(gb.predict(Fte))

    yt = dte["price"].values

    def metrics(p):
        e = yt - p
        return {"MAE_eur": round(float(np.mean(np.abs(e)))), "MAPE_pct": round(float(np.mean(np.abs(e) / yt) * 100), 1),
                "median_APE_pct": round(float(np.median(np.abs(e) / yt) * 100), 1),
                "R2": round(float(1 - np.sum(e ** 2) / np.sum((yt - yt.mean()) ** 2)), 3)}
    model_cmp = [
        {"model": "Baseline: brand × age median", **metrics(p_base)},
        {"model": "Hedonic regression (OLS)", **metrics(p_ols)},
        {"model": "Gradient boosting", **metrics(p_gb)},
    ]

    # permutation importance (grouped by original feature), on a test subsample
    sub = Fte.sample(6000, random_state=SEED)
    pi = permutation_importance(gb, sub, np.log(dte.loc[sub.index, "price"]), n_repeats=5,
                                random_state=SEED, scoring="neg_mean_absolute_error")
    names = {"age_years": "Age", "mileage_km": "Mileage", "power_ps": "Horsepower", "brand": "Brand",
             "model_key": "Model", "fuel": "Fuel type", "transmission": "Transmission", "color": "Colour",
             "segment": "Premium vs volume"}
    imp = pd.Series(pi.importances_mean, index=[names[c] for c in Fte.columns]).clip(lower=0)
    importance = [{"feature": k, "share_pct": round(v, 1)} for k, v in (imp / imp.sum() * 100).sort_values(ascending=False).items()]

    # partial dependence (average of ICE curves), in EUR
    base_rows = Fte.sample(2500, random_state=SEED + 1)
    def pdp(col, grid):
        out = []
        for g in grid:
            Z = base_rows.copy(); Z[col] = g
            out.append({"x": float(g), "price": round(float(np.mean(np.exp(gb.predict(Z)))))})
        return out
    pdps = {"age": pdp("age_years", np.arange(0, 16, 0.5)),
            "mileage": pdp("mileage_km", np.arange(0, 300_001, 10_000)),
            "power": pdp("power_ps", np.arange(60, 501, 20))}

    # deal finder: held-out listings priced far below the model estimate
    deals = dte.assign(estimate=p_gb.round(-1), gap=p_gb - yt, ratio=yt / p_gb)
    # 25-45% below estimate; bigger gaps are almost always data errors, damage or leasing transfers
    deals = deals[deals["ratio"].between(0.55, 0.75) & deals["price"].between(3000, 60000) & (deals["age_years"] <= 12) & (deals["power_ps"] <= 300)
                  & deals["brand"].isin([b for b in brands if big[b] >= 300])]
    deals = deals.sort_values("gap", ascending=False).head(12)
    deal_rows = [{"car": f"{r.brand} {r.model}", "year": int(r.year), "km": int(r.mileage_km), "ps": int(r.power_ps),
                  "fuel": r.fuel, "price": int(r.price), "estimate": int(r.estimate),
                  "below_pct": round((1 - r.ratio) * 100)} for r in deals.itertuples()]
    flag_share = round(float(((yt / p_gb) < 0.75).mean() * 100), 1)

    # descriptive: price distribution & market structure
    bins = np.r_[0, 5000, 10000, 15000, 20000, 25000, 30000, 40000, 50000, 75000, 100000, 300000]
    labels = ["<5k", "5–10k", "10–15k", "15–20k", "20–25k", "25–30k", "30–40k", "40–50k", "50–75k", "75–100k", "100k+"]
    hist = pd.cut(df["price"], bins, labels=labels).value_counts().reindex(labels)
    brand_tbl = (df[df["brand"] != "Other brands"].groupby("brand")
                 .agg(listings=("price", "size"), median_price=("price", "median"), median_age=("age_years", "median"),
                      median_km=("mileage_km", "median")).sort_values("listings", ascending=False).head(15).reset_index())
    # empirical retention per brand: median price by age, indexed to age 1
    emp = {}
    for b in ["Volkswagen", "Mercedes-Benz", "BMW", "Audi", "Opel", "Ford", "Skoda", "Toyota", "Tesla", "Porsche"]:
        g = df[df["brand"] == b].groupby(np.floor(df["age_years"]).astype(int))["price"].agg(["median", "size"])
        g = g[(g.index <= 12) & (g["size"] >= 15)]
        if 1 in g.index and len(g) >= 4:
            emp[b] = [{"age": int(a), "index": round(100 * v / g.loc[1, "median"], 1), "median": int(v)}
                      for a, v in g["median"].items() if a >= 1]

    # estimator payload (OLS B): coefficients for the browser
    cb = coefB["coef"]
    est = {"const": cb["const"], "smear": smear, "km_lin": cb["km_lin"], "knots": KNOTS,
           "km_k": [cb[f"km_k{k}"] for k in KNOTS], "log_ps": cb["log_ps"], "automatic": cb["automatic"],
           "age": {str(a): cb[f"age_{a}"] for a in range(1, 21)},
           "age_x_premium": cb["age_x_premium"], "age_x_electric": cb["age_x_electric"],
           "fuel": {f: cb[f"fuel_{f}"] for f in ["Diesel", "Hybrid", "Electric", "Gas (LPG/CNG)"]},
           "color": {k: cb[f"color_{k}"] for k in colors},
           "brand": {b: cb[f"brand_{b}"] for b in brands},
           "model": {m: cb[f"model_{m}"] for m in models_list},
           "premium": sorted(df.loc[df["segment"] == "Premium", "brand"].unique().tolist())}
    est = json.loads(json.dumps(est, default=float))
    catalog = {}
    for m in models_list:
        b, mo = m.split("|", 1)
        catalog.setdefault(b, []).append(mo)
    # typical spec per model to prefill the estimator
    typical = (df.assign(k=df["brand"] + "|" + df["model"]).groupby("k")
               .agg(ps=("power_ps", "median"), km=("mileage_km", "median"), age=("age_years", "median"),
                    fuel=("fuel", lambda x: x.mode()[0]), trans=("transmission", lambda x: x.mode()[0])))
    typical = typical.loc[typical.index.isin(models_list)].round(0)
    typical["ps"] = typical["ps"].astype(int); typical["km"] = typical["km"].astype(int); typical["age"] = typical["age"].astype(int)

    quality = json.loads((R / "data_quality.json").read_text())
    payload = {
        "overview": {"listings": int(len(df)), "brands": int(df["brand"].nunique()), "models": int(df["model"].nunique()),
                     "median_price": int(df["price"].median()), "median_age": round(float(df["age_years"].median()), 1),
                     "median_km": int(df["mileage_km"].median()), "snapshot": "24 June 2023",
                     "fuel_mix": df["fuel"].value_counts(normalize=True).mul(100).round(1).to_dict(),
                     "automatic_share": round(float((df["transmission"] == "Automatic").mean() * 100), 1)},
        "quality": quality, "effects": effects, "color_effects": color_fx, "brand_effects": brand_fx,
        "depreciation": {"volume": dep, "premium": dep_prem, "electric": dep_ev, "typical_life": dep_life},
        "mileage_curve": km_curve, "retention_by_brand": emp,
        "model_comparison": model_cmp, "importance": importance, "pdp": pdps, "deals": deal_rows,
        "deal_flag_share_pct": flag_share, "price_hist": [{"bin": k, "n": int(v)} for k, v in hist.items()],
        "brand_table": json.loads(brand_tbl.round(1).to_json(orient="records")),
        "estimator": est, "catalog": {b: sorted(v) for b, v in catalog.items()},
        "typical": json.loads(typical.to_json(orient="index")),
    }
    (R / "dashboard_data.json").write_text(json.dumps(payload))
    pd.DataFrame(model_cmp).to_csv(R / "model_comparison.csv", index=False)
    pd.DataFrame(effects + color_fx).to_csv(R / "controlled_effects.csv", index=False)
    pd.DataFrame(brand_fx).to_csv(R / "brand_premium.csv", index=False)
    pd.DataFrame(importance).to_csv(R / "feature_importance.csv", index=False)
    pd.DataFrame(deal_rows).to_csv(R / "deal_candidates.csv", index=False)

    print(pd.DataFrame(model_cmp).to_string(index=False))
    print(pd.DataFrame(effects).to_string(index=False))
    print(pd.DataFrame(importance).to_string(index=False))
    print("brand fx:", [(r["factor"], r["effect_pct"]) for r in brand_fx])
    print("color fx:", [(r["factor"], r["effect_pct"]) for r in color_fx])
    print("dep:", [(d["age"], d["index"]) for d in dep][:11], "\nprem:", [(d["age"], d["index"]) for d in dep_prem][:11])
    print("life:", [(d["age"], d["index"], d["km"]) for d in dep_life][:16], "\nkm:", km_curve[::3])
    print("ev:", [(d["age"], d["index"]) for d in dep_ev])
    print("deals:", deal_rows[:3], flag_share)
    print("models in estimator:", len(models_list))


if __name__ == "__main__":
    main()
