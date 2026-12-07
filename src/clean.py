"""Clean and validate raw AutoScout24 listings (Germany, snapshot 24 June 2023).

Every rule is logged to reports/data_quality.json so the cleaning is auditable.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "germany_used_cars_sample.csv"
OUT = ROOT / "data" / "processed" / "cars_clean.csv"
REPORT = ROOT / "reports" / "data_quality.json"
SNAPSHOT = pd.Timestamp("2023-06-24")

PREMIUM = {"mercedes-benz", "bmw", "audi", "porsche", "land-rover", "jaguar", "volvo", "lexus",
           "maserati", "tesla", "bentley", "ferrari", "lamborghini", "aston-martin", "alpina",
           "cadillac", "infiniti", "ds-automobiles", "cupra", "polestar", "genesis"}
FUEL_MAP = {"Petrol": "Petrol", "Diesel": "Diesel", "Hybrid": "Hybrid", "Diesel Hybrid": "Hybrid",
            "Electric": "Electric", "LPG": "Gas (LPG/CNG)", "CNG": "Gas (LPG/CNG)"}


def parse_consumption(s: pd.Series) -> pd.Series:
    """'7,2 l/100 km' -> 7.2 ; anything else -> NaN"""
    num = s.astype(str).str.extract(r"^([\d]+,?[\d]*)\s*l/100", expand=False)
    return pd.to_numeric(num.str.replace(",", "."), errors="coerce")


def clean(df: pd.DataFrame):
    log = {"rows_raw": len(df)}
    df = df.drop(columns=["Unnamed: 0"]).copy()

    # 1. Column-shifted rows (scraper misalignment): year must be a 4-digit number
    shifted = ~df["year"].astype(str).str.fullmatch(r"(19|20)\d{2}")
    log["shifted_rows_removed"] = int(shifted.sum())
    df = df[~shifted]

    # 2. Type conversion
    for c in ["year", "price_in_euro", "power_ps", "power_kw"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["consumption_l_100km"] = parse_consumption(df["fuel_consumption_l_100km"])
    df.loc[~df["consumption_l_100km"].between(1, 30), "consumption_l_100km"] = np.nan  # unit/typo errors
    reg = pd.to_datetime(df["registration_date"], format="%m/%Y", errors="coerce")
    df["age_years"] = ((SNAPSHOT - reg).dt.days / 365.25).round(2)

    # 3. Required fields
    req = ["price_in_euro", "power_ps", "mileage_in_km", "age_years"]
    miss = df[req].isna().any(axis=1)
    log["missing_required_removed"] = int(miss.sum())
    df = df[~miss]

    # 4. Plausibility rules (documented thresholds)
    rules = {
        "price_out_of_range (<500 or >300k EUR)": ~df["price_in_euro"].between(500, 300_000),
        "power_implausible (<40 or >800 PS)": ~df["power_ps"].between(40, 800),
        "mileage_implausible (>500k km)": df["mileage_in_km"] > 500_000,
        "age_negative_or_pre_1995": (df["age_years"] < -0.1) | (df["year"] < 1995),
        "new_car_with_high_km (age<1y, >50k km)": (df["age_years"] < 1) & (df["mileage_in_km"] > 50_000),
    }
    log["rule_violations_removed"] = {}
    bad = pd.Series(False, index=df.index)
    for name, mask in rules.items():
        log["rule_violations_removed"][name] = int((mask & ~bad).sum())
        bad |= mask
    df = df[~bad]

    # 5. Exact duplicate listings
    key = ["brand", "model", "registration_date", "price_in_euro", "mileage_in_km", "power_ps", "color"]
    dup = df.duplicated(subset=key)
    log["duplicates_removed"] = int(dup.sum())
    df = df[~dup]

    # 6. Harmonise categories
    df["fuel"] = df["fuel_type"].map(FUEL_MAP).fillna("Other")
    df["transmission"] = df["transmission_type"].replace({"Semi-automatic": "Automatic"})
    df = df[df["transmission"].isin(["Automatic", "Manual"])]
    df["color"] = df["color"].fillna("unknown")
    df["segment"] = np.where(df["brand"].isin(PREMIUM), "Premium", "Volume")
    df["brand_name"] = df["brand"].str.replace("-", " ").str.title().replace(
        {"Bmw": "BMW", "Mercedes Benz": "Mercedes-Benz", "Mini": "MINI", "Ds Automobiles": "DS", "Seat": "SEAT"})
    # model names include the brand ("Alfa Romeo 164") -> strip it
    df["model_name"] = [re.sub(rf"^{re.escape(b)}\s*", "", m, flags=re.I).strip() or m
                        for b, m in zip(df["brand_name"], df["model"].astype(str))]
    df["age_years"] = df["age_years"].clip(lower=0)

    log["rows_clean"] = len(df)
    log["share_kept"] = round(len(df) / log["rows_raw"], 4)
    keep = ["brand_name", "model_name", "segment", "year", "age_years", "price_in_euro", "power_ps",
            "mileage_in_km", "fuel", "transmission", "color", "consumption_l_100km"]
    df = df[keep].rename(columns={"brand_name": "brand", "model_name": "model", "price_in_euro": "price",
                                  "mileage_in_km": "mileage_km"})
    # hard post-conditions
    assert df["price"].between(500, 300_000).all() and not df.duplicated().any()
    return df.reset_index(drop=True), log


if __name__ == "__main__":
    df, log = clean(pd.read_csv(RAW, low_memory=False))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    REPORT.write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))
