# What sets the price of a used car in Germany

Analysis of **58,700 real AutoScout24 listings** (June 2023). The pipeline cleans and validates the raw data, measures each price factor with a controlled regression, benchmarks three prediction models, and presents everything on an interactive dashboard with a live price estimator.

### **[▶ Open the interactive dashboard](https://ankitaasamal.github.io/used-car-price-analysis/)**

[![Live price estimator](reports/figures/estimator.png)](https://ankitaasamal.github.io/used-car-price-analysis/)

---

## Key findings

| Question | Answer |
|---|---|
| What matters most for price? | **Age (39%), horsepower (26%) and mileage (16%)** carry 81% of the model's predictive power. Colour barely matters (0.2%). |
| How fast do cars lose value? | A typical car keeps **56% of its value after 5 years and 32% after 10**, as age and mileage accumulate together. Age alone, at fixed mileage, takes it to 75% after 5 years. |
| What does an automatic add? | **+6.6%** (95% CI 5.9–7.3%), holding age, mileage, power, fuel and brand constant. |
| What does mileage cost? | **−3.7% per extra 10,000 km** (at around 60,000 km). The first 20,000 km cost the most. |
| Is the badge worth it? | Less than you'd think. **At identical power, a Mercedes-Benz prices like a VW (−0.1%)** and a BMW 13% *below*. Buyers pay mostly for horsepower. Porsche (+54%) is the exception. |
| Premium vs volume brands? | Premium brands lose **~1.4% less value per year**. Electric cars lose ~1.6% *more* per year. |

## Model performance (held-out 20%, 11,700 listings)

| Model | Median error | MAPE | MAE | R² |
|---|---:|---:|---:|---:|
| Baseline: median price of same brand & age | ±23.1% | 33.3% | €7,941 | 0.467 |
| Hedonic regression (OLS, log price) | ±11.3% | 19.0% | €4,375 | 0.787 |
| **Gradient boosting** | **±9.2%** | **15.7%** | **€3,497** | **0.882** |

The two models do different jobs:
- **The regression explains.** Its coefficients are interpretable effects with confidence intervals ("an automatic adds 6.6%"). It is small enough to run **inside the browser**, so it powers the dashboard's live estimator.
- **The gradient boosting predicts.** It captures non-linear effects and interactions, and it supplies the feature-importance ranking and the "priced below estimate" flags.

![Depreciation](reports/figures/depreciation.png)
![Controlled effects](reports/figures/effects.png)
![Brand premium](reports/figures/brand_premium.png)

## Pipeline

```
raw listings (60,000) ─► clean & validate ─► hedonic regression ─► gradient boosting ─► dashboard
                          58,719 kept,         controlled effects    accuracy, importance,   docs/index.html
                          every rule logged    + browser estimator   deal flags             (GitHub Pages)
```

| Step | Script | What it does |
|---|---|---|
| 1 | `src/clean.py` | Removes rows with shifted columns, parses text fields (`"7,2 l/100 km"` → 7.2), applies documented plausibility rules, de-duplicates and harmonises categories. Writes `reports/data_quality.json`. |
| 2 | `src/analyze.py` | OLS on log price with age dummies, a piecewise-linear mileage spline, log power, fuel, gearbox, colour, brand (and model) fixed effects and HC1 robust standard errors. Then a gradient-boosting model with native categorical features, permutation importance, partial dependence and a deal finder. |
| 3 | `src/build_dashboard.py` | Injects the results into a self-contained HTML dashboard. The charts are hand-built SVG, with no chart library. |

### Data cleaning
![Data quality](reports/figures/data_quality.png)

Some of the data problems handled:
- **Scraper misalignment:** 45 rows had values shifted one column (e.g. "Manual" in the fuel field).
- **Impossible values:** a €3.25M asking price, 3.8M km, 5 PS.
- **Duplicates:** 678 listings posted more than once.
- **Modelling pitfall:** a log-mileage term exaggerated the value of a car's first kilometres, which made 1-year-old cars look *more* valuable than new ones. A mileage spline fixed it.

## Run it

```bash
pip install -r requirements.txt
python run_pipeline.py        # about 15 seconds
```
Then open `docs/index.html` in a browser.

## Limitations
- These are **asking prices**, not final sale prices.
- The data has no accident, trim or service-history fields, so a listing far below its estimate is a *candidate* to check, not a guaranteed bargain.
- The model over-values rare high-performance cars (>300 PS), because few comparable listings exist. These are excluded from the deal finder.
- Diesel's +17% partly reflects that diesels cost more new and are often higher trims. The data can't separate the two.

## Data & credits
- **Source:** [Germany Used Cars Dataset 2023](https://www.kaggle.com/datasets/wspirat/germany-used-cars-dataset-2023), with 251,079 AutoScout24 listings collected on 24 June 2023, licensed **CC0** (public domain).
- This repo uses a reproducible 60,000-row sample of it (`data/raw/germany_used_cars_sample.csv`), taken from [praveenkumar3245/german-used-car-price-prediction](https://github.com/praveenkumar3245/german-used-car-price-prediction).
- To run on the full dataset, download it from Kaggle and point `RAW` in `src/clean.py` at it.

**Tech:** Python · pandas · NumPy · scikit-learn · HTML/CSS/JavaScript (SVG)

---
*Ankita Samal, M.Sc. Computer Science (Autonomous Systems), University of Stuttgart · [GitHub](https://github.com/ankitaasamal)*
