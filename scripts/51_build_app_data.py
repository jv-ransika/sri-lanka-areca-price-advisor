"""Small lookup tables for the Streamlit app (data/app/)."""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; APP = ROOT / "data" / "app"; APP.mkdir(parents=True, exist_ok=True)
dc = pd.read_csv(ROOT / "data/cleaned/areca_sl_district_clean.csv", parse_dates=["date"])
nat = dc.groupby("date").dried_average.mean().rename("nat"); dc = dc.join(nat, on="date")
recent = dc[dc.date >= dc.date.max() - pd.Timedelta(days=364)]
prem = recent.groupby("district").apply(lambda g: np.exp(np.log(g.dried_average / g.nat).mean())).rename("premium_vs_national")
last = dc.sort_values("date").groupby("district").tail(1).set_index("district")[["date", "dried_average", "fresh_average"]].rename(columns={"date": "last_report", "dried_average": "last_dried_lkr_kg", "fresh_average": "last_fresh_lkr_100"})
fresh_recent = dc[dc.date >= dc.date.max() - pd.Timedelta(days=182)].groupby("district").fresh_average.median().rename("fresh_median_6m")
pd.concat([prem, last, fresh_recent], axis=1).round(3).reset_index().to_csv(APP / "districts.csv", index=False)
D = pd.read_csv(ROOT / "data/merged/areca_weekly_features.csv", parse_dates=["date"])
D[["date", "target_dried"]].rename(columns={"target_dried": "national_dried_lkr_kg"}).to_csv(APP / "national_history.csv", index=False)
dc[["date", "district", "dried_average", "fresh_average"]].to_csv(APP / "district_history.csv", index=False)
D["month"] = D.date.dt.month; D["detrended"] = np.log(D.target_dried) - np.log(D.target_dried).rolling(52, center=True, min_periods=26).mean()
s = D.groupby("month").detrended.mean(); (np.exp(s) * 100).round(1).rename("seasonal_index").reset_index().to_csv(APP / "seasonality.csv", index=False)
H = pd.read_csv(ROOT / "reports/final_model_holdout_predictions.csv", parse_dates=["date"]); H.to_csv(APP / "backtest_2022_2026.csv", index=False)
print("app data:", sorted(p.name for p in APP.iterdir()))
