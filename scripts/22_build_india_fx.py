"""India areca mandi weekly indicators + FX (USD/LKR CBSL via Macro Lab; USD/INR ECB reference via Frankfurter) -> data/cleaned/.
Units: AGMARKNET prices are INR per QUINTAL (100 kg) -> /100 = INR/kg. Weeks start Monday.
Outputs: india_areca_weekly_indicators.csv, fx_daily.csv, fx_weekly.csv
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; EXT = ROOT / "data" / "raw" / "external"; CLN = ROOT / "data" / "cleaned"
d = pd.read_parquet(EXT / "mandi_areca_raw.parquet")
d["date"] = pd.to_datetime(d["Arrival_Date"])
for c in ("Min_Price", "Max_Price", "Modal_Price"): d[c + "_kg"] = d[c] / 100.0
audit = dict(rows=len(d), modal_le0=int((d.Modal_Price <= 0).sum()), modal_lt_500_per_qtl=int((d.Modal_Price < 500).sum()),
             modal_gt_100000_per_qtl=int((d.Modal_Price > 100000).sum()), min_gt_max=int((d.Min_Price > d.Max_Price).sum()),
             modal_outside_minmax=int(((d.Modal_Price < d.Min_Price) | (d.Modal_Price > d.Max_Price)).sum()))
v = d[(d.Modal_Price >= 1000) & (d.Modal_Price <= 100000)].copy()   # plausible range, INR/quintal (documented; excluded rows counted in audit)
audit["rows_after_plausibility_filter"] = len(v)
v["week"] = v["date"].dt.to_period("W-SUN").dt.start_time
def agg(g):
    p = g["Modal_Price_kg"]
    return pd.Series(dict(modal_median=p.median(), modal_mean=p.mean(), modal_p25=p.quantile(.25), modal_p75=p.quantile(.75), n_obs=len(g), n_markets=g["Market"].nunique(),
                          dispersion_iqr_over_median=(p.quantile(.75) - p.quantile(.25)) / p.median() if p.median() else np.nan))
rows = []
for name, sel in {"all": v, "karnataka": v[v.State == "Karnataka"], "kerala": v[v.State == "Kerala"], "assam": v[v.State == "Assam"],
                  "goa": v[v.State == "Goa"], "karnataka_chali": v[(v.State == "Karnataka") & v.Variety.str.contains("Chali", case=False)],
                  "karnataka_rashi": v[(v.State == "Karnataka") & v.Variety.str.contains("Rashi", case=False)]}.items():
    w = sel.groupby("week").apply(agg).reset_index(); w["region"] = name; rows.append(w)
W = pd.concat(rows)
W.to_csv(CLN / "india_areca_weekly_indicators.csv", index=False)
(CLN / "india_areca_audit.json").write_text(json.dumps(audit, indent=1))
# FX
usdlkr = pd.read_csv(EXT / "fx" / "LK.EXT.FX.USD.SELL.D.csv"); usdlkr.columns = ["date", "usd_lkr"]; usdlkr["date"] = pd.to_datetime(usdlkr["date"])
j = json.load(open(EXT / "fx" / "usdinr_ecb.json")); usdinr = pd.DataFrame([(k, x["INR"]) for k, x in j["rates"].items()], columns=["date", "usd_inr"]); usdinr["date"] = pd.to_datetime(usdinr["date"])
fx = pd.DataFrame({"date": pd.date_range("2015-01-01", "2026-12-04")}).merge(usdlkr, how="left").merge(usdinr, how="left")
fx[["usd_lkr", "usd_inr"]] = fx[["usd_lkr", "usd_inr"]].ffill()   # carry last published rate over weekends/holidays (rate known at that time)
fx["inr_lkr"] = fx["usd_lkr"] / fx["usd_inr"]                      # LKR per 1 INR (cross rate)
fx.to_csv(CLN / "fx_daily.csv", index=False)
fx["week"] = fx["date"].dt.to_period("W-SUN").dt.start_time
fx.groupby("week")[["usd_lkr", "usd_inr", "inr_lkr"]].mean().reset_index().to_csv(CLN / "fx_weekly.csv", index=False)
print(audit); print(W.groupby("region").agg(weeks=("week", "nunique"), first=("week", "min"), last=("week", "max"), mean_n_obs=("n_obs", "mean")).round(1).to_string())
print(fx[["usd_lkr", "usd_inr", "inr_lkr"]].describe().round(2).to_string())
