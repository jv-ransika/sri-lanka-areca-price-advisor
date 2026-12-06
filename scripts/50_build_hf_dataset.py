"""Assemble the publishable Hugging Face dataset folder: hf_dataset/
Clean names, explicit units, ISO dates, provenance URL per row, uniqueness checks, stats for the dataset card.
Run from project root: python scripts/50_build_hf_dataset.py
"""
import json, shutil
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; CLN = ROOT / "data" / "cleaned"; MRG = ROOT / "data" / "merged"; REP = ROOT / "reports"
OUT = ROOT / "hf_dataset"; DATA = OUT / "data"
if DATA.exists(): shutil.rmtree(DATA)
DATA.mkdir(parents=True)
S = {}
def save(df, name, key):
    assert not df.duplicated(key).any(), f"duplicate keys in {name}"
    df.to_csv(DATA / f"{name}.csv", index=False)
    dcol = next((c for c in ("report_date", "week_start", "month", "year", "effective_date") if c in df.columns), None)
    S[name] = dict(rows=len(df), columns=len(df.columns), first=str(df[dcol].min()) if dcol else None, last=str(df[dcol].max()) if dcol else None,
                   missing_share={c: round(float(df[c].isna().mean()), 3) for c in df.columns if df[c].isna().any()})
    print(f"{name:42s} {len(df):6d} rows x {len(df.columns):3d} cols")

# 1 district weekly (Sri Lanka, Dept of Export Agriculture)
dc = pd.read_csv(CLN / "areca_sl_district_clean.csv", parse_dates=["date"])
src = pd.read_csv(CLN / "exagri_areca_wide.csv", parse_dates=["date"])[["date", "district", "source_url"]].drop_duplicates(["date", "district"])
dc = dc.merge(src, on=["date", "district"], how="left")
d1 = pd.DataFrame({"report_date": dc.date.dt.date, "week_start": dc.date.dt.to_period("W-SUN").dt.start_time.dt.date, "district": dc.district,
                   "dried_avg_lkr_per_kg": dc.dried_average, "dried_max_lkr_per_kg": dc.dried_highest,
                   "fresh_avg_lkr_per_100_nuts": dc.fresh_average, "fresh_max_lkr_per_100_nuts": dc.fresh_highest, "source_url": dc.source_url})
d1 = d1.sort_values(["report_date", "district"]); save(d1, "sl_areca_district_weekly", ["report_date", "district"])

# 2 national weekly
nw = pd.read_csv(CLN / "areca_sl_national_weekly.csv", parse_dates=["date", "week"])
d2 = pd.DataFrame({"report_date": nw.date.dt.date, "week_start": nw.week.dt.date, "dried_avg_lkr_per_kg": nw.sl_dried_mean.round(2), "dried_median_lkr_per_kg": nw.sl_dried_med,
                   "dried_max_median_lkr_per_kg": nw.sl_dried_max_med, "dried_cross_district_cv": (nw.sl_dried_sd / nw.sl_dried_mean).round(4), "n_districts_dried": nw.n_dried_districts.astype(int),
                   "fresh_avg_lkr_per_100_nuts": nw.sl_fresh_mean.round(2), "n_districts_fresh": nw.n_fresh_districts.astype(int)})
save(d2, "sl_areca_national_weekly", ["report_date"])

# 3 India mandi weekly indicators
ind = pd.read_csv(CLN / "india_areca_weekly_indicators.csv", parse_dates=["week"])
d3 = pd.DataFrame({"week_start": ind.week.dt.date, "region": ind.region, "modal_median_inr_per_kg": ind.modal_median.round(2), "modal_mean_inr_per_kg": ind.modal_mean.round(2),
                   "modal_p25_inr_per_kg": ind.modal_p25.round(2), "modal_p75_inr_per_kg": ind.modal_p75.round(2), "dispersion_iqr_over_median": ind.dispersion_iqr_over_median.round(4),
                   "n_market_day_obs": ind.n_obs.astype(int), "n_markets": ind.n_markets.astype(int)})
d3 = d3[d3.week_start >= pd.Timestamp("2015-01-01").date()]; save(d3, "india_areca_mandi_weekly", ["week_start", "region"])

# 4 FX weekly
fx = pd.read_csv(CLN / "fx_weekly.csv", parse_dates=["week"])
d4 = pd.DataFrame({"week_start": fx.week.dt.date, "usd_lkr": fx.usd_lkr.round(4), "usd_inr": fx.usd_inr.round(4), "lkr_per_inr": fx.inr_lkr.round(5)}); save(d4, "fx_weekly", ["week_start"])

# 5 trade
t = pd.read_csv(CLN / "trade_india_imports_monthly.csv", parse_dates=["date"])
d5 = pd.DataFrame({"month": t.date.dt.strftime("%Y-%m"), "india_imports_kg": t.india_imp_kg, "india_imports_usd": t.india_imp_usd.round(2), "from_sri_lanka_kg": t.lka_to_india_kg,
                   "from_sri_lanka_usd": t.lka_to_india_usd.round(2), "from_other_suppliers_kg": t.other_suppliers_kg, "india_unit_value_usd_per_kg": t.india_unit_value_usd_kg.round(4),
                   "sri_lanka_unit_value_usd_per_kg": t.lka_unit_value_usd_kg.round(4), "sri_lanka_share_of_india_imports_kg": t.lka_share_of_india_imports_kg.round(4)})
save(d5, "trade_india_areca_imports_monthly", ["month"])
a = pd.read_csv(CLN / "trade_srilanka_exports_annual_080280.csv")
d6 = a[["year", "partnerCode", "partnerDesc", "net_weight_kg", "trade_value_usd", "usd_per_kg"]].rename(columns={"partnerCode": "partner_code", "partnerDesc": "partner"}); d6["usd_per_kg"] = d6.usd_per_kg.round(4)
save(d6, "trade_srilanka_areca_exports_annual", ["year", "partner_code"])

# 6 policy events
save(pd.read_csv(CLN / "policy_events_india_areca.csv"), "policy_events_india_areca", ["effective_date", "product_scope"])

# 7 weather (areca-relevant groups)
wx = pd.read_csv(CLN / "weather_weekly_features.csv", parse_dates=["week"])
cols = [c for c in wx.columns if c.startswith(("lk_areca_", "in_karnataka_", "in_kerala_"))]
d7 = wx[["week"] + cols].rename(columns={"week": "week_start"}); d7["week_start"] = d7.week_start.dt.date; save(d7, "weather_weekly_trailing_windows", ["week_start"])

# 8 model-ready feature table
F = pd.read_csv(MRG / "areca_weekly_features.csv", parse_dates=["date", "week"])
F = F.rename(columns={"date": "report_date", "week": "week_start", "target_dried": "target_dried_avg_lkr_per_kg"}); F["report_date"] = F.report_date.dt.date; F["week_start"] = F.week_start.dt.date
save(F, "areca_model_features_weekly", ["report_date"])
dd = pd.read_csv(REP / "data_dictionary.csv"); dd = dd[dd.dataset == "areca_weekly_features.csv"].drop(columns="dataset")
dd["column"] = dd.column.replace({"date": "report_date", "week": "week_start", "target_dried": "target_dried_avg_lkr_per_kg"}); dd.to_csv(DATA / "areca_model_features_dictionary.csv", index=False)

# 9 bonus: cinnamon grades, same reports
cl = pd.read_csv(CLN / "exagri_cinnamon_long.csv", parse_dates=["date"])
cl = cl[(cl.stat.isin(["average", "highest"])) & (~cl.district.isin(["National", "Average Price"])) & cl.value.notna()]
c9 = cl.pivot_table(index=["date", "district", "product", "source_url"], columns="stat", values="value", aggfunc="first").reset_index()
c9 = c9.sort_values(["date", "district", "product"]).drop_duplicates(["date", "district", "product"])
d9 = pd.DataFrame({"report_date": c9.date.dt.date, "district": c9.district, "grade": c9["product"], "avg_lkr_per_kg": c9["average"], "max_lkr_per_kg": c9["highest"], "source_url": c9.source_url})
save(d9, "sl_cinnamon_district_weekly", ["report_date", "district", "grade"])

S["_district_counts"] = d1.groupby("district").dried_avg_lkr_per_kg.count().to_dict()
S["_report_dates"] = int(d1.report_date.nunique()); S["_districts"] = int(d1.district.nunique())
S["_valid_dried"] = int(d1.dried_avg_lkr_per_kg.notna().sum()); S["_valid_fresh"] = int(d1.fresh_avg_lkr_per_100_nuts.notna().sum())
(OUT / "dataset_stats.json").write_text(json.dumps(S, indent=1, default=str)); print(json.dumps({k: v for k, v in S.items() if k.startswith("_")}, indent=1, default=str))
