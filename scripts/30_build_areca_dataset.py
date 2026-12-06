"""Build the weekly dried-areca (Karunka) modelling tables.

Inputs  (data/cleaned): exagri_areca_wide.csv, india_areca_weekly_indicators.csv, fx_weekly.csv, weather_weekly_features.csv
Outputs (data/cleaned + data/merged):
  areca_sl_district_clean.csv      validated district-week observations (Sri Lanka, Dept of Export Agriculture)
  areca_sl_national_weekly.csv     national weekly aggregate (median over districts) - 1 row per report week
  data/merged/areca_weekly_features.csv   target + leak-safe features, one row per report week
  reports/areca_audit.json         counts used in the audit

Timing rule: a report dated D (week start Monday W). Features use ONLY
  - Sri Lankan reports with date < D;
  - Indian weeks <= W-7 (previous fully completed Mon-Sun week);
  - FX weekly mean of week W-7 (previous complete week);
  - weather windows ending Sunday W-1;
  - policy flags known on D (effective date <= D).
Target for report D is the national dried average price (LKR/kg) of the report; model predicts log(price_D / last_known_price).
"""
import json, os
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]; CLN = ROOT / "data" / "cleaned"; MRG = ROOT / "data" / "merged"; REP = ROOT / "reports"
MRG.mkdir(exist_ok=True, parents=True)
audit = {}
w = pd.read_csv(CLN / "exagri_areca_wide.csv", parse_dates=["date"])
audit["district_week_rows_extracted"] = len(w)
audit["distinct_report_dates"] = int(w.date.nunique()); audit["districts"] = int(w.district.nunique())
audit["first_date"] = str(w.date.min().date()); audit["last_date"] = str(w.date.max().date())
key = ["date", "district"]
dup = w.duplicated(key, keep=False)
audit["duplicate_district_date_rows"] = int(dup.sum())
conf = w[dup].groupby(key)[["dried_average", "dried_highest", "fresh_average", "fresh_highest"]].nunique().max(axis=1)
audit["conflicting_duplicate_keys"] = int((conf > 1).sum())
w = w.sort_values(key).drop_duplicates(key, keep="first")
# the reports carry derived rows (district = "National" / "Average Price"); they are NOT districts. "National" == mean of district averages (verified: max abs diff 5.07, 75% exactly equal)
audit["derived_rows_national_or_average_price"] = int(w.district.isin(["National", "Average Price"]).sum())
w = w[~w.district.isin(["National", "Average Price"])].copy()
audit["districts_after_removing_derived_rows"] = int(w.district.nunique()); audit["district_names"] = sorted(w.district.unique())
# validity rules (documented): positive values; average <= highest; plausible ranges
bad_order_d = w.dried_average > w.dried_highest; bad_order_f = w.fresh_average > w.fresh_highest
audit["dried_avg_gt_highest"] = int(bad_order_d.sum()); audit["fresh_avg_gt_highest"] = int(bad_order_f.sum())
w.loc[bad_order_d, ["dried_average", "dried_highest"]] = np.nan; w.loc[bad_order_f, ["fresh_average", "fresh_highest"]] = np.nan
audit["dried_outside_50_1500"] = int(((w.dried_average < 50) | (w.dried_average > 1500)).sum())
audit["fresh_outside_10_3000"] = int(((w.fresh_average < 10) | (w.fresh_average > 3000)).sum())
w.loc[(w.dried_average < 50) | (w.dried_average > 1500), ["dried_average", "dried_highest"]] = np.nan
w.loc[(w.fresh_average < 10) | (w.fresh_average > 3000), ["fresh_average", "fresh_highest"]] = np.nan
audit["valid_dried_obs"] = int(w.dried_average.notna().sum()); audit["valid_fresh_obs"] = int(w.fresh_average.notna().sum())
audit["obs_with_both"] = int((w.dried_average.notna() & w.fresh_average.notna()).sum())
w["year"] = w.date.dt.year
audit["missing_dried_by_year"] = w.groupby("year").dried_average.apply(lambda s: round(s.isna().mean(), 3)).to_dict()
audit["missing_fresh_by_year"] = w.groupby("year").fresh_average.apply(lambda s: round(s.isna().mean(), 3)).to_dict()
audit["valid_dried_by_district"] = w.groupby("district").dried_average.count().to_dict()
audit["valid_fresh_by_district"] = w.groupby("district").fresh_average.count().to_dict()
w.drop(columns=["file", "source_url"]).to_csv(CLN / "areca_sl_district_clean.csv", index=False)

# national weekly aggregate
def agg(g):
    return pd.Series(dict(sl_dried_med=g.dried_average.median(), sl_dried_mean=g.dried_average.mean(), sl_dried_max_med=g.dried_highest.median(),
                          sl_dried_sd=g.dried_average.std(), n_dried_districts=g.dried_average.count(),
                          sl_fresh_med=g.fresh_average.median(), sl_fresh_mean=g.fresh_average.mean(), n_fresh_districts=g.fresh_average.count()))
N = w.groupby("date").apply(agg).reset_index()
N["week"] = N.date.dt.to_period("W-SUN").dt.start_time
audit["weeks_with_dated_report_dup"] = int(N.week.duplicated().sum())
N = N.sort_values("date").drop_duplicates("week", keep="last")
valid = N[N.n_dried_districts >= 3].copy()
audit["national_weeks_total"] = len(N); audit["national_weeks_with_dried_target(>=3 districts)"] = len(valid)
gap = valid.date.diff().dt.days; audit["median_gap_days"] = float(gap.median()); audit["gaps_gt_10_days"] = int((gap > 10).sum())
N.to_csv(CLN / "areca_sl_national_weekly.csv", index=False)

# --- features ---------------------------------------------------------------------------------------
V = valid.reset_index(drop=True)
APP_NEXT = os.environ.get("APP_NEXT") == "1"   # app mode: append the NEXT report week (price unknown) so the app can forecast from the latest report
if APP_NEXT:
    nxt = {c: np.nan for c in V.columns}; nxt["date"] = V.date.max() + pd.Timedelta(days=7); nxt["week"] = nxt["date"].to_period("W-SUN").start_time
    V = pd.concat([V, pd.DataFrame([nxt])], ignore_index=True)
D = pd.DataFrame({"date": V.date, "week": V.week, "target_dried": V.sl_dried_mean, "n_dried_districts": V.n_dried_districts})
p = V.sl_dried_mean
for L in (1, 2, 3, 4, 8):
    D[f"dried_lag{L}"] = p.shift(L)
D["dried_chg1"] = np.log(p.shift(1) / p.shift(2)); D["dried_chg4"] = np.log(p.shift(1) / p.shift(5))
D["dried_roll4_mean"] = p.shift(1).rolling(4).mean(); D["dried_roll8_std"] = np.log(p).diff().shift(1).rolling(8).std()
D["dried_roll12_mean"] = p.shift(1).rolling(12).mean()
D["dried_dev_from_roll12"] = np.log(p.shift(1) / D["dried_roll12_mean"])
D["district_spread_lag1"] = (V.sl_dried_sd / V.sl_dried_mean).shift(1)
D["fresh_lag1"] = V.sl_fresh_mean.shift(1); D["fresh_lag4_mean"] = V.sl_fresh_mean.shift(1).rolling(4, min_periods=2).mean()
D["fresh_per_dried_lag1"] = (V.sl_fresh_mean / V.sl_dried_mean).shift(1)    # LKR per 100 nuts divided by LKR per kg dried (units differ; relationship feature only)
D["weeks_since_last_report"] = (V.week - V.week.shift(1)).dt.days / 7
D["woy_sin"] = np.sin(2 * np.pi * V.week.dt.isocalendar().week.astype(float).values / 52); D["woy_cos"] = np.cos(2 * np.pi * V.week.dt.isocalendar().week.astype(float).values / 52)
D["month"] = V.week.dt.month
# India (previous complete week), converted to LKR/kg with FX of that same previous week
ind = pd.read_csv(CLN / "india_areca_weekly_indicators.csv", parse_dates=["week"]); fx = pd.read_csv(CLN / "fx_weekly.csv", parse_dates=["week"])
prev = D[["week"]].copy(); prev["wk_prev"] = prev.week - pd.Timedelta(days=7)
for reg in ("all", "karnataka", "kerala", "assam", "karnataka_chali", "karnataka_rashi"):
    s = ind[ind.region == reg].set_index("week")[["modal_median", "dispersion_iqr_over_median", "n_obs"]]
    s = s.reindex(pd.date_range(s.index.min(), "2026-12-01", freq="W-MON"))
    s["chg1"] = np.log(s.modal_median / s.modal_median.shift(1)); s["chg4"] = np.log(s.modal_median / s.modal_median.shift(4))
    s["ffill_age_w"] = (s.modal_median.notna()).astype(int).groupby(s.modal_median.notna().cumsum()).cumsum().sub(1).where(s.modal_median.isna(), 0)
    m = prev.merge(s.add_prefix(f"in_{reg}_").reset_index().rename(columns={"index": "wk_prev"}), on="wk_prev", how="left")
    for c in [c for c in m.columns if c.startswith(f"in_{reg}_")]: D[c] = m[c].values
fxp = prev.merge(fx.rename(columns={"week": "wk_prev"}), on="wk_prev", how="left")
D["fx_inr_lkr_prevwk"] = fxp.inr_lkr.values; D["fx_usd_lkr_prevwk"] = fxp.usd_lkr.values
fxs = fx.set_index("week").inr_lkr; D["fx_inr_lkr_chg4"] = np.log(fxs.reindex(prev.wk_prev).values / fxs.shift(4).reindex(prev.wk_prev).values)
D["india_karnataka_lkr_kg_prevwk"] = D["in_karnataka_modal_median"] * D["fx_inr_lkr_prevwk"]
D["india_sl_ratio_prevwk"] = D["india_karnataka_lkr_kg_prevwk"] / D["dried_lag1"]      # India (converted) vs SL last price; NOT a grade-equivalence claim
# weather
wx = pd.read_csv(CLN / "weather_weekly_features.csv", parse_dates=["week"]) if (CLN / "weather_weekly_features.csv").exists() else None
if wx is not None:
    D = D.merge(wx, on="week", how="left")
# policy events (dates from secondary sources; see reports). Flags apply from effective date; not universal (EOU/SEZ/Advance Authorisation exempt)
pol = pd.DataFrame([("2023-02-15", "india_mip_351_080280"), ("2025-04-02", "india_roasted_areca_mip"), ("2025-10-15", "india_08028090_prohibited_below_351")], columns=["eff", "name"])
for _, r in pol.iterrows(): D[f"policy_{r['name']}"] = (D.date >= pd.Timestamp(r["eff"])).astype(int)
# macro regime
D["post_fx_float_2022_03"] = (D.date >= "2022-03-08").astype(int)
if APP_NEXT:
    (ROOT / "data" / "app").mkdir(parents=True, exist_ok=True); D.to_csv(ROOT / "data" / "app" / "areca_features_with_next.csv", index=False)
    print("app feature table written; next origin", D.date.iloc[-1].date()); raise SystemExit
D.to_csv(MRG / "areca_weekly_features.csv", index=False)
feat_cols = [c for c in D.columns if c not in ("date", "week", "target_dried")]
audit["feature_table_rows"] = len(D); audit["feature_columns"] = len(feat_cols)
local = ["dried_lag1", "dried_lag2", "dried_lag3", "dried_lag4", "dried_lag8", "dried_chg1", "dried_chg4", "dried_roll4_mean", "dried_roll8_std", "dried_roll12_mean",
         "dried_dev_from_roll12", "district_spread_lag1", "fresh_lag1", "fresh_lag4_mean", "fresh_per_dried_lag1", "weeks_since_last_report", "woy_sin", "woy_cos"]
audit["rows_complete_local"] = int(D.dropna(subset=["target_dried"] + local).shape[0])
audit["rows_complete_local_plus_india_karnataka"] = int(D.dropna(subset=["target_dried"] + local + ["in_karnataka_modal_median", "fx_inr_lkr_prevwk"]).shape[0])
if wx is not None:
    wxc = [c for c in D.columns if c.startswith("lk_areca_")]
    audit["rows_complete_local_plus_weather"] = int(D.dropna(subset=["target_dried"] + local + wxc).shape[0])
audit["overlap_SL_India_weeks_karnataka"] = int(D.dropna(subset=["target_dried", "in_karnataka_modal_median"]).shape[0])
(REP / "areca_audit.json").write_text(json.dumps(audit, indent=1, default=str))
print(json.dumps({k: v for k, v in audit.items() if not isinstance(v, dict)}, indent=1))
