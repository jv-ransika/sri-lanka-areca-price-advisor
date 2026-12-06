"""Generate reports/data_dictionary.csv with exact calculation for every column of the cleaned/merged tables."""
import re
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]; CLN = ROOT / "data" / "cleaned"; MRG = ROOT / "data" / "merged"
rows = []
def add(ds, col, desc, unit, vtype, calc): rows.append(dict(dataset=ds, column=col, description=desc, unit=unit, value_type=vtype, calculation=calc))
F = "areca_weekly_features.csv"
spec = {
 "date": ("Report 'Date of collection' (Tuesday typically)", "date", "observed", "page date; filename date if page year != folder year (10 files)"),
 "week": ("Monday of the report's ISO week", "date", "engineered", "date.to_period('W-SUN').start_time"),
 "target_dried": ("TARGET: national dried areca (Karunka) average farm-gate price", "LKR/kg", "observed (derived by agency)", "mean over districts of the 'Average Price' column; equals the report's own 'National' row (checked)"),
 "n_dried_districts": ("districts with a valid dried price that week", "count", "engineered", "count of non-null dried_average (valid 50-1500 LKR/kg, average<=highest)"),
 "weeks_since_last_report": ("weeks between this and previous report week", "weeks", "engineered", "(week - previous week)/7"),
 "woy_sin": ("week-of-year seasonality", "-1..1", "engineered", "sin(2*pi*ISO week/52)"), "woy_cos": ("week-of-year seasonality", "-1..1", "engineered", "cos(2*pi*ISO week/52)"),
 "month": ("calendar month", "1-12", "engineered", "week.month"),
 "dried_chg1": ("log change between last two reports", "log", "engineered", "log(P[t-1]/P[t-2])"), "dried_chg4": ("log change over 4 reports (ending t-1)", "log", "engineered", "log(P[t-1]/P[t-5])"),
 "dried_roll4_mean": ("mean of previous 4 reports", "LKR/kg", "engineered", "P.shift(1).rolling(4).mean()"), "dried_roll12_mean": ("mean of previous 12 reports", "LKR/kg", "engineered", "P.shift(1).rolling(12).mean()"),
 "dried_roll8_std": ("volatility of last 8 weekly log returns (ending t-1)", "log", "engineered", "log(P).diff().shift(1).rolling(8).std()"),
 "dried_dev_from_roll12": ("deviation of last price from 12-report mean", "log", "engineered", "log(P[t-1]/roll12_mean)"),
 "district_spread_lag1": ("cross-district coefficient of variation, previous report", "ratio", "engineered", "(sd/mean of district dried prices).shift(1)"),
 "fresh_lag1": ("previous report: mean district fresh price", "LKR per 100 nuts", "engineered", "mean of fresh_average over districts, shift(1)"),
 "fresh_lag4_mean": ("mean of previous 4 fresh prices", "LKR per 100 nuts", "engineered", "fresh.shift(1).rolling(4,min_periods=2).mean()"),
 "fresh_per_dried_lag1": ("fresh price per 100 nuts divided by dried price per kg, previous report", "ratio (mixed units)", "engineered", "(fresh_mean/dried_mean).shift(1)"),
 "fx_inr_lkr_prevwk": ("LKR per 1 INR, mean of previous complete week", "LKR/INR", "engineered", "weekly mean of (USD/LKR CBSL / USD/INR ECB), week = W-7"),
 "fx_usd_lkr_prevwk": ("USD/LKR TT selling, previous complete week", "LKR/USD", "observed (weekly mean)", "weekly mean of daily rate, ffilled over non-publication days"),
 "fx_inr_lkr_chg4": ("log change of INR/LKR over 4 weeks ending previous week", "log", "engineered", "log(fx[W-7]/fx[W-35])"),
 "india_karnataka_lkr_kg_prevwk": ("Karnataka mandi modal price converted to LKR/kg (previous complete week)", "LKR/kg", "engineered", "median modal INR/quintal /100 * INR/LKR"),
 "india_sl_ratio_prevwk": ("converted Karnataka price / last SL dried price", "ratio", "engineered", "india_karnataka_lkr_kg_prevwk / dried_lag1 (grades NOT equivalent)"),
 "post_fx_float_2022_03": ("LKR float date flag", "0/1", "engineered", "date >= 2022-03-08"),
}
for L in (1, 2, 3, 4, 8): spec[f"dried_lag{L}"] = (f"SL dried national price {L} report(s) earlier", "LKR/kg", "engineered", f"target.shift({L})")
df = pd.read_csv(MRG / F, nrows=3)
for c in df.columns:
    if c in spec: d, u, t, k = spec[c]; add(F, c, d, u, t, k); continue
    m = re.match(r"in_(\w+?)_(modal_median|dispersion_iqr_over_median|n_obs|chg1|chg4|ffill_age_w)$", c)
    if m: add(F, c, f"India AGMARKNET areca, region/variety group '{m[1]}': {m[2]} of week W-7", "INR/kg (modal_median) / ratio / log", "engineered", "weekly aggregate over market-day rows with modal price 1000-100000 INR/quintal, /100; chg = log ratio vs 1/4 weeks earlier"); continue
    m = re.match(r"(lk_areca|lk_cinnamon|in_karnataka|in_kerala|in_assam)_(rain_sum|temp_mean|tmax_mean|tmin_mean|rh_mean|sun_sum|soil_mean|et0_sum)_(\d+)d$", c)
    if m: add(F, c, f"{m[2]} over trailing {m[3]} days ending Sunday before report week, spatial mean of {m[1]} points", "mm / degC / % / h / m3m3", "engineered from observed reanalysis", "rolling window on daily series, min_periods=window"); continue
    m = re.match(r"policy_(.+)", c)
    if m: add(F, c, f"policy regime flag: {m[1]}", "0/1", "engineered", "1 if report date >= effective date (see policy_events_india_areca.csv)"); continue
    add(F, c, "(see 30_build_areca_dataset.py)", "", "", "")
for name, desc in {"areca_sl_district_clean.csv": "validated district-week SL areca prices (dried Rs/kg avg+max, fresh Rs/100 nuts avg+max)", "areca_sl_national_weekly.csv": "weekly national aggregates",
                   "india_areca_weekly_indicators.csv": "weekly Indian mandi indicators per region (modal_median INR/kg etc.)", "fx_weekly.csv": "weekly mean FX", "weather_weekly_features.csv": "trailing weather windows",
                   "trade_india_imports_monthly.csv": "India monthly HS080280 imports (kg, USD, unit value, Sri Lanka share)", "policy_events_india_areca.csv": "dated policy events with exemptions",
                   "faostat_monthly_producer_price_lkr_kg.csv": "FAOSTAT monthly producer prices LKR/kg areca/cinnamon/tea", "exagri_long_all_products.csv": "all 50 product columns x district x date long table (raw string kept in raw_value)",
                   "exagri_cinnamon_long.csv": "cinnamon grade prices long table"}.items():
    p = CLN / name
    if p.exists():
        for c in pd.read_csv(p, nrows=2).columns: add(name, c, desc if c in ("value", "date") else "", "", "", "")
pd.DataFrame(rows).to_csv(ROOT / "reports" / "data_dictionary.csv", index=False); print(len(rows), "dictionary rows")
