"""Ablation: final ensemble WITHOUT any absolute price levels and WITHOUT any Indian data.
Features: Sri Lankan price CHANGES/ratios only + month number + season + weather + FX change + policy flags.
Same tuned member settings (models/areca_h4_meta.json), same blend w, same 2022-2026 holdout walk-forward as 38_tune_final.py.
"""
import json, os, warnings
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import r2_score
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; REP = ROOT / "reports"
D = pd.read_csv(ROOT / "data/merged/areca_weekly_features.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
meta = json.load(open(ROOT / "models/areca_h4_meta.json"))
D["month_num"] = D.date.dt.month
r = np.log(D.target_dried / D.target_dried.shift(1)).shift(1)       # weekly changes known at origin
D["chg_lag2"] = r.shift(1); D["vol4"] = r.rolling(4).std(); D["chg8"] = np.log(D.dried_lag1 / D.dried_lag8)
D["fresh_chg4"] = np.log(D.fresh_lag1 / D.fresh_lag4_mean)
WX = [c for c in D.columns if (c.startswith("lk_areca_") or c.startswith("in_karnataka_")) and ("rain_sum_" in c or "temp_mean_" in c) and c.split("_")[-1] in ("30d", "90d")]
NOPRICE = ["dried_chg1", "chg_lag2", "dried_chg4", "chg8", "dried_dev_from_roll12", "dried_roll8_std", "vol4", "district_spread_lag1", "fresh_per_dried_lag1", "fresh_chg4",
           "weeks_since_last_report", "month_num", "woy_sin", "woy_cos", "fx_inr_lkr_chg4"] + WX + [c for c in D.columns if c.startswith("policy_")] + ["post_fx_float_2022_03"]
FULL = meta["features"]
H = 4; P = D.target_dried.values; L = D.dried_lag1.values; n = len(D)
y = np.full(n, np.nan); y[: n - (H - 1)] = np.log(P[H - 1:] / L[: n - (H - 1)])
valid = np.where(~np.isnan(y) & ~np.isnan(L))[0]
hold = valid[(D.date.values[valid] >= np.datetime64("2022-01-01")) & (valid + H - 1 < n)]
def make(name, p):
    from sklearn.pipeline import make_pipeline; from sklearn.impute import SimpleImputer
    if name == "ExtraTrees": from sklearn.ensemble import ExtraTreesRegressor; return make_pipeline(SimpleImputer(strategy="median"), ExtraTreesRegressor(random_state=0, n_jobs=1, **p))
    if name == "RandomForest": from sklearn.ensemble import RandomForestRegressor; return make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(random_state=0, n_jobs=1, **p))
    if name == "CatBoost": from catboost import CatBoostRegressor; return CatBoostRegressor(random_seed=0, verbose=0, thread_count=1, **p)
    if name == "LightGBM": from lightgbm import LGBMRegressor; return LGBMRegressor(random_state=0, verbose=-1, n_jobs=1, subsample=0.8, subsample_freq=1, **p)
def wf(name, cols, tag):
    X = D[cols].values; p = meta["tuning"][name]["best_params"]; out = []; m = None
    for k, i in enumerate(hold):
        if m is None or k % 8 == 0: tr = valid[valid + H - 1 < i]; m = make(name, p).fit(X[tr], y[tr])
        out.append(float(m.predict(X[[i]])[0]))
    return tag, name, np.array(out)
R = Parallel(n_jobs=8)(delayed(wf)(m, cols, tag) for tag, cols in (("no_price", NOPRICE), ("full", FULL)) for m in meta["members"])
act = P[hold + H - 1]; last = L[hold]; w = meta["w"]; rows = []; rng = np.random.default_rng(0); bp = np.abs(last - act)
def add(name, f):
    ae = np.abs(f - act); d = bp - ae; bs = [d[(rng.integers(0, len(d) - H, len(d) // H)[:, None] + np.arange(H)).ravel()].mean() for _ in range(1000)]
    rows.append(dict(model=name, MAE=round(float(ae.mean()), 2), MAPE_pct=round(float((ae / act).mean() * 100), 2), R2=round(float(r2_score(act, f)), 4),
                     vs_same_price_pct=round(float((1 - ae.mean() / bp.mean()) * 100), 2), ci95_gain=[round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)]))
add("Persistence (same price)", last)
for tag in ("full", "no_price"):
    mem = {m: o for t, m, o in R if t == tag}
    add(f"Ensemble {tag} (w={w})", last * np.exp(w * np.mean(list(mem.values()), axis=0)))
    add(f"Ensemble {tag} (no blend)", last * np.exp(np.mean(list(mem.values()), axis=0)))
    for m in mem: add(f"{m} {tag}", last * np.exp(mem[m]))
T = pd.DataFrame(rows).sort_values("MAE"); T.to_csv(REP / "ablation_no_price_levels.csv", index=False)
print("no-price features:", len(NOPRICE), NOPRICE); print(T.to_string(index=False))
