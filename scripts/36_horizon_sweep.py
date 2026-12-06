"""Horizon sweep 4..10 weeks: all model types vs 'same price' (persistence) and linear regression, in parallel on CPU cores.
Origin = just before report i (last known price = report i-1). Target = log(price at report i+h-1 / last known price).
Leak guard: training row j used for origin i only if j+h-1 < i. Walk-forward expanding window, refit every 8 origins.
Ensembles (no extra fits): Voting = mean of member forecasts; Stacking = non-negative linear weights learned on PAST out-of-sample forecasts only.
Output: reports/horizon_sweep.json, reports/horizon_sweep_table.csv, reports/figures/horizon_sweep.png
"""
import json, os, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import nnls
from sklearn.metrics import r2_score
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; REP = ROOT / "reports"; FIG = REP / "figures"
D = pd.read_csv(ROOT / "data/merged/areca_weekly_features.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
LOCAL = ["dried_lag1", "dried_lag2", "dried_lag3", "dried_lag4", "dried_lag8", "dried_chg1", "dried_chg4", "dried_roll4_mean", "dried_roll8_std", "dried_roll12_mean",
         "dried_dev_from_roll12", "district_spread_lag1", "fresh_lag1", "fresh_lag4_mean", "fresh_per_dried_lag1", "weeks_since_last_report", "woy_sin", "woy_cos"]
INTL = ["in_karnataka_modal_median", "in_karnataka_chg1", "in_karnataka_chg4", "in_karnataka_dispersion_iqr_over_median", "in_kerala_modal_median", "in_kerala_chg1", "in_all_modal_median",
        "in_all_chg4", "in_karnataka_chali_modal_median", "in_karnataka_rashi_modal_median", "fx_inr_lkr_prevwk", "fx_inr_lkr_chg4", "fx_usd_lkr_prevwk", "india_karnataka_lkr_kg_prevwk", "india_sl_ratio_prevwk"]
WX = [c for c in D.columns if (c.startswith("lk_areca_") or c.startswith("in_karnataka_")) and ("rain_sum_" in c or "temp_mean_" in c) and c.split("_")[-1] in ("30d", "90d")]
POL = [c for c in D.columns if c.startswith("policy_")] + ["post_fx_float_2022_03"]
FEATS = LOCAL + INTL + WX + POL
P = D.target_dried.values; L = D.dried_lag1.values; n = len(D); X = D[FEATS]
HORIZONS = list(range(4, 11)); MODELS = ["LinearRegression", "Ridge", "ExtraTrees", "RandomForest", "CatBoost", "LightGBM", "XGBoost", "GradBoost"]

def make(name):
    from sklearn.pipeline import make_pipeline; from sklearn.impute import SimpleImputer; from sklearn.preprocessing import StandardScaler
    if name == "LinearRegression":
        from sklearn.linear_model import LinearRegression; return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LinearRegression())
    if name == "Ridge":
        from sklearn.linear_model import RidgeCV; return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 20)))
    if name == "ExtraTrees":
        from sklearn.ensemble import ExtraTreesRegressor; return make_pipeline(SimpleImputer(strategy="median"), ExtraTreesRegressor(300, min_samples_leaf=3, max_features=0.5, random_state=0, n_jobs=1))
    if name == "RandomForest":
        from sklearn.ensemble import RandomForestRegressor; return make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(300, min_samples_leaf=3, max_features=0.5, random_state=0, n_jobs=1))
    if name == "CatBoost":
        from catboost import CatBoostRegressor; return CatBoostRegressor(iterations=300, depth=4, learning_rate=0.05, random_seed=0, verbose=0, thread_count=1)
    if name == "LightGBM":
        from lightgbm import LGBMRegressor; return LGBMRegressor(n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8, subsample_freq=1, colsample_bytree=0.6, min_child_samples=15, random_state=0, verbose=-1, n_jobs=1)
    if name == "XGBoost":
        from xgboost import XGBRegressor; return XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.6, random_state=0, verbosity=0, n_jobs=1)
    if name == "GradBoost":
        from sklearn.pipeline import make_pipeline as mp; from sklearn.impute import SimpleImputer as SI; from sklearn.ensemble import GradientBoostingRegressor
        return mp(SI(strategy="median"), GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8, random_state=0))

def setup(h):
    y = np.full(n, np.nan); y[: n - (h - 1)] = np.log(P[h - 1:] / L[: n - (h - 1)])
    valid = np.where(~np.isnan(y) & ~np.isnan(L))[0]; first = valid[0]
    test = np.array([i for i in valid if i - first >= 104 and i + h - 1 < n]); return y, valid, test

def run(h, name):
    t0 = time.time(); y, valid, test = setup(h); out = []; m = None
    for k, i in enumerate(test):
        if m is None or k % 8 == 0:
            tr = valid[valid + h - 1 < i]; m = make(name).fit(X.iloc[tr].values, y[tr])
        out.append(float(m.predict(X.iloc[[i]].values)[0]))
    return h, name, np.array(out), time.time() - t0

t0 = time.time()
jobs = [(h, m) for h in HORIZONS for m in MODELS]
res = Parallel(n_jobs=min(11, os.cpu_count() - 1), verbose=5)(delayed(run)(h, m) for h, m in jobs)
print(f"all fits done in {time.time() - t0:.0f}s", flush=True)
pred = {(h, m): p for h, m, p, _ in res}; secs = {(h, m): s for h, m, _, s in res}

rows, OUT = [], {}
rng = np.random.default_rng(0)
for h in HORIZONS:
    y, valid, test = setup(h); act = P[test + h - 1]; last = L[test]; logret = np.log(act / last)
    fc = {"Persistence (same price)": last, "4-week average": D.dried_roll4_mean.values[test]}
    for m in MODELS: fc[m] = last * np.exp(pred[(h, m)])
    mem = ["ExtraTrees", "CatBoost", "LightGBM", "RandomForest"]
    fc["Voting (ET+CatBoost+LGBM+RF)"] = last * np.exp(np.mean([pred[(h, m)] for m in mem], axis=0))
    # stacking: NNLS weights over [members..., persistence(=0 log-return)] fitted on PAST test origins whose outcome is known
    Z = np.column_stack([pred[(h, m)] for m in mem] + [np.zeros(len(test))]); st = np.zeros(len(test)); W = None
    for k in range(len(test)):
        known = np.where(test[:k] + h - 1 < test[k])[0]
        if len(known) >= 52 and (W is None or k % 8 == 0): W, _ = nnls(Z[known], logret[known]); W = W / W.sum() if W.sum() > 0 else W
        st[k] = Z[k] @ W if W is not None else np.mean(Z[k, :-1])
    fc["Stacking (NNLS on past forecasts, incl. persistence)"] = last * np.exp(st)
    fc["Voting + persistence (shrink 50%)"] = last * np.exp(0.5 * np.mean([pred[(h, m)] for m in mem], axis=0))
    base_p = np.abs(fc["Persistence (same price)"] - act); base_lr = np.abs(fc["LinearRegression"] - act)
    H = {}
    for name, f in fc.items():
        e = f - act; ae = np.abs(e)
        d = base_p - ae; blocks = np.array([d[(rng.integers(0, len(d) - h, len(d) // h)[:, None] + np.arange(h)).ravel()].mean() for _ in range(400)])
        H[name] = dict(MAE=round(float(ae.mean()), 2), RMSE=round(float(np.sqrt((e ** 2).mean())), 2), MAPE_pct=round(float((ae / act).mean() * 100), 2),
                       R2_level=round(float(r2_score(act, f)), 4), R2_change=round(float(r2_score(logret, np.log(f / last))), 4),
                       gain_vs_persistence_pct=round(float((1 - ae.mean() / base_p.mean()) * 100), 2), gain_vs_linreg_pct=round(float((1 - ae.mean() / base_lr.mean()) * 100), 2),
                       ci95_MAE_gain_vs_persistence=[round(float(np.percentile(blocks, 2.5)), 2), round(float(np.percentile(blocks, 97.5)), 2)])
        rows.append(dict(horizon_weeks=h, model=name, **{k: v for k, v in H[name].items() if k != "ci95_MAE_gain_vs_persistence"}, ci_lo=H[name]["ci95_MAE_gain_vs_persistence"][0], ci_hi=H[name]["ci95_MAE_gain_vs_persistence"][1]))
    OUT[f"h{h}"] = dict(n_test=len(test), first=str(D.date[test[0]].date()), last=str(D.date[test[-1]].date()), results=H)
    pd.DataFrame({"date": D.date[test].values, "actual": act, **{k: v for k, v in fc.items()}}).to_csv(REP / f"horizon_sweep_h{h}_predictions.csv", index=False)
T = pd.DataFrame(rows); T.to_csv(REP / "horizon_sweep_table.csv", index=False)
OUT["fit_seconds"] = {f"h{h}|{m}": round(s, 1) for (h, m), s in secs.items()}
OUT["features"] = FEATS
(REP / "horizon_sweep.json").write_text(json.dumps(OUT, indent=1))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(10, 5))
for name, col, lw in [("Persistence (same price)", "#9aa3ad", 2.2), ("LinearRegression", "#d94f4f", 1.6), ("ExtraTrees", "#2a9d6f", 1.2), ("CatBoost", "#8a5cd0", 1.2),
                      ("Voting (ET+CatBoost+LGBM+RF)", "#257de0", 2.2), ("Stacking (NNLS on past forecasts, incl. persistence)", "#f0a500", 1.6)]:
    s = T[T.model == name].sort_values("horizon_weeks"); ax.plot(s.horizon_weeks, s.MAE, marker="o", color=col, lw=lw, label=name)
ax.set_xlabel("forecast horizon (weeks ahead)"); ax.set_ylabel("MAE (LKR per kg)"); ax.set_title("Dried areca forecast error by horizon (walk-forward test)", loc="left")
ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e6e9ee"); ax.legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(FIG / "horizon_sweep.png", dpi=140)
best = T[~T.model.isin(["Persistence (same price)", "4-week average", "LinearRegression", "Ridge"])].sort_values("MAE").groupby("horizon_weeks").head(1)
print(best[["horizon_weeks", "model", "MAE", "gain_vs_persistence_pct", "gain_vs_linreg_pct", "ci_lo", "ci_hi", "R2_level"]].to_string(index=False))
print(T[T.model.isin(["Persistence (same price)", "LinearRegression"])][["horizon_weeks", "model", "MAE", "R2_level"]].to_string(index=False))
