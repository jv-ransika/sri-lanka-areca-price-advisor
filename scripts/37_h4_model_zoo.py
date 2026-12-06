"""4-week-ahead model zoo: statistical time-series models, other classical ML, hybrid, vs existing ensembles. Same test origins as 36_horizon_sweep (h=4).
Statistical models are refit at EVERY origin on the log price series up to the last known report (no future data).
Hybrid = ETS forecast x exp(ExtraTrees prediction of ETS's log error), trees trained only on origins whose outcome is known.
Output: reports/h4_model_zoo.csv, reports/h4_model_zoo_predictions.csv
"""
import os, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import r2_score
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; REP = ROOT / "reports"
D = pd.read_csv(ROOT / "data/merged/areca_weekly_features.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
exec(open(ROOT / "scripts/36_horizon_sweep.py", encoding="utf-8").read().split("P = D.target_dried.values")[0].split("D = pd.read_csv")[1].split("\n", 1)[1])  # reuse feature lists
FEATS = LOCAL + INTL + WX + POL
P = D.target_dried.values; L = D.dried_lag1.values; n = len(D); H = 4; logP = np.log(P)
y = np.full(n, np.nan); y[: n - (H - 1)] = np.log(P[H - 1:] / L[: n - (H - 1)])
valid = np.where(~np.isnan(y) & ~np.isnan(L))[0]; first = valid[0]
test = np.array([i for i in valid if i - first >= 104 and i + H - 1 < n]); act = P[test + H - 1]; last = L[test]

def stat_fc(kind, i):
    import warnings; warnings.filterwarnings("ignore")
    s = logP[: i]                                     # reports 0..i-1 (last known = i-1)
    if kind == "ETS (damped trend)":
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        f = ExponentialSmoothing(s, trend="add", damped_trend=True).fit(optimized=True).forecast(H)[-1]
    elif kind == "ETS (simple)":
        from statsmodels.tsa.holtwinters import SimpleExpSmoothing
        f = SimpleExpSmoothing(s).fit().forecast(H)[-1]
    elif kind == "ARIMA(1,1,1)":
        from statsmodels.tsa.arima.model import ARIMA
        f = ARIMA(s, order=(1, 1, 1)).fit().forecast(H)[-1]
    elif kind == "Theta":
        from statsmodels.tsa.forecasting.theta import ThetaModel
        f = np.asarray(ThetaModel(pd.Series(s), period=52, deseasonalize=False).fit().forecast(H))[-1]
    return float(np.exp(f))

def run_stat(kind):
    t0 = time.time(); out = [stat_fc(kind, i) for i in test]; return kind, np.array(out), time.time() - t0

def make(name):
    from sklearn.pipeline import make_pipeline; from sklearn.impute import SimpleImputer; from sklearn.preprocessing import StandardScaler
    if name == "SVR": from sklearn.svm import SVR; return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), SVR(C=0.3, epsilon=0.02))
    if name == "KNN": from sklearn.neighbors import KNeighborsRegressor; return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), KNeighborsRegressor(15, weights="distance"))
    if name == "HistGradientBoosting": from sklearn.ensemble import HistGradientBoostingRegressor; return HistGradientBoostingRegressor(max_depth=3, learning_rate=0.04, max_iter=300, min_samples_leaf=15, random_state=0)
    if name == "Huber": from sklearn.linear_model import HuberRegressor; return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), HuberRegressor(alpha=1.0, max_iter=2000))
    if name == "ElasticNet": from sklearn.linear_model import ElasticNetCV; return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), ElasticNetCV(l1_ratio=[.1, .5, .9], cv=3))
    if name == "LinearRegression (local)": from sklearn.linear_model import LinearRegression; return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LinearRegression())
    if name == "ExtraTrees": from sklearn.ensemble import ExtraTreesRegressor; return make_pipeline(SimpleImputer(strategy="median"), ExtraTreesRegressor(300, min_samples_leaf=3, max_features=0.5, random_state=0, n_jobs=1))

def run_ml(name, cols, target=None):
    t0 = time.time(); yy = y if target is None else target; X = D[cols].values; out = []; m = None
    for k, i in enumerate(test):
        if m is None or k % 8 == 0:
            tr = valid[(valid + H - 1 < i) & ~np.isnan(yy[valid])]; m = make(name).fit(X[tr], yy[tr])
        out.append(float(m.predict(X[[i]])[0]))
    return name, np.array(out), time.time() - t0

t0 = time.time()
STATS = ["ETS (damped trend)", "ETS (simple)", "ARIMA(1,1,1)", "Theta"]
ML = [("SVR", FEATS), ("KNN", FEATS), ("HistGradientBoosting", FEATS), ("Huber", FEATS), ("ElasticNet", FEATS), ("LinearRegression (local)", LOCAL)]
res = Parallel(n_jobs=min(11, os.cpu_count() - 1), verbose=5)([delayed(run_stat)(k) for k in STATS] + [delayed(run_ml)(nm, c) for nm, c in ML])
print(f"stage 1 done {time.time() - t0:.0f}s", flush=True)
fc = {"Persistence (same price)": last}
for name, p, s in res:
    fc[name] = p if name in STATS else last * np.exp(p)

# hybrid: ETS at every report (needed as feature/base for training rows) -> trees learn ETS's log error
ets_all = np.full(n, np.nan)
def ets_at(i):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    import warnings; warnings.filterwarnings("ignore")
    return i, float(np.exp(ExponentialSmoothing(logP[:i], trend="add", damped_trend=True).fit().forecast(H)[-1]))
idx_all = [i for i in valid if i >= 30]
for i, v in Parallel(n_jobs=11)(delayed(ets_at)(i) for i in idx_all): ets_all[i] = v
D["ets_fc_ratio"] = np.log(ets_all / L)                   # ETS's predicted 4-week log change, known at origin
err = np.full(n, np.nan); ok = ~np.isnan(ets_all) & ~np.isnan(y); err[ok] = y[ok] - D.ets_fc_ratio.values[ok]
name, pe, _ = run_ml("ExtraTrees", FEATS + ["ets_fc_ratio"], target=err)
fc["Hybrid: ETS + ExtraTrees on ETS error"] = ets_all[test] * np.exp(pe)
name, pq, _ = run_ml("ExtraTrees", FEATS + ["ets_fc_ratio"])
fc["ExtraTrees + ETS-forecast feature"] = last * np.exp(pq)

# bring in the ensembles from the sweep (same test origins)
sw = pd.read_csv(REP / "horizon_sweep_h4_predictions.csv", parse_dates=["date"])
assert np.allclose(sw.actual.values, act)
for c in ["ExtraTrees", "CatBoost", "RandomForest", "LightGBM", "XGBoost", "Voting (ET+CatBoost+LGBM+RF)", "Stacking (NNLS on past forecasts, incl. persistence)", "Voting + persistence (shrink 50%)", "Ridge", "LinearRegression"]:
    fc[c + (" (sweep)" if c in ("ExtraTrees",) else "")] = sw[c].values
fc["Voting(trees) + ETS + persistence (equal thirds)"] = np.exp((np.log(sw["Voting (ET+CatBoost+LGBM+RF)"].values) + np.log(fc["ETS (damped trend)"]) + np.log(last)) / 3)
rows = []; rng = np.random.default_rng(0); bp = np.abs(last - act)
for k, f in fc.items():
    ae = np.abs(f - act); d = bp - ae
    bs = [d[(rng.integers(0, len(d) - H, len(d) // H)[:, None] + np.arange(H)).ravel()].mean() for _ in range(500)]
    rows.append(dict(model=k, MAE=round(float(ae.mean()), 2), RMSE=round(float(np.sqrt(((f - act) ** 2).mean())), 2), MAPE_pct=round(float((ae / act).mean() * 100), 2),
                     R2_level=round(float(r2_score(act, f)), 4), gain_vs_persistence_pct=round(float((1 - ae.mean() / bp.mean()) * 100), 2),
                     ci95_lo=round(float(np.percentile(bs, 2.5)), 2), ci95_hi=round(float(np.percentile(bs, 97.5)), 2)))
T = pd.DataFrame(rows).sort_values("MAE"); T.to_csv(REP / "h4_model_zoo.csv", index=False)
pd.DataFrame({"date": D.date[test].values, "actual": act, **fc}).to_csv(REP / "h4_model_zoo_predictions.csv", index=False)
print(T.to_string(index=False)); print(f"total {time.time() - t0:.0f}s")
