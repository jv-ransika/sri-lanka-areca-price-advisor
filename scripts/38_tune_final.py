"""Tune + evaluate + save the final 4-week-ahead dried areca model (voting ensemble shrunk toward last price).

1. DEVELOPMENT period (origins before 2022-01-01): randomized hyper-parameter search per member (ExtraTrees, RandomForest, CatBoost, LightGBM)
   with TimeSeriesSplit(5 folds, gap = horizon) -> no training target overlaps validation.
2. Blend weight w (share of the tree forecast vs last price) chosen on the development out-of-fold predictions only.
3. HOLDOUT (origins 2022-01-01 .. end): walk-forward, refit every 8 origins, compare tuned vs untuned vs baselines.
4. Calibrated 80% range: past-errors-only quantile of |log error| (split-conformal, rolling).
5. Refit on ALL data; save models/areca_h4_model.joblib + models/areca_h4_meta.json (features, w, interval quantile, metrics).
"""
import json, os, time, warnings
from pathlib import Path
import joblib, numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import TimeSeriesSplit, ParameterSampler
from sklearn.metrics import r2_score
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; REP = ROOT / "reports"; MOD = ROOT / "models"; MOD.mkdir(exist_ok=True)
D = pd.read_csv(ROOT / "data/merged/areca_weekly_features.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
exec(open(ROOT / "scripts/36_horizon_sweep.py", encoding="utf-8").read().split("P = D.target_dried.values")[0].split("D = pd.read_csv")[1].split("\n", 1)[1])
FEATS = LOCAL + INTL + WX + POL
H = 4; P = D.target_dried.values; L = D.dried_lag1.values; n = len(D); X = D[FEATS].values
y = np.full(n, np.nan); y[: n - (H - 1)] = np.log(P[H - 1:] / L[: n - (H - 1)])
valid = np.where(~np.isnan(y) & ~np.isnan(L))[0]
SPLIT = pd.Timestamp("2022-01-01")
dev = valid[D.date.values[valid] < SPLIT]; hold = valid[(D.date.values[valid] >= SPLIT) & (valid + H - 1 < n)]
MEMBERS = ["ExtraTrees", "RandomForest", "CatBoost", "LightGBM"]
SPACE = {
 "ExtraTrees": dict(n_estimators=[200, 400, 600], min_samples_leaf=[1, 3, 5, 10, 20], max_features=[0.3, 0.5, 0.7, 1.0], max_depth=[None, 6, 10]),
 "RandomForest": dict(n_estimators=[200, 400, 600], min_samples_leaf=[1, 3, 5, 10, 20], max_features=[0.3, 0.5, 0.7], max_depth=[None, 6, 10]),
 "CatBoost": dict(iterations=[200, 400, 700], depth=[3, 4, 5, 6], learning_rate=[0.02, 0.03, 0.05, 0.08], l2_leaf_reg=[1, 3, 10, 30]),
 "LightGBM": dict(n_estimators=[200, 400, 700], max_depth=[2, 3, 4, 6], learning_rate=[0.02, 0.03, 0.05], num_leaves=[7, 15, 31], min_child_samples=[10, 20, 40], colsample_bytree=[0.5, 0.7, 1.0]),
}
DEFAULT = {"ExtraTrees": dict(n_estimators=300, min_samples_leaf=3, max_features=0.5), "RandomForest": dict(n_estimators=300, min_samples_leaf=3, max_features=0.5),
           "CatBoost": dict(iterations=300, depth=4, learning_rate=0.05), "LightGBM": dict(n_estimators=300, max_depth=3, learning_rate=0.03, colsample_bytree=0.6, min_child_samples=15)}
N_ITER = 20

def make(name, p, threads=1):
    from sklearn.pipeline import make_pipeline; from sklearn.impute import SimpleImputer
    if name == "ExtraTrees": from sklearn.ensemble import ExtraTreesRegressor; return make_pipeline(SimpleImputer(strategy="median"), ExtraTreesRegressor(random_state=0, n_jobs=threads, **p))
    if name == "RandomForest": from sklearn.ensemble import RandomForestRegressor; return make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(random_state=0, n_jobs=threads, **p))
    if name == "CatBoost": from catboost import CatBoostRegressor; return CatBoostRegressor(random_seed=0, verbose=0, thread_count=threads, **p)
    if name == "LightGBM": from lightgbm import LGBMRegressor; return LGBMRegressor(random_state=0, verbose=-1, n_jobs=threads, subsample=0.8, subsample_freq=1, **p)
    if name == "LinearRegression": from sklearn.linear_model import LinearRegression; from sklearn.preprocessing import StandardScaler; return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LinearRegression())

tss = TimeSeriesSplit(n_splits=5, gap=H)
folds = [(dev[tr], dev[va]) for tr, va in tss.split(dev)]

def cv_score(name, p):
    oof = np.full(n, np.nan); errs = []
    for tr, va in folds:
        m = make(name, p).fit(X[tr], y[tr]); pr = m.predict(X[va]); oof[va] = pr
        errs.append(np.mean(np.abs(L[va] * np.exp(pr) - P[va + H - 1])))
    return name, p, float(np.mean(errs)), oof

t0 = time.time()
cands = [(m, dict(p)) for m in MEMBERS for p in ParameterSampler(SPACE[m], N_ITER, random_state=0)] + [(m, DEFAULT[m]) for m in MEMBERS]
res = Parallel(n_jobs=min(11, os.cpu_count() - 1), verbose=3)(delayed(cv_score)(m, p) for m, p in cands)
print(f"tuning {len(cands)} configs x 5 folds in {time.time() - t0:.0f}s", flush=True)
TUNE = {}
for m in MEMBERS:
    r = sorted([x for x in res if x[0] == m], key=lambda x: x[2]); dflt = [x for x in res if x[0] == m and x[1] == DEFAULT[m]][0]
    TUNE[m] = dict(best_params=r[0][1], cv_MAE=round(r[0][2], 2), default_cv_MAE=round(dflt[2], 2), oof=r[0][3], oof_default=dflt[3])
    print(m, "default", round(dflt[2], 2), "-> tuned", round(r[0][2], 2), r[0][1], flush=True)
# blend weight on dev out-of-fold predictions
va_all = np.concatenate([va for _, va in folds]); mean_oof = np.mean([TUNE[m]["oof"][va_all] for m in MEMBERS], axis=0)
bp = np.abs(L[va_all] - P[va_all + H - 1])
W = {w: float(np.mean(np.abs(L[va_all] * np.exp(w * mean_oof) - P[va_all + H - 1]))) for w in np.round(np.arange(0, 1.01, 0.1), 2)}
w_best = min(W, key=W.get); print("dev blend MAE by w:", {k: round(v, 2) for k, v in W.items()}, "-> w =", w_best, "| dev persistence", round(bp.mean(), 2), flush=True)

# holdout walk-forward
def wf(name, p):
    out = []; m = None
    for k, i in enumerate(hold):
        if m is None or k % 8 == 0:
            tr = valid[valid + H - 1 < i]; m = make(name, p).fit(X[tr], y[tr])
        out.append(float(m.predict(X[[i]])[0]))
    return name, str(p), np.array(out)
jobs = [(m, TUNE[m]["best_params"]) for m in MEMBERS] + [(m, DEFAULT[m]) for m in MEMBERS]
wfr = Parallel(n_jobs=9)(delayed(wf)(m, p) for m, p in jobs)
tuned = {m: o for m, ps, o in wfr if ps == str(TUNE[m]["best_params"])}; untuned = {m: o for m, ps, o in wfr if ps == str(DEFAULT[m])}
X_loc = D[LOCAL].values; lr = []; mm = None
for k, i in enumerate(hold):
    if mm is None or k % 8 == 0: tr = valid[valid + H - 1 < i]; mm = make("LinearRegression", None).fit(X_loc[tr], y[tr])
    lr.append(float(mm.predict(X_loc[[i]])[0]))
act = P[hold + H - 1]; last = L[hold]
FC = {"Persistence (same price)": last, "Linear regression (local features)": last * np.exp(lr),
      "Voting untuned, w=0.5": last * np.exp(0.5 * np.mean([untuned[m] for m in MEMBERS], axis=0)),
      "Voting tuned, w=1.0 (no blend)": last * np.exp(np.mean([tuned[m] for m in MEMBERS], axis=0)),
      f"FINAL: Voting tuned, w={w_best} (dev-chosen)": last * np.exp(w_best * np.mean([tuned[m] for m in MEMBERS], axis=0))}
for m in MEMBERS: FC[f"{m} tuned"] = last * np.exp(tuned[m])
rng = np.random.default_rng(0); rows = []; bpa = np.abs(last - act); lra = np.abs(FC["Linear regression (local features)"] - act)
for k, f in FC.items():
    ae = np.abs(f - act); d = bpa - ae
    bs = [d[(rng.integers(0, len(d) - H, len(d) // H)[:, None] + np.arange(H)).ravel()].mean() for _ in range(1000)]
    rows.append(dict(model=k, MAE=round(float(ae.mean()), 2), RMSE=round(float(np.sqrt(((f - act) ** 2).mean())), 2), MAPE_pct=round(float((ae / act).mean() * 100), 2),
                     R2=round(float(r2_score(act, f)), 4), vs_same_price_pct=round(float((1 - ae.mean() / bpa.mean()) * 100), 2), vs_linreg_pct=round(float((1 - ae.mean() / lra.mean()) * 100), 2),
                     ci95_gain_vs_same_price=[round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)]))
T = pd.DataFrame(rows).sort_values("MAE"); T.to_csv(REP / "final_model_holdout.csv", index=False); print(T.to_string(index=False))
fin = FC[f"FINAL: Voting tuned, w={w_best} (dev-chosen)"]
# conformal 80% interval on holdout (past errors only, seeded with dev OOF errors of the final blend)
dev_err = list(np.abs(np.log(P[va_all + H - 1] / (L[va_all] * np.exp(w_best * mean_oof)))))
herr = np.abs(np.log(act / fin)); cov, wid = [], []
for k in range(len(hold)):
    known = dev_err + list(herr[: max(0, k - (H - 1))]); q = np.quantile(known, 0.8)
    cov.append(fin[k] * np.exp(-q) <= act[k] <= fin[k] * np.exp(q)); wid.append(2 * (np.exp(q) - 1) * 100)
q_final = float(np.quantile(dev_err + list(herr), 0.8))
print(f"80% interval holdout coverage {np.mean(cov):.3f}, mean width ±{np.mean(wid) / 2:.1f}%", flush=True)
pd.DataFrame({"date": D.date.values[hold], "actual": act, **FC}).to_csv(REP / "final_model_holdout_predictions.csv", index=False)

# refit on ALL data and save
full = valid
final_models = {m: make(m, TUNE[m]["best_params"], threads=-1).fit(X[full], y[full]) for m in MEMBERS}
imp = {}
for m in ("ExtraTrees", "RandomForest"):
    est = final_models[m].steps[-1][1]; imp[m] = est.feature_importances_
imp_df = pd.DataFrame({"feature": FEATS, "importance": np.mean([imp[m] for m in imp], axis=0)}).sort_values("importance", ascending=False); imp_df.to_csv(REP / "final_model_feature_importance.csv", index=False)
joblib.dump(final_models, MOD / "areca_h4_model.joblib")
meta = dict(target="dried areca national average price 4 reports (~4 weeks) after the last known report, LKR/kg",
            prediction="last_price * exp(w * mean(member predictions of log change))", members=MEMBERS, w=w_best, features=FEATS,
            interval_80_log_halfwidth=round(q_final, 5), trained_rows=int(len(full)), trained_until=str(D.date.max().date()),
            tuning={m: dict(best_params=TUNE[m]["best_params"], cv_MAE_dev=TUNE[m]["cv_MAE"], default_cv_MAE_dev=TUNE[m]["default_cv_MAE"]) for m in MEMBERS},
            dev_blend_MAE_by_w=W, holdout=dict(first=str(D.date.values[hold][0])[:10], last=str(D.date.values[hold][-1])[:10], n=int(len(hold)), table=rows,
                                              interval_80_coverage=round(float(np.mean(cov)), 3), interval_mean_halfwidth_pct=round(float(np.mean(wid) / 2), 1)),
            top_features=imp_df.head(15).round(4).to_dict("records"))
(MOD / "areca_h4_meta.json").write_text(json.dumps(meta, indent=1, default=str)); print("saved", MOD / "areca_h4_model.joblib", f"total {time.time() - t0:.0f}s")
