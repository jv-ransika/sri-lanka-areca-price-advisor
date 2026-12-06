"""Quick test: can ensembles predict 4-week PRICE RISK better than baselines?
Origin = just before report i (last known price = report i-1). Horizon = 4 reports after last known.
 A) classification: big move = |log(P[i+3]/P[i-1])| >= 10%
 B) regression: realised volatility = std of weekly log returns over reports i..i+3
Leak guard: training row j used for origin i only if j+3 < i. Walk-forward, refit every 8 origins.
Baselines: majority class; logistic regression (rubric's simple-model baseline); 'yesterday's volatility' rule (trailing 8-week std).
"""
import json, warnings
from pathlib import Path
import numpy as np, pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, f1_score, balanced_accuracy_score, r2_score, mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; REP = ROOT / "reports"
D = pd.read_csv(ROOT / "data/merged/areca_weekly_features.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
P = D.target_dried.values; n = len(D); H = 4
r = np.log(D.target_dried / D.target_dried.shift(1))            # weekly return realised at report i
past = r.shift(1)                                                 # returns known at origin i (up to report i-1)
D["abs_ret_lag1"] = past.abs(); D["abs_ret_lag2"] = past.shift(1).abs(); D["vol4_past"] = past.rolling(4).std(); D["vol12_past"] = past.rolling(12).std()
D["maxabs8_past"] = past.abs().rolling(8).max(); D["n_big_weeks_12"] = (past.abs() > 0.05).rolling(12).sum()
LOCAL = ["dried_lag1", "dried_chg1", "dried_chg4", "dried_roll8_std", "dried_dev_from_roll12", "district_spread_lag1", "fresh_per_dried_lag1", "weeks_since_last_report", "woy_sin", "woy_cos",
         "abs_ret_lag1", "abs_ret_lag2", "vol4_past", "vol12_past", "maxabs8_past", "n_big_weeks_12"]
INTL = ["in_karnataka_chg1", "in_karnataka_chg4", "in_karnataka_dispersion_iqr_over_median", "in_all_chg4", "fx_inr_lkr_chg4", "india_sl_ratio_prevwk"]
L = D.dried_lag1.values
move = np.full(n, np.nan); move[: n - H + 1] = np.log(P[H - 1:] / L[: n - H + 1])
rv = np.full(n, np.nan); rr = r.values
for i in range(n - H + 1): rv[i] = np.std(rr[i:i + H], ddof=1)
big = (np.abs(move) >= 0.10).astype(float); big[np.isnan(move)] = np.nan
ok = np.where(~np.isnan(move) & D.vol12_past.notna().values)[0]; first = ok[0]
test = [i for i in ok if i - first >= 104]
R = dict(n_origins_test=len(test), first=str(D.date[test[0]].date()), last=str(D.date[test[-1]].date()), base_rate_big_move=round(float(np.nanmean(big[test])), 3))
def wf(make, cols, y, proba):
    out, m = [], None
    for k, i in enumerate(test):
        if m is None or k % 8 == 0:
            tr = [j for j in ok if j + H - 1 < i]
            m = make().fit(D.loc[tr, cols].values, y[tr].astype(int) if proba else y[tr])
        x = D.loc[[i], cols].values
        out.append(float(m.predict_proba(x)[0, 1]) if proba else float(m.predict(x)[0]))
    return np.array(out)
yt = big[test].astype(int); cls = {}
def cscore(p, name, thr=None):
    thr = thr if thr is not None else np.mean(big[[j for j in ok if j < test[0]]])  # threshold = training base rate (no test info)
    cls[name] = dict(ROC_AUC=round(float(roc_auc_score(yt, p)), 3), PR_AUC=round(float(average_precision_score(yt, p)), 3), Brier=round(float(brier_score_loss(yt, np.clip(p, 0, 1))), 4),
                     balanced_acc=round(float(balanced_accuracy_score(yt, p >= thr)), 3), F1=round(float(f1_score(yt, p >= thr)), 3))
train_rate = np.mean(big[[j for j in ok if j < test[0]]])
cscore(np.full(len(test), train_rate) + np.random.default_rng(0).normal(0, 1e-9, len(test)), "Baseline: constant base rate")
cscore(D.vol12_past.values[test] / np.nanmax(D.vol12_past.values[test]), "Baseline: trailing 12-wk volatility rule", thr=np.nanmedian(D.vol12_past.values[test]) / np.nanmax(D.vol12_past.values[test]))
for sname, cols in (("local", LOCAL), ("local+intl", LOCAL + INTL)):
    cscore(wf(lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.3, max_iter=1000)), cols, big, True), f"Logistic regression | {sname}")
    cscore(wf(lambda: make_pipeline(SimpleImputer(strategy="median"), ExtraTreesClassifier(200, min_samples_leaf=5, max_features=0.5, random_state=0, n_jobs=-1)), cols, big, True), f"ExtraTrees | {sname}")
    cscore(wf(lambda: LGBMClassifier(n_estimators=200, max_depth=3, learning_rate=0.04, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, min_child_samples=15, random_state=0, verbose=-1), cols, big, True), f"LightGBM | {sname}")
    cscore(wf(lambda: CatBoostClassifier(iterations=200, depth=4, learning_rate=0.05, random_seed=0, verbose=0), cols, big, True), f"CatBoost | {sname}")
    print(sname, {k: v["ROC_AUC"] for k, v in cls.items()}, flush=True)
R["big_move_classification"] = cls
# volatility regression (log of realised vol)
yv = np.log(rv + 1e-4); vt = yv[test]; reg = {}
def rscore(p, name): reg[name] = dict(R2=round(float(r2_score(vt, p)), 3), MAE_log=round(float(mean_absolute_error(vt, p)), 3), corr=round(float(np.corrcoef(vt, p)[0, 1]), 3))
rscore(np.log(D.vol4_past.values[test] + 1e-4), "Baseline: last 4-wk volatility (persistence)")
rscore(np.log(D.vol12_past.values[test] + 1e-4), "Baseline: last 12-wk volatility (persistence)")
for sname, cols in (("local", LOCAL), ("local+intl", LOCAL + INTL)):
    rscore(wf(lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LinearRegression()), cols, yv, False), f"Linear regression | {sname}")
    rscore(wf(lambda: make_pipeline(SimpleImputer(strategy="median"), ExtraTreesRegressor(200, min_samples_leaf=5, max_features=0.5, random_state=0, n_jobs=-1)), cols, yv, False), f"ExtraTrees | {sname}")
    rscore(wf(lambda: CatBoostRegressor(iterations=200, depth=4, learning_rate=0.05, random_seed=0, verbose=0), cols, yv, False), f"CatBoost | {sname}")
    rscore(wf(lambda: LGBMRegressor(n_estimators=200, max_depth=3, learning_rate=0.04, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, min_child_samples=15, random_state=0, verbose=-1), cols, yv, False), f"LightGBM | {sname}")
R["volatility_regression_log"] = reg
(REP / "areca_risk_results.json").write_text(json.dumps(R, indent=1)); print(json.dumps(R, indent=1))
