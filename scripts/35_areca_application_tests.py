"""Broad test of candidate grower applications for dried areca. Every test: chronological walk-forward, leak guard, baselines.

A  4-week direction       : rise >=5% / fall <=-5% / flat (national)                 baselines: majority, persistence-of-last-4wk-direction, logistic regression
B  district panel 4-week  : district price 4 reports after last known (14 districts) baselines: own last price, linear regression
C  fair-price nowcast     : district price this week from OTHER districts this week   baselines: other-district mean, own last price, linear regression
D  fresh-price estimator  : fresh Rs/100 nuts from same-week dried price & district  baselines: own last fresh, linear regression
E  conformal 4-week range : calibrated 80% interval around the 4-week forecast         coverage vs width
F  seasonality            : does month-of-year shift 4-week returns? (best time to sell)
Output: reports/areca_application_tests.json
"""
import json, os, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import kruskal
from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, r2_score, mean_absolute_error, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; REP = ROOT / "reports"
D = pd.read_csv(ROOT / "data/merged/areca_weekly_features.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
dc = pd.read_csv(ROOT / "data/cleaned/areca_sl_district_clean.csv", parse_dates=["date"])
OUT = {}; H = 4; REFIT = int(os.environ.get("REFIT", 8)); PARTS = os.environ.get("PARTS", "ABCDEF")  # PARTS selects blocks; slow district-category CatBoost variants only with CATVAR=1
CATVAR = os.environ.get("CATVAR", "0") == "1"
lin = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LinearRegression())
logit = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.3, max_iter=2000))
cb_r = lambda: CatBoostRegressor(iterations=200, depth=4, learning_rate=0.05, random_seed=0, verbose=0)
lg_r = lambda: LGBMRegressor(n_estimators=300, max_depth=4, learning_rate=0.04, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, min_child_samples=20, random_state=0, verbose=-1)
et_r = lambda: make_pipeline(SimpleImputer(strategy="median"), ExtraTreesRegressor(200, min_samples_leaf=5, max_features=0.6, random_state=0, n_jobs=-1))

def walk(df, time_col, feats, y, make, test_times, gap_ok, proba=False, cat=None):
    """generic walk-forward over unique origins (times). gap_ok(train_time, test_time) -> bool (target known)."""
    pred = pd.Series(np.nan, index=df.index); m = None; times = sorted(test_times)
    for k, t in enumerate(times):
        if m is None or k % REFIT == 0:
            tr = df.index[gap_ok(df[time_col], t) & y.notna()]
            X = df.loc[tr, feats]
            m = make().fit(X if cat else X.values, y[tr].astype(int) if proba else y[tr], **({"cat_features": cat} if cat else {}))
        te = df.index[df[time_col] == t]
        X = df.loc[te, feats]; X = X if cat else X.values
        pred[te] = m.predict_proba(X)[:, -1] if proba == "bin" else (m.predict(X).ravel() if not proba else m.predict(X).ravel())
    return pred

# ------------------------------------------------------------------ A: 4-week direction (national)
P = D.target_dried.values; L = D.dried_lag1.values; n = len(D)
mv = np.full(n, np.nan); mv[: n - H + 1] = np.log(P[H - 1:] / L[: n - H + 1])
D["mv4"] = mv; D["dir3"] = np.where(np.isnan(mv), np.nan, np.where(mv >= 0.05, 2, np.where(mv <= -0.05, 0, 1)))
D["rise5"] = np.where(np.isnan(mv), np.nan, (mv >= 0.05).astype(float))
D["idx"] = np.arange(n)
r = np.log(D.target_dried / D.target_dried.shift(1)).shift(1)
D["vol4_past"] = r.rolling(4).std(); D["vol12_past"] = r.rolling(12).std(); D["mom12"] = np.log(D.dried_lag1 / D.dried_lag1.shift(11))
FA = ["dried_lag1", "dried_chg1", "dried_chg4", "dried_roll8_std", "dried_dev_from_roll12", "district_spread_lag1", "fresh_per_dried_lag1", "woy_sin", "woy_cos", "vol4_past", "vol12_past", "mom12",
      "in_karnataka_chg1", "in_karnataka_chg4", "in_all_chg4", "fx_inr_lkr_chg4", "india_sl_ratio_prevwk"]
okA = D.index[D.dir3.notna() & D.vol12_past.notna()]; tA = [i for i in okA if i - okA[0] >= 104]
gap = lambda tcol, t: (tcol + H - 1 < t)
if "A" in PARTS:
  A = {"n_test": len(tA), "class_share": D.loc[tA, "dir3"].value_counts(normalize=True).round(3).to_dict()}
  yA = D.dir3.loc[tA].astype(int).values
  prev_dir = np.where(D.dried_chg4 >= 0.05, 2, np.where(D.dried_chg4 <= -0.05, 0, 1))[tA]
  A["Baseline majority (train)"] = dict(bal_acc=round(float(balanced_accuracy_score(yA, np.full(len(yA), int(D.loc[okA[:104], "dir3"].mode()[0])))), 3), macro_f1=round(float(f1_score(yA, np.full(len(yA), int(D.loc[okA[:104], "dir3"].mode()[0])), average="macro")), 3))
  A["Baseline: last 4-wk direction repeats"] = dict(bal_acc=round(float(balanced_accuracy_score(yA, prev_dir)), 3), macro_f1=round(float(f1_score(yA, prev_dir, average="macro")), 3))
  sub = D.loc[okA].copy()
  for name, mk in {"Logistic regression": logit, "CatBoost": lambda: CatBoostClassifier(iterations=300, depth=4, learning_rate=0.05, random_seed=0, verbose=0, auto_class_weights="Balanced"),
                   "LightGBM": lambda: LGBMClassifier(n_estimators=300, max_depth=3, learning_rate=0.04, class_weight="balanced", subsample=0.8, subsample_freq=1, colsample_bytree=0.7, random_state=0, verbose=-1),
                   "ExtraTrees": lambda: make_pipeline(SimpleImputer(strategy="median"), ExtraTreesClassifier(200, min_samples_leaf=5, max_features=0.6, class_weight="balanced", random_state=0, n_jobs=-1))}.items():
      p = walk(sub, "idx", FA, sub.dir3, mk, tA, gap, proba=True).loc[tA].astype(int).values
      A[name] = dict(bal_acc=round(float(balanced_accuracy_score(yA, p)), 3), macro_f1=round(float(f1_score(yA, p, average="macro")), 3))
      pb = walk(sub, "idx", FA, sub.rise5, mk, tA, gap, proba="bin").loc[tA].values
      A[name]["rise5_ROC_AUC"] = round(float(roc_auc_score(D.rise5.loc[tA].astype(int), pb)), 3)
      print("A", name, A[name], flush=True)
  OUT["A_direction_4wk"] = A

# ------------------------------------------------------------------ build district panel
dc = dc.sort_values(["district", "date"]); dc = dc[dc.dried_average.notna()]
nat = D[["date", "target_dried", "idx", "in_karnataka_chg4", "fx_inr_lkr_chg4", "india_sl_ratio_prevwk", "woy_sin", "woy_cos", "dried_chg4", "dried_roll8_std"]].rename(columns={"target_dried": "nat"})
pn = dc.merge(nat, on="date", how="inner")
g = pn.groupby("district")
pn["own_lag1"] = g.dried_average.shift(1); pn["own_lag2"] = g.dried_average.shift(2); pn["own_lag4"] = g.dried_average.shift(4); pn["own_lag8"] = g.dried_average.shift(8)
pn["own_chg4"] = np.log(pn.own_lag1 / pn.own_lag4); pn["nat_lag1"] = g.nat.shift(1); pn["rel_lag1"] = np.log(pn.own_lag1 / pn.nat_lag1)
pn["rel_mean_past"] = g.rel_lag1.transform(lambda s: s.expanding(min_periods=8).mean())
pn["own_fresh_lag1"] = g.fresh_average.shift(1)
pn["fut"] = g.dried_average.shift(-(H - 1))   # district price 4 reports after last known (lag1)
pn["y_B"] = np.log(pn.fut / pn.own_lag1)
pn["district_c"] = pn.district.astype("category")
FB = ["own_lag1", "own_lag2", "own_lag4", "own_lag8", "own_chg4", "rel_lag1", "rel_mean_past", "nat_lag1", "dried_chg4", "dried_roll8_std", "own_fresh_lag1", "in_karnataka_chg4", "fx_inr_lkr_chg4", "woy_sin", "woy_cos"]
okB = pn.index[pn.y_B.notna() & pn.own_lag8.notna()]; pb = pn.loc[okB].copy(); times = sorted(pb.idx.unique()); tB = [t for t in times if t - times[0] >= 104]
B = {"rows": int(len(pb)), "n_test_origins": len(tB), "districts": int(pb.district.nunique())}
te = pb.idx.isin(tB); act = pb.loc[te, "fut"].values; last = pb.loc[te, "own_lag1"].values
def bscore(pred_lvl, name):
    B[name] = dict(MAE=round(float(mean_absolute_error(act, pred_lvl)), 2), MAPE_pct=round(float(np.mean(np.abs(pred_lvl - act) / act) * 100), 2), R2_level=round(float(r2_score(act, pred_lvl)), 4),
                   R2_change=round(float(r2_score(np.log(act / last), np.log(pred_lvl / last))), 4))
bscore(last, "Baseline: own last price")
for name, mk in ({"Linear regression": lin, "CatBoost": cb_r, "LightGBM": lg_r, "ExtraTrees": et_r} if "B" in PARTS else {}).items():
    pr = walk(pb, "idx", FB, pb.y_B, mk, tB, gap); bscore(last * np.exp(pr[te].values), name); print("B", name, B[name], flush=True)
pbc = pb.copy(); FBc = FB + ["district_c"]
if CATVAR and "B" in PARTS:
  pr = walk(pbc, "idx", FBc, pbc.y_B, cb_r, tB, gap, cat=["district_c"]);   bscore(last * np.exp(pr[te].values), "CatBoost + district category"); print("B cat", B["CatBoost + district category"], flush=True)
OUT["B_district_panel_4wk"] = B; print("B baseline", B["Baseline: own last price"], flush=True)

# ------------------------------------------------------------------ C: fair-price nowcast (same report, other districts)
s = pn.groupby("date").dried_average.agg(["sum", "count"]); pn = pn.join(s, on="date")
pn["others_mean"] = (pn["sum"] - pn.dried_average) / (pn["count"] - 1)
pn["others_mean_lag1"] = pn.groupby("district").others_mean.shift(1)
pn["y_C"] = np.log(pn.dried_average / pn.others_mean)
FC = ["others_mean", "own_lag1", "rel_lag1", "rel_mean_past", "own_chg4", "others_mean_lag1", "woy_sin", "woy_cos", "own_fresh_lag1"]
okC = pn.index[pn.y_C.notna() & pn.own_lag8.notna() & (pn["count"] >= 4)]; pc = pn.loc[okC].copy(); timesC = sorted(pc.idx.unique()); tC = [t for t in timesC if t - timesC[0] >= 104]
gap0 = lambda tcol, t: (tcol < t)
teC = pc.idx.isin(tC); actC = pc.loc[teC, "dried_average"].values; om = pc.loc[teC, "others_mean"].values
C = {"rows": int(len(pc)), "n_test_weeks": len(tC)}
def cscore(pred, name): C[name] = dict(MAE=round(float(mean_absolute_error(actC, pred)), 2), MAPE_pct=round(float(np.mean(np.abs(pred - actC) / actC) * 100), 2), R2=round(float(r2_score(actC, pred)), 4))
cscore(om, "Baseline: other districts' mean this week"); print("C base", flush=True); cscore(pc.loc[teC, "own_lag1"].values, "Baseline: own last price")
cscore(om * np.exp(pc.loc[teC, "rel_mean_past"].fillna(0).values), "Baseline: others' mean x district's historical premium")
for name, mk in {"Linear regression": lin, "CatBoost": cb_r, "LightGBM": lg_r}.items():
    pr = walk(pc, "idx", FC, pc.y_C, mk, tC, gap0); cscore(om * np.exp(pr[teC].values), name); print("C", name, C[name], flush=True)
if CATVAR: pr = walk(pc, "idx", FC + ["district_c"], pc.y_C, cb_r, tC, gap0, cat=["district_c"]); cscore(om * np.exp(pr[teC].values), "CatBoost + district category")
OUT["C_fair_price_nowcast"] = C

# ------------------------------------------------------------------ D: fresh price estimator (same week dried known)
pn["natfresh"] = pn.groupby("date").fresh_average.transform("mean")
pn["natfresh_lag1"] = pn.groupby("district").natfresh.shift(1)
FD = ["dried_average", "own_fresh_lag1", "natfresh_lag1", "own_lag1", "rel_mean_past", "woy_sin", "woy_cos", "nat"]
FD0 = ["dried_average", "nat", "rel_mean_past", "woy_sin", "woy_cos"]    # no fresh history: 'what would fresh fetch?' from dried price & district only
okD = pn.index[pn.fresh_average.notna() & pn.own_fresh_lag1.notna()]; pdd = pn.loc[okD].copy(); pdd["y_D"] = np.log(pdd.fresh_average)
timesD = sorted(pdd.idx.unique()); tD = [t for t in timesD if t - timesD[0] >= 104]; teD = pdd.idx.isin(tD); actD = pdd.loc[teD, "fresh_average"].values
Dd = {"rows": int(len(pdd)), "n_test_weeks": len(tD)}
def dscore(pred, name): Dd[name] = dict(MAE=round(float(mean_absolute_error(actD, pred)), 2), MAPE_pct=round(float(np.mean(np.abs(pred - actD) / actD) * 100), 2), R2=round(float(r2_score(actD, pred)), 4))
dscore(pdd.loc[teD, "own_fresh_lag1"].values, "Baseline: own last fresh price")
for fs, cols in (("with fresh history", FD), ("dried price + district only", FD0)):
    for name, mk in {"Linear regression": lin, "CatBoost": cb_r, "LightGBM": lg_r}.items():
        pr = walk(pdd, "idx", cols, pdd.y_D, mk, tD, gap0); dscore(np.exp(pr[teD].values), f"{name} | {fs}"); print("D", name, fs, Dd[f"{name} | {fs}"], flush=True)
    if CATVAR: pr = walk(pdd, "idx", cols + ["district_c"], pdd.y_D, cb_r, tD, gap0, cat=["district_c"]); dscore(np.exp(pr[teD].values), f"CatBoost + district category | {fs}")
OUT["D_fresh_price_estimator"] = Dd

# ------------------------------------------------------------------ E: conformal 80% range for 4-week forecast
hp = pd.read_csv(REP / "areca_horizon_h4_predictions.csv", parse_dates=["date"])
E = {}
for col in ("persistence", "CatBoost | local + international", "ExtraTrees | local + all"):
    if col not in hp: continue
    err = np.abs(np.log(hp.actual / hp[col])).values; cov, wid = [], []
    for k in range(len(hp)):
        past = err[: max(0, k - (H - 1))]                 # only errors whose outcome was known
        if len(past) < 52: continue
        q = np.quantile(past, 0.8); lo, hi = hp[col].iloc[k] * np.exp(-q), hp[col].iloc[k] * np.exp(q)
        cov.append(lo <= hp.actual.iloc[k] <= hi); wid.append((hi - lo) / hp.actual.iloc[k])
    E[col] = dict(n=len(cov), coverage=round(float(np.mean(cov)), 3), mean_width_pct=round(float(np.mean(wid) * 100), 1))
OUT["E_conformal_4wk_80pct"] = E

# ------------------------------------------------------------------ F: seasonality
f = D.dropna(subset=["mv4"]).copy(); f["month"] = f.date.dt.month
grp = [g.mv4.values for _, g in f.groupby("month")]
F = dict(kruskal_p=round(float(kruskal(*grp).pvalue), 4), mean_4wk_change_pct_by_month=(f.groupby("month").mv4.mean() * 100).round(2).to_dict(),
         median_price_index_by_month=(f.groupby("month").target_dried.median() / f.target_dried.median()).round(3).to_dict())
OUT["F_seasonality"] = F
(REP / "areca_application_tests.json").write_text(json.dumps(OUT, indent=1, default=str)); print(json.dumps(OUT, indent=1, default=str))
