"""Preliminary ML feasibility for dried areca (Karunka) weekly farm-gate price, Sri Lanka (Dept of Export Agriculture reports).

Run: python scripts/31_areca_experiments.py     Output: reports/areca_results.json, reports/areca_walk_forward.csv, reports/figures/areca_*.png
Walk-forward expanding window; first MIN_TRAIN report-weeks train only; refit every REFIT weeks; strictly past data.
Target: log(price_t / price_{t-1 report}) -> converted back to LKR/kg. All feature sets built in 30_build_areca_dataset.py (leak-safe timing).
Not a production model; fixed small configs; no hyper-parameter search.
"""
import json, warnings
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from catboost import CatBoostRegressor, CatBoostClassifier
from hmmlearn.hmm import GaussianHMM
from lightgbm import LGBMRegressor
from sklearn.cluster import KMeans, DBSCAN
from sklearn.ensemble import ExtraTreesRegressor, ExtraTreesClassifier, GradientBoostingRegressor, IsolationForest
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, silhouette_score, r2_score
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor, XGBClassifier
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; REP = ROOT / "reports"; FIG = REP / "figures"; FIG.mkdir(parents=True, exist_ok=True)
D = pd.read_csv(ROOT / "data" / "merged" / "areca_weekly_features.csv", parse_dates=["date", "week"]).sort_values("date").reset_index(drop=True)
R = {}
LOCAL = ["dried_lag1", "dried_lag2", "dried_lag3", "dried_lag4", "dried_lag8", "dried_chg1", "dried_chg4", "dried_roll4_mean", "dried_roll8_std",
         "dried_roll12_mean", "dried_dev_from_roll12", "district_spread_lag1", "fresh_lag1", "fresh_lag4_mean", "fresh_per_dried_lag1",
         "weeks_since_last_report", "woy_sin", "woy_cos"]
INTL = ["in_karnataka_modal_median", "in_karnataka_chg1", "in_karnataka_chg4", "in_karnataka_dispersion_iqr_over_median", "in_kerala_modal_median", "in_kerala_chg1",
        "in_all_modal_median", "in_all_chg4", "in_karnataka_chali_modal_median", "in_karnataka_rashi_modal_median", "fx_inr_lkr_prevwk", "fx_inr_lkr_chg4",
        "fx_usd_lkr_prevwk", "india_karnataka_lkr_kg_prevwk", "india_sl_ratio_prevwk"]
WX_SL = [c for c in D.columns if c.startswith("lk_areca_") and any(c.endswith(s) for s in ("rain_sum_30d", "rain_sum_90d", "temp_mean_30d", "sun_sum_30d", "soil_mean_30d", "rh_mean_30d", "rain_sum_14d", "rain_sum_60d"))]
WX_IN = [c for c in D.columns if c.startswith("in_karnataka_rain") or c.startswith("in_karnataka_temp") or c.startswith("in_karnataka_soil")]
WX_IN = [c for c in D.columns if c.startswith("in_karnataka_") and ("rain_sum" in c or "temp_mean" in c)]
POL = [c for c in D.columns if c.startswith("policy_")] + ["post_fx_float_2022_03"]
SETS = {"1 local only": LOCAL, "2 local + international (India, FX)": LOCAL + INTL, "3 local + weather": LOCAL + WX_SL + WX_IN,
        "4 local + policy/regime": LOCAL + POL, "5 local + all justified": LOCAL + INTL + WX_SL + WX_IN + POL}
y = np.log(D.target_dried / D.dried_lag1)
ok = D.dried_lag1.notna() & D.target_dried.notna()
idx_all = D.index[ok]; MIN_TRAIN, REFIT = 104, 8
test_idx = [i for i in idx_all if (i - idx_all[0]) >= MIN_TRAIN]
R["data"] = dict(rows_in_feature_table=len(D), rows_with_target_and_lag=int(ok.sum()), first_test=str(D.date[test_idx[0]].date()), last_test=str(D.date[test_idx[-1]].date()),
                 n_test=len(test_idx), min_train=MIN_TRAIN, refit_every=REFIT)
MODELS = {
    "Ridge": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 20))),
    "ExtraTrees": lambda: make_pipeline(SimpleImputer(strategy="median"), ExtraTreesRegressor(150, min_samples_leaf=3, max_features=0.5, random_state=0, n_jobs=-1)),
    "XGBoost": lambda: XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.04, subsample=0.8, colsample_bytree=0.6, random_state=0, verbosity=0),
    "LightGBM": lambda: LGBMRegressor(n_estimators=200, max_depth=3, learning_rate=0.04, subsample=0.8, subsample_freq=1, colsample_bytree=0.6, min_child_samples=15, random_state=0, verbose=-1),
    "CatBoost": lambda: CatBoostRegressor(iterations=150, depth=4, learning_rate=0.05, random_seed=0, verbose=0),
    "GaussianProcess": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), GaussianProcessRegressor(ConstantKernel(0.01) * RBF(3.0) + WhiteKernel(0.01), normalize_y=True, random_state=0)),
}
act = D.target_dried[test_idx]; last = D.dried_lag1[test_idx]
res, preds = {}, {"date": D.date[test_idx].values, "actual": act.values, "persistence": last.values}
def score(pred, name):
    e = pd.Series(np.asarray(pred), index=test_idx) - act
    res[name] = dict(MAE=round(float(e.abs().mean()), 3), RMSE=round(float(np.sqrt((e ** 2).mean())), 3), MAPE_pct=round(float((e.abs() / act).mean() * 100), 3),
                     R2_level=round(float(r2_score(act, act + e)), 4), MAE_post2022=round(float(e[D.date[test_idx] >= "2022-03-01"].abs().mean()), 3),
                     MAE_pre2022=round(float(e[D.date[test_idx] < "2022-03-01"].abs().mean()), 3))
score(last, "Persistence (last report)")
score(D.dried_roll4_mean[test_idx], "4-report rolling mean")
sn = D.set_index("date").target_dried.reindex(D.date[test_idx] - pd.Timedelta(days=364), method="nearest", tolerance=pd.Timedelta(days=5)).values
score(np.where(np.isnan(sn), last.values, sn), "Seasonal naive (52w, fallback persistence)")
for sname, cols in SETS.items():
    cols = [c for c in cols if c in D.columns]
    for mname, mk in MODELS.items():
        out, m = [], None
        for k, i in enumerate(test_idx):
            if m is None or k % REFIT == 0:
                tr = [j for j in idx_all if j < i]; m = mk().fit(D.loc[tr, cols].values, y[tr].values)
            out.append(float(m.predict(D.loc[[i], cols].values)[0]))
        p = last.values * np.exp(np.array(out)); name = f"{mname} | {sname}"; preds[name] = p; score(p, name)
        print(f"{name:55s} MAE {res[name]['MAE']:.3f} (persist {res['Persistence (last report)']['MAE']:.3f})", flush=True)
R["walk_forward"] = res
pd.DataFrame(preds).to_csv(REP / "areca_walk_forward.csv", index=False)
best = min((k for k in res if "|" in k), key=lambda k: res[k]["MAE"]); R["best_model"] = best; R["best_metrics"] = res[best]

# does external data help? paired comparison per model family (MAE difference vs local-only, with block-bootstrap CI on |err|)
def abs_err(name): return np.abs(np.asarray(preds[name]) - act.values)
rng = np.random.default_rng(0); cmp = {}
for mname in MODELS:
    base = abs_err(f"{mname} | 1 local only")
    for sname in list(SETS)[1:]:
        d = base - abs_err(f"{mname} | {sname}")      # positive = external better
        bs = [d[(rng.integers(0, len(d) - 8, len(d) // 8)[:, None] + np.arange(8)).ravel() % len(d)].mean() for _ in range(500)]
        cmp[f"{mname} | {sname}"] = dict(mean_MAE_gain=round(float(d.mean()), 3), ci95=[round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)])
R["external_vs_local_paired"] = cmp

# quantile GBM intervals on best feature set
bset = best.split(" | ")[1]; cols = [c for c in SETS[bset] if c in D.columns]; q = {0.1: [], 0.9: []}
for k, i in enumerate(test_idx):
    if k % REFIT == 0:
        tr = [j for j in idx_all if j < i]; ms = {a: GradientBoostingRegressor(loss="quantile", alpha=a, n_estimators=150, max_depth=2, learning_rate=0.05, random_state=0).fit(D.loc[tr, cols].fillna(D.loc[tr, cols].median()).values, y[tr].values) for a in q}
    for a in q: q[a].append(float(ms[a].predict(D.loc[[i], cols].fillna(D.loc[idx_all, cols].median()).values)[0]))
lo, hi = last.values * np.exp(q[0.1]), last.values * np.exp(q[0.9])
R["quantile_gbm"] = dict(feature_set=bset, nominal=0.8, coverage=round(float(((act.values >= lo) & (act.values <= hi)).mean()), 3), mean_width_pct=round(float(((hi - lo) / act.values).mean() * 100), 2))

# classification: rising / stable / falling (threshold +-2%)
chg = np.log(D.target_dried / D.dried_lag1); cls = pd.cut(chg, [-9, -0.02, 0.02, 9], labels=[0, 1, 2]).astype("float")
R["classification"] = dict(threshold_pct=2, share=pd.Series(cls[test_idx]).value_counts(normalize=True).round(3).to_dict())
for sname in ("1 local only", "5 local + all justified"):
    cols = [c for c in SETS[sname] if c in D.columns]; pr = []; m = None
    for k, i in enumerate(test_idx):
        if m is None or k % REFIT == 0:
            tr = [j for j in idx_all if j < i and not np.isnan(cls[j])]
            m = make_pipeline(SimpleImputer(strategy="median"), ExtraTreesClassifier(150, min_samples_leaf=3, max_features=0.5, class_weight="balanced", random_state=0, n_jobs=-1)).fit(D.loc[tr, cols].values, cls[tr].astype(int).values)
        pr.append(int(m.predict(D.loc[[i], cols].values)[0]))
    t = cls[test_idx].astype(int).values; pr = np.array(pr)
    R["classification"][sname] = dict(accuracy=round(float((pr == t).mean()), 3), macro_f1=round(float(f1_score(t, pr, average="macro")), 3))
t = cls[test_idx].astype(int).values
R["classification"]["majority_class_accuracy"] = round(float(max(np.bincount(t)) / len(t)), 3)
prevcls = cls.shift(1)[test_idx].fillna(1).astype(int).values
R["classification"]["persistence_accuracy(last class repeated)"] = round(float((prevcls == t).mean()), 3)
R["classification"]["persistence_macro_f1"] = round(float(f1_score(t, prevcls, average="macro")), 3)

# regimes + anomalies on weekly log returns
r = np.log(D.target_dried / D.dried_lag1).dropna().values.reshape(-1, 1)
for k in (2, 3):
    h = GaussianHMM(k, covariance_type="full", n_iter=300, random_state=0).fit(r); st = h.predict(r)
    R[f"hmm_{k}"] = dict(means_pct=[round(float(m) * 100, 2) for m in h.means_.ravel()], std_pct=[round(float(np.sqrt(c)) * 100, 2) for c in h.covars_.ravel()],
                        weeks=[int((st == s).sum()) for s in range(k)], persistence=[round(float(h.transmat_[s, s]), 3) for s in range(k)], bic_like=round(float(-2 * h.score(r) + (k * k + 2 * k) * np.log(len(r))), 1))
Z = pd.DataFrame({"ret": np.log(D.target_dried / D.dried_lag1), "spread": D.district_spread_lag1, "fresh_ratio": D.fresh_per_dried_lag1}).dropna()
iso = IsolationForest(n_estimators=300, contamination=0.03, random_state=0).fit(Z); flag = iso.predict(Z) == -1
R["isolation_forest"] = dict(n=int(len(Z)), flagged=int(flag.sum()), flagged_dates=[str(D.date[i].date()) for i in Z.index[flag]][:30])

# regional segmentation (districts): behaviour features
dc = pd.read_csv(ROOT / "data" / "cleaned" / "areca_sl_district_clean.csv", parse_dates=["date"])
nat = dc.groupby("date").dried_average.mean().rename("nat")
dc = dc.merge(nat, on="date"); dc["rel"] = np.log(dc.dried_average / dc.nat); dc["ret"] = dc.sort_values("date").groupby("district").dried_average.transform(lambda s: np.log(s / s.shift(1)))
prof = dc.groupby("district").agg(n_dried=("dried_average", "count"), rel_mean=("rel", "mean"), rel_sd=("rel", "std"), ret_sd=("ret", "std"),
                                 fresh_cover=("fresh_average", lambda s: s.notna().mean()), dried_cover=("dried_average", lambda s: s.notna().mean())).dropna()
prof = prof[prof.n_dried >= 50]
Xp = StandardScaler().fit_transform(prof[["rel_mean", "rel_sd", "ret_sd", "fresh_cover"]])
seg = {}
for k in (2, 3, 4):
    if len(prof) > k + 1:
        km = KMeans(k, n_init=20, random_state=0).fit(Xp); seg[f"kmeans_k{k}"] = dict(silhouette=round(float(silhouette_score(Xp, km.labels_)), 3), sizes=np.bincount(km.labels_).tolist())
        gm = GaussianMixture(k, random_state=0).fit(Xp); seg[f"gmm_k{k}"] = dict(bic=round(float(gm.bic(Xp)), 1))
best_k = max((k for k in seg if k.startswith("kmeans")), key=lambda k: seg[k]["silhouette"]) if seg else None
if best_k:
    kk = int(best_k[-1]); lab = KMeans(kk, n_init=20, random_state=0).fit_predict(Xp); prof["segment"] = lab
prof.round(3).to_csv(REP / "areca_district_segments.csv"); R["district_segmentation"] = dict(n_districts=int(len(prof)), results=seg, chosen=best_k)

# drying economics (ASSUMPTION-BASED: recovery & 100-nut weight are NOT verified universal values)
dd = D.dropna(subset=["target_dried"]).copy(); fr = pd.read_csv(ROOT / "data" / "cleaned" / "areca_sl_national_weekly.csv", parse_dates=["date"])[["date", "sl_fresh_mean"]]
dd = dd.merge(fr, on="date", how="left")
econ = {}
for rec_g, nut_g in [(4.8, 20.0), (4.0, 20.0), (5.5, 20.0)]:
    kg_dried_per_100 = 100 * nut_g / 1000 * (rec_g / nut_g)       # = 100 * rec_g / 1000
    dd["dried_value_per_100"] = dd.target_dried * kg_dried_per_100
    prem = (dd.dried_value_per_100 - dd.sl_fresh_mean).dropna()
    econ[f"recovery_{rec_g}g_per_{nut_g}g"] = dict(n=int(len(prem)), kg_dried_per_100_nuts=round(kg_dried_per_100, 3), share_weeks_dried_value_gt_fresh=round(float((prem > 0).mean()), 3),
                                                 median_gross_gain_lkr_per_100=round(float(prem.median()), 1), p10=round(float(prem.quantile(.1)), 1), p90=round(float(prem.quantile(.9)), 1))
R["drying_economics_assumption_based"] = econ
(REP / "areca_results.json").write_text(json.dumps(R, indent=1, default=str))
# figure
fig, ax = plt.subplots(2, 1, figsize=(11, 8))
ax[0].plot(D.date, D.target_dried, color="#257de0", lw=1.6, label="SL national dried areca (median of districts)")
if "in_karnataka_modal_median" in D: ax[0].plot(D.date, D.in_karnataka_modal_median * D.fx_inr_lkr_prevwk, color="#d94f4f", lw=1, label="Karnataka mandi modal (converted LKR/kg, previous week)")
ax[0].legend(fontsize=8); ax[0].set_ylabel("LKR/kg"); ax[0].set_title("Dried areca: Sri Lanka farm-gate vs Karnataka mandi (different grades; not equivalent)", fontsize=10)
lab = sorted(res, key=lambda k: res[k]["MAE"])[:14]; ax[1].barh(lab[::-1], [res[k]["MAE"] for k in lab[::-1]], color=["#999" if "Persist" in k or "mean" in k else "#257de0" for k in lab[::-1]])
ax[1].axvline(res["Persistence (last report)"]["MAE"], color="#d94f4f", ls="--"); ax[1].set_title("Walk-forward MAE (LKR/kg); red = persistence", fontsize=10)
for a in ax: a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(FIG / "areca_overview.png", dpi=130)
print("BEST", best, res[best]); print("PERSIST", res["Persistence (last report)"]); print(json.dumps({k: R[k] for k in ("quantile_gbm", "classification", "isolation_forest")}, indent=1)[:2500])
