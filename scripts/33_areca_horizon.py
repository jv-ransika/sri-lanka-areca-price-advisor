"""Multi-week-ahead dried areca forecasts. Forecast origin = just before report i (last known price = report i-1, 'dried_lag1').
Horizon h: target = price at report i+h-1 (h=1: the next report; h=4: three reports after that, i.e. ~4 weeks after the last known price).
Leak guard: a training row j is used for test row i only if its target is already known, i.e. j + h - 1 < i.
Walk-forward, expanding window, refit every 8 weeks. Output reports/areca_horizon_results.json + areca_horizon_predictions.csv
"""
import json, warnings
from pathlib import Path
import numpy as np, pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; REP = ROOT / "reports"
D = pd.read_csv(ROOT / "data/merged/areca_weekly_features.csv", parse_dates=["date", "week"]).sort_values("date").reset_index(drop=True)
LOCAL = ["dried_lag1", "dried_lag2", "dried_lag3", "dried_lag4", "dried_lag8", "dried_chg1", "dried_chg4", "dried_roll4_mean", "dried_roll8_std", "dried_roll12_mean",
         "dried_dev_from_roll12", "district_spread_lag1", "fresh_lag1", "fresh_lag4_mean", "fresh_per_dried_lag1", "weeks_since_last_report", "woy_sin", "woy_cos"]
INTL = ["in_karnataka_modal_median", "in_karnataka_chg1", "in_karnataka_chg4", "in_karnataka_dispersion_iqr_over_median", "in_kerala_modal_median", "in_kerala_chg1", "in_all_modal_median",
        "in_all_chg4", "in_karnataka_chali_modal_median", "in_karnataka_rashi_modal_median", "fx_inr_lkr_prevwk", "fx_inr_lkr_chg4", "fx_usd_lkr_prevwk", "india_karnataka_lkr_kg_prevwk", "india_sl_ratio_prevwk"]
WX = [c for c in D.columns if (c.startswith("lk_areca_") or c.startswith("in_karnataka_")) and ("rain_sum_" in c or "temp_mean_" in c) and c.split("_")[-1] in ("30d", "90d")]
POL = [c for c in D.columns if c.startswith("policy_")] + ["post_fx_float_2022_03"]
SETS = {"local only": LOCAL, "local + international": LOCAL + INTL, "local + all": LOCAL + INTL + WX + POL}
MODELS = {"Ridge": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 20))),
          "ExtraTrees": lambda: make_pipeline(SimpleImputer(strategy="median"), ExtraTreesRegressor(150, min_samples_leaf=3, max_features=0.5, random_state=0, n_jobs=-1)),
          "LightGBM": lambda: LGBMRegressor(n_estimators=200, max_depth=3, learning_rate=0.04, subsample=0.8, subsample_freq=1, colsample_bytree=0.6, min_child_samples=15, random_state=0, verbose=-1),
          "CatBoost": lambda: CatBoostRegressor(iterations=150, depth=4, learning_rate=0.05, random_seed=0, verbose=0)}
P = D.target_dried.values; L = D.dried_lag1.values; n = len(D); R = {}; preds = {}
for h in (4, 8):
    y = np.full(n, np.nan); y[: n - (h - 1)] = np.log(P[h - 1:] / L[: n - (h - 1)])      # log(price at report i+h-1 / last known price)
    valid = np.where(~np.isnan(y) & ~np.isnan(L))[0]; first = valid[0]
    test = [i for i in valid if i - first >= 104]
    act = P[np.array(test) + h - 1] if max(test) + h - 1 < n else None
    test = [i for i in test if i + h - 1 < n]; act = P[np.array(test) + h - 1]; last = L[test]
    res = {}
    def sc(p, name):
        e = np.asarray(p) - act
        res[name] = dict(MAE=round(float(np.abs(e).mean()), 2), RMSE=round(float(np.sqrt((e ** 2).mean())), 2), MAPE_pct=round(float((np.abs(e) / act).mean() * 100), 2),
                         R2_level=round(float(r2_score(act, np.asarray(p))), 4), R2_change=round(float(r2_score(np.log(act / last), np.log(np.asarray(p) / last))), 4))
    sc(last, "Persistence (last known price)"); sc(D.dried_roll4_mean.values[test], "4-report mean")
    for sname, cols in SETS.items():
        cols = [c for c in cols if c in D.columns]
        for mname, mk in MODELS.items():
            out, m = [], None
            for k, i in enumerate(test):
                if m is None or k % 8 == 0:
                    tr = [j for j in valid if j + h - 1 < i]                              # target of training row must be known before origin i
                    m = mk().fit(D.loc[tr, cols].values, y[tr])
                out.append(float(m.predict(D.loc[[i], cols].values)[0]))
            p = last * np.exp(out); name = f"{mname} | {sname}"; sc(p, name); preds[f"h{h} {name}"] = p
            print(f"h={h} {name:40s} MAE {res[name]['MAE']:.2f} R2chg {res[name]['R2_change']:.3f} (persist {res['Persistence (last known price)']['MAE']:.2f})", flush=True)
    R[f"h{h}"] = dict(n_test=len(test), first_test=str(D.date[test[0]].date()), last_test=str(D.date[test[-1]].date()), results=res)
    pd.DataFrame({"date": D.date[test].values, "actual": act, "persistence": last, **{k[len(f"h{h} "):]: v for k, v in preds.items() if k.startswith(f"h{h} ")}}).to_csv(REP / f"areca_horizon_h{h}_predictions.csv", index=False)
(REP / "areca_horizon_results.json").write_text(json.dumps(R, indent=1)); print("DONE")
