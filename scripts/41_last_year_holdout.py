"""Simple holdout: train ONCE on all data before the last 12 months, test on the last 12 months (no retraining) - mimics app use.
Leak guard: a training row is used only if its 4-week target date is before the first test origin."""
import json, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, f1_score, roc_auc_score
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
D = pd.read_csv(ROOT / "data/merged/areca_weekly_features.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
meta = json.load(open(ROOT / "models/areca_h4_meta.json")); F = meta["features"]; w = meta["w"]
exec(open(ROOT / "scripts/39_no_price_levels_test.py", encoding="utf-8").read().split("def make")[1].split("def wf")[0].join(["def make", ""]))
H = 4; P = D.target_dried.values; L = D.dried_lag1.values; n = len(D); X = D[F].values
y = np.full(n, np.nan); y[: n - (H - 1)] = np.log(P[H - 1:] / L[: n - (H - 1)]); valid = np.where(~np.isnan(y) & ~np.isnan(L))[0]
last_date = D.date[valid[valid + H - 1 < n].max() + H - 1]; start = last_date - pd.Timedelta(days=365)
test = valid[(D.date.values[valid] >= np.datetime64(start)) & (valid + H - 1 < n)]
train = valid[valid + H - 1 < test[0]]
mods = {m: make(m, meta["tuning"][m]["best_params"]).fit(X[train], y[train]) for m in meta["members"]}
from sklearn.pipeline import make_pipeline; from sklearn.impute import SimpleImputer; from sklearn.preprocessing import StandardScaler; from sklearn.linear_model import LinearRegression
LOC = F[:18]; lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LinearRegression()).fit(D[LOC].values[train], y[train])
act = P[test + H - 1]; last = L[test]
fc = {"Final ensemble": last * np.exp(w * np.mean([m.predict(X[test]) for m in mods.values()], axis=0)), "Same price (naive)": last, "Linear regression": last * np.exp(lr.predict(D[LOC].values[test]))}
print(f"train origins {len(train)} ({D.date[train[0]].date()}..{D.date[train[-1]].date()}), test origins {len(test)} ({D.date[test[0]].date()}..{D.date[test[-1]].date()}), price range {act.min():.0f}-{act.max():.0f}")
rise = (act > last).astype(int); print(f"share of rising weeks {rise.mean():.2f}")
OUT = dict(train=[str(D.date[train[0]].date()), str(D.date[train[-1]].date()), int(len(train))], test=[str(D.date[test[0]].date()), str(D.date[test[-1]].date()), int(len(test))],
           test_price_range=[round(float(act.min())), round(float(act.max()))], share_rise=round(float(rise.mean()), 3), retraining="none (trained once)", results={})
for k, f in fc.items():
    s = np.log(f / last); pred = (s > 0).astype(int)
    OUT["results"][k] = dict(MAE=round(float(mean_absolute_error(act, f)), 2), RMSE=round(float(np.sqrt(mean_squared_error(act, f))), 2), MAPE_pct=round(float(np.mean(np.abs(f - act) / act) * 100), 2), R2=round(float(r2_score(act, f)), 3), direction_accuracy=round(float(accuracy_score(rise, pred)), 3), F1=round(float(f1_score(rise, pred, zero_division=0)), 3), AUC=round(float(roc_auc_score(rise, s)) if s.std() > 0 else 0.5, 3))
    print(f"{k:20s} MAE {mean_absolute_error(act, f):6.1f}  RMSE {np.sqrt(mean_squared_error(act, f)):6.1f}  MAPE {np.mean(np.abs(f - act) / act) * 100:5.2f}%  R2 {r2_score(act, f):6.3f}  "
          f"dir-acc {accuracy_score(rise, pred):.3f}  F1 {f1_score(rise, pred, zero_division=0):.3f}  AUC {roc_auc_score(rise, s) if s.std() > 0 else 0.5:.3f}")

(ROOT / "reports" / "last_year_holdout.json").write_text(json.dumps(OUT, indent=1)); print("saved reports/last_year_holdout.json")
