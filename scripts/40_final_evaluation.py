"""Full evaluation of the final model using the metrics from the course lecture (Evaluation Metrics, ITE 3533 week 14).

Regression (main task):   MAE, MSE, RMSE  (+ MAPE, R2, 80% interval coverage)
Classification view:      direction of the 4-week change (RISE vs FALL) derived from the forecast ->
                          confusion matrix, accuracy, precision, recall, F1, ROC curve + AUC
Generalisation:           training error vs test error (overfitting check)
Data split:               train/validation = 2016-2021 (time-series CV tuning), test = 2022-2026 walk-forward holdout
Inputs: reports/final_model_holdout_predictions.csv (from 38_tune_final.py), models/areca_h4_model.joblib
"""
import json
from pathlib import Path
import joblib, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve)
ROOT = Path(__file__).resolve().parents[1]; REP = ROOT / "reports"; FIG = REP / "figures"; FIG.mkdir(exist_ok=True, parents=True)
H = pd.read_csv(REP / "final_model_holdout_predictions.csv", parse_dates=["date"])
meta = json.load(open(ROOT / "models/areca_h4_meta.json"))
FINAL = [c for c in H.columns if c.startswith("FINAL")][0]
MODELS = {"Final ensemble": FINAL, "Same price (naive baseline)": "Persistence (same price)", "Linear regression (baseline)": "Linear regression (local features)"}
act = H.actual.values; last = H["Persistence (same price)"].values
OUT = {"test_period": [str(H.date.min().date()), str(H.date.max().date())], "n_test": len(H)}

# ---------------- regression metrics
reg = {}
for name, col in MODELS.items():
    p = H[col].values; mse = mean_squared_error(act, p)
    reg[name] = dict(MAE=round(mean_absolute_error(act, p), 2), MSE=round(mse, 1), RMSE=round(float(np.sqrt(mse)), 2),
                     MAPE_pct=round(float(np.mean(np.abs(p - act) / act) * 100), 2), R2=round(r2_score(act, p), 4))
OUT["regression"] = reg

# ---------------- classification view: will price RISE (positive class) in 4 weeks?
rise = (act > last).astype(int)
cls = {}
for name, col in MODELS.items():
    if col == "Persistence (same price)":
        pred = np.zeros_like(rise); score = np.zeros(len(rise))          # 'no change' => never predicts a rise
    else:
        score = np.log(H[col].values / last); pred = (score > 0).astype(int)
    tn, fp, fn, tp = confusion_matrix(rise, pred, labels=[0, 1]).ravel()
    auc = roc_auc_score(rise, score) if np.unique(score).size > 1 else 0.5
    cls[name] = dict(TP=int(tp), FN=int(fn), FP=int(fp), TN=int(tn), accuracy=round(accuracy_score(rise, pred), 3),
                     precision=round(precision_score(rise, pred, zero_division=0), 3), recall=round(recall_score(rise, pred, zero_division=0), 3),
                     F1=round(f1_score(rise, pred, zero_division=0), 3), ROC_AUC=round(float(auc), 3))
OUT["direction_classification"] = dict(positive_class="price higher after 4 weeks", share_rise=round(float(rise.mean()), 3), models=cls)

# ---------------- interval coverage (80%)
q = meta["interval_80_log_halfwidth"]; f = H[FINAL].values
OUT["interval_80"] = dict(holdout_rolling_coverage=meta["holdout"]["interval_80_coverage"], halfwidth_pct=round((np.exp(q) - 1) * 100, 1))

# ---------------- training vs test error (overfitting check)
D = pd.read_csv(ROOT / "data/merged/areca_weekly_features.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
models = joblib.load(ROOT / "models/areca_h4_model.joblib"); X = D[meta["features"]].values
P = D.target_dried.values; L = D.dried_lag1.values; n = len(D); h = 4
y = np.full(n, np.nan); y[: n - (h - 1)] = np.log(P[h - 1:] / L[: n - (h - 1)]); ok = np.where(~np.isnan(y) & ~np.isnan(L))[0]
pr = np.mean([m.predict(X[ok]) for m in models.values()], axis=0); fit = L[ok] * np.exp(meta["w"] * pr)
OUT["train_vs_test"] = dict(train_MAE_in_sample_final_model=round(float(np.mean(np.abs(fit - P[ok + h - 1]))), 2), test_MAE_walk_forward=reg["Final ensemble"]["MAE"],
                            note="training error = final model on the data it was fitted on; test error = honest walk-forward on 2022-2026")
OUT["data_split"] = dict(train_validation="2016-2021: 5-fold time-series CV for hyper-parameter tuning and blend weight", test="2022-01 to 2026-11: walk-forward holdout, never used for tuning")
(REP / "final_evaluation.json").write_text(json.dumps(OUT, indent=1)); print(json.dumps(OUT, indent=1))

# ---------------- figures
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
cm = np.array([[cls["Final ensemble"]["TN"], cls["Final ensemble"]["FP"]], [cls["Final ensemble"]["FN"], cls["Final ensemble"]["TP"]]])
ax[0].imshow(cm, cmap="Blues"); ax[0].set_xticks([0, 1], ["Pred FALL", "Pred RISE"]); ax[0].set_yticks([0, 1], ["Actual FALL", "Actual RISE"])
for (i, j), v in np.ndenumerate(cm): ax[0].text(j, i, v, ha="center", va="center", color="white" if v > cm.max() / 2 else "#222", fontsize=13)
ax[0].set_title("Confusion matrix: 4-week direction (final model)", fontsize=10)
for name, col, c in (("Final ensemble", FINAL, "#257de0"), ("Linear regression", "Linear regression (local features)", "#d94f4f")):
    fpr, tpr, _ = roc_curve(rise, np.log(H[col].values / last)); ax[1].plot(fpr, tpr, color=c, lw=2, label=f"{name} (AUC {cls[name if name == 'Final ensemble' else 'Linear regression (baseline)']['ROC_AUC']})")
ax[1].plot([0, 1], [0, 1], color="#9aa3ad", ls="--", label="chance (0.5)"); ax[1].set_xlabel("False positive rate"); ax[1].set_ylabel("True positive rate (recall)"); ax[1].legend(fontsize=8, frameon=False); ax[1].set_title("ROC curve: predicting a price rise", fontsize=10)
names = list(reg); x = np.arange(3); ax[2].bar(x - 0.2, [reg[k]["MAE"] for k in names], 0.4, color="#257de0", label="MAE"); ax[2].bar(x + 0.2, [reg[k]["RMSE"] for k in names], 0.4, color="#9bc4f0", label="RMSE")
ax[2].set_xticks(x, ["Final\nensemble", "Same price", "Linear\nregression"]); ax[2].set_ylabel("LKR per kg"); ax[2].legend(frameon=False, fontsize=8); ax[2].set_title("Regression error on 2022-2026 test", fontsize=10)
for a in ax[1:]: a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "final_evaluation.png", dpi=140)
fig, ax = plt.subplots(figsize=(11, 4.6)); ax.plot(H.date, act, color="#222", lw=1.8, label="actual (4 weeks later)")
ax.plot(H.date, f, color="#257de0", lw=1.4, label="final ensemble forecast"); ax.fill_between(H.date, f * np.exp(-q), f * np.exp(q), color="#257de0", alpha=.15, label="80% range")
ax.plot(H.date, last, color="#9aa3ad", lw=1, ls="--", label="same price (naive)"); ax.set_ylabel("LKR per kg"); ax.legend(frameon=False, fontsize=8)
ax.set_title("4-week-ahead forecast vs actual, unseen test period 2022-2026", loc="left"); ax.spines[["top", "right"]].set_visible(False); fig.tight_layout(); fig.savefig(FIG / "final_forecast_vs_actual.png", dpi=140)
