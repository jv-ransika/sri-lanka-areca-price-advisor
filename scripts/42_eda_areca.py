"""EDA figures + lead/lag statistics for dried areca (SL) vs Karnataka mandi + FX; writes reports/areca_eda.json and figures."""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; REP = ROOT / "reports"; FIG = REP / "figures"; FIG.mkdir(exist_ok=True, parents=True)
D = pd.read_csv(ROOT / "data/merged/areca_weekly_features.csv", parse_dates=["date", "week"]); dc = pd.read_csv(ROOT / "data/cleaned/areca_sl_district_clean.csv", parse_dates=["date"])
E = {}
E["yearly_mean_dried_lkr_kg"] = D.groupby(D.date.dt.year).target_dried.mean().round(1).to_dict()
E["min_max_dried"] = [float(D.target_dried.min()), float(D.target_dried.max())]
E["max_weekly_move_pct"] = round(float(np.exp(np.log(D.target_dried).diff().abs().max()) - 1) * 100, 1)
E["median_abs_weekly_move_pct"] = round(float(np.log(D.target_dried).diff().abs().median() * 100), 2)
E["weeks_unchanged_within_1pct"] = round(float((np.log(D.target_dried).diff().abs() < 0.01).mean()), 3)
sl = np.log(D.set_index("week").target_dried).diff(); ind = np.log(D.set_index("week").in_karnataka_modal_median.shift(-1)).diff()   # undo the 1-week publication shift: India week W-7 value sits on row W
ind_aligned = np.log(D.set_index("week").in_karnataka_modal_median).diff()
E["xcorr_sl_change_vs_india_change_at_lag_weeks"] = {k: round(float(sl.corr(ind_aligned.shift(k - 1))), 3) for k in range(0, 9)}   # row W holds India(W-7): shift(k-1)=India(W-7-(k-1)) => India lag k weeks
lv = D.dropna(subset=["target_dried", "india_karnataka_lkr_kg_prevwk"])
E["level_corr_sl_vs_karnataka_lkr"] = round(float(np.corrcoef(np.log(lv.target_dried), np.log(lv.india_karnataka_lkr_kg_prevwk))[0, 1]), 3)
E["ratio_karnataka_lkr_over_sl_quantiles"] = lv.india_sl_ratio_prevwk.quantile([.1, .5, .9]).round(2).to_dict()
fxl = D.dropna(subset=["fx_inr_lkr_prevwk"]); E["corr_sl_change_vs_fx_inr_lkr_change_lag1"] = round(float(sl.corr(np.log(D.set_index("week").fx_inr_lkr_prevwk).diff())), 3)
dd = D.dropna(subset=["fresh_lag1"]); E["corr_log_fresh_lag1_vs_dried"] = round(float(np.corrcoef(np.log(dd.fresh_lag1), np.log(dd.target_dried))[0, 1]), 3)
(REP / "areca_eda.json").write_text(json.dumps(E, indent=1, default=str)); print(json.dumps(E, indent=1, default=str))
fig, ax = plt.subplots(3, 1, figsize=(11, 11))
ax[0].plot(D.date, D.target_dried, color="#257de0", lw=1.6, label="Sri Lanka dried (Karunka) national avg"); ax[0].plot(D.date, D.india_karnataka_lkr_kg_prevwk, color="#d94f4f", lw=1, label="Karnataka mandi modal, converted (prev. week)")
ax[0].axvline(pd.Timestamp("2023-02-15"), color="#888", ls=":"); ax[0].axvline(pd.Timestamp("2025-10-15"), color="#888", ls=":"); ax[0].text(pd.Timestamp("2023-03-01"), 80, "India MIP Rs351", fontsize=7); ax[0].text(pd.Timestamp("2025-10-25"), 80, "Notif 43/25-26", fontsize=7)
ax[0].set_ylabel("LKR/kg"); ax[0].legend(fontsize=8); ax[0].set_title("Dried areca farm-gate price, Sri Lanka vs India mandi (different grades)", fontsize=10)
piv = dc.pivot_table(index="date", columns="district", values="dried_average"); 
for c in piv.columns: ax[1].plot(piv.index, piv[c], lw=.6, alpha=.7)
ax[1].set_title("District dried prices (14 districts) - spread is small, moves together", fontsize=10); ax[1].set_ylabel("LKR/kg")
r = np.log(D.target_dried).diff(); ax[2].plot(D.date, r * 100, color="#257de0", lw=.8); ax[2].set_title("Weekly % change in national dried price", fontsize=10); ax[2].set_ylabel("%")
for a in ax: a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(FIG / "areca_eda.png", dpi=130)
D.to_parquet(ROOT / "data/merged/areca_weekly_features.parquet", index=False); dc.to_parquet(ROOT / "data/cleaned/areca_sl_district_clean.parquet", index=False)
