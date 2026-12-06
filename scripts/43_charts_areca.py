"""Line charts for dried areca price (national) - saved to reports/figures/."""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as mdates
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; FIG = ROOT / "reports" / "figures"; FIG.mkdir(exist_ok=True, parents=True)
BLUE, RED, GREY, INK = "#257de0", "#d94f4f", "#9aa3ad", "#222"
D = pd.read_csv(ROOT / "data/merged/areca_weekly_features.csv", parse_dates=["date"])
dc = pd.read_csv(ROOT / "data/cleaned/areca_sl_district_clean.csv", parse_dates=["date"])
def style(ax):
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e6e9ee", lw=.8); ax.xaxis.set_major_locator(mdates.YearLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
# 1 national dried price
fig, ax = plt.subplots(figsize=(11, 4.8)); ax.plot(D.date, D.target_dried, color=BLUE, lw=1.8)
ax.set_title("Dried areca (Karunka) - Sri Lanka national farm-gate price, weekly", loc="left", fontsize=12, color=INK); ax.set_ylabel("LKR per kg"); style(ax)
pk = D.loc[D.target_dried.idxmax()]; ax.annotate(f"peak {pk.target_dried:,.0f}\n{pk.date:%b %Y}", (pk.date, pk.target_dried), xytext=(15, -5), textcoords="offset points", fontsize=8, arrowprops=dict(arrowstyle="-", color=GREY))
ax.annotate(f"latest {D.target_dried.iloc[-1]:,.0f}\n{D.date.iloc[-1]:%d %b %Y}", (D.date.iloc[-1], D.target_dried.iloc[-1]), xytext=(-70, -40), textcoords="offset points", fontsize=8, arrowprops=dict(arrowstyle="-", color=GREY))
fig.tight_layout(); fig.savefig(FIG / "areca_01_national_price.png", dpi=140); plt.close(fig)
# 2 districts (small multiples of spread: min-max band + national line)
g = dc.groupby("date").dried_average.agg(["min", "max", "mean"]).reset_index()
fig, ax = plt.subplots(figsize=(11, 4.8)); ax.fill_between(g.date, g["min"], g["max"], color=BLUE, alpha=.18, lw=0, label="range across 14 districts"); ax.plot(g.date, g["mean"], color=BLUE, lw=1.6, label="national average")
ax.set_title("District prices barely differ: they move together", loc="left", fontsize=12, color=INK); ax.set_ylabel("LKR per kg"); ax.legend(frameon=False, fontsize=9); style(ax)
fig.tight_layout(); fig.savefig(FIG / "areca_02_district_range.png", dpi=140); plt.close(fig)
# 3 Sri Lanka vs Karnataka converted
fig, ax = plt.subplots(figsize=(11, 4.8)); ax.plot(D.date, D.target_dried, color=BLUE, lw=1.8, label="Sri Lanka dried (Karunka)"); ax.plot(D.date, D.india_karnataka_lkr_kg_prevwk, color=RED, lw=1.2, label="Karnataka mandi modal price, converted to LKR/kg (previous week)")
ax.set_title("Sri Lanka vs India price level (different grades - not equivalent)", loc="left", fontsize=12, color=INK); ax.set_ylabel("LKR per kg"); ax.legend(frameon=False, fontsize=9); style(ax)
for dte, t in (("2023-02-15", "India MIP\nRs 351"), ("2025-10-15", "Notif.\n43/2025-26")): ax.axvline(pd.Timestamp(dte), color=GREY, ls=":"); ax.text(pd.Timestamp(dte), ax.get_ylim()[1] * .93, t, fontsize=7, ha="left", color="#555")
fig.tight_layout(); fig.savefig(FIG / "areca_03_sl_vs_india.png", dpi=140); plt.close(fig)
# 4 dried vs fresh (two panels, no dual axis)
fig, ax = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True); ax[0].plot(D.date, D.target_dried, color=BLUE, lw=1.6); ax[0].set_title("Dried (LKR per kg)", loc="left", fontsize=10); style(ax[0])
fr = pd.read_csv(ROOT / "data/cleaned/areca_sl_national_weekly.csv", parse_dates=["date"]); ax[1].plot(fr.date, fr.sl_fresh_mean, color="#2a9d6f", lw=1.4); ax[1].set_title("Fresh (LKR per 100 nuts)", loc="left", fontsize=10); style(ax[1])
fig.tight_layout(); fig.savefig(FIG / "areca_04_dried_vs_fresh.png", dpi=140); plt.close(fig)
# 5 forecast vs actual (1-week ahead, best model) + persistence
P = pd.read_csv(ROOT / "reports/areca_walk_forward.csv", parse_dates=["date"]); m = "CatBoost | 2 local + international (India, FX)"
fig, ax = plt.subplots(figsize=(11, 4.8)); ax.plot(P.date, P.actual, color=INK, lw=1.8, label="actual"); ax.plot(P.date, P[m], color=BLUE, lw=1.1, label="CatBoost (India + FX) 1-week-ahead"); ax.plot(P.date, P.persistence, color=GREY, lw=.9, ls="--", label="same as last week")
ax.set_title("1-week-ahead forecast vs actual: model and 'same as last week' are almost identical", loc="left", fontsize=11, color=INK); ax.set_ylabel("LKR per kg"); ax.legend(frameon=False, fontsize=9); style(ax)
fig.tight_layout(); fig.savefig(FIG / "areca_05_forecast_1week.png", dpi=140); plt.close(fig)
print("ok")
