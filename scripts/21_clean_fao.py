"""FAOSTAT producer prices (monthly, LCU/tonne) + production for Sri Lanka areca nuts / cinnamon / tea leaves -> data/cleaned/."""
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]; EXT = ROOT / "data" / "raw" / "external" / "fao"; CLN = ROOT / "data" / "cleaned"
MON = {m: i + 1 for i, m in enumerate(["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"])}
pp = pd.read_csv(EXT / "faostat_pp_srilanka_cinnamon_areca_tea.csv")
m = pp[(pp.Months != "Annual value") & pp.Element.str.contains("LCU")].copy()
m["date"] = pd.to_datetime(dict(year=m.Year, month=m.Months.map(MON), day=1))
m["price_lkr_kg"] = m.Value / 1000
m["crop"] = m.Item.map({"Areca nuts": "areca", "Cinnamon and cinnamon-tree flowers, raw": "cinnamon", "Tea leaves": "tea"})
m = m.dropna(subset=["crop"])[["crop", "date", "price_lkr_kg", "Flag"]].sort_values(["crop", "date"])
m.to_csv(CLN / "faostat_monthly_producer_price_lkr_kg.csv", index=False)
q = pd.read_csv(EXT / "faostat_qcl_srilanka_cinnamon_areca_tea.csv"); q = q[q.Item.isin(["Areca nuts", "Cinnamon and cinnamon-tree flowers, raw", "Tea leaves"])]
q[["Item", "Element", "Unit", "Year", "Value", "Flag"]].to_csv(CLN / "faostat_annual_production_area.csv", index=False)
print(m.groupby("crop").agg(n=("date", "size"), first=("date", "min"), last=("date", "max"), dup=("date", lambda s: s.duplicated().sum())))
print(m[m.crop == "areca"].set_index("date").price_lkr_kg.resample("YS").agg(["mean", "count"]).round(1).T.to_string())
