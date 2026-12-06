"""UN Comtrade (public preview) HS 080280 areca nuts -> monthly India imports (mirror view of Sri Lankan exports) + annual tables.
Outputs data/cleaned/trade_india_imports_monthly.csv, trade_annual_080280.csv, reports/trade_audit.json
Classification note: HS 6-digit 080280 = areca nuts (fresh OR dried, undifferentiated). National lines (India 08028010/08028090) are not exposed by the preview API.
Unit value = USD/kg = primaryValue / netWgt. Sri Lankan-reported monthly exports returned 0 rows in the preview endpoint (annual only).
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; EXT = ROOT / "data" / "raw" / "external"; CLN = ROOT / "data" / "cleaned"; REP = ROOT / "reports"
d = pd.read_json(EXT / "comtrade_080280_raw.jsonl", lines=True)
d = d[d.customsCode.eq("C00") & d.motCode.eq(0) & d.partner2Code.eq(0)]
audit = dict(raw_rows=int(len(pd.read_json(EXT / "comtrade_080280_raw.jsonl", lines=True))), rows_total_c00=len(d))
m = d[(d.freqCode == "M") & (d.reporterCode == 699) & (d.flowCode == "M")].copy()
m["date"] = pd.to_datetime(m.period.astype(str) + "01", format="%Y%m%d")
tot = m[m.partnerCode == 0].set_index("date")[["netWgt", "primaryValue"]].rename(columns={"netWgt": "india_imp_kg", "primaryValue": "india_imp_usd"})
lka = m[m.partnerCode == 144].set_index("date")[["netWgt", "primaryValue"]].rename(columns={"netWgt": "lka_to_india_kg", "primaryValue": "lka_to_india_usd"})
oth = m[~m.partnerCode.isin([0, 144])].groupby("date")[["netWgt", "primaryValue"]].sum().rename(columns={"netWgt": "other_suppliers_kg", "primaryValue": "other_suppliers_usd"})
mi = pd.concat([tot, lka, oth], axis=1).reindex(pd.date_range(tot.index.min(), tot.index.max(), freq="MS"))
mi["india_unit_value_usd_kg"] = mi.india_imp_usd / mi.india_imp_kg; mi["lka_unit_value_usd_kg"] = mi.lka_to_india_usd / mi.lka_to_india_kg
mi["lka_share_of_india_imports_kg"] = mi.lka_to_india_kg / mi.india_imp_kg
mi["reported_month"] = mi.india_imp_kg.notna()
mi.index.name = "date"; mi.to_csv(CLN / "trade_india_imports_monthly.csv")
audit["india_monthly_months"] = int(mi.reported_month.sum()); audit["india_monthly_first"] = str(mi.index.min().date()); audit["india_monthly_last"] = str(mi.index.max().date())
audit["months_missing_in_range"] = [str(x.date()) for x in mi.index[~mi.reported_month]]
audit["top_partners_by_total_kg"] = m[~m.partnerCode.isin([0])].groupby("partnerCode").netWgt.sum().sort_values(ascending=False).head(8).round(0).to_dict()
a = d[d.freqCode == "A"].copy()
if len(a):
    a = a[["period", "reporterCode", "flowCode", "partnerCode", "netWgt", "primaryValue"]]; a.to_csv(CLN / "trade_annual_080280.csv", index=False); audit["annual_rows"] = len(a)
(REP / "trade_audit.json").write_text(json.dumps(audit, indent=1, default=str)); print(json.dumps({k: v for k, v in audit.items() if k != "months_missing_in_range"}, indent=1)); print(mi[["india_imp_kg", "lka_to_india_kg", "lka_share_of_india_imports_kg", "india_unit_value_usd_kg"]].resample("YS").mean().round(2).to_string())
