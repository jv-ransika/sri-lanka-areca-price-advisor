"""Dataset audit: exact counts for every source/merged table, missingness per column & year, duplicates, report-format changes. Writes reports/*.csv/json."""
import json, re
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; CLN = ROOT / "data" / "cleaned"; MRG = ROOT / "data" / "merged"; REP = ROOT / "reports"; RAW = ROOT / "data" / "raw"
A = {}
man = pd.read_csv(RAW / "areca" / "exagri_manifest.csv")
A["exagri_reports"] = dict(candidate_urls=len(man), downloaded_200=int((man.status.astype(str) == "200").sum()), failed_404=int((man.status.astype(str) == "404").sum()),
                          urls_by_year=man.groupby("year").size().to_dict(), downloaded_by_year=man[man.status.astype(str) == "200"].groupby("year").size().to_dict(),
                          note="two 2016 URLs are percent-encoding duplicates of the same page; 8 URLs are dead links (404)")
log = pd.read_csv(CLN / "exagri_parse_log.csv", parse_dates=["date"])
A["exagri_parse"] = dict(files_parsed=len(log), files_without_date=int(log.date.isna().sum()), files_with_areca_table=int((log.areca_header.fillna("") != "").sum()),
                         files_without_areca_table=log[log.areca_header.fillna("") == ""].file.tolist(), distinct_areca_header_strings=log.areca_header.fillna("").nunique(),
                         tables_per_file=log.n_tables.value_counts().sort_index().to_dict(),
                         tables_per_file_by_year=log.assign(y=log.date.dt.year).groupby("y").n_tables.agg(lambda s: sorted(s.unique().tolist())).to_dict())
hdr = log.assign(y=log.date.dt.year).groupby("areca_header").y.agg(["min", "max", "size"]).reset_index(); hdr.to_csv(REP / "areca_header_variants_by_year.csv", index=False)
A["areca_header_variants"] = hdr.to_dict("records")
L = pd.read_csv(CLN / "exagri_long_all_products.csv", parse_dates=["date"])
A["exagri_long_rows_all_products"] = len(L); A["exagri_products_count"] = int(L["product"].nunique()); A["exagri_district_labels"] = sorted(L.district.unique().tolist())
w = pd.read_csv(CLN / "exagri_areca_wide.csv", parse_dates=["date"])
dc = pd.read_csv(CLN / "areca_sl_district_clean.csv", parse_dates=["date"])
A["areca_district_rows"] = dict(wide_rows_incl_derived_and_dups=len(w), clean_district_rows=len(dc), distinct_dates=int(dc.date.nunique()), districts=int(dc.district.nunique()),
                               first=str(dc.date.min().date()), last=str(dc.date.max().date()), distinct_iso_weeks=int(dc.date.dt.to_period("W-SUN").nunique()),
                               valid_dried_avg=int(dc.dried_average.notna().sum()), valid_dried_max=int(dc.dried_highest.notna().sum()), valid_fresh_avg=int(dc.fresh_average.notna().sum()),
                               valid_fresh_max=int(dc.fresh_highest.notna().sum()), both_dried_and_fresh=int((dc.dried_average.notna() & dc.fresh_average.notna()).sum()),
                               dried_only=int((dc.dried_average.notna() & dc.fresh_average.isna()).sum()), fresh_only=int((dc.dried_average.isna() & dc.fresh_average.notna()).sum()),
                               neither=int((dc.dried_average.isna() & dc.fresh_average.isna()).sum()))
ww = w[~w.district.isin(["National", "Average Price"])]
dup = ww[ww.duplicated(["date", "district"], keep=False)].sort_values(["date", "district"])
cf = dup.groupby(["date", "district"])[["dried_average", "fresh_average"]].nunique(); cf = cf[(cf > 1).any(axis=1)]
A["areca_duplicates"] = dict(duplicate_rows=len(dup), duplicate_keys=int(dup.groupby(["date", "district"]).ngroups), conflicting_keys=len(cf),
                            example_conflicts=[dict(date=str(k[0].date()), district=k[1], values=dup[(dup.date == k[0]) & (dup.district == k[1])][["dried_average", "fresh_average", "file"]].astype(str).values.tolist()) for k in cf.index[:5]],
                            resolution="kept first row after sorting by (date, district); conflicts are where two report files for the same date differ")
# fresh coverage by district-year and missingness
dc["year"] = dc.date.dt.year
miss = []
for col in ("dried_average", "dried_highest", "fresh_average", "fresh_highest"):
    t = dc.groupby(["district", "year"])[col].apply(lambda s: s.isna().mean()).reset_index(name="missing_share"); t["column"] = col; t["dataset"] = "areca_sl_district_clean"; miss.append(t)
M = pd.concat(miss); M.to_csv(REP / "missingness_areca_district_year.csv", index=False)
fresh_cov = dc.groupby("district").fresh_average.apply(lambda s: s.notna().mean()).round(3).to_dict(); A["fresh_coverage_by_district"] = fresh_cov
# generic missingness for every table
rows = []
for name, p in {"areca_sl_district_clean": CLN / "areca_sl_district_clean.csv", "areca_sl_national_weekly": CLN / "areca_sl_national_weekly.csv", "areca_weekly_features": MRG / "areca_weekly_features.csv",
                "india_areca_weekly_indicators": CLN / "india_areca_weekly_indicators.csv", "fx_weekly": CLN / "fx_weekly.csv", "weather_weekly_features": CLN / "weather_weekly_features.csv",
                "trade_india_imports_monthly": CLN / "trade_india_imports_monthly.csv", "faostat_monthly_producer_price_lkr_kg": CLN / "faostat_monthly_producer_price_lkr_kg.csv"}.items():
    if not p.exists(): continue
    df = pd.read_csv(p); dcol = next((c for c in ("date", "week") if c in df.columns), None)
    yr = pd.to_datetime(df[dcol]).dt.year if dcol else pd.Series(0, index=df.index)
    for c in df.columns:
        if c == dcol: continue
        rows.append(dict(dataset=name, column=c, n_rows=len(df), missing_n=int(df[c].isna().sum()), missing_share=round(float(df[c].isna().mean()), 4)))
pd.DataFrame(rows).to_csv(REP / "missingness_report.csv", index=False)
# India mandi audit
ind = pd.read_parquet(RAW / "external" / "mandi_areca_raw.parquet")
ind["date"] = pd.to_datetime(ind.Arrival_Date)
A["india_mandi"] = dict(rows=len(ind), first=str(ind.date.min().date()), last=str(ind.date.max().date()), states=int(ind.State.nunique()), markets=int(ind.Market.nunique()), varieties=int(ind.Variety.nunique()),
                        rows_by_state=ind.State.value_counts().head(8).to_dict(), exact_duplicates=int(ind.duplicated().sum()), duplicate_keys=int(ind.duplicated(["date", "State", "District", "Market", "Variety", "Grade"]).sum()),
                        arrival_quantity_column="NOT present in this distribution", units="INR per quintal (100 kg) -> /100 = INR/kg (AGMARKNET convention; not stated in the HF files, taken from AGMARKNET definition)")
A["india_mandi"].update(json.load(open(CLN / "india_areca_audit.json")))
ov = pd.read_csv(MRG / "areca_weekly_features.csv", parse_dates=["date", "week"])
A["overlaps"] = dict(sl_weeks_with_target=int(ov.target_dried.notna().sum()), sl_weeks_with_india_karnataka_prev_week=int(ov.dropna(subset=["target_dried", "in_karnataka_modal_median"]).shape[0]),
                    sl_weeks_with_weather=int(ov.dropna(subset=["target_dried", "lk_areca_rain_sum_90d"]).shape[0]) if "lk_areca_rain_sum_90d" in ov else None)
A["rows_stages"] = json.load(open(REP / "areca_audit.json"))
# Trade
t = pd.read_csv(CLN / "trade_india_imports_monthly.csv"); A["trade_india_monthly"] = dict(months=int(t.reported_month.sum()), first=t.date.min(), last=t.date.max(), missing_months=int((~t.reported_month).sum()))
# cinnamon
cl = L[(L["product"].isin(["Alba", "C-5 Sp", "C-5", "C-4", "M-5", "M-4", "H-1", "H-2", "H-Faq", "Heen", "Gorosu", "Cinnamon Leaf Oil", "Cinnamon Bark Oil-60%", "Cinnamon Bark Oil-40%"])) & (L.stat == "average")]
cd = cl[~cl.district.isin(["National", "Average Price"])]
A["cinnamon"] = dict(products={p: dict(valid_district_obs=int(g.value.notna().sum()), rows=len(g), first=str(g.date.min().date()), last=str(g.date.max().date()),
                                       districts_with_data=int(g[g.value.notna()].district.nunique())) for p, g in cd.groupby("product")},
                     districts=sorted(cd.district.unique().tolist()), bark_oil_all_missing=bool(cd[cd["product"].str.contains("Bark Oil")].value.notna().sum() == 0))
(REP / "audit.json").write_text(json.dumps(A, indent=1, default=str)); print("ok")
