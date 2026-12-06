"""Download yearly AGMARKNET parquet files (HF: sainath017/mandi-india-daily-prices-2001-2026; orig. AGMARKNET/data.gov.in, GODL-India),
keep ONLY areca/betel/supari rows (unchanged values) in data/raw/external/mandi_areca_raw.parquet, then delete the large yearly file.
"""
import json, datetime as dt, urllib.request
from pathlib import Path
import pandas as pd, pyarrow.parquet as pq, pyarrow.compute as pc
ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "data" / "raw" / "external"; TMP = EXT / "_tmp"; TMP.mkdir(exist_ok=True, parents=True)
parts, stats = [], []
for y in range(2001, 2027):
    url = f"https://huggingface.co/datasets/sainath017/mandi-india-daily-prices-2001-2026/resolve/main/data/mandi_daily_by_year/mandi_daily_{y}.parquet"
    p = TMP / f"{y}.parquet"
    urllib.request.urlretrieve(url, p)
    t = pq.read_table(p); c = t.column("Commodity")
    mask = pc.or_(pc.or_(pc.match_substring(c, "Arec"), pc.match_substring(c, "Betel")), pc.match_substring(c, "Supari"))
    sub = t.filter(mask).to_pandas(); parts.append(sub)
    stats.append(dict(year=y, total_rows=t.num_rows, areca_rows=len(sub)))
    print(y, t.num_rows, len(sub), flush=True); p.unlink()
df = pd.concat(parts, ignore_index=True); df.to_parquet(EXT / "mandi_areca_raw.parquet", index=False)
pd.DataFrame(stats).to_csv(EXT / "mandi_download_stats.csv", index=False)
(EXT / "mandi_areca_raw.meta.json").write_text(json.dumps(dict(rows=len(df), fetched_utc=dt.datetime.now(dt.UTC).isoformat(), source="https://huggingface.co/datasets/sainath017/mandi-india-daily-prices-2001-2026", licence="GODL-India (per dataset card; LICENSE file field 'other')")))
print("done", len(df))
