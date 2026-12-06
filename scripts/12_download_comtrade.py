"""UN Comtrade+ PUBLIC PREVIEW API (no key): monthly HS 080280 (areca nuts) trade, one period per request, ~4 s spacing (rate limited).
Sri Lanka exports (reporter 144, flow X) and India imports (reporter 699, flow M), 2015-01..2026-10. Raw JSON rows appended to JSONL, resumable.
Preview returns partner rows (partnerCode only; descriptions blank) and may cap/limit records; coverage gaps are recorded in the manifest.
"""
import json, time, datetime as dt, urllib.request, urllib.error
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "external" / "comtrade_080280_raw.jsonl"
MAN = ROOT / "data" / "raw" / "external" / "comtrade_080280_manifest.jsonl"
done = set()
if MAN.exists():
    for l in open(MAN): r = json.loads(l); done.add((r["reporter"], r["flow"], r["period"]))
jobs = [(699, "M", "M"), (144, "X", "A"), (144, "M", "A"), (699, "M", "A"), (699, "X", "A")]  # Sri Lanka monthly returned 0 rows in preview -> annual only
for rep, flow, freq in jobs:
    periods = [f"{y}{m:02d}" for y in range(2015, 2027) for m in range(1, 13) if (y, m) <= (2026, 10)] if freq == "M" else [str(y) for y in range(2005, 2026)]
    for per in periods:
        if (rep, flow, per) in done: continue
        url = f"https://comtradeapi.un.org/public/v1/preview/C/{freq}/HS?reporterCode={rep}&flowCode={flow}&cmdCode=080280&period={per}"
        for attempt in range(6):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "academic-research"}), timeout=60) as r:
                    j = json.loads(r.read()); status = 200; break
            except urllib.error.HTTPError as e:
                status = e.code; j = None
                if e.code == 429: time.sleep(8 + 4 * attempt); continue
                break
            except Exception as e:
                status = -1; j = None; time.sleep(5)
        n = len(j["data"]) if j and "data" in j else 0
        with open(OUT, "a", encoding="utf-8") as f:
            for d in (j or {}).get("data", []): f.write(json.dumps(d) + "\n")
        with open(MAN, "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(reporter=rep, flow=flow, period=per, status=status, rows=n, freq=freq, fetched_utc=dt.datetime.now(dt.UTC).isoformat())) + "\n")
        print(rep, flow, freq, per, status, n, flush=True); time.sleep(4)
print("done")
