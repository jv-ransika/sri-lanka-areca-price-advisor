"""UN Comtrade public preview: ANNUAL cinnamon exports. HS 090611 (Ceylon cinnamon, neither crushed nor ground) vs 090619 (other, i.e. cassia etc.)
reporters: Sri Lanka 144, Indonesia 360, Vietnam 704, China 156. One period per request, ~4 s apart. Monthly not attempted (preview limits).
"""
import json, time, datetime as dt, urllib.request, urllib.error
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "data" / "raw" / "external" / "comtrade_cinnamon_raw.jsonl"
done = set()
if OUT.exists():
    for l in open(OUT): r = json.loads(l); done.add((r["reporterCode"], r["cmdCode"], r["period"]))
log = ROOT / "data" / "raw" / "external" / "comtrade_cinnamon_manifest.jsonl"
for rep in (144, 360, 704, 156):
    for cmd in ("090611", "090619"):
        for y in range(2012, 2026):
            url = f"https://comtradeapi.un.org/public/v1/preview/C/A/HS?reporterCode={rep}&flowCode=X&cmdCode={cmd}&period={y}"
            st, j = None, None
            for a in range(6):
                try:
                    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "academic-research"}), timeout=60) as r: j = json.loads(r.read()); st = 200; break
                except urllib.error.HTTPError as e:
                    st = e.code
                    if e.code == 429: time.sleep(8 + 4 * a); continue
                    break
                except Exception: time.sleep(5)
            rows = (j or {}).get("data", [])
            with open(OUT, "a", encoding="utf-8") as f:
                for d in rows: f.write(json.dumps(d) + "\n")
            with open(log, "a", encoding="utf-8") as f: f.write(json.dumps(dict(reporter=rep, cmd=cmd, period=y, status=st, rows=len(rows), t=dt.datetime.now(dt.UTC).isoformat())) + "\n")
            print(rep, cmd, y, st, len(rows), flush=True); time.sleep(4)
print("done")
