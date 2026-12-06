"""Discover and download every Department of Export Agriculture weekly farm-gate price report (exagri.info/mkt).
Raw HTML is saved unchanged under data/raw/areca/exagri_reports/<year>/. Resumable. 1 request/second.
Outputs: data/raw/areca/exagri_manifest.csv (url, year, local_path, status, bytes, fetched_utc)
"""
import csv, re, time, datetime as dt
from pathlib import Path
from urllib.parse import urljoin, quote
import urllib.request, urllib.error
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "areca" / "exagri_reports"; OUT.mkdir(parents=True, exist_ok=True)
BASE = "https://exagri.info/mkt/"
UA = "Mozilla/5.0 (compatible; academic-research-bot; polite 1 req/s)"
def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read(), r.status
def sleep(): time.sleep(1.0)
urls = {}
body, _ = get(BASE); (OUT / "_index.html").write_bytes(body); sleep()
for h in re.findall(rb'href="([^"]+\.html?)"', body, re.I):
    u = urljoin(BASE, h.decode("latin-1")); urls[u] = "index"
for y in range(2014, 2027):
    d = f"{BASE}{y}/"
    try:
        b, _ = get(d); sleep()
    except Exception as e:
        print("dir", y, "ERR", e); continue
    (OUT / f"_dir_{y}.html").write_bytes(b)
    n0 = len(urls)
    for h in re.findall(rb'href="([^"?]+\.html?)"', b, re.I):
        u = urljoin(d, h.decode("latin-1"))
        if "/mkt/" in u and re.search(r"/mkt/\d{4}/", u): urls.setdefault(u, "dir")
    print("dir", y, "links added", len(urls) - n0, flush=True)
urls = {u: s for u, s in urls.items() if re.search(r"/mkt/(20\d\d)/[^/]+\.html?$", u)}
print("total candidate report URLs", len(urls), flush=True)
man = OUT.parent / "exagri_manifest.csv"
done = {}
if man.exists():
    for r in csv.DictReader(open(man, encoding="utf-8")): done[r["url"]] = r
rows = list(done.values())
for i, u in enumerate(sorted(urls)):
    if u in done and done[u]["status"] == "200": continue
    year = re.search(r"/mkt/(\d{4})/", u).group(1)
    p = OUT / year / re.sub(r"[^A-Za-z0-9._-]", "_", u.split("/")[-1]); p.parent.mkdir(exist_ok=True)
    try:
        b, st = get(quote(u, safe=":/%"))
        p.write_bytes(b); rec = dict(url=u, year=year, local_path=str(p.relative_to(ROOT)), status=str(st), bytes=len(b))
    except urllib.error.HTTPError as e:
        rec = dict(url=u, year=year, local_path="", status=str(e.code), bytes=0)
    except Exception as e:
        rec = dict(url=u, year=year, local_path="", status="ERR:" + type(e).__name__, bytes=0)
    rec["fetched_utc"] = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = [r for r in rows if r["url"] != u] + [rec]
    if i % 25 == 0:
        print(i, len(urls), rec["status"], flush=True)
        with open(man, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rec)); w.writeheader(); w.writerows(rows)
    sleep()
with open(man, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["url", "year", "local_path", "status", "bytes", "fetched_utc"]); w.writeheader(); w.writerows(rows)
print("done", len(rows), sum(r["status"] == "200" for r in rows))
