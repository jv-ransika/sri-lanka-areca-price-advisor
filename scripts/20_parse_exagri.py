"""Parse all downloaded Department of Export Agriculture weekly reports (HTML) into tidy long tables.
Inputs : data/raw/areca/exagri_reports/<year>/*.html  (+ exagri_manifest.csv)
Outputs: data/cleaned/exagri_long_all_products.csv  (every table: date, district, product, stat, value, unit_in_header, source_url, file)
         data/cleaned/exagri_areca_wide.csv        (dried/fresh avg+max per district-week)
         data/cleaned/exagri_cinnamon_long.csv
         data/cleaned/exagri_parse_log.csv         (per-file: date found, n tables, areca header, n rows ...)
Nothing is imputed: '-' / blanks / 0 -> NaN with raw string kept in `raw_value`.
"""
import re, html, glob
from pathlib import Path
import pandas as pd, numpy as np
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "areca" / "exagri_reports"; CLN = ROOT / "data" / "cleaned"; CLN.mkdir(parents=True, exist_ok=True)
man = pd.read_csv(ROOT / "data" / "raw" / "areca" / "exagri_manifest.csv")
url_by_path = {Path(p).as_posix(): u for p, u in zip(man.local_path.fillna(""), man.url)}
clean = lambda s: html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", s))).strip()
def rows_of(tb): return [[clean(c) for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", r, re.S | re.I)] for r in re.findall(r"<tr[^>]*>(.*?)</tr>", tb, re.S | re.I)]
def num(s):
    s = s.replace(",", "").strip()
    try: return float(s)
    except ValueError: return np.nan
HDR = re.compile(r"^(?P<prod>.+?)\s*\((?P<stat>Highest Price|Average Price)\)\s*$", re.I)
DISTRICT_FIX = {"Nuwara_eliya": "Nuwara Eliya", "Nuwaraeliya": "Nuwara Eliya", "Nuwara-eliya": "Nuwara Eliya", "Monaragala": "Monaragala", "Moneragala": "Monaragala",
                "Kalutara ": "Kalutara", "Hambantota": "Hambantota", "Mathale": "Matale", "Kurunagala": "Kurunegala"}
long, log = [], []
for f in sorted(glob.glob(str(RAW / "20*" / "*.htm*"))):
    fp = Path(f); rel = fp.relative_to(ROOT).as_posix(); t = fp.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"Date of collection\s*:?\s*(\d{1,2})[.\-/](\d{1,2})[.\-/](\d{4})", re.sub(r"<[^>]+>", " ", t))
    page_date = pd.Timestamp(int(m[3]), int(m[2]), int(m[1])) if m else pd.NaT
    fy = int(fp.parent.name); fm = re.match(r"^(\d{1,2})\.(\d{2})\.(\d{4})\.html?$", fp.name)
    fname_date = pd.Timestamp(int(fm[3]), int(fm[2]), int(fm[1])) if fm else pd.NaT
    # date resolution (documented): page 'Date of collection' if its year equals the folder year; else filename date if its year equals the folder year; else page date
    if pd.notna(page_date) and page_date.year == fy: date, dsrc = page_date, "page"
    elif pd.notna(fname_date) and fname_date.year == fy: date, dsrc = fname_date, "filename"
    else: date, dsrc = page_date, "page_unverified"
    n_tables = 0; areca_hdr = ""; n_rows = 0
    for tb in re.findall(r"<table.*?</table>", t, re.S | re.I):
        R = rows_of(tb)
        if not R or not R[0] or R[0][0].lower() != "district": continue
        n_tables += 1; hdr = R[0]
        if any(re.search(r"karunka|dried", h, re.I) for h in hdr): areca_hdr = " | ".join(hdr[1:])
        for r in R[1:]:
            if len(r) < 2 or not r[0] or r[0].lower() in ("district", "average", "total"): continue
            for h, v in zip(hdr[1:], r[1:]):
                mm = HDR.match(h)
                prod, stat = (mm["prod"], mm["stat"].split()[0].lower()) if mm else (h, "value")
                long.append((date, DISTRICT_FIX.get(r[0], r[0]), prod, stat, num(v), v, rel, url_by_path.get(rel, "")))
                n_rows += 1
    log.append(dict(file=rel, date=date, date_source=dsrc, page_date=page_date, filename_date=fname_date, n_tables=n_tables, areca_header=areca_hdr, n_long_rows=n_rows, date_from_page=bool(m)))
L = pd.DataFrame(long, columns=["date", "district", "product", "stat", "value", "raw_value", "file", "source_url"])
L.loc[L["value"] <= 0, "value"] = np.nan
L.to_csv(CLN / "exagri_long_all_products.csv", index=False)
pd.DataFrame(log).to_csv(CLN / "exagri_parse_log.csv", index=False)
a = L[L["product"].str.contains(r"Karunka|Fresh-\(100|Dried", case=False, regex=True)].copy()
a["crop"] = np.where(a["product"].str.contains("Dried|Karunka", case=False), "dried", "fresh")
a["unit_in_header"] = a["product"]
w = a.pivot_table(index=["date", "district", "file", "source_url"], columns=["crop", "stat"], values="value", aggfunc="first")
w.columns = [f"{c}_{s}" for c, s in w.columns]; w = w.reset_index()
w.to_csv(CLN / "exagri_areca_wide.csv", index=False)
a[["unit_in_header"]].drop_duplicates().to_csv(CLN / "exagri_areca_header_variants.csv", index=False)
L[L["product"].str.contains(r"Alba|C-5|C-4|M-5|M-4|H-1|H-2|H-FAQ|Heen|Gorosu|Bark Oil|Leaf Oil|Cinnamon", case=False, regex=True)].to_csv(CLN / "exagri_cinnamon_long.csv", index=False)
print("files", len(log), "long rows", len(L), "areca wide rows", len(w))
