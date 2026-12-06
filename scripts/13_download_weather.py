"""Open-Meteo historical (ERA5-based) daily weather at representative growing locations. Rate-limited, resumable. Raw JSON unchanged.
Coordinates = approximate growing-area points chosen by analyst (NOT district capitals where avoidable); see reports for limits.
"""
import json, time, urllib.parse, urllib.request, urllib.error
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "data" / "raw" / "external" / "weather"; OUT.mkdir(parents=True, exist_ok=True)
LOC = {  # name: (lat, lon, role)
 "lk_kegalle": (7.25, 80.35, "areca"), "lk_kurunegala": (7.45, 80.30, "areca"), "lk_kalutara": (6.60, 80.10, "areca/cinnamon"),
 "lk_ratnapura": (6.68, 80.40, "areca"), "lk_kandy": (7.29, 80.63, "areca"), "lk_matale": (7.47, 80.62, "areca/cinnamon"),
 "lk_gampaha": (7.09, 80.00, "areca"), "lk_matara": (5.95, 80.55, "cinnamon"), "lk_galle": (6.10, 80.30, "cinnamon"),
 "in_shivamogga_ka": (13.93, 75.57, "areca"), "in_dakshina_kannada_ka": (12.91, 75.10, "areca"), "in_chitradurga_ka": (14.23, 76.40, "areca"),
 "in_kasaragod_kl": (12.50, 75.00, "areca"), "in_darrang_as": (26.45, 92.00, "areca")}
VARS = "precipitation_sum,temperature_2m_max,temperature_2m_min,temperature_2m_mean,relative_humidity_2m_mean,sunshine_duration,soil_moisture_0_to_7cm_mean,et0_fao_evapotranspiration"
for k, (la, lo, role) in LOC.items():
    p = OUT / f"{k}.json"
    if p.exists() and p.stat().st_size > 50000: continue
    q = urllib.parse.urlencode(dict(latitude=la, longitude=lo, start_date="2015-01-01", end_date="2026-11-30", daily=VARS, timezone="auto"))
    for a in range(8):
        try:
            with urllib.request.urlopen(f"https://archive-api.open-meteo.com/v1/archive?{q}", timeout=120) as r: p.write_bytes(r.read()); print(k, "ok", flush=True); break
        except urllib.error.HTTPError as e:
            print(k, "HTTP", e.code, flush=True); time.sleep(65 if e.code == 429 else 10)
    time.sleep(25)
(OUT / "locations.json").write_text(json.dumps({k: dict(lat=v[0], lon=v[1], role=v[2]) for k, v in LOC.items()}, indent=1))
print("done")
