"""Weekly trailing weather features from Open-Meteo daily files. For a report in week starting Monday W, all windows END on Sunday W-1 (no same-week data).
Windows 7,14,30,60,90 days: rain sum, mean temp, mean max/min temp, mean RH, sunshine hours sum, mean soil moisture, ET0 sum.
Groups: lk_areca (Kegalle, Kurunegala, Kalutara, Ratnapura, Kandy, Matale, Gampaha), lk_cinnamon (Matara, Galle, Kalutara, Matale), in_karnataka, in_kerala, in_assam. Output data/cleaned/weather_weekly_features.csv
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; WX = ROOT / "data" / "raw" / "external" / "weather"; CLN = ROOT / "data" / "cleaned"
GROUPS = {"lk_areca": ["lk_kegalle", "lk_kurunegala", "lk_kalutara", "lk_ratnapura", "lk_kandy", "lk_matale", "lk_gampaha"],
          "lk_cinnamon": ["lk_matara", "lk_galle", "lk_kalutara", "lk_matale"],
          "in_karnataka": ["in_shivamogga_ka", "in_dakshina_kannada_ka", "in_chitradurga_ka"], "in_kerala": ["in_kasaragod_kl"], "in_assam": ["in_darrang_as"]}
def load(k):
    p = WX / f"{k}.json"
    if not p.exists(): return None
    j = json.loads(p.read_text())["daily"]; d = pd.DataFrame(j); d["date"] = pd.to_datetime(d.pop("time")); return d.set_index("date")
weeks = pd.date_range("2015-04-06", "2026-11-30", freq="W-MON")
out = []
for g, locs in GROUPS.items():
    ds = [x for x in (load(k) for k in locs) if x is not None]
    if not ds: continue
    d = sum(ds) / len(ds)                                 # daily mean across locations (spatial average of grid points)
    d["sunshine_h"] = d["sunshine_duration"] / 3600
    for w in (7, 14, 30, 60, 90):
        r = pd.DataFrame(index=d.index)
        r[f"rain_sum_{w}d"] = d["precipitation_sum"].rolling(w, min_periods=w).sum()
        r[f"temp_mean_{w}d"] = d["temperature_2m_mean"].rolling(w, min_periods=w).mean()
        r[f"tmax_mean_{w}d"] = d["temperature_2m_max"].rolling(w, min_periods=w).mean()
        r[f"tmin_mean_{w}d"] = d["temperature_2m_min"].rolling(w, min_periods=w).mean()
        r[f"rh_mean_{w}d"] = d["relative_humidity_2m_mean"].rolling(w, min_periods=w).mean()
        r[f"sun_sum_{w}d"] = d["sunshine_h"].rolling(w, min_periods=w).sum()
        r[f"soil_mean_{w}d"] = d["soil_moisture_0_to_7cm_mean"].rolling(w, min_periods=w).mean()
        r[f"et0_sum_{w}d"] = d["et0_fao_evapotranspiration"].rolling(w, min_periods=w).sum()
        d = d.join(r)
    feat = d[[c for c in d.columns if c.endswith("d") and c.split("_")[-1][:-1].isdigit()]]
    f = feat.reindex(weeks - pd.Timedelta(days=1))        # value at Sunday W-1 = window ending that day
    f.index = weeks; f.columns = [f"{g}_{c}" for c in f.columns]; out.append(f)
res = pd.concat(out, axis=1); res.index.name = "week"; res.reset_index().to_csv(CLN / "weather_weekly_features.csv", index=False)
print(res.shape, res.isna().mean().max().round(3), [g for g in GROUPS if any(c.startswith(g) for c in res.columns)])
