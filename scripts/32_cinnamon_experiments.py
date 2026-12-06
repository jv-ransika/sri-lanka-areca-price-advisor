"""Cinnamon bark grade-level weekly price feasibility (Dept of Export Agriculture reports). National row = report's own 'National' (mean of district averages).
Targets: C-5, C-4, H-1, Alba (weekly national average price, LKR/kg as printed; unit per report header not stated in column name -> verified in report text). Walk-forward, persistence baseline."""
import json, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; CLN = ROOT / "data" / "cleaned"; REP = ROOT / "reports"
L = pd.read_csv(CLN / "exagri_long_all_products.csv", parse_dates=["date"])
c = L[(L["product"].isin(["Alba", "C-5 Sp", "C-5", "C-4", "M-5", "M-4", "H-1", "H-2", "H-Faq", "Heen", "Gorosu"])) & (L.stat == "average")]
nat = c[c.district == "National"].drop_duplicates(["date", "product"]).pivot(index="date", columns="product", values="value")
dist = c[~c.district.isin(["National", "Average Price"])]
R = dict(grades={}, districts=int(dist.district.nunique()))
fx = pd.read_csv(CLN / "fx_weekly.csv", parse_dates=["week"]).set_index("week").usd_lkr
wx = pd.read_csv(CLN / "weather_weekly_features.csv", parse_dates=["week"]).set_index("week")
wxc = [x for x in wx.columns if x.startswith("lk_cinnamon_") and any(x.endswith(s) for s in ("rain_sum_30d", "rain_sum_90d", "temp_mean_30d", "soil_mean_30d", "sun_sum_30d"))]
for g in ["C-5", "C-4", "H-1", "Alba", "Gorosu"]:
    s = nat[g].dropna(); s = s[s > 0]
    R["grades"][g] = dict(n_weeks=int(len(s)), first=str(s.index.min().date()), last=str(s.index.max().date()))
    D = pd.DataFrame({"y": s}); D["week"] = D.index.to_period("W-SUN").start_time
    for k in (1, 2, 3, 4, 8): D[f"lag{k}"] = D.y.shift(k)
    D["chg1"] = np.log(D.lag1 / D.lag2); D["chg4"] = np.log(D.lag1 / D.lag1.shift(4)); D["roll4"] = D.y.shift(1).rolling(4).mean(); D["vol8"] = np.log(D.y).diff().shift(1).rolling(8).std()
    D["fx_prev"] = fx.reindex(D.week - pd.Timedelta(days=7)).values
    D["fx_chg4"] = np.log(D.fx_prev / fx.shift(4).reindex(D.week - pd.Timedelta(days=7)).values)
    for x in wxc: D[x] = wx[x].reindex(D.week).values
    D["post_fx"] = (D.index >= "2022-03-08").astype(int)
    local = ["lag1", "lag2", "lag3", "lag4", "lag8", "chg1", "chg4", "roll4", "vol8"]; ext = local + ["fx_prev", "fx_chg4", "post_fx"] + wxc
    D = D.dropna(subset=["lag1", "lag2", "lag8", "chg4", "vol8"]).reset_index(drop=False)
    yr = np.log(D.y / D.lag1); n0 = 104; res = {}
    mk = {"Ridge": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 20))),
          "ExtraTrees": lambda: make_pipeline(SimpleImputer(strategy="median"), ExtraTreesRegressor(200, min_samples_leaf=3, max_features=0.5, random_state=0, n_jobs=2)),
          "XGBoost": lambda: XGBRegressor(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.6, random_state=0, verbosity=0, n_jobs=2)}
    test = list(range(n0, len(D))); act = D.y[test].values; last = D.lag1[test].values
    res["Persistence"] = dict(MAE=round(float(np.abs(last - act).mean()), 2), MAPE_pct=round(float((np.abs(last - act) / act).mean() * 100), 2))
    for sname, cols in (("local", local), ("local+FX+weather", ext)):
        for mn, f in mk.items():
            out, m = [], None
            for k, i in enumerate(test):
                if m is None or k % 6 == 0: m = f().fit(D.loc[:i - 1, cols].values, yr[:i].values)
                out.append(float(m.predict(D.loc[[i], cols].values)[0]))
            p = last * np.exp(out); res[f"{mn} | {sname}"] = dict(MAE=round(float(np.abs(p - act).mean()), 2), MAPE_pct=round(float((np.abs(p - act) / act).mean() * 100), 2))
    R["grades"][g]["walk_forward"] = res; R["grades"][g]["n_test"] = len(test)
    print(g, {k: v["MAE"] for k, v in res.items()}, flush=True)
(REP / "cinnamon_results.json").write_text(json.dumps(R, indent=1))
