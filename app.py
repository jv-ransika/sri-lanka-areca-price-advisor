"""Areca Price Advisor (Sri Lanka) - Streamlit app.

4-week-ahead forecast of the dried areca nut (Karunka) farm-gate price with a calibrated 80% range,
a 'sell fresh now vs dry and sell later' comparison, an offer check, seasonality, and a backtest view.
Model: voting ensemble (tuned ExtraTrees, RandomForest, CatBoost, LightGBM) predicting the 4-week log-price change,
shrunk 50% toward 'no change'. See README.md and reports/evaluation_notes.md.
"""
import json
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
APP = ROOT / "data" / "app"
DATASET_URL = "https://huggingface.co/datasets/jv-ransika/sri-lanka-areca-prices"

st.set_page_config(page_title="Areca Price Advisor - Sri Lanka", page_icon="🌴", layout="wide")


@st.cache_resource
def load_model():
    meta = json.loads((ROOT / "models" / "areca_h4_meta.json").read_text())
    return joblib.load(ROOT / "models" / "areca_h4_model.joblib"), meta


@st.cache_data
def load_data():
    feats = pd.read_csv(APP / "areca_features_with_next.csv", parse_dates=["date"])
    dist = pd.read_csv(APP / "districts.csv", parse_dates=["last_report"])
    nat = pd.read_csv(APP / "national_history.csv", parse_dates=["date"])
    dh = pd.read_csv(APP / "district_history.csv", parse_dates=["date"])
    season = pd.read_csv(APP / "seasonality.csv")
    bt = pd.read_csv(APP / "backtest_2022_2026.csv", parse_dates=["date"])
    return feats, dist, nat, dh, season, bt


models, meta = load_model()
feats, dist, nat, dh, season, bt = load_data()
W, Q = meta["w"], meta["interval_80_log_halfwidth"]
FINAL_COL = [c for c in bt.columns if c.startswith("FINAL")][0]


def predict_change(row: pd.Series) -> float:
    """Model output: expected 4-week log change of the price (already shrunk toward no change)."""
    x = row[meta["features"]].astype(float).values.reshape(1, -1)
    return float(W * np.mean([m.predict(x)[0] for m in models.values()]))


def rs(v: float) -> str:
    return f"Rs {v:,.0f}"


# ---------------------------------------------------------------- header
st.title("🌴 Areca Price Advisor - Sri Lanka")
st.caption("Dried areca nut (Karunka) price outlook for growers: 4 weeks ahead, with an honest price range. "
           "Built from Department of Export Agriculture weekly farm-gate prices (2016-2026).")

mode = st.sidebar.radio("Mode", ["Price outlook (latest)", "Check a past week (backtest)"])
st.sidebar.markdown("---")

if mode == "Price outlook (latest)":
    origin = feats.iloc[-1]                                   # next report week; all inputs known before it
    last_report = feats.date.iloc[-2]
    district = st.sidebar.selectbox("Your district", dist.district.tolist(), index=int(np.argmax(dist.district.eq("Kurunegala"))))
    d = dist.set_index("district").loc[district]
    st.sidebar.markdown("**Your prices**")
    local_price = st.sidebar.number_input("Dried price in your area today (Rs/kg)", min_value=50.0, max_value=3000.0,
                                          value=float(d.last_dried_lkr_kg), step=5.0,
                                          help=f"Default = latest official price for {district} ({d.last_report:%d %b %Y}).")
    default_fresh = float(d.last_fresh_lkr_100) if pd.notna(d.last_fresh_lkr_100) else float(d.fresh_median_6m) if pd.notna(d.fresh_median_6m) else 600.0
    fresh_offer = st.sidebar.number_input("Fresh price offered to you (Rs per 100 nuts)", min_value=0.0, max_value=5000.0, value=default_fresh, step=10.0)
    n_nuts = st.sidebar.number_input("Number of fresh nuts you have", min_value=100, max_value=1_000_000, value=5000, step=500)
    with st.sidebar.expander("Drying assumptions"):
        recovery = st.number_input("Dried Karunka per 100 fresh nuts (kg)", 0.1, 1.5, 0.48, 0.01,
                                   help="Indicative: about 4.8 g dried per 20 g fresh nut; varies by nut size and drying.")
        dry_cost = st.number_input("Drying + handling cost (Rs per kg dried)", 0.0, 500.0, 0.0, 5.0)
    offer_dried = st.sidebar.number_input("Optional: dried price a buyer offers you (Rs/kg)", min_value=0.0, max_value=3000.0, value=0.0, step=5.0)

    c = predict_change(origin)
    fc = local_price * np.exp(c); lo, hi = fc * np.exp(-Q), fc * np.exp(Q)
    target_date = last_report + pd.Timedelta(days=28)

    st.subheader(f"Outlook for {district}: dried price around {target_date:%d %b %Y}")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Today (your input)", rs(local_price))
    k2.metric("Expected in ~4 weeks", rs(fc), f"{(np.exp(c) - 1) * 100:+.1f}%")
    k3.metric("Likely low (80% range)", rs(lo))
    k4.metric("Likely high (80% range)", rs(hi))
    trend = "a small rise" if c > 0.01 else "a small fall" if c < -0.01 else "little change"
    st.info(f"The model expects **{trend}** over the next 4 weeks. In past testing, the real price fell inside the "
            f"shown range about **8 times out of 10** (84.7% on 2022-2026). Treat this as decision support, not a guarantee.")

    # chart: national history + district history + forecast with range
    hist_n = nat[nat.date >= nat.date.max() - pd.Timedelta(days=548)].assign(series="National average")
    hist_d = dh[(dh.district == district) & (dh.date >= dh.date.max() - pd.Timedelta(days=548))][["date", "dried_average"]].rename(columns={"dried_average": "national_dried_lkr_kg"}).assign(series=f"{district}")
    hist = pd.concat([hist_n, hist_d]).rename(columns={"national_dried_lkr_kg": "price"})
    fdf = pd.DataFrame({"date": [last_report, target_date], "price": [local_price, fc], "series": ["Forecast", "Forecast"]})
    band = pd.DataFrame({"date": [target_date], "lo": [lo], "hi": [hi]})
    base = alt.Chart(hist).mark_line().encode(x=alt.X("date:T", title=None), y=alt.Y("price:Q", title="Rs per kg", scale=alt.Scale(zero=False)),
                                              color=alt.Color("series:N", scale=alt.Scale(domain=["National average", district, "Forecast"], range=["#9aa3ad", "#257de0", "#d94f4f"]), title=None),
                                              tooltip=["date:T", "series:N", alt.Tooltip("price:Q", format=",.0f")])
    fl = alt.Chart(fdf).mark_line(strokeDash=[6, 4], point=True).encode(x="date:T", y="price:Q", color=alt.Color("series:N"), tooltip=["date:T", alt.Tooltip("price:Q", format=",.0f")])
    rb = alt.Chart(band).mark_errorbar(thickness=3, color="#d94f4f").encode(x="date:T", y=alt.Y("lo:Q", title="Rs per kg"), y2="hi:Q")
    st.altair_chart((base + fl + rb).properties(height=330), width="stretch")

    # fresh vs dry
    st.subheader("Sell fresh now, or dry and sell later?")
    kg_dried = n_nuts / 100 * recovery
    fresh_income = n_nuts / 100 * fresh_offer
    dry_mid, dry_lo, dry_hi = [(kg_dried * p - kg_dried * dry_cost) for p in (fc, lo, hi)]
    a, b, cc = st.columns(3)
    a.metric("Sell fresh today", rs(fresh_income), help=f"{n_nuts:,} nuts x Rs {fresh_offer:,.0f} per 100")
    b.metric("Dry, sell in ~4 weeks (expected)", rs(dry_mid), f"{dry_mid - fresh_income:+,.0f} vs fresh", help=f"{kg_dried:,.1f} kg dried x forecast price - drying cost")
    cc.metric("Dry: likely range", f"{rs(dry_lo)} - {rs(dry_hi)}")
    if dry_lo > fresh_income:
        st.success("Drying looks better even in the low case of the range.")
    elif dry_hi < fresh_income:
        st.warning("Selling fresh looks better even in the high case of the range.")
    else:
        st.info("It depends on how the price moves: the fresh offer lies inside the range of drying outcomes.")
    st.caption("Drying yield and costs are your own assumptions (see sidebar). Drying takes about 3-4 weeks; the forecast covers that period.")

    if offer_dried > 0:
        st.subheader("Is the dried price offer fair?")
        diff_today = (offer_dried / local_price - 1) * 100
        st.write(f"The offer of **{rs(offer_dried)}/kg** is **{diff_today:+.1f}%** compared with today's local price "
                 f"({rs(local_price)}). The expected price in ~4 weeks is {rs(fc)} (likely {rs(lo)} - {rs(hi)}).")
        if offer_dried >= hi:
            st.success("The offer is above the likely 4-week range: selling now looks attractive.")
        elif offer_dried <= lo:
            st.warning("The offer is below the likely 4-week range: consider waiting or finding another buyer.")
        else:
            st.info("The offer is within the likely 4-week range.")

    st.subheader("Typical seasonal pattern")
    sdf = season.assign(month_name=pd.to_datetime(season.month, format="%m").dt.strftime("%b"))
    st.altair_chart(alt.Chart(sdf).mark_bar(color="#257de0").encode(x=alt.X("month_name:N", sort=list(sdf.month_name), title=None),
                    y=alt.Y("seasonal_index:Q", title="Price index (100 = normal)", scale=alt.Scale(domain=[85, 112])),
                    tooltip=["month_name", "seasonal_index"]).properties(height=240), width="stretch")
    st.caption("Long-term trend removed. On average prices are lowest around Feb-Apr and highest around Aug-Nov (2016-2026). Past pattern, not a promise.")
    missing = [f for f in meta["features"] if pd.isna(origin[f])]
    if missing:
        st.caption(f"Note: {len(missing)} Indian-market inputs are not available after April 2026 in the compiled data; the model handles them as missing. "
                   f"Latest Sri Lankan report used: {last_report:%d %b %Y}.")

else:
    st.subheader("How did the model do in the past? (unseen test period 2022-2026)")
    dates = bt.date.dt.date.tolist()
    pick = st.sidebar.select_slider("Forecast made in week of", options=dates, value=dates[len(dates) // 2])
    r = bt[bt.date.dt.date == pick].iloc[0]
    f, act, naive = r[FINAL_COL], r.actual, r["Persistence (same price)"]
    lo, hi = f * np.exp(-Q), f * np.exp(Q)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Last known price then", rs(naive))
    k2.metric("Model forecast (4 wk)", rs(f))
    k3.metric("Actual 4 weeks later", rs(act), f"{(act / f - 1) * 100:+.1f}% vs forecast")
    k4.metric("Inside 80% range?", "Yes" if lo <= act <= hi else "No", f"{rs(lo)} - {rs(hi)}")
    show = bt.rename(columns={FINAL_COL: "Model forecast", "Persistence (same price)": "Same price (naive)", "actual": "Actual"})
    long = show.melt(id_vars="date", value_vars=["Actual", "Model forecast", "Same price (naive)"], var_name="series", value_name="price")
    ch = alt.Chart(long).mark_line().encode(x=alt.X("date:T", title="forecast made in week"), y=alt.Y("price:Q", title="Rs per kg", scale=alt.Scale(zero=False)),
                                            color=alt.Color("series:N", scale=alt.Scale(range=["#222222", "#257de0", "#9aa3ad"]), title=None),
                                            tooltip=["date:T", "series:N", alt.Tooltip("price:Q", format=",.0f")])
    rule = alt.Chart(pd.DataFrame({"date": [pd.Timestamp(pick)]})).mark_rule(color="#d94f4f").encode(x="date:T")
    st.altair_chart((ch + rule).properties(height=360), width="stretch")
    tab = pd.DataFrame(meta["holdout"]["table"])[["model", "MAE", "RMSE", "MAPE_pct", "R2", "vs_same_price_pct", "vs_linreg_pct"]]
    st.dataframe(tab.rename(columns={"MAPE_pct": "MAPE %", "vs_same_price_pct": "better than same price %", "vs_linreg_pct": "better than linear regression %"}), hide_index=True, width="stretch")

with st.expander("About the model and data"):
    st.markdown(f"""
- **Target:** national average dried areca price about 4 weeks after the latest weekly report; your local price is scaled by the same predicted % change.
- **Model:** voting ensemble of 4 tuned tree models (Extra Trees, Random Forest, CatBoost, LightGBM) predicting the 4-week log-price change,
  shrunk 50% toward "no change" (weight chosen on 2016-2021 only). 45 inputs: recent Sri Lankan price changes and volatility, fresh/dried ratio,
  Indian market prices and exchange rates, weather in growing areas, season and India import-policy dates. All inputs are known before the forecast week.
- **Test (2022-2026, unseen, walk-forward):** MAE 70.1 Rs/kg (8.5%) vs 75.4 for "same price" and 89.6 for linear regression;
  rise/fall accuracy 66.5%; 80% range covered 84.7% of real prices.
- **Data:** Department of Export Agriculture weekly farm-gate prices (14 districts, 2016-2026); AGMARKNET (India); CBSL/ECB exchange rates; Open-Meteo weather.
  Dataset: [{DATASET_URL}]({DATASET_URL})
- **Limits:** weekly agency averages, not transaction prices; sudden shocks cannot be predicted; drying yield is an assumption you can change.
- Model trained until {meta['trained_until']}.
""")
