# 🌴 Areca Price Advisor: Sri Lanka

A machine learning app that gives Sri Lankan areca nut growers a **4-week outlook for the dried areca (Karunka) farm-gate price**, with a calibrated 80% price range. It also compares **selling fresh now** with **drying and selling in about 4 weeks**.

- **Live app:** https://areca-price-advisor.streamlit.app/
- **Dataset (Hugging Face):** https://huggingface.co/datasets/jv-ransika/sri-lanka-areca-prices
- **Course:** CM3720 Machine Learning, continuous assessment

## Problem
Areca nut is an important smallholder cash crop in Sri Lanka. 96–99.9% of exports go to India, and the dried price moved between about 200 and 1,384 Rs/kg in 2016–2026. Growers must decide whether to sell fresh nuts now or dry them for 3–4 weeks, usually without price information. This project turns 10 years of public weekly prices into a forecast and decision tool.

## Data
I collected and published a new dataset (see the dataset card on Hugging Face):
- **Department of Export Agriculture, Sri Lanka:** weekly district farm-gate prices of dried and fresh areca nut, 2016-01 to 2026-11 (539 weekly reports, 14 districts, 7,408 dried-price observations), scraped from https://exagri.info/mkt/
- **AGMARKNET (India):** 383,616 market-day areca prices, aggregated weekly
- **UN Comtrade:** India's areca imports (monthly) and Sri Lanka's areca exports (annual)
- **Central Bank of Sri Lanka / ECB:** USD/LKR and USD/INR exchange rates
- **Open-Meteo:** weather in Sri Lankan and Indian growing areas
- **India DGFT import-policy events**

## Model
| Item | Choice |
|---|---|
| Target | national dried price **4 weeks after** the latest report, modelled as the 4-week **log-price change** |
| Features | 45, all known before the forecast week: Sri Lankan price lags, changes and volatility, fresh/dried ratio, Indian market prices and exchange rates, weather (30/90-day), season, policy flags |
| Final model | **Voting ensemble** of tuned Extra Trees, Random Forest, CatBoost and LightGBM, shrunk 50% toward "no change" |
| Tuning | randomized search (20 settings × 5-fold time-series CV with a gap) on 2016–2021 only |
| Baselines | linear regression (course baseline), "same price" (naive), Ridge, ARIMA, ETS, Theta and 16 more models tested |
| Uncertainty | calibrated 80% range from past forecast errors |

## Results (unseen test period 2022-01 to 2026-11, walk-forward, 242 weeks)
| Model | MAE (Rs/kg) | RMSE | MAPE | R² | Rise/fall accuracy | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|
| **Final ensemble** | **70.1** | **102.5** | **8.5%** | **0.685** | **66.5%** | **0.70** | **0.68** |
| Same price (naive) | 75.4 | 109.4 | 9.1% | 0.641 | 48.3% | 0 | 0.50 |
| Linear regression | 89.6 | 122.9 | 10.8% | 0.547 | 53.3% | 0.51 | 0.60 |

- 7% lower MAE than the naive forecast (block-bootstrap 95% CI of the gain: +0.4 to +9.9 Rs/kg) and 22% lower than linear regression.
- The 80% range contained the real price in 84.7% of test weeks.
- A supporting last-12-months holdout and a no-price-level ablation are in [`reports/evaluation_notes.md`](reports/evaluation_notes.md).

## Repository layout
```
app.py                      Streamlit application
models/                     saved final ensemble + metadata (features, blend weight, interval, metrics)
data/app/                   small tables used by the app
data/merged/                model-ready weekly feature table
scripts/                    full pipeline: download -> parse -> clean -> features -> experiments -> tuning -> evaluation
reports/                    results, figures, data dictionary, evaluation notes
hf_dataset/                 dataset card + licence for the Hugging Face dataset
```

Main pipeline scripts:
`10_download_exagri.py`, `11_download_mandi_areca.py`, `12_download_comtrade.py`, `13_download_weather.py`, `20_parse_exagri.py`, `22_build_india_fx.py`, `23_build_weather_features.py`, `30_build_areca_dataset.py`, `36_horizon_sweep.py`, `37_h4_model_zoo.py`, `38_tune_final.py`, `40_final_evaluation.py`, `51_build_app_data.py`.

## Run the app locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Reproduce the pipeline
```bash
pip install -r requirements-pipeline.txt
python scripts/10_download_exagri.py        # ~10-40 min, polite 1 request/second
python scripts/11_download_mandi_areca.py
python scripts/12_download_comtrade.py
python scripts/13_download_weather.py
python scripts/20_parse_exagri.py
python scripts/22_build_india_fx.py
python scripts/23_build_weather_features.py
python scripts/24_build_trade.py
python scripts/30_build_areca_dataset.py
python scripts/38_tune_final.py             # tuning + holdout + saves models/
python scripts/40_final_evaluation.py
APP_NEXT=1 python scripts/30_build_areca_dataset.py && python scripts/51_build_app_data.py
```

## Limitations and future work
- Prices are weekly district averages published by an agency, not individual transactions. Sudden shocks (policy, enforcement, crises) cannot be forecast.
- The compiled Indian market data ends in April 2026. A live AGMARKNET feed and arrival (supply) volumes are the most valuable next additions.
- The drying yield (about 0.48 kg per 100 nuts) is indicative and can be changed in the app.
- The model is retrained from new weekly reports by re-running the pipeline.

## Sources and licences
Department of Export Agriculture Sri Lanka (government publication, attributed), AGMARKNET (GODL-India), UN Comtrade, Central Bank of Sri Lanka, European Central Bank, Open-Meteo (CC BY 4.0). Libraries: scikit-learn, CatBoost, LightGBM, pandas, Streamlit, statsmodels.
