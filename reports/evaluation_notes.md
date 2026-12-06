# Evaluation notes: final 4-week dried areca model

Final model: voting ensemble of tuned Extra Trees, Random Forest, CatBoost and LightGBM, which predicts the 4-week log-price change. The forecast is shrunk 50% toward "same price" (blend weight chosen on 2016–2021 only) and converted back to a price with a calibrated 80% range.

## Main test: walk-forward, 2022-01-04 to 2026-11-03 (242 weekly origins)
Tuned on 2016–2021 only (5-fold time-series CV). Retrained every 8 weeks, using past data only.

| Model | MAE | MSE | RMSE | MAPE | R² (price) | R² (4-wk change) | Dir. accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Final ensemble** | **70.12** | **10,496** | **102.45** | **8.54%** | **0.685** | **0.10** | **0.665** | 0.649 | 0.768 | **0.703** | **0.684** |
| Same price (naive) | 75.41 | 11,959 | 109.36 | 9.10% | 0.641 | 0.00 | 0.483 | 0 | 0 | 0 | 0.50 |
| Linear regression | 89.61 | 15,115 | 122.94 | 10.77% | 0.547 | −0.20 | 0.533 | 0.558 | 0.464 | 0.507 | 0.601 |

- Gain over "same price": 7.0% MAE; block-bootstrap 95% CI of the gain is +0.4 to +9.9 LKR/kg, which is above zero, so the gain is significant.
- Gain over linear regression: 21.8% MAE.
- 80% range: 84.7% of actual prices fell inside; half-width about ±15%.
- Training vs test MAE: 40.9 (in-sample) vs 70.1 (walk-forward test). The test figure is the one reported.

## Supporting check: last-12-months holdout, trained once (no retraining)
Train 2016-01-12 to 2025-10-28 (485 origins); test 2025-11-25 to 2026-11-03 (47 origins). Prices in the test year stayed between 752 and 1,014 LKR/kg, and 40% of weeks rose.

| Model | MAE | RMSE | MAPE | R² | Dir. accuracy | F1 | AUC |
|---|---|---|---|---|---|---|---|
| Final ensemble | **41.5** | 53.4 | **4.68%** | 0.454 | **0.617** | 0.18 | 0.51 |
| Same price (naive) | 42.4 | **52.8** | 4.87% | **0.466** | 0.596 | 0 | 0.50 |
| Linear regression | 51.5 | 69.3 | 5.80% | 0.081 | 0.532 | 0.39 | 0.46 |

### Why the last-year error is lower, and why that does not mean a better model
- It is the **same model**: same features, same tuned settings, same blend. Only the training and test period differ.
- The test year was **calm**, so every method had small errors; "same price" also fell from 75.4 to 42.4.
- Errors from different test periods cannot be compared directly. The fair comparison is against the baseline **on the same period**:

| Test | Model MAE ÷ naive MAE | Gain vs naive |
|---|---|---|
| Last 12 months | 41.5 / 42.4 = 0.98 | 2% (a tie) |
| Walk-forward 2022–2026 | 70.1 / 75.4 = 0.93 | 7% (significant) |

- The last-year test has only about 12 independent 4-week windows, so a few weeks can flip the result. The 242-week walk-forward covers several market phases (crisis peak, crash, recovery, calm) and is the main result.
- Interpretation: the model's gains come mostly in **volatile** periods. In calm periods it behaves like a cautious naive forecast, and it still beats linear regression clearly (19% lower MAE).

Files: `final_evaluation.json`, `last_year_holdout.json`, `final_model_holdout.csv`, `figures/final_evaluation.png`, `figures/final_forecast_vs_actual.png`.

## Blend weight: tuned, not fixed
The final forecast is `last price × exp(w × mean tree prediction)`. The weight w was chosen by grid search on the **2016–2021 cross-validation (out-of-fold) predictions only**:

| w | 0.0 (same price) | 0.1 | 0.2 | 0.3 | 0.4 | **0.5** | 0.6 | 0.7 | 0.8 | 0.9 |
|---|---|---|---|---|---|---|---|---|---|---|
| Dev MAE (Rs/kg) | 35.25 | 34.83 | 34.46 | 34.13 | 33.90 | **33.77** | 33.80 | 34.00 | 34.29 | 34.71 |

w = 0.5 minimised the development error. On the unseen 2022–2026 test the blend also helped: MAE 70.1 with w = 0.5, against 71.1 with no blend (w = 1.0).

## Why the forecast appears to lag the actual price
In a backtest chart drawn by "week the forecast was made", the actual price 4 weeks later moves first, and the forecast catches up about 4 weeks after a jump. Reasons:
- The forecast starts from today's price and adds a small predicted change (shrunk 50% toward "no change").
- Large moves (the late-2022 crash, the April 2025 rise) were driven by shocks that leave no trace in the data beforehand, so no model can anticipate them. It reacts once they appear in the reported prices.
- The price behaves close to a random walk: statistical time-series models (ETS, ARIMA, Theta) all converged to "same price". For such series, every honest forecast resembles a lagged copy of the price.
- The model's added value is therefore in **direction** (66.5% rise/fall accuracy against 48% for "same price"), a **7% lower error**, and a **calibrated range** (84.7% coverage), not in predicting shocks.
- Reducing the lag needs leading indicators that were not available: Indian arrivals/volumes, export shipments and live AGMARKNET prices (future work).

## Seasonality (corrected)
An earlier raw month-by-month comparison suggested January was the cheapest month, but that was distorted by the 2016–2026 upward trend. After removing the trend (log price minus a 52-week centred moving average), the seasonal index (100 = normal) is:

| Jan | Feb | Mar | Apr | May | Jun | Jul | Aug | Sep | Oct | Nov | Dec |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 98.7 | 94.8 | **90.7** | 94.9 | 98.9 | 97.5 | 100.4 | 104.1 | 103.7 | **107.4** | 106.7 | 102.7 |

Prices are typically lowest around **February–April** and highest around **August–November**. This is the version shown in the app.

## App inputs: design decision
The app forecasts from the latest official weekly report: the model's 45 inputs come from that data, so growers do not need to enter technical values. The user enters their district, local price, fresh-nut offer, quantity, drying assumptions and an optional buyer offer. The app applies the model's predicted 4-week change to the user's local price, then derives the range, the fresh-vs-dry comparison and the offer check.
