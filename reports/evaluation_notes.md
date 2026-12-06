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
