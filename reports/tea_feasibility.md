# Tea green leaf — feasibility (re-used from the completed tea study)

Full detail: `../tea-green-leaf-intelligence/reports/` (FINAL_DECISION_REPORT, ML_FEASIBILITY_REPORT, DATA_QUALITY_REPORT, DATA_SOURCE_INVENTORY). Copies of the key files are in `data/raw/tea/from_prior_study/`. This session did **not** re-download tea data; only FAOSTAT's tea-leaf series was re-confirmed through the FAO bulk file used for areca/cinnamon (`data/cleaned/faostat_monthly_producer_price_lkr_kg.csv`: 109 months, 2016-01 → 2025-01).

## Actual data obtained (verified, from the prior study)
| Item | Count / coverage |
|---|---|
| National monthly green-leaf price (FAOSTAT, observed, flag A) | **109 months, Jan 2016 – Jan 2025**, contiguous |
| Regional monthly (Ministry 2018, Table 1.21, source Tea Board) | 60 rows (5 regions × 12 months), **2018 only** |
| Annual national price (TSHDA) | 23 rows 1994–2016 (+2017) |
| Factory level | 2 company aggregates (TSFL FY24/25, FY25/26); no factory-month data |
| Tea Board monthly PDFs | blocked by bot challenge; not circumvented |

## Findings
- The target is the Tea Board smallholder price (FAO annual = TSHDA annual to ±0.02 Rs/kg for 2000–2009).
- It tracks the **previous month's Colombo auction level almost mechanically** (R² of log level 0.983 at 1-month lag; change correlation 0.78).
- Walk-forward over 55 months: a **2-input log-linear rule** (log auction t−1, log price t−1) MAE 4.58 LKR/kg (MAPE 2.6%); persistence 6.32; best ML (XGBoost) 5.56. **ML adds nothing over the rule.**
- Regional or factory-level prediction: **not supported** (2018-only regional table, no factory records).
- The official reasonable-price formula is not accessible in authoritative text; the 68% supplier share / 4.6 leaf-to-tea ratio exist only on a third-party calculator and are unverified.
- Price labels were **not** manufactured from auction prices; all targets are observed or extracted values.

## Score and decision (see `final_recommendation.md` for the scoring table)
**NO-GO as the main assignment project**; CONDITIONAL GO only as a transparent benchmark/scenario tool (not as an ML-forecasting product).
