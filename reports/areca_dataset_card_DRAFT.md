# DRAFT dataset card — Sri Lankan weekly farm-gate areca nut prices (district level) with India mandi, FX, weather and policy context

**Status: DRAFT. NOT published. Redistribution rights have not been confirmed (see Licence). Do not upload until you approve and rights are cleared.**

## Description
Weekly farm-gate ("producers' prices") of **dried areca nut (Karunka, Rs./kg)** and **fresh areca nut (Rs. per 100 nuts)** for 14 Sri Lankan districts, 5 Jan 2016 – 25 Nov 2026 (539 report dates), parsed from the Department of Export Agriculture's weekly web reports, plus a leak-safe weekly feature table (527 complete modelling rows) that adds lagged prices, India AGMARKNET mandi indicators (converted to LKR/kg), FX, trailing weather and dated India import-policy flags.

## Files
| File | Rows | Description |
|---|---|---|
| `areca_sl_district_clean.csv` | 7,3xx–7,5xx district-week rows (see audit) | district, date, dried/fresh average and highest price |
| `areca_sl_national_weekly.csv` | 539 | weekly aggregates over districts |
| `areca_weekly_features.csv` | 539 (527 complete on local features) | target `target_dried` + engineered features (265 columns) |
| `india_areca_weekly_indicators.csv` | per region-week | median modal price INR/kg, IQR dispersion, n markets |
| `policy_events_india_areca.csv` | 4 | dated policy events with exemptions |

Exact calculation of every column: `reports/data_dictionary.csv`.

## Sources
1. Dept of Export Agriculture, Economic Research Unit — weekly "Producers' Prices (Farm Gate) of EAC", https://exagri.info/mkt/ (extraction 2026-12-06; 542 of 550 linked report URLs retrieved, 8 dead links).
2. AGMARKNET (Govt of India) via the Hugging Face distribution `sainath017/mandi-india-daily-prices-2001-2026` (GODL-India per card).
3. CBSL USD/LKR via Macro Lab; ECB USD/INR via Frankfurter API.
4. Open-Meteo historical weather (ERA5-based); UN Comtrade+ public preview (trade context, not in the feature table).
5. India DGFT notifications as reported by Deccan Herald, TaxGuru, Taxscan, Global Trade Alert (secondary sources).

## Collection and cleaning methodology
- Crawl: index + yearly directory listings, 1 request/second, honest user agent; robots.txt contains no disallow rules.
- Parse: every table with header "District"; "-" and zeros → missing; raw strings kept in the long table.
- Date resolution: page "Date of collection" unless its year contradicts the folder (10 files) → filename date.
- Derived rows "National"/"Average Price" removed from district tables ("National" equals the mean of district averages and is used as the national target).
- Validity rules: dried 50–1,500 LKR/kg, fresh 10–3,000 LKR/100 nuts, average ≤ highest. No imputation.
- Duplicates: 56 exact duplicate district-date rows (percent-encoded URL duplicates) removed; conflicting duplicates: 0 after date fix.
- Timing rule: features for report week W use only SL reports before W, Indian weeks ≤ W−7, FX of week W−7, weather ending the Sunday before W.

## Limitations
- Prices are agency-collected district averages, not transactions; 14 districts with strongly correlated prices; weekly gaps >10 days occur 18 times.
- Fresh price is missing for most weeks in Galle, Hambantota, Nuwara Eliya and ~48% of Monaragala.
- India mandi grades are not equivalent to Karunka; India prices are INR/quintal converted by the analyst.
- Policy dates come from press/secondary sources; exemptions (EOU/SEZ/Advance Authorisation) mean flags are not universal.
- The drying economics example uses an unverified recovery rate (4.8 g dried per 20 g raw).
- Benchmark: no model beat last-report persistence by a meaningful margin (see `model_benchmark.md`).

## Intended uses
Education/research on commodity price dynamics; benchmarking a quoted price against recent district prices; baseline for price-uncertainty studies.

## Inappropriate uses
Trading or credit decisions on weekly forecasts; claiming predictive accuracy beyond persistence; treating Indian mandi prices as equivalent to Karunka; legal/tax interpretations of DGFT policy.

## Licence status
- Upstream exagri.info pages carry **no licence or reuse statement**; the data are a government publication. Written permission from the Department of Export Agriculture should be obtained before redistribution of the raw prices.
- AGMARKNET: GODL-India (attribution). Open-Meteo: CC BY 4.0 (free API non-commercial). FAOSTAT: CC BY 4.0. ECB rates: free with attribution.
- Until permission is obtained, only the **derived feature table without raw district prices** or code-only release is advisable.

## Citation
Cite each source above and "Sri Lanka Agri Intelligence — areca weekly dataset (draft), compiled 2026-12-06 from exagri.info and public sources".
