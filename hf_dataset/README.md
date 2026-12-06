---
license: other
license_name: mixed-public-sources-attribution-required
license_link: LICENSE.md
language:
- en
pretty_name: Sri Lanka Areca Nut (Karunka) Farm-Gate Prices 2016-2026 with India Market, FX, Trade, Weather and Policy Context
size_categories:
- 10K<n<100K
task_categories:
- tabular-regression
- time-series-forecasting
tags:
- sri-lanka
- agriculture
- areca-nut
- betel-nut
- karunka
- commodity-prices
- farm-gate-prices
- cinnamon
- india
- agmarknet
configs:
- config_name: sl_areca_district_weekly
  data_files: data/sl_areca_district_weekly.csv
  default: true
- config_name: sl_areca_national_weekly
  data_files: data/sl_areca_national_weekly.csv
- config_name: areca_model_features_weekly
  data_files: data/areca_model_features_weekly.csv
- config_name: india_areca_mandi_weekly
  data_files: data/india_areca_mandi_weekly.csv
- config_name: trade_india_areca_imports_monthly
  data_files: data/trade_india_areca_imports_monthly.csv
- config_name: trade_srilanka_areca_exports_annual
  data_files: data/trade_srilanka_areca_exports_annual.csv
- config_name: fx_weekly
  data_files: data/fx_weekly.csv
- config_name: weather_weekly_trailing_windows
  data_files: data/weather_weekly_trailing_windows.csv
- config_name: policy_events_india_areca
  data_files: data/policy_events_india_areca.csv
- config_name: sl_cinnamon_district_weekly
  data_files: data/sl_cinnamon_district_weekly.csv
---

# Sri Lanka Areca Nut (Karunka) Farm-Gate Prices, 2016–2026

Weekly **farm-gate prices of dried areca nut (Karunka) and fresh areca nut** for **14 Sri Lankan districts**, from **5 January 2016 to 25 November 2026** (539 weekly reports), extracted from the Department of Export Agriculture's published weekly producer-price reports. The dataset adds context that influences areca prices: Indian wholesale (mandi) prices, exchange rates, India's areca imports from Sri Lanka, Sri Lanka's areca exports, India's import-policy events, and weather, plus a model-ready weekly feature table.

To our knowledge this is the first public, machine-readable compilation of these weekly district prices.

## Why it matters
Areca nut is a major smallholder cash crop in Sri Lanka, and almost all exports go to India (96–99.9% by weight each year, 2014–2025). The dried price moved between about 196 and 1,384 LKR/kg over the period. Growers usually sell to collectors with little price information, so a structured history supports price benchmarking, seasonal selling decisions and research.

## Files

| Config / file | Rows | Grain | Content |
|---|---:|---|---|
| `sl_areca_district_weekly` (default) | 7,413 | report date × district | dried avg/max LKR per kg, fresh avg/max LKR per 100 nuts, source URL |
| `sl_areca_national_weekly` | 539 | report date | national average (mean of districts), median, cross-district variation, number of reporting districts |
| `areca_model_features_weekly` | 539 | report date | target + 265 leak-safe engineered features (see `areca_model_features_dictionary.csv`) |
| `india_areca_mandi_weekly` | 3,765 | week × region | AGMARKNET areca modal-price indicators (INR/kg) for all India, Karnataka, Kerala, Assam, Goa, Karnataka Chali, Karnataka Rashi |
| `trade_india_areca_imports_monthly` | 140 | month | India's HS 080280 imports: total, from Sri Lanka, other suppliers, unit values (2015-01 to 2026-08) |
| `trade_srilanka_areca_exports_annual` | 48 | year × partner | Sri Lanka's HS 080280 exports by destination (2014–2025; 2018 not reported) |
| `fx_weekly` | 623 | week | USD/LKR, USD/INR, LKR per INR |
| `weather_weekly_trailing_windows` | 608 | week | rainfall, temperature, humidity, sunshine, soil moisture, ET0 over 7/14/30/60/90-day trailing windows for Sri Lankan areca areas, Karnataka and Kerala |
| `policy_events_india_areca` | 4 | event | India's areca import-policy changes with scope, exemptions and evidence level |
| `sl_cinnamon_district_weekly` | 27,491 | report date × district × grade | bonus: cinnamon grade prices (Alba, C-5 Sp, C-5, C-4, M-5, M-4, H-1, H-2, H-FAQ, Heen, Gorosu, leaf oil) from the same reports |

### Main table schema: `sl_areca_district_weekly`

| Column | Type | Unit | Description |
|---|---|---|---|
| `report_date` | date | – | "Date of collection" printed in the weekly report (usually a Tuesday) |
| `week_start` | date | – | Monday of that ISO week |
| `district` | string | – | Sri Lankan district (14) |
| `dried_avg_lkr_per_kg` | float | LKR/kg | average farm-gate price of dried areca (Karunka) |
| `dried_max_lkr_per_kg` | float | LKR/kg | highest reported price |
| `fresh_avg_lkr_per_100_nuts` | float | LKR per 100 nuts | average price of fresh nuts |
| `fresh_max_lkr_per_100_nuts` | float | LKR per 100 nuts | highest reported fresh price |
| `source_url` | string | – | the report the row was extracted from |

Valid observations: dried 7,408; fresh 5,363. Missing values mean "not reported" ("-" in the source); nothing is imputed.

## Sources
1. **Department of Export Agriculture, Sri Lanka**, Economic Research Unit: weekly "Producers' Prices (Farm Gate) of EAC", https://exagri.info/mkt/ (542 of 550 linked report pages retrieved on 2026-12-06; 8 links were dead).
2. **AGMARKNET**, Ministry of Agriculture & Farmers Welfare, Government of India, via the Hugging Face compilation `sainath017/mandi-india-daily-prices-2001-2026` (original data under GODL-India). 383,616 areca rows aggregated to weekly indicators.
3. **UN Comtrade** (HS 080280): India imports (monthly) and Sri Lanka exports (annual).
4. **Central Bank of Sri Lanka** USD/LKR (via Macro Lab) and **European Central Bank** USD/INR reference rates (via Frankfurter API).
5. **Open-Meteo** Historical Weather API (ERA5-based reanalysis): 7 Sri Lankan areca-area points, 3 Karnataka points, 1 Kerala point.
6. **India DGFT** notifications on areca minimum import price, as reported by Deccan Herald (16 Feb 2023), TaxGuru (Notification 43/2025-26) and Global Trade Alert (Notification 02/2025-26).

## How the dataset was built

### 1. Collection
The Department of Export Agriculture publishes a weekly web page of farm-gate prices for export crops. All 550 report links in its archive (2016–2026) were downloaded slowly (one page per second); 542 opened and 8 were dead links. The original pages were kept unchanged.

### 2. Extraction
Each page contains one price table per crop. The areca table gives, for each district, the average and highest price of **dried nuts (LKR per kg)** and **fresh nuts (LKR per 100 nuts)**. The cinnamon table gives prices by grade. These were read into rows of *date × district × price*.

### 3. Cleaning

| Issue found | Action | Rows affected |
|---|---|---:|
| Missing values written as "-" or 0 | Recorded as missing (never filled in) | – |
| Wrong year in the report's printed date (copy-paste error in the source) | Used the date in the file name instead | 10 reports |
| Same report listed twice in the archive | Kept one copy | 56 rows |
| "National" and "Average Price" rows (calculated by the source, not districts) | Removed from the district table; the national average is provided separately | 539 rows |
| Average price higher than the maximum price | Set to missing | 4 values |
| Prices outside a plausible range (dried 50–1,500 LKR/kg; fresh 10–3,000 LKR per 100 nuts) | Checked | 0 found |

### 4. Indian market prices
Indian wholesale prices (AGMARKNET) are reported in INR per quintal (100 kg) and were converted to INR per kg. 879 of 383,616 records with implausible prices were excluded, and the rest were summarised by week (median price, spread, number of markets).

### 5. Model-ready table (no future information)
`areca_model_features_weekly` is built so that each row only uses information that was available **before** that week's report:

| Information | What each row uses |
|---|---|
| Sri Lankan prices | earlier weekly reports only |
| Indian prices and exchange rates | the previous complete week |
| Weather | periods ending the day before the report week |
| Policy events | only after their effective date |

The exact calculation of every column is in `areca_model_features_dictionary.csv`.

## Known limitations
- Prices are agency-collected district averages from weekly field reports, not individual transactions; quality grade within "dried" is not specified.
- Fresh prices are rarely reported for Galle, Hambantota and Nuwara Eliya, and for about half the weeks in Monaragala.
- 18 gaps between reports exceed 10 days.
- Indian mandi varieties and grades are not equivalent to Sri Lankan Karunka; the converted comparison shows price levels only.
- HS 080280 trade data covers fresh and dried areca together.
- Trade data is published with a delay of about 3 months (monthly) and about a year (annual), and recent months are provisional.
- Policy dates come from secondary sources; exemptions (100% EOUs, SEZ units, Advance Authorisation) mean the measures do not apply to every shipment.
- Weather values are reanalysis grid points, not station observations.

## Intended uses
- Price history, seasonality and volatility analysis for Sri Lankan areca nut.
- Benchmarking an offered price against district prices.
- Machine-learning practice on real agricultural time series (forecasting, nowcasting, interval estimation).

## Out-of-scope uses
- Trading or credit decisions based solely on these data.
- Treating Indian mandi prices as the price of Sri Lankan Karunka.
- Legal interpretation of Indian import policy.

## Licence and attribution
This is a compilation of public sources with different terms; see `LICENSE.md`. Sri Lankan price data are published by the Department of Export Agriculture (government publication; please attribute). AGMARKNET data: GODL-India. Open-Meteo: CC BY 4.0. UN Comtrade: attribution required. The compilation, cleaning and feature engineering are released for research and educational use with attribution.

## Citation
```
Sri Lanka Areca Nut (Karunka) Farm-Gate Prices 2016–2026 (compiled dataset), 2026.
Sources: Department of Export Agriculture Sri Lanka (exagri.info/mkt); AGMARKNET (Govt of India);
UN Comtrade; Central Bank of Sri Lanka; European Central Bank; Open-Meteo.
```
