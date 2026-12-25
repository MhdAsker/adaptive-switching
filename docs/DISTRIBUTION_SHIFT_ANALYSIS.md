# Distribution shift in German ID-AEP

| Berlin delivery year | Median ID-AEP | P95 ID-AEP |
|---|---:|---:|
| 2023 | 97.52 | 193.08 |
| 2024 | 79.40 | 158.53 |
| 2025 | 90.26 | 174.03 |
| 2026 | 126.52 | 297.82 |

Prices are in €/MWh. The target distribution uses delivery-year membership, while the scoring panels additionally constrain issuance and eligible coverage. Monthly tables include observed and predicted quantiles, standard deviations, negative-price frequencies and the frequency above the fixed development P99.

Day-ahead median rose from €89.21/MWh in the development sample to €125.20/MWh in 2026. The delayed ID-AEP feature median rose from €87.68 to €125.73/MWh. Empirical KS distances were 0.346 and 0.330 for these price features, compared with 0.024 for wind, 0.012 for irradiance and 0.093 for temperature. For day-ahead, only 0.09% lay outside the previous min–max range. The price shift involved many previously rare but historically seen feature values. High-price underprediction and the relative performance of anchored and refit trees are consistent with terminal-leaf predictions saturating in high-price conditions. This observational comparison does not isolate a structural market cause or show that literal out-of-range features account for most misses.

## Forecast vintages and fundamentals

The incremental acquisition found 994 daily 00 UTC IFS runs for the requested interval, with no missing dates. Both weather panels apply the same conservative eight-hour dissemination delay. Across the 34,264 replay forecasts, the median age fell from 43.75 to 19.75 hours and P95 from 76.25 to 30.75 hours. [Open-Meteo Single Runs archive](https://open-meteo.com/en/docs/single-runs-api).

The matched pooled spread experiment holds the training and testing periods fixed. Sparse IFS had MAE €42.12/MWh, daily IFS €42.08, daily enriched IFS €41.98, and market-only €41.77. Enrichment includes geographic aggregation with a separate North Sea wind signal, cyclic direction as vector components, irradiance changes within one vintage and a backward-only temperature anomaly. The age and lead-time tables describe heterogeneous performance. Age and lead are associated with product timing, so those slices do not estimate the causal value of a fresher run. More frequent weather alone did little to explain or fix the large late-year miss. Weather predictors are proxies for potential wind, solar and demand conditions.

Single-family ablations of the sparse pooled spread model raised MAE to €42.43/MWh without wind, €42.43 without solar and €42.63 without momentum. Removing the scarcity family lowered MAE to €41.87. These individually perturbed feature sets can share signals, so the differences do not add up to the net weather effect. [Ablation scores](../reports/phase7/matched_dayahead.csv).

SMARD describes published day-ahead load and generation forecasts. Historical calendar series alone do not certify every value’s original release and revision history. The OPSD exports and an issue-time-labelled alternate archive were reviewed as candidate sources. Their coverage and provenance did not establish a continuous, comparable original TSO vintage panel for this experiment. No retrospective ENTSO-E revision entered the features. [SMARD manual](https://www.smard.de/resource/blob/220052/9d526adf4b948599da4a956dfae6dab9/smard-benutzerhandbuch-04-2026-data.pdf#page=45) · [OPSD source inventory](https://github.com/Open-Power-System-Data/time_series/blob/master/input/sources.yml) · [Alternate candidate archive](https://huggingface.co/datasets/akderekaan/de-power-forecast-data).

[Annual distributions](../reports/phase7/annual_distributions.csv) · [Monthly distributions](../reports/phase7/monthly_distributions.csv) · [Feature shift](../reports/phase7/feature_shift.csv) · [Weather age and lead](../reports/phase7/weather_freshness.csv) · [Price distribution figure](../reports/phase7/figures/price-distribution.svg)
