# Phase 7 diagnostics

The Phase 6 experiment at `1bbfaa3` remains the reference. Its source, frozen settings, feature snapshots and provenance, trained models, 2026 predictions, decision audit and weights, metrics, and statistical tests were copied to `artifacts/phase7/reference_phase6`. The SHA-256 manifest verifies 76 files before they are used. The [original results](2026_FORECASTING_RESULTS.md) retain their original forecasts and metrics. The new comparison uses all 34,264 original forecast IDs where possible and a common 32,748-product panel wherever a strategy requires the already-available day-ahead price.

## Timing and deterioration

Forecasts issue 60 minutes before delivery. ID-AEP feedback enters at the project’s conservative modeled D+2 publication boundary. A result becomes observable on that clock, including in replay. The year distributions use Europe/Berlin delivery dates. Monthly and rolling results group by UTC forecast issuance. Signed bias is forecast minus actual.

| Phase 6 soft ensemble | Mean ID-AEP | Mean forecast | MAE | Bias |
|---|---:|---:|---:|---:|
| January through July 2026 | 102.32 | 89.72 | 31.22 | −12.59 |
| August through December 2026 | 189.96 | 131.37 | 70.62 | −58.60 |

All values are €/MWh. The rise in errors was concentrated in higher-price products. Above the development P99 of €316.94/MWh, 1,330 products averaged €534.86/MWh and the Phase 6 soft forecast averaged €175.19/MWh. Absolute error averaged €359.67/MWh. Products with any available covariate outside its training P01–P99 interval had MAE €91.30 across 6,733 rows versus €36.44 across the other 27,531. This comparison combines different hours and price conditions and cannot attribute the gap to a particular feature.

On matched products the Phase 6 soft model's MAE was €47.76/MWh in August, €81.03 in November and €113.20 in December. Corresponding day-ahead MAE was €38.85, €37.48 and €80.75/MWh. The late-year errors in both series suggest the change was wider than the tree model. Separately, the tree models compressed the high end of the price distribution relative to auction and actual prices. [Distribution shift](DISTRIBUTION_SHIFT_ANALYSIS.md) and [bias analysis](FORECAST_BIAS_ANALYSIS.md) examine those mechanisms.

## Expert competition

The Phase 6 hard selector tied for or chose the ex-post best expert on 22.53% of products. Hard-selection MAE was €47.32/MWh versus a five-expert hindsight bound of €40.22/MWh, leaving €7.10/MWh of within-system headroom. Mean cross-expert forecast standard deviation was €6.42/MWh. The five spread experts' oracle had MAE €38.66/MWh on the matched panel, above the observable day-ahead benchmark at €36.83/MWh. An oracle that sees current outcomes is only a capacity diagnostic.

Phase 6 off-diagonal expert correlations range from 0.973 to 0.993 for forecasts and from 0.997 to 0.999 for signed residuals. Experts share price history and calendar inputs. Their common actual also raises residual correlation when price excursions are missed by several experts at once. A drift alert and a loss update reveal changes only after the modeled release when they depend on target values. These diagnostics cannot isolate delayed feedback from weak specialized inputs and overlapping experts. The regime scores, refit comparisons, and feature ablations provide complementary evidence.

- [Monthly prices, errors and frequencies](../reports/phase7/monthly_distributions.csv) and [monthly strategy scores](../reports/phase7/monthly.csv)
- [Rolling prices, MAE and RMSE](../reports/phase7/rolling.csv), [price calibration](../reports/phase7/calibration.csv), and [residual distribution](../reports/phase7/residuals.csv)
- [Expert oracle and selection](../reports/phase7/specialization.csv), [correlations](../reports/phase7/expert_correlations.csv), [regime performance](../reports/phase7/regime_performance.csv), and [feature-family SHAP summaries](../reports/phase7/shap_groups.csv)
- [Monthly MAE figure](../reports/phase7/figures/monthly-mae.svg) and [price-calibration figure](../reports/phase7/figures/price-calibration.svg)
