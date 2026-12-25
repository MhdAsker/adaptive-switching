# 2026 German ID-AEP forecasting results

The weather-enabled run scored **34,264 of 34,264** reserved forecasts issued from
**1 January 00:00 through 23 December 21:45 UTC**. The sample covers 357 Berlin
delivery days and twelve issuance months, with partial January and December boundary days.
The conservative observation cutoff was 25 December 2026 13:00 UTC. Five fixed XGBoost
experts were selected using 2025 validation data and refit with labels observable before
2026. The weather-enabled development panel contained 61,048 mature labels before
model-specific lookbacks. The no-weather comparison scores the same IDs and outcomes.

## Forecast results

| Forecast | Products | Coverage | MAE | RMSE | Median absolute error | Bias |
|---|---:|---:|---:|---:|---:|---:|
| Delayed comparable ID-AEP (B01) | 34,264 | 100% | 71.21 | 216.12 | 40.12 | −0.48 |
| Eligible SDAC day-ahead price (B02) | 32,748 | 95.58% | 36.83 | 149.36 | 20.07 | −6.36 |
| Ridge regression (B03) | 34,264 | 100% | 39.72 | 146.50 | 23.57 | −1.15 |
| Pooled XGBoost (B04) | 34,264 | 100% | 48.45 | 158.32 | 26.93 | −33.15 |
| Validation-selected static expert (B05) | 34,264 | 100% | 48.45 | 158.32 | 26.93 | −33.15 |
| Equal-weight ensemble (B06) | 34,264 | 100% | 47.17 | 157.98 | 25.29 | −31.16 |
| Validation-weighted fixed ensemble (B07) | 34,264 | 100% | 48.23 | 158.45 | 26.65 | −32.96 |
| Error-only soft (B10) | 34,264 | 100% | 47.11 | 157.96 | 25.18 | −31.07 |
| Fundamental-only soft (B11) | 34,264 | 100% | 47.28 | 158.01 | 25.36 | −31.37 |
| Combined hard (B12) | 34,264 | 100% | 47.32 | 158.05 | 25.27 | −31.15 |
| Combined soft (B13) | 34,264 | 100% | 47.22 | 158.00 | 25.28 | −31.27 |
| Drift-aware soft (B15) | 34,264 | 100% | 47.22 | 158.00 | 25.28 | −31.26 |
| Previous-day comparable auction (B16) | 34,164 | 99.71% | 53.22 | 157.92 | 30.37 | −6.51 |
| Spread-target XGBoost (S01, exploratory) | 32,748 | 95.58% | 42.77 | 151.63 | 23.35 | −23.33 |

Error columns are in EUR/MWh. Individual-expert MAE was **46.60 wind**, **49.67 solar**,
**45.71 temperature/scarcity**, **47.26 restricted momentum**, and **48.45 multivariate**.
The last model was selected as the static expert on 2025 and converged to the same
recipe and predictions as pooled XGBoost. Full-sample B13 improved MAE by **2.54%**
against that comparator and **2.10%** against B07. B13 trailed the ex-post best
individual expert, ridge, equal weights and error-only soft.

**Matched comparison with day-ahead.** On the same **32,748** auction-eligible
forecasts, MAE was **36.83** for the auction, **39.49** for ridge, **42.77** for the
spread-target XGBoost, **46.68** for adaptive soft and **47.92** for the fixed weighted
ensemble. The separate market-only run also left the auction ahead on MAE. These are
forecasts of the ID-AEP delivery index at a 60-minute lead, where the corresponding
day-ahead auction has normally cleared.

For B13, directional accuracy relative to the latest eligible comparable ID-AEP was
75.61%, negative-price precision/recall/F1 were 0.743/0.488/0.589, and extreme-price
MAE/RMSE were 107.33/291.55 EUR/MWh. There were 2,638 below-zero targets. The
median target was 126.53 EUR/MWh, with 5th and 95th percentiles of −2.42 and
297.83 EUR/MWh. The
extreme-price definition uses the development 5th/95th percentiles and flagged 9,780
holdout targets. These sample counts and B13's negative bias indicate that absolute
errors from another index, market era, or sampling period should not be used as a
numerical standard.

## Paired statistical tests

Differences are `strategy absolute error − baseline absolute error` in EUR/MWh.
Each row contains 34,264 paired forecasts across 357 UTC delivery days. Intervals use
the three-day moving-block bootstrap. The HAC Diebold–Mariano p-values are corrected
with Holm across the six overall comparisons.

| Strategy vs baseline | Paired MAE difference | 95% block interval | Holm-adjusted p |
|---|---:|---|---:|
| Hard vs pooled XGBoost | −1.137 | [−1.638, −0.726] | <0.001 |
| Soft vs pooled XGBoost | −1.233 | [−1.617, −0.899] | <0.001 |
| Hard vs static specialist | −1.137 | [−1.638, −0.726] | <0.001 |
| Soft vs static specialist | −1.233 | [−1.617, −0.899] | <0.001 |
| Hard vs fixed weighted mixture | −0.918 | [−1.346, −0.564] | <0.001 |
| Soft vs fixed weighted mixture | −1.014 | [−1.322, −0.748] | <0.001 |

Pooled and static specialist predictions were identical in this specification, so
their repeated contrasts carry the same evidence. For soft versus pooled, the
three-day paired RMSE interval was [−1.295, +0.235] EUR/MWh.

## By issuance month

MAE in EUR/MWh. SDAC uses that month's eligible subset. December ends on the 23rd.

| 2026 UTC month | Forecasts | Eligible SDAC | Pooled | Fixed mixture | Adaptive soft |
|---|---:|---:|---:|---:|---:|
| January | 2,976 | 28.80 | 28.56 | 28.66 | 28.66 |
| February | 2,688 | 20.39 | 20.10 | 20.02 | 20.15 |
| March | 2,976 | 28.32 | 27.94 | 27.65 | 27.19 |
| April | 2,880 | 35.82 | 36.49 | 36.14 | 35.88 |
| May | 2,976 | 29.21 | 31.84 | 31.53 | 30.78 |
| June | 2,880 | 39.10 | 44.99 | 44.54 | 43.61 |
| July | 2,976 | 28.29 | 33.20 | 32.75 | 31.79 |
| August | 2,976 | 38.85 | 51.27 | 50.73 | 48.44 |
| September | 2,880 | 50.59 | 65.86 | 65.11 | 61.94 |
| October | 2,976 | 34.71 | 60.21 | 59.87 | 57.83 |
| November | 2,880 | 37.48 | 83.13 | 83.85 | 83.39 |
| December | 2,200 | 80.75 | 113.15 | 113.41 | 112.58 |

The documented SDAC archive had a missing delivery day, 20 November 2026. First-hour
coverage is also constrained by the modeled auction release boundary. The statistical
sample above for the primary family does not require the auction baseline.

## Regimes, feedback and economic diagnostics

Weather-based relevance slices can overlap. Relative to the validation-weighted
fixed mixture, B13 MAE moved from 35.88 to 35.95 in wind (9,032 products), from
37.42 to 37.56 in solar (8,349), from 49.41 to 49.01 in temperature/scarcity (13,224),
from 72.34 to 70.89 in high auction-price movement (9,103), and from 32.09 to
32.29 in the mixed slice (3,685). These are weather or auction proxies,
with no observed residual-load, generation, or contemporaneous intraday-volatility inputs.

The 2025 gate selection chose the 12-hour release-time window. Hard selection made
3,023 switches (8.82% of forecasts), with mean observed holding time 155 minutes.
Expert selection shares were 20.48% wind, 17.80% solar, 35.53% scarcity,
25.45% momentum, and 0.74% multivariate. Soft B13 mean weight turnover was 0.044
per issuance. The drift-aware soft result was nearly identical on MAE. CUSUM flagged
12.43% of issuances under this release reconstruction. In the B15 drift-response
diagnostic, 305 of 355 alert onsets were censored and the median for the 50
uncensored events was 60 minutes from alert. The detector could only respond to
released earlier-day errors.

The market-only run's B13 MAE was **47.96**, versus **47.22** for the weather-enabled
specification on the identical 34,264 products. The pooled model moved in the opposite
direction (47.95 market-only versus 48.45 weather-enabled). These differences include
the effect of different training-history lengths. They do not isolate weather value.

For B13, Spearman correlation was 0.825 and Kendall's tau was 0.649. The pooled model
had 0.832 and 0.654. Spread-target XGBoost reached 0.852 and 0.676 on its eligible
subset. Overall correct spread sign against the known auction in the 32,748 matched
products was 53.5% for B13, 54.0% for pooled XGBoost, and 53.8% for spread-target
XGBoost. These are product-level diagnostics. [2026 battery evidence limits](2026_BESS_RESULTS.md)

The local final run includes `evaluation.parquet`, `monthly.parquet`,
`statistical_tests.parquet`, `behavior.parquet`, `drift_event_study.parquet`,
and matched day-ahead tables `matched_auction.parquet` and `matched_auction_tests.parquet`.
The split manifest records exact dates, mature label counts, feature coverage and source hashes.
[Reproduction steps](reproducibility_guide.md)
