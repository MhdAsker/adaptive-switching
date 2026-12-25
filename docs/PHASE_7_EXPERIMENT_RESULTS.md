# Phase 7 experiment results

## Protocol

The archived Phase 6 predictions were matched by forecast ID. The common day-ahead panel covers 32,748 of the 34,264 reserved forecasts (95.58%). The original experiment records all 34,264. Model, weather, retraining and correction choices used chronological pre-2026 data. Static convex weights were fitted in early 2025 maturity order and placed about 45.1% on wind and 54.9% on multivariate. Validation scored 16,832 eligible matured products in the second half of 2025. The selected combined candidate was M08, the release-time five-spread mixture. Its validation MAE was €26.6266/MWh versus €26.6285 for the monthly expanding challenger and €27.8746 for day-ahead. M12 records that selection. All 2026 results below are exploratory.

## Experiment matrix

| ID | Frozen candidate | MAE | RMSE | Bias |
|---|---|---:|---:|---:|
| M01 | Phase 6 pooled XGBoost | 48.19 | 161.21 | −32.57 |
| M02 | Phase 6 adaptive soft mixture | 46.68 | 160.76 | −30.39 |
| M03 | Direct Ridge | 39.49 | 149.29 | +0.34 |
| M04 | Observed day-ahead price | 36.83 | 149.36 | −6.36 |
| M05 | Pooled spread tree | 42.12 | 151.97 | −23.47 |
| M06 | Validation-selected member of five spread experts, multivariate | 42.12 | 151.97 | −23.47 |
| M07 | Static weighted spread mixture | 41.63 | 152.35 | −22.98 |
| M08 | Adaptive five-spread mixture | 41.68 | 152.83 | −23.01 |
| M09 | Pre-2026 bias selection, uncorrected static mixture | 41.63 | 152.35 | −22.98 |
| M10 | Adaptive seven-expert mixture, including day-ahead and Ridge | 37.36 | 150.15 | −13.98 |
| M11 | Validation-selected monthly expanding retraining | 38.16 | 151.04 | −17.45 |
| M12 | Validation-selected combined architecture, M08 | 41.68 | 152.83 | −23.01 |

Errors are €/MWh on the same eligible products. M05's recipe and feature union match the multivariate expert. Individual specialists, the retained archived controls, shrinkage and sensitivity models are in the CSVs. The leaderboard includes median error, directional accuracy, negative-price precision, recall and F1, extreme-price performance, rank correlations, coverage, and relative skill. Relative skill is one minus model MAE divided by day-ahead MAE on matched products. The strategy with the lowest MAE need not have the lowest RMSE or highest negative-price F1.

## Scheduled retraining and weighting

| Schedule | Matched MAE (€/MWh) |
|---|---:|
| Fixed five, static weights | 41.63 |
| Fixed five, adaptive weights | 41.68 |
| Monthly expanding retrain, pooled | 38.16 |
| Monthly rolling 90, 180, 365 and 730 days, pooled | 37.17 / 36.93 / 38.53 / 38.96 |
| Weekly rolling 180 and 365 days, pooled | 37.30 / 37.49 |
| Monthly refit five, static weights | 38.19 |
| Monthly refit five, adaptive weights | 38.26 |

Every refresh uses feature snapshots issued before its cutoff and ID-AEP labels released strictly before it. Retraining moved the baseline substantially in this 2026 replay. The apparent advantage of the 180-day rolling schedule is a sensitivity result and did not replace the 2025-selected expanding schedule. Updating weights increased MAE by €0.05/MWh in the fixed set and €0.07/MWh in the refitted set. The matched weather ablation, its dates and limitations are in [Distribution shift](DISTRIBUTION_SHIFT_ANALYSIS.md).

Rolling windows are capped by the available common fit history, beginning 4 April 2024. The 730-day specification therefore uses fewer than 730 days at early cutoffs. The study recorded 338 model fits, including development, variants and scheduled refits. The computational export records summed wall seconds per fit, including overlaps when jobs ran concurrently.

## Paired uncertainty

M12 reduced matched MAE by €5.00/MWh (10.70%) versus Phase 6 M02. The paired three-day block interval was [−€8.04, −€2.87]/MWh, while the Holm-adjusted HAC p-value across comparisons was 0.121. M10 improved over M02 by €9.32/MWh with interval [−€13.28, −€6.12] and adjusted p = 0.018. M10 exceeded day-ahead error by €0.53/MWh, with interval [+€0.04, +€1.02] and adjusted p = 0.410. The block intervals are unadjusted, and the p-values use a separate HAC procedure with multiplicity adjustment. They summarize dependence and uncertainty on the examined period and cannot establish independent confirmation.

[Available-case metrics](../reports/phase7/leaderboard.csv) · [Matched metrics and confidence](../reports/phase7/matched_dayahead.csv) · [Validation rankings](../reports/phase7/validation.csv) · [Monthly errors](../reports/phase7/monthly.csv) · [Paired comparisons](../reports/phase7/before_after.csv) · [Fit cost and prediction coverage](../reports/phase7/computation.csv) · [Before/after figure](../reports/phase7/figures/phase6-comparison.svg)
