# Statistical evaluation

The primary metric is MAE. Prespecified confirmatory comparisons are combined hard (B12)
and combined soft (B13) against the best static expert (B05) and pooled XGBoost (B04).
Each difference uses matching forecast IDs with both predictions and a mature outcome.
Report the paired sample size. Full metric tables include method-specific coverage.
Directional accuracy is relative to the observable comparable intraday reference. Negative
prices use the strict below-zero definition. The confusion counts distinguish an incorrect
negative-price alert from a missed negative-price event. Extreme metrics use Phase 2's
fold-training thresholds and show separate upper/lower-tail bias where available.

The Diebold–Mariano implementation compares absolute loss with Bartlett HAC weighting.
Aggregate paired losses and counts by UTC delivery day so multiple forecasts for a delivery
product are in one block. The day-level score is the total loss differential minus the daily
count times the paired mean. Divide the sum of differential losses by the estimated standard
error of the sum. The default uses seven daily autocovariance lags, treating intervening
no-observation days as zero count. Sparse and zero-variance samples leave the statistic missing.
Day aggregation retains all within-day dependence and the HAC lags allow dependence across
days. Uneven coverage or structural breaks can weaken asymptotic inference.
[Diebold and Mariano, Comparing Predictive Accuracy](https://www.tandfonline.com/doi/abs/10.1080/07350015.1995.10524599).

Circular moving-block bootstrap resamples day sequences at lengths of 1, 3 and 7 days.
Report sensitivity of MAE, RMSE and relative-gain intervals to block size. The fallback day
key for generic comparison tables is UTC issuance day when delivery data is absent.
The code declines intervals with fewer than three observed days or fewer than two blocks of
calendar span. Larger blocks and longer periods are important for persistent conditions.
Holm-adjusted p-values apply to the four overall primary comparisons. Regime-level tests and
development sensitivity results are exploratory. Positive improvement is defined relative to
the benchmark. Economic interpretation requires separate data about executable prices and costs.
