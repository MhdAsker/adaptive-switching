# Concept drift methodology

Covariate change concerns the input distribution. Conditional drift concerns the relationship
between inputs and prices. Forecast deterioration concerns realized forecasting errors.
No single alert identifies a change in the conditional price relationship.

The implementation uses warm-started, two-sided CUSUM indicators. Each warms up on arriving
values, then accumulates upward and downward excess over a pre-alert reference mean with
a configurable slack. It emits an alert after crossing the configured threshold and starts a
new warm-up. Covariate indicators use the Phase 2 renewable, residual-load, volatility and
mixed relevance channels as summaries. Missing inputs skip the corresponding update.
Per-expert error CUSUMs aid diagnosis. The aggregate response uses the scale-adjusted median
absolute error and median signed residual across all five experts, on complete expert cases.
The shared scaling value is computed before a feedback batch. Complete-case monitoring avoids
an alert caused solely by a change in expert coverage.

Page–Hinkley would track cumulative departures from a running mean. ADWIN would compare
adaptive subwindows and needs its concentration assumptions checked against dependent price
errors. EWMA is already available as a descriptive loss series. Fixed-reference CUSUM was
chosen for interpretable triggering and a small set of validation parameters. No empirical
comparison between detector families has been made.

Drift-aware policies temporarily halve the error window, shorten the EWMA decay or increase
its adjustment, reduce hysteresis, bypass the minimum holding time when score improvement
qualifies, and speed up soft smoothing or Hedge updates. The response lasts three hours by
default. Compare each response-enabled arm with the corresponding ordinary arm. A change in
expert weights leaves fitted expert trees intact. Scheduled refits are supported separately.

The event-study table compares three hours before and after the first issuance at which an
alert becomes active. Response time is elapsed time to a different hard expert or to soft
total-variation movement of at least 0.25 from the pre-alert weights. An absent response
within that window is censored. These are alert-relative diagnostics, and closely spaced alerts
can have overlapping comparison windows. There are no independent ground-truth regime
transition timestamps in the available project data.
