# Phase 3 handoff

Phase 2 provides model and replay interfaces. Empirical validation is blocked by data
availability. Static expert performance, diversity, and oracle headroom remain unmeasured.

## Forecast artifacts

An audited Phase 2 run writes `artifacts/phase2/<run>/validation_predictions.parquet`, sorted
by forecast issuance. Each row has a unique DE-LU `forecast_id`, aware UTC
`forecast_issued_at`, `delivery_start` and `delivery_end`, `forecast_horizon_minutes=60`,
fold, model and data versions, five `<expert>_prediction` and `<expert>_relevance` columns.
It also includes persistence, day-ahead, full XGBoost, linear, equal-weight and best-static
predictions, the static identity, and rule/ramp relevance diagnostics.

`validation_outcomes.parquet` contains the ID key, `actual_price`,
`target_observed_at` and training-derived extreme thresholds. Any replay consumer must
release an outcome only when its observation instant is at or before the processing clock.
Record both the forecast and the feedback times. When clocks tie, decide ordering explicitly
and reproduce same-timestamp availability assumptions on both validation and deployment.
The exchange window closes at D−30m. A vendor timestamp or delay may place observability later.
Use `read_released_outcomes(path, as_of, after=previous_clock)` to read only labeled rows in
the requested observation interval through a Parquet predicate.

`validation_joined.parquet` contains realized outcomes and hindsight outputs for offline
reporting. For replay, read the predictions and outcomes separately. `run.json` contains
the fit cutoffs, normalization bounds and training decisions.

Load a fold's expert using `WindExpert.load(Path(...))` or the corresponding expert class
against `models/fold_NNN/<expert>/`. Pass the matrix returned by `build_expert_features`
to `predict`. Native attribution is available from `explain`. Relevance uses only known
inputs and training-fit component bounds. Missing component values cannot supply evidence
for a regime. See [regime definitions](regime_definition.md).

## Later research

After acquiring and auditing the target, run the Phase 2 validation and inspect coverage,
regime comparisons, loss correlations, ablations and oracle gain. An authorized Phase 3
experiment can compare delayed-feedback Hedge, fixed-share and discounted loss with static
weights and the validation-selected expert. Ablate the issuer-time relevance context and
report turnover and label-delay sensitivity. Freeze settings before any final-test scoring.
Precise transaction coverage, original forecast vintages and historical label delays remain
the priorities for data onboarding.
