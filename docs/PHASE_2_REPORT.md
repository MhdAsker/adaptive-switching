# Phase 2 report

Implemented the five specialized XGBoost experts, shared feature and weighting contracts,
chronological tuning and refit, static baselines, validation metrics, attribution and diversity
diagnostics, hindsight oracle, and Parquet output for delayed-feedback replay.

The [legacy audit](legacy_project_audit.md) found ENTSO-E day-ahead history and forecasting
artifacts. No verified continuous-intraday series was available from either workspace.
No empirical model was fitted and no research figures, metrics, or empirical predictions were
produced. The hypothesis that economically specialized experts improve conditional performance
remains untested. The [training instructions](model_training.md) describe the audited inputs
and how to produce empirical outputs once those inputs are present.

The implementation was exercised with explicitly labeled synthetic software tests, including
negative prices, missing values, future arrivals, final-holdout contamination, nested folds,
baselines, reproducibility, and all five model serialization round-trips. The test data
provide coverage of code paths only.

Verification on Python 3.12.3 and XGBoost 3.2.0 yielded **36 passing tests** and a clean
`python -m ruff check .`. The training CLI help and the default Phase 2 YAML configuration
also loaded successfully.

The user-supplied brief leaves several modeling choices open. Provisional defaults are L1
for a standalone expert, pooled inner-fold MAE for objective selection, a four-point weight
grid, and training-fold 5th/95th percentile tail thresholds. Solar geometry uses central
Germany. Validation timing, availability assumptions, and archive coverage require local
verification on the eventual licensed data. Sparse data and missing vintages may limit
diagnostic comparisons. The [Phase 3 handoff](PHASE_3_HANDOFF.md) describes the software
contract and the evidence still needed.
