# Research hypotheses

Phase 3 operationalizes the primary confirmatory family with paired MAE comparisons of combined
hard and soft adaptation against the validation-selected static expert and pooled XGBoost.
Report all four tests with Holm correction on the reserved interval and treat regime,
drift and sensitivity breakdowns as exploratory. See
[statistical evaluation](statistical_evaluation.md).

All hypotheses are prospective. The family of primary tests and correction for multiple
comparisons must be registered before opening the final test period.

## Primary hypothesis

**H1 (adaptive performance).** On the untouched chronological test set, the pre-specified
regime-aware online mixture has lower mean absolute error than both (a) a pooled XGBoost model
using the union of features and (b) the strongest naive recent-price/VWAP benchmark.

Null: the adaptive mixture's expected loss is no lower. Test paired loss differentials with a
dependence-aware procedure (stationary/block bootstrap or HAC/Diebold-Mariano variant matched
to the horizon). Report effect size and uncertainty, not only p-values.

## Secondary hypotheses

- **H2 (conditional specialization):** each specialist has at least one pre-defined ex-ante
  regime where its conditional loss is lower than the pooled specialist-average loss.
- **H3 (regime information):** adding ex-ante regime context to a gate improves loss relative
  to the same online algorithm using only lagged revealed expert losses.
- **H4 (adaptation):** delayed-feedback online weights outperform fixed validation-estimated
  weights during pre-defined drift windows without materially worsening full-sample loss.
- **H5 (tails):** the adaptive mixture reduces pinball loss/large-error frequency in the upper
  and lower target tails relative to the pooled benchmark.
- **H6 (renewable revisions):** wind and solar forecast *revisions available at issuance* add
  predictive value beyond their latest levels and calendar controls.
- **H7 (scarcity):** the demand/scarcity expert's relative competence improves with high
  forecast residual load and low forecast supply margin.
- **H8 (market dynamics):** the momentum/volatility expert's relative competence improves when
  recent observable intraday volatility and trading activity are high.
- **H9 (economic relevance):** after realistic execution and battery constraints, the adaptive
  forecast policy improves net risk-adjusted value relative to policies based on the pooled
  and naive forecasts. H9 is deferred until a separate BESS protocol is approved.

## Operational definitions

- Regimes and thresholds are fit only on each training history. Continuous interactions are
  preferred in the main model; discretized regimes are used for interpretation/robustness.
- Online weights at issuance `t` may use losses only for targets with
  `target_observed_at <= t`.
- Primary target/horizon: 15-minute product, ID1-style VWAP over `[D-60m,D-30m)`, forecast at
  `D-60m`; official EPEX ID1 may be used if licensed and its methodology is confirmed.
- MAE is primary because spikes make squared loss unstable. RMSE, pinball loss, directional
  spread accuracy, calibration, and BESS value are secondary.
- Evaluation is chronological. Hyperparameters and all analysis choices are frozen before the
  final holdout is scored.

