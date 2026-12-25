# Phase 3 report

Phase 3 implements delayed-feedback expert replay, rolling and exponentially weighted error
tracking, historical priors, hard and soft policies, fixed-share Hedge, drift monitoring,
benchmark comparisons, walk-forward scheduling, statistical evaluation and the Phase 4
issuance-only forecast contract. The five Phase 2 fit, predict and reload interfaces were
verified with synthetic software tests. No trained empirical artifacts or eligible market
predictions were present in this workspace. The earlier read-only legacy audit found day-ahead
prices. Phase 3 research figures, market metrics and significance results are pending a genuine
continuous intraday dataset.

Verification on Python 3.12.3 used `python -m pytest -q` and `python -m ruff check .`.
The full suite passed **50 tests**. The Phase 3 subset passed **14 tests** after the last
reporting change. Both CLI entry points loaded. The tests cover delayed and tied feedback,
multiple pending IDs, duplicate rejection, missing prices, priors, checkpoint recovery, DST,
frozen fit boundaries, deterministic benchmarks, statistical routines, and Parquet export.
The reporting smoke test intercepted figure writes, so it produced no research images.

| Research question | Phase 3 evidence |
|---|---|
| 1. Do specialized experts provide meaningful error diversity? | Unmeasured. The replay can measure disagreement, and the Phase 2 validation diagnostics compare forecast and residual correlations. |
| 2. Does dynamic selection beat the best static expert? | Unmeasured. B12/B13 and B05 are identified as primary paired comparisons. |
| 3. Does the system beat full-feature XGBoost? | Unmeasured. B04 is retained with the Phase 2 validation-tuned specifications. |
| 4. Does fundamental gating improve error-only adaptation? | Unmeasured. B08/B10 and B12/B13 isolate the score's relevance contribution. |
| 5. Does drift detection improve adaptation? | Unmeasured. B14/B15 and the response-disabled arms exercise this comparison. |
| 6. Does soft weighting outperform hard switching? | Unmeasured. Both architectures and Hedge are supported. |
| 7. Do switching penalties stabilize selection at acceptable accuracy cost? | Synthetic tests verify tolerance of small score changes. Accuracy and turnover trade-offs require empirical evaluation. |
| 8. Are improvements statistically and practically meaningful? | Unmeasured. Paired loss comparisons, dependence-aware intervals and multiplicity correction are implemented. |
| 9. Under which conditions does the system fail? | Software limits are observable when expert predictions are missing, outcomes are sparse, or a regime input is missing. Market failure conditions are unmeasured. |
| 10. Is it robust enough for BESS trading evaluation? | The point-forecast interface is implemented. Evidence of forecasting robustness and executable price coverage is still required. |

Design defaults chosen for this phase include feedback-before-issuance at shared timestamps,
continuous overnight state, 24-hour rolling error memory, an uncalibrated relevance gate,
three-hour drift response, and fixed model fits for the final period unless a schedule is
declared before scoring. The detector treats covariate alerts as diagnostic and uses
outcome-based deterioration for a response. These choices remain provisional.

Use the [backtesting protocol](backtesting_protocol.md) for reproduction and the
[Phase 4 handoff](PHASE_4_HANDOFF.md) for the as-of forecast curve.
