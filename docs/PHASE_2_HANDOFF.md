# Phase 2 handoff contract

Phase 2 may implement the five XGBoost experts and comparative baselines only after the gates
in `PHASE_1_REPORT.md` are approved.

## Canonical modeling row

One row represents one forecast issuance and one 15-minute delivery product. Required fields:

```text
product_id, bidding_zone, forecast_issued_at,
delivery_start, delivery_end, target_window_end, target_observed_at,
target_price_eur_mwh, target_volume_mwh, target_trade_count, no_trade,
source_name, source_version, data_kind
```

All timestamps are aware UTC. Preserve original exchange product labels separately. The
target is an official licensed ID1 or explicitly labeled ID1-style VWAP over
`[delivery_start-60m, delivery_start-30m)`.

## Feature groups/interfaces

Each expert receives calendar controls plus only its registered group:

1. **Wind:** wind forecast levels/vintages, onshore/offshore, ramps, penetration, and lagged
   observable forecast errors.
2. **Solar:** solar forecast, ramps, penetration, archived irradiance/cloud forecasts, and
   deterministic daylight.
3. **Demand/scarcity:** load forecasts/revisions, residual load/ramps, available conventional
   capacity, outage state, transfer capacity, and supply margin.
4. **Market dynamics:** only observable lagged trades/completed VWAPs, returns, rolling means,
   volatility, DA spread, and completed volume/liquidity fields.
5. **Multivariate:** registered cross-group interactions; no unrestricted future-derived
   inputs.

The pooled XGBoost comparator uses the union. Equal/static ensembles and recent-price/VWAP,
seasonal naive, and regularized linear benchmarks are mandatory.

Feature builders accept a frame containing `forecast_issued_at` and `available_at` and raise
`FutureInformationError` when any row violates `available_at <= forecast_issued_at`. Use
`availability_asof_join` and `select_latest_vintage`, never ordinary joins on event time.

## Online/regime interface

A future expert should expose `fit(train)`, `predict(issue_rows)`, and stable feature metadata.
The gate input at issuance may contain ex-ante regime covariates and losses for labels satisfying
`target_observed_at <= issuance`; it must never contain the current outcome. Store per-issue
expert predictions, weights/selection, regime probabilities, revealed-time loss, and model/data
versions so the sequence can be replayed.

Regime thresholds/HMM parameters fit within each training window. Align latent state labels
without looking at validation/test outcomes. Compare hard selection, convex weighting,
discounted EWMA/Hedge/fixed-share, and static weights with pre-registered tuning.

## Validation rules

- Sort by issuance; no random split.
- Derive actual fold dates only after the licensed coverage/missingness audit.
- Require all training labels observable at the fold cutoff.
- Purge any target interval overlapping validation; fit imputers/scalers/encoders and regime
  thresholds on training only.
- Tune on walk-forward validation. Lock the final holdout and score it once after decisions are
  frozen.
- Use paired, dependence-aware inference and report performance by season, regime, volatility,
  negative price, spike, and market-design era with adequate sample counts.

## Required pre-model acceptance checks

1. Licensed raw data cached immutably with checksum and sidecar provenance.
2. Trade timestamps, volume units, corrections, and DST product mapping verified.
3. Reconstructed targets reconciled with official indices or discrepancies explained.
4. Forecast vintages/availability delays audited and documented.
5. No-trade/missingness policy and final sample approved.
6. Benchmark, ablation, metric, tuning, and final-test protocol pre-registered.

Phase 2 stops at forecast evaluation. BESS optimization remains a later, separately approved
phase requiring executable-price and liquidity assumptions.

