# Persistent project context

## Scope

The project tests whether specialized XGBoost experts plus adaptive, regime-aware online
selection improve German continuous-intraday price forecasts. Phase 2 implements expert
training and chronological validation. Phase 3 implements delayed-feedback adaptation and
research evaluation. Phase 4 implements battery optimization, settlement, economic comparison,
an artifact-driven local dashboard and a research manuscript.

## Non-negotiable rules

- Internal timestamps are timezone-aware UTC. `Europe/Berlin` is presentation/market time.
- Every time-varying input carries `event_time`, `published_at`, and `available_at`.
- A row can enter features only when `available_at <= forecast_issued_at`.
- A realized label can update an online learner only at `target_observed_at`.
- Preserve raw files; cache by content hash and record retrieval/provenance metadata.
- Forecast vintages are immutable and selected as-of issuance time.
- Never replace continuous-intraday prices with day-ahead, auction, synthetic, or proxy prices.
- Synthetic data is allowed only in clearly marked software tests.
- Random train/test splits and final-test tuning are prohibited.

## Locked Phase 1 decision

Primary design: predict a 15-minute German product's ID1-style VWAP over `[D-60m,D-30m)`
at issuance `D-60m`, where `D` is delivery start. Forecast evaluation requires authorized
transaction or index data. An execution model belongs to the later battery phase.

## Required columns

Core temporal contract: `event_time`, `published_at`, `available_at`,
`forecast_issued_at`, `delivery_start`, `delivery_end`, and `target_observed_at`, all UTC.
Price target is EUR/MWh; power is MW; energy is MWh.

## Phase 4 status

The validation runner uses audited development snapshots with per-input availability timestamps.
Empirical results remain blocked on verified intraday coverage. Keep the final test period
reserved. At equal UTC timestamps release outcomes for earlier forecasts before issuance.
Keep issuance and outcome tables separate. Read `docs/backtesting_protocol.md` and
`docs/PHASE_4_HANDOFF.md` for the frozen final specification and point-forecast contract.
Phase 4 uses separate validation and reserved market bundles. Keep price formation, simulated
execution and physical dispatch separate. The index proxy is distinct from historical quote
replay. See `docs/reproducibility_guide.md` for the commands and `docs/FINAL_RESEARCH_REPORT.md`
for empirical status.

