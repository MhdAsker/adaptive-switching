# Phase 4 forecast interface

Read `forecasts.parquet` from an authorized Phase 3 run. Each row is an issuance-time forecast
for one strategy and delivery product. UTC `available_at` is issuance in the replay. A live
integration should record realized computational and feed latency in this field.

| Field | Meaning |
|---|---|
| `forecast_id`, `strategy_id`, `stream_id` | Forecast key, benchmark/policy key and product stream |
| `forecast_issued_at`, `delivery_start`, `delivery_end`, `forecast_horizon_minutes` | Aware UTC clocks and lead minutes |
| `predicted_price_eur_mwh`, `observable_reference_price` | Point price forecast and contemporaneous reference |
| `prediction_uncertainty` | Null. Coverage-calibrated intervals have not been implemented |
| `selected_expert`, `expert_weights` | Hard selected identity or available convex weights in wind, solar, scarcity, momentum, interaction order |
| `available_at`, `model_version` | Replay eligibility clock and fit version |

Use `curve_at(forecasts, as_of, strategy)` to select the latest available forecast per product.
This only returns deliveries after the decision and issued at or before it. Coverage from one
60-minute forecasting design can be sparse across the forward delivery curve. Additional
products require genuinely available forecasts with an audited information set.

Strategies B01, B04, B05, B06, B12, B13, B14 and B15 correspond respectively to persistence,
pooled XGBoost, fixed-identity expert, equal mixture, hard, soft, drift-aware hard and
drift-aware soft. `decisions.parquet` is an issuance-only audit and `outcomes.parquet` carries
realized feedback. Hindsight results appear in offline scoring only.

Forecasting performance, regime evidence and suitability for BESS evaluation remain
unmeasured on continuous intraday data. The Phase 1 reference VWAP describes a transaction
window. Any economic evaluation requires executable bid/ask or trade evidence, latency,
fees, liquidity and the market's effective execution constraints.
