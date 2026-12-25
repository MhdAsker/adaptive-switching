# Data dictionary and feature availability contract

All timestamps are timezone-aware UTC in storage. Local calendar columns are derived from
`Europe/Berlin`. Units are normalized to MW, MWh, EUR/MWh, degrees, m/s, °C, and W/m².

## Core identifiers and timestamps

| Field | Type/unit | Definition and availability |
|---|---|---|
| `source_name` | string | Provider/product identifier |
| `source_version` | string | Document/version/methodology identifier |
| `event_time` | UTC timestamp | Physical/forecast valid time; not an availability claim |
| `published_at` | UTC timestamp | Provider-declared release time |
| `retrieved_at` | UTC timestamp | Immutable ingestion time |
| `available_at` | UTC timestamp | Earliest usable time after configured delay |
| `forecast_issued_at` | UTC timestamp | Model decision cutoff |
| `delivery_start`, `delivery_end` | UTC timestamp | Half-open delivery interval |
| `target_observed_at` | UTC timestamp | Target-window completion plus verified publication delay |
| `product_id_original` | string | Unmodified vendor/exchange product identifier, critical for DST |
| `bidding_zone` | string | Primary value `DE_LU` |
| `data_kind` | enum | `observation`, `forecast`, `transaction`, `index`, or `synthetic_test` |

## Market and target fields

| Field | Unit | Definition |
|---|---|---|
| `execution_time` | UTC | Continuous trade match time |
| `price_eur_mwh` | EUR/MWh | Individual transaction price |
| `volume_mwh` | MWh | Executed energy; vendor MW fields must be duration-converted explicitly |
| `target_price_eur_mwh` | EUR/MWh | Declared future-window VWAP/official licensed index |
| `day_ahead_price_eur_mwh` | EUR/MWh | Day-ahead MCP available after auction publication |
| `intraday_auction_price_eur_mwh` | EUR/MWh | IDA MCP labeled by IDA1/2/3 |
| `observable_price_eur_mwh` | EUR/MWh | Last trade or completed rolling VWAP whose `available_at` is at/before issue |
| `trading_volume_mwh` | MWh | Volume in a completed backward-looking window |

## Fundamental/weather inputs

| Field | Unit | Economic meaning / condition |
|---|---|---|
| `load_forecast_mw` | MW | Latest load vintage available at issue |
| `wind_forecast_mw` | MW | Sum or calibrated aggregation of onshore/offshore available forecasts |
| `wind_onshore_forecast_mw`, `wind_offshore_forecast_mw` | MW | Technology-specific vintages |
| `solar_forecast_mw` | MW | Latest solar-generation forecast vintage |
| `conventional_available_mw` | MW | Capacity known available after applying dated outage messages |
| `cross_border_flow_mw` | MW | Lagged actual flow or forward schedule, clearly distinguished |
| `interconnector_available_mw` | MW | Available transfer capacity known at issue |
| `wind_speed_ms` | m/s | Archived weather forecast for declared hub height/grid aggregation |
| `wind_direction_deg` | degree | Circular weather forecast; encode sine/cosine for models |
| `shortwave_radiation_wm2` | W/m² | Irradiance forecast |
| `temperature_c` | °C | Weather forecast |
| `cloud_cover_pct` | % | Weather forecast |

## Derived feature groups

| Feature | Definition | Availability rule |
|---|---|---|
| `wind_ramp_mw` | `W(t,D)-W(t,D-15m)` for same issuance vintage | Both horizons in available vintage |
| `wind_penetration` | `W/L` | Forecasts available at issue; null if `L=0` |
| `historical_wind_error_mw` | old wind forecast minus realized wind | Realization must already be available at issue |
| `solar_ramp_mw`, `solar_penetration` | Analogous solar definitions | Same rule |
| `daylight` | deterministic local calendar indicator | Known in advance; preserve DST |
| `residual_load_mw` | `L-W-S` | All three from issue-time vintages |
| `residual_load_ramp_mw` | backward/delivery-horizon difference in residual load | Same vintage/availability contract |
| `demand_revision_mw` | latest load vintage minus preceding available vintage | Both publications at/before issue |
| `supply_margin_mw` | conventional available capacity minus residual load | Outage state and forecasts available at issue |
| `price_return` | difference of two observable past prices | Both windows complete before issue |
| `price_mean_k`, `price_volatility_k` | rolling mean/std of prices shifted one row | Never includes current/future target |
| `observable_id_da_spread_eur_mwh` | observable intraday price minus DA MCP | Both available at issue |
| interaction fields | products such as `wind × load`, `residual × conventional` | Components individually available |
| `weather_generation_interaction` | declared weather forecast × generation forecast | Same issue-time vintage policy |

Missing values remain explicit with cause fields (`no_trade`, `not_published`, `source_outage`,
`not_applicable`). Imputation parameters fit on training data only. Duplicate identity keys are
source-specific; exact duplicates may be reported/removed in processed copies but raw data is
immutable.

## Phase 2 issue snapshots

The Phase 2 trainer reads one row per DE-LU quarter-hour and uses the Phase 1 UTC timeline.
Include `bidding_zone=DE_LU`, `delivery_start`, `delivery_end`, `forecast_issued_at`,
`target_observed_at`, `target_price_eur_mwh`, and `data_kind`. A null target represents an
unavailable/no-trade label. Assemble issue snapshots using audited as-of joins. Each populated
raw predictor listed in `features/expert_inputs.py::INPUTS` requires its own
`<column>_available_at`. That timestamp is the latest availability of all upstream inputs
to the value. Preserve source, valid time, publication and vintage in provenance upstream.
The trainer rejects a populated feature missing timing evidence or published after issuance.

| Additional input | Meaning |
|---|---|
| `wind_prev_delivery_mw`, `solar_prev_delivery_mw`, `load_prev_delivery_mw` | Previous delivery quarter-hour forecasts available in the current snapshot, using comparable vintages |
| `wind_forecast_revision_mw`, `solar_forecast_revision_mw`, `demand_revision_mw` | Latest minus previous available forecast for the same delivery product |
| `historical_wind_error_mw`, `historical_solar_error_mw` | Previous forecast minus realization for a matched earlier period, with both already available |
| `wind_forecast_uncertainty_mw` | Archived ensemble or vetted pre-issuance uncertainty estimate |
| `import_available_mw` | Audited import capability consistent with conventional capacity and residual load; retain null if unavailable |
| `observable_price_event_time` | Time of last comparable trade or close of a completed comparable price window, no later than its availability |
| `transaction_count`, `trading_volume_mwh` | Count and energy volume in the audited completed trailing liquidity window |
| `bid_ask_eur_mwh` | Observable quoted bid-ask spread from a documented order-book feed |

Populate market snapshots with a consistent rule for product comparability and quote age.
Day-ahead auction prices may anchor the forecast after publication. The Phase 2 target is
the licensed continuous intraday index or an audited continuous-trade aggregation.
The [handoff](PHASE_3_HANDOFF.md) defines the prediction and outcome Parquet tables.

