# Forecasting problem and temporal contract

## Primary estimand

Let `D` be a 15-minute product's delivery start in UTC and let the forecast issue time be
`t = D - 60 minutes`. For licensed transactions `j` for that product with execution time
`tau_j` in `[D-60m, D-30m)`, price `p_j` (EUR/MWh), and energy volume `v_j` (MWh), define

\[
y_{D}^{ID1*}=\frac{\sum_{j:\,D-60m\le\tau_j<D-30m}p_jv_j}
{\sum_{j:\,D-60m\le\tau_j<D-30m}v_j}.
\]

The forecast is

\[
\hat y_{t,60m}=f_{\theta_t}(X_t),\qquad X_t\in\mathcal F_t,
\]

where `F_t` is the information actually available at issuance. `ID1*` means a reconstructed
ID1-style VWAP; it must not be presented as the official EPEX index unless the licensed field
and methodology are official.

The target contains no pre-issuance transactions: it is a future aggregation beginning at
issuance. It becomes complete at D-30m. If the vendor publishes it with delay `delta`, then
`target_observed_at = D-30m+delta`; only then may its loss update an online gate. A transaction
feed can reveal partial target information earlier, but partial values must not train against
the final target.

If the window contains no trades, the target is missing—never forward-filled. The no-trade
event and price conditional on trading are separate outcomes.

## Horizon choice

| Horizon to delivery | Assessment |
|---|---|
| 15 minutes | Operationally attractive but the current German official ID1/ID3 window is already complete at D-30m; a D-15 forecast needs a different transaction/execution target and high-quality real-time microstructure data. Local gate closure/latency may leave little feasible action time. |
| 30 minutes | At D-30m, official ID1 is observed, so predicting that same index is nowcasting a known value. A later execution-price target is possible but requires order-book data and a dated gate-closure model. |
| 60 minutes | Chosen. At D-60m the entire ID1 window is future, while the D-30m completion leaves a potential execution interval. It supports four 15-minute issuance/product steps and delayed online updates. |

The choice is conditional on acquiring licensed ID1 or transactions. Open historical coverage
alone does not make the target feasible.

## Timestamp vocabulary

- **Event timestamp:** physical/reference time a measurement or forecast value describes.
- **Forecast issuance timestamp (`forecast_issued_at`):** instant the model prediction is
  frozen; defines the information set.
- **Data publication timestamp (`published_at`):** provider-declared release instant/version.
- **Data availability timestamp (`available_at`):** earliest instant the research/trading
  system could consume it, including conservative provider/network/processing delay.
- **Trade execution timestamp:** instant a buy/sell match occurs.
- **Delivery start/end:** UTC interval over which energy is physically delivered; end is start
  plus 15 minutes for the primary product.
- **Target observation timestamp (`target_observed_at`):** aggregation-window completion plus
  verified publication/ingestion delay.

For every feature row, require `available_at <= forecast_issued_at`. Event time alone is never
proof of availability. For each online update at time `u`, require
`target_observed_at <= u`.

## Vintage selection and revisions

Forecast documents must be stored immutably with initialization, publication, retrieval,
valid/event time, and version. For each issue/product pair choose

\[
v^*(t)=\arg\max_{v}\{available\_at_v: available\_at_v\le t\}.
\]

Revised or realized wind/solar/load after `t` is prohibited. Historical forecast error may be
used only when both the old forecast and its corresponding realization had become available
by `t`.

## UTC and daylight saving time

All joins, windows, and durations use aware UTC instants. `Europe/Berlin` is used only for
market calendar features and presentation. Spring days contain 23 local hours and autumn days
25; repeated local times require a UTC offset or exchange product identifier. Naive local
timestamps are rejected because `02:15` can be nonexistent or ambiguous. Never assume a fixed
96 quarter-hours per local delivery day: there are 92/96/100 on DST transition/normal days.

## Actionability and later execution

At D-60m, features and the prediction are frozen. The target finishes at D-30m; a Phase 2
policy could then trade before the applicable local closure, subject to real latency and
liquidity. This design evaluates a reference price, not guaranteed fill profit. If the eventual
decision must be made at D-60m rather than D-30m, the target should instead represent an
executable post-decision price/cost and must be re-approved.

## Validation protocol

Chronological folds must ensure all training labels satisfy
`target_observed_at <= training_cutoff`. Purge overlapping target windows when a validation
origin could share transactions with training. Transformations, regime thresholds, feature
selection, and tuning fit on training only. Actual dates will be set only after licensed data
coverage and structural breaks are audited; the final holdout remains untouched.

