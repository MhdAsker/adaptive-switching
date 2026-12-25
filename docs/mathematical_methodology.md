# Mathematical methodology

For delivery start \(D\), issuance is \(t=D-60\mathrm{m}\), and the target is the volume-weighted
continuous-trade price in \([D-60\mathrm{m},D-30\mathrm{m})\) for that quarter-hour delivery.
Publication and processing may further delay the label. An untraded window yields a missing
target. Phase 2 uses the Phase 1 timing and price definition.

Each expert estimates \(\hat y_{t,60}^{(k)}=f_k(X_t^{(k)};\theta_k)\) with information available
at issuance. Training minimizes the sum of weighted point losses plus XGBoost regularization.
For error \(e=\hat y-y\), the objectives are squared error \(e^2/2\), absolute error
\(|e|\), and pseudo-Huber
\(\delta^2(\sqrt{1+(e/\delta)^2}-1)\). The pseudo-Huber scale is the training target IQR with
a floor of 1 EUR/MWh. Tree fitting starts from the training median. Squared error puts more
emphasis on extreme errors, absolute loss targets the conditional median, and pseudo-Huber
smooths the transition between quadratic and linear behavior. L1 is the provisional standalone
default. The pooled inner validation selects the common objective for a fold by MAE.
[XGBoost objectives and Huber parameter](https://xgboost.readthedocs.io/en/release_3.2.0/parameter.html#learning-task-parameters).

Use delivery forecasts \(L,W,S\) from the issuance snapshot. Penetrations divide generation
by positive load plus \(10^{-6}\). Ramp differences subtract the forecast for the previous
quarter-hour from the same issuance snapshot, using comparable vintages. Residual load is
\(RL=L-W-S\). The margin proxy is \(C+I-RL\) when both conventional availability \(C\) and
defensible import capability \(I\) exist. Outage coverage, dispatch constraints, flows,
reserve requirements and foreign supply can affect its interpretation. Residual load
measures demand net of forecast wind and solar.

Momentum uses price differences between observed snapshots at exact UTC lags, in EUR/MWh.
Volatility is the sample standard deviation of available 15-minute changes within the preceding
hour. The available-price EWMA uses a 30-minute half-life. Stale observations retain their age
and provider-defined comparability. Separate trade count and volume describe liquidity.

Interaction inputs include wind × load, solar × residual load, residual load × volatility,
renewable penetration × volatility, and wind × wind speed. Solar geometry approximates
daylight and elevation at 51°N, 10°E independently of weather.

Directional accuracy compares the sign of forecast and realized differences from the latest
observable comparable intraday reference, with zero as a distinct direction. Extremes fall
strictly below the training 5th or above the 95th percentile of each fold. The hindsight
oracle minimizes absolute expert error per observed label. Ties follow the registered expert
order. Its MAE gap measures retrospective headroom for hard switching.

Phase 3 estimates scaled expert loss from outcomes released by the current clock and blends
it with earlier out-of-sample priors. Suitability is a sum of negative scaled loss and
log normalized relevance. Hard selection applies switching penalties and hysteresis.
The soft policy uses masked softmax weights with optional smoothing. See
[online methodology](online_learning_methodology.md) for the update equations and clocks.
