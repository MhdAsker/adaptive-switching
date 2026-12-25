# Expert architecture

The five specialists share `BaseExpert` and the CPU histogram XGBoost regressor. Each class
selects columns from an explicit feature contract. Common controls are the last comparable
observable intraday price, the published day-ahead reference and local calendar fields.

| Expert | Main inputs | Intended conditions |
|---|---|---|
| Wind | Onshore, offshore, total wind, penetration, revisions, historical errors, wind speed and ramps, wind-adjusted load and price interaction | Wind supply is large or changes quickly |
| Solar | PV, irradiance, cloud, revisions, historical errors, daylight, solar elevation, ramps and solar-adjusted demand | Daytime oversupply and sunrise or sunset ramps |
| Scarcity | Demand and revisions, residual load and ramps, outages, capacity, imports, flows and temperature | High residual load and potentially tight supply |
| Momentum | Recent prices and exact time lags, spread, price changes, acceleration, EWMA, volatility, volume, counts, bid-ask and age | Rapid price changes and observable market activity |
| Interaction | Full union and explicit renewable, load, weather and volatility interactions | Multiple material fundamental drivers of similar strength |

The standard full XGBoost receives the same union as the interaction expert and uniform
training weights. This isolates mixed-regime weighting and gives the pooled model access to
interactions. A validation-selected zero weight strength is admissible. In that case the
interaction expert may empirically resemble the pooled model.

`fit(X, y, sample_weight=None)`, `predict(X)`, `save(path)` and `Class.load(path)` share the
same selected-column contract. Inputs are ordered internally, required columns and numeric
types are checked, and missing values retain XGBoost's missing routing. The feature builder
enforces timing before creating this matrix. See [training](model_training.md) and
[handoff](PHASE_3_HANDOFF.md).
