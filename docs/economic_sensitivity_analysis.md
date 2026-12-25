# Economic sensitivity analysis

Development selects the shared optimization horizon from 1, 3, 6, 12 and 24 hours using
the static XGBoost policy. Equal economic scores favor the shorter horizon. Only forecasts
available on the decision clock can price products within that maximum. Fixed terminal,
minimum terminal and inventory-valued policies are configurable. Changes in forecasting
lead or adaptation require an independently validated forecast stream with matching timestamps.

The one-at-a-time scenario grid varies 1/2/4-hour energy-to-power ratio, 0.5/1/2 MW power,
SOC limits, round-trip efficiency, throughput charges, inventory marks, fees, slippage,
latency, decision cadence, horizon and conservative margins. Quote mode varies visible-depth
participation. Index mode varies assumed spread and partial fills. A nonzero risk margin
adds a per-leg reservation cost in the optimizer while financial settlement still uses
actual simulated fees and slippage. Interval-aware decision costs require a separate
chronologically validated interval source. Expert disagreement alone cannot activate them.

The software reports discrete brackets when adaptive gain relative to T04 changes sign
across observed scenario settings. It does not assume monotone responses or interpolate
thresholds with no evidence. Sensitivity runs are on development in the reproducible CLI.
The economic holdout uses the frozen configuration. No empirical sensitivity curves or
break-even estimates were produced.
