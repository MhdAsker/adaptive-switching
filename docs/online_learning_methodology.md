# Online learning methodology

For issuance \(t\), the engine receives five forecasts, their Phase 2 fundamental relevance
values and an optional observable reference. At clock \(u\) a label enters the information
set only when its release time \(\tau_t\leq u\). Errors are realized minus issued price,
in EUR/MWh. Every loss uses the prediction stored under the original forecast ID.

The tracker stores absolute, squared and signed errors, count, update age, rolling MAE/RMSE,
direction relative to the stored reference, and EWMA absolute error. Windows operate on
release time or the count of available forecasts per expert. The time-based EWMA gain is
\(1-\exp(-\Delta t/\tau)\). A simultaneous batch supplies the mean per-expert loss to the EWMA.
The tracker never adds missing predictions or missing prices to accuracy counts. Horizons
and issue products may overlap. The replay pools feedback across the declared comparison
sample and keeps hard incumbents and previous mixture weights per stream.

Priors use eligible earlier out-of-sample forecast/label pairs. The conditional form shrinks
hour, weekday, season and relevant regime buckets toward pooled historical MAE using ten
global pseudo-observations per bucket. The historical-best form favors the validation winner on
global MAE. Uniform initialization gives every expert the same loss. Default state persists
overnight. A comparison arm resets the performance and selection state on Berlin day changes,
while pending forecasts and duplicate protection persist.

Blend recent and prior loss using \(n/(n+\kappa)\), with \(n\) counted per expert. Divide by the
shared median of eligible absolute errors, floored at 1 EUR/MWh. The default score combines
negative scaled loss with log softmax-transformed relevance. Missing relevance is set to the
mean of the other available scores for gating and logged as missing at issuance. Relevance
scores express relative suitability. Probability calibration has not been performed.

The time-window sensitivity grid covers 1, 3, 6, 12, 24 and 48 hours and 7 days.
The runner also examines count windows, EWMA gains, decay time constants, prior strength and
other decision parameters one at a time on development. The operational history cap defaults
to 20,000 observations per expert. Confirm that it covers the desired window at the deployed
product frequency.

The Hedge comparator uses past-release scale, caps loss at five scaled units and treats missing
expert losses as the contemporaneous observed-expert mean. Fixed share returns some mass to
all five experts. The gate adds the log currently available fundamental weight. Delayed and
irregular feedback, changing market conditions, and time-varying expert availability motivate
validation under replay. The project claims no regret bound for this implementation.
