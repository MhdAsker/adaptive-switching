# Adaptive switching architecture

An issuance record contains a unique forecast ID, UTC clock, delivery interval, five
predictions, observable reference, relevance and model version. An outcome record contains
the same ID, observable timestamp and realized price. Unknown prices have a null outcome.
If an explicit no-trade event is available, the engine can resolve the ID and skip learning.
A product with no outcome message stays pending in the persisted state.

Submit each timestamp once. The engine first validates the batch. At a shared UTC instant it
processes outcomes for earlier forecasts in forecast-ID order, then issuances in forecast-ID
order. A label must follow its own forecast and its target-window close. The default DE-LU
15-minute window closes at delivery minus 30 minutes. Other products can provide their own
window end. An event received with a clock older than the committed live state must be
quarantined or replayed from an earlier checkpoint. The offline event queue accepts unsorted
input and orders it by availability before replay.

Hard selection subtracts a cost from candidates other than the incumbent, then applies
hysteresis to the remaining advantage. A minimum holding time can defer switching. A missing
incumbent falls back immediately to the available expert with the highest score. During an
eligible drift response the minimum hold can be bypassed and the hysteresis decreases.
All missing experts produce a missing forecast. Eligibility and changes remain in the audit.

Soft weighting applies a masked, stabilized softmax to the score. It smooths against the
previous supported distribution, applies a floor only to available experts, and normalizes.
The Hedge alternative uses the same missing-forecast mask. Decision records contain the
component scores, costs, numeric change relative to the incumbent, rolling and exponentially
weighted errors, gate, priors, weights, response state and model/configuration versions.
`explain_decision` describes the measured score contributions. Outcome timestamps and prices
are recorded in a separate feedback table and joined only in offline evaluation.

The JSON checkpoint contains the clock, original pending predictions, resolved IDs, expert
errors, detector state, incumbents and mixture weights. Restore it before consuming later
timestamps and keep the already emitted decision log. Checkpoints retain all pending and
resolved identifiers for a replay and should be sized for the evaluation period.
