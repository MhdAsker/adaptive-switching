# Ablations and sensitivity

Empirical estimates are unavailable. The runner compares a complete delayed-feedback policy
with variants omitting the recent-loss term, fundamental gate, informative historical prior,
drift response, switching cost, hysteresis or weight smoothing. A cloned pooled forecast in
all five expert slots tests the role of forecast diversity. Rerun Phase 2 to produce the
issuance-only variant export. It supplies unweighted specialized forecasts and full-feature
weighted and unweighted forecasts for separating model specialization from adaptation.
The runner reports missing coverage when a variant cannot make an eligible forecast.

For each paired ablation and fold, the tables keep candidate MAE, complete-policy MAE,
absolute and relative differences, sample sizes, runtime, switching activity and weight
turnover. Sensitivity is a one-at-a-time validation screen covering 1–168 hour windows,
count windows, exponential decay, learning rate, relevance and error multipliers, prior
strength, switching controls, smoothing, temperatures, weight floors, fixed share, and
detector sensitivity. Ranking uses the same covered observations across candidates. The
development ranking is descriptive and is assessed separately on the reserved interval.
