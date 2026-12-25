# Day-ahead-anchored models

For products with an already-observable auction price, the supervised target is the realized ID-AEP minus the day-ahead price. Each expert predicts that spread. The forecast adds its predicted spread to the known auction price. The price from the auction can also be used as a covariate to learn conditional spread behavior.

The five experts retain distinct weather and price inputs for wind, solar, scarcity/temperature, momentum and multivariate conditions where admitted by the feature rules. The multivariate expert uses the same feature union and recipe as the pooled spread tree, so its predictions coincide with M05. The comparison also includes direct-price trees, direct and spread Ridge, a validation-weighted static spread mixture, and a recent-loss weighted spread mixture. All phase comparisons below score the same 32,748 forecast IDs.

| Forecast | MAE (€/MWh) |
|---|---:|
| Direct-price pooled tree, same Phase 7 recipe | 49.29 |
| Pooled spread tree | 42.12 |
| Day-ahead-anchored Ridge | 39.67 |
| Static spread ensemble | 41.63 |
| Adaptive five-spread mixture | 41.68 |
| Adaptive mixture with day-ahead and Ridge | 37.36 |
| Zero spread, leave the auction price unchanged | 36.83 |
| Causally shrunk spread | 36.74 |

The 42-day release-time loss gate was selected before the 2026 evaluation. In M10 the auction and anchored Ridge are two extra competitors alongside the five spread experts. The separate shrinkage rule adjusts the spread by a historical reliability coefficient bounded between zero and one. A zero coefficient leaves the auction price unchanged. On the matched 2026 panel it left 33.2% of products at the auction price and applied one quarter of the predicted spread to another 33.7%. The coefficient uses previously matured forecast errors only.

Within this exploratory sample, anchoring lowered the pooled tree error by €7.17/MWh. M10 approached day-ahead but still had higher MAE. Causal shrinkage lowered day-ahead MAE by €0.095/MWh, with a paired three-day block-bootstrap interval of [−€0.373, +€0.168]/MWh and Holm-adjusted HAC p = 1.00. Its RMSE was €149.68/MWh versus €149.36 for the auction. The MAE difference is inconclusive.

[Matched metrics](../reports/phase7/matched_dayahead.csv) · [Paired inference](../reports/phase7/before_after.csv) · [Shrinkage audit](../reports/phase7/shrinkage.csv) · [Feature ablations and schedules](PHASE_7_EXPERIMENT_RESULTS.md)
