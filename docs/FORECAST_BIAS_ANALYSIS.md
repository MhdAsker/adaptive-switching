# Forecast bias analysis

Phase 6 underestimated German ID-AEP as prices rose in late 2026. Its adaptive soft forecast went from a bias of −€12.59/MWh in January–July to −€58.60/MWh in August–December. On the common day-ahead panel, bias was −€30.39/MWh for the Phase 6 soft mixture, −€33.41 for the new direct-price tree, −€23.47 for the otherwise comparable spread-target tree, and −€6.36 for the day-ahead price itself.

## Online protocol

A positive update raises the forecast. At issuance the correction uses actual minus predicted residuals that have already crossed the modeled D+2 publication boundary. Compare rolling mean, rolling median, exponentially weighted errors, regime-conditioned correction, and day-ahead-anchored correction with an uncorrected forecast. Candidate adaptation periods are 7, 28 and 90 days. The configuration is selected on pre-2026 validation. The method-by-method sensitivity table shows each family's historical choice, including the direct-price comparison. The production study’s five-spread ensemble selected no correction. M09 therefore equals the original static mixture on the frozen run.

The direct-price 28-day rolling median reduced 2026 MAE from €49.29 to €44.25/MWh and changed bias from −€33.41 to −€13.00/MWh. Negative-price F1 fell from 0.632 to 0.338. The correction offsets a sustained level error but inherits a delay and applies backward-looking evidence during a change in conditions. Its direct-tree result remained weaker than simple day-ahead. Bias near zero also has little diagnostic power by itself. Ridge had matched bias of +€0.34/MWh and MAE of €39.49/MWh.

| Static spread correction sensitivity | Validation MAE | 2026 MAE | 2026 bias |
|---|---:|---:|---:|
| None | 26.81 | 41.63 | −22.98 |
| Mean | 27.93 | 39.88 | −6.11 |
| Median | 26.84 | 39.61 | −13.63 |
| Exponential | 27.85 | 40.09 | −5.41 |
| Regime-specific | 28.52 | 40.00 | −5.37 |
| Anchor with exponential correction to day-ahead | 28.32 | 37.78 | −1.95 |

Validation selected 90 days within each correction family. The 2026 sensitivity gains did not change the frozen choice.

Chronological replay labels corrective adjustments at issuance. It reveals the associated gains or losses only when the outcome becomes observable. The final-quarter errors and raw replay are retained locally and excluded from the public exports.

[Correction sensitivity](../reports/phase7/bias_methods.csv) · [Frozen development scores](../reports/phase7/validation.csv) · [Matched results](../reports/phase7/matched_dayahead.csv) · [Condition-stratified errors](../reports/phase7/condition_errors.csv)
