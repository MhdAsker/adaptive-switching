# Baseline comparison

| Comparator | Definition |
|---|---|
| Persistence | Latest observable comparable continuous intraday price available at issuance |
| Day-ahead | Published DE-LU day-ahead clearing price aligned to the delivery product |
| Full XGBoost | Unweighted full feature union including explicit interactions, with inner chronological loss and hyperparameter search |
| Ridge | Full feature union, training-only imputation and scaling, tuned L2 penalty |
| Equal weight | Arithmetic mean of the five expert forecasts |
| Single static expert | Expert with the lowest first-fold inner-validation MAE, with identity fixed across outer folds |
| Hindsight oracle | Lowest absolute error among the five experts for each realized price, evaluated on validation for switching headroom |

Baseline statistics are pending real continuous intraday data. The runner reports MAE, RMSE,
median absolute error, signed bias, direction relative to persistence, precision/recall/F1 for
negative prices, and extreme MAE/RMSE. Missing predictions reduce model-specific coverage.
The all-model paired panel keeps the same supported rows for every comparison.
The hindsight gap and winning frequencies are diagnostics. An oracle choice requires the
realized target and is excluded from the issuance predictions.
