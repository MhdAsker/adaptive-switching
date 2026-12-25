# ID-AEP 2026 empirical protocol

## Estimand and chronology

Predict the continuous-trade-derived German **ID-AEP**, in EUR/MWh per Berlin
quarter-hour product, 60 minutes before delivery. The operational event clock is UTC.
ID-AEP's documented D+1 publication is modeled as availability at the beginning of
Berlin D+2. The current-product auction becomes eligible at Berlin delivery-day midnight.
For IFS weather, use the most recent archived 00 UTC initialization for the relevant
valid hour subject to at least eight hours of dissemination delay.

| Stage | Clock boundary | Use |
|---|---|---|
| Initial training | Market-only from 2023-01-01 UTC, weather from 2024-04-04 UTC, both ending before 2025-01-01 UTC | Fit candidate regressor recipes with mature labels |
| Recipe validation | 2025-01-01 through September 2025 UTC | Choose six comparable candidate XGBoost recipe trials per specialist and full baseline |
| Static and online validation | October through December 2025 UTC | Freeze best static specialist and nonnegative static combination using 2025 out-of-sample residuals; tune gate on December |
| Final fit | All eligible observations before 2026-01-01 UTC, subject to the selected lookback per model | Freeze expert models and analytical settings |
| Holdout | 2026-01-01 UTC through issuances for the last complete product day whose outcomes pass the 2026-12-25 13:00 UTC observation cut | Score causally, with identical products across principal policies |

The shorter weather and longer market-only specifications differ in available features
and fit history. Their result tables use the same test outcomes. Calendar and
weather-driven specialists remain distinct from true renewable-power and residual-load
experts. The forecast mixture may update weights and change its incumbent with released
losses. The fitted XGBoost models remain fixed during 2026.

## Estimation and contrasts

The validation budget examines XGBoost depth, learning rate, absolute or pseudo-Huber
loss, relevance weighting, stopping rounds, and one- or two-year lookbacks. Ridge,
available day-ahead, previous-day auction, delayed same-clock ID-AEP persistence,
pooled XGBoost, preselected static expert, equal weights and the static weighted
ensemble are comparators. Contemporary transaction persistence and recent-trade VWAP
require an event feed. Three gate settings span 12, 48, and 72 hours with different
smoothing, hysteresis, switching penalty and forgetting. Hard, soft, error-only,
fundamental-only, drift-aware, and delayed Hedge policies are reported.

The primary comparison family pairs B12 and B13 separately against pooled XGBoost
(B04), best static expert (B05), and fixed weighted ensemble (B07). Use identical
forecast IDs, daily HAC/Diebold–Mariano inference, circular day blocks of one, three and
seven days, and Holm adjustment over the six overall comparisons. Regime, weather
specification and monthly analyses are descriptive. The declared estimand and these
options are stored in the repository configuration. A frozen receipt fixes data
hashes, selected model recipes, static weights, and online settings before the 2026
replay and report.

Spread-focused XGBoost fits `ID-AEP minus eligible SDAC` and adds the available SDAC value
back at prediction time. Its support is restricted to eligible auction observations.
This exploratory model and paired rank and spread-direction metrics probe forecast
properties relevant to dispatch. Blockwise simultaneous dispatch forecasts and
realized trade regret require executable market inputs and are deferred.

## Local artifacts

The experiment stores raw checksums, prepared snapshots, model selections, model binaries,
per-issue predictions, release events, decision audits, paired results and monthly tables.
Only code and aggregate findings are tracked. Use the [reproduction guide](reproducibility_guide.md).
