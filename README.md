# Adaptive Regime-Aware Mixture of Experts for German Intraday Electricity

This repository implements a point-in-time experiment for forecasting German continuous
intraday electricity prices and testing their value for battery dispatch. Five specialized
XGBoost models compete under a gate that uses fundamentals available at forecast issuance and
forecast errors available after target release. A separate rolling-horizon backtest compares
battery strategies under common execution and physical constraints. **Gridpulse** makes the
same models, decisions, and simulated trades inspectable in an interactive replay terminal.

**Evidence status.** Phase 6 evaluates real German **ID-AEP** prices using a delayed
publication model. The original ID1-style research target and executable battery P&L still
require licensed intraday transaction and execution evidence.

[Run Gridpulse](terminal/README.md) ·
[Reproduce the experiments](docs/reproducibility_guide.md) ·
[Methods manuscript (PDF)](output/pdf/adaptive-regime-aware-moe.pdf) ·
[Research assessment](docs/FINAL_RESEARCH_REPORT.md)

## Phase 7 exploratory results

The day-ahead auction price remained the strongest simple predictor of German ID-AEP.
On 32,748 matched 2026 products, spread-target training lowered pooled tree MAE from
**€49.29 to €42.12/MWh**. The unchanged auction price scored **€36.83/MWh**.
The best validation-selected five-expert architecture scored **€41.68/MWh** versus
**€46.68/MWh** for the Phase 6 adaptive mixture on the same products. Static spread
weights reached **€41.63/MWh**, slightly ahead of updating weights at each issuance.

Causal shrinkage reached **€36.74/MWh**. The paired 95% block-bootstrap interval for
its MAE difference versus auction was **[−€0.373, +€0.168]/MWh**. The data do not establish
an improvement over day-ahead. Phase 7 selected models using 2025 validation only. The
already examined 2026 data remain exploratory and 2027 is reserved for confirmation.
Real intraday battery P&L, charge/discharge usage and throughput remain unmeasured.

[Phase 7 assessment](docs/PHASE_7_RESEARCH_ASSESSMENT.md) ·
[Full experiment matrix](docs/PHASE_7_EXPERIMENT_RESULTS.md) ·
[Gridpulse Research Lab](terminal/README.md#research-lab) ·
[Dashboard screenshots](docs/screenshots)

## Phase 6 empirical result on German ID-AEP

The weather-enabled experiment scored **34,264** reserved forecasts issued from
**1 January to 23 December 2026**, 60 minutes before delivery. Forecasts used archived
IFS weather, eligible ENTSO-E day-ahead auction prices, and prior ID-AEP values whose
conservative publication clocks had passed. The five experts were refit with labels
available before 2026 and held fixed during the test.

| Forecast | MAE on all 34,264 products (€/MWh) |
|---|---:|
| Validation-selected static expert / pooled XGBoost | 48.45 |
| Validation-weighted fixed mixture | 48.23 |
| Combined adaptive soft | 47.22 |
| Equal-weight ensemble | 47.17 |
| Best individual expert on the replay (temperature/scarcity) | 45.71 |
| Ridge regression | 39.72 |

The adaptive soft policy improved MAE by **2.10%** against the fixed weighted mixture.
On the **32,748** products with an eligible day-ahead reference, its MAE was **46.68**,
against **36.83** for the day-ahead reference. The empirical target is a retrospectively
published market index. Historical execution, battery revenue and throughput remain
unmeasured. Gridpulse loads the historical forecast and release events when the empirical
artifacts are present.

[2026 forecast results](docs/2026_FORECASTING_RESULTS.md) ·
[Data acquisition](docs/REAL_DATA_ACQUISITION_REPORT.md) ·
[Feature availability](docs/FEATURE_AVAILABILITY_AUDIT.md) ·
[Empirical protocol](docs/EMPIRICAL_EXPERIMENT_PROTOCOL.md) ·
[2026 battery evidence](docs/2026_BESS_RESULTS.md) ·
[Phase 6 assessment](docs/EMPIRICAL_RESEARCH_ASSESSMENT.md)

## Results from the synthetic replay

The replay covers 288 quarter-hour delivery products from **19 to 21 November 2025 UTC**.
The trading policies use a common set of simulated market prices and execution assumptions.
All euro amounts are simulated under index-proxy execution. They represent one reproducible
scenario and exclude capital and financing costs.

### Does combining experts improve the forecasts?

All rows below use the same 288 observed targets. Lower error is better.

| Model or policy | MAE (€/MWh) | RMSE (€/MWh) |
|---|---:|---:|
| Wind expert | 10.04 | 12.89 |
| Solar expert | 13.61 | 16.50 |
| Scarcity expert | 10.86 | 13.48 |
| Momentum expert | 10.47 | 13.56 |
| Multivariate expert, selected before replay as the static expert (B05) | 10.33 | 13.37 |
| Pooled XGBoost (B04) | 10.69 | 14.17 |
| Persistence (B01) | 17.92 | 22.75 |
| Equal-weight ensemble (B06) | 8.83 | 11.36 |
| Fixed weighted ensemble (B07) | 8.55 | 11.21 |
| Combined hard selection (B12) | 10.46 | 13.38 |
| Combined soft mixture (B13) | 8.87 | 11.15 |
| Drift-aware soft mixture (B15) | 8.79 | 11.06 |

The soft mixture reduced MAE by **11.7% versus the wind expert**, which had the lowest
MAE among the five individual experts on this replay, and by **17.0% versus pooled XGBoost**.
It also beat the preselected static expert by **14.1%** on MAE. The fixed weighted ensemble
had lower MAE than either soft adaptive variant. Hard selection modestly improved on
pooled XGBoost and trailed the preselected static expert. The replay shows a benefit from
combining experts in this scenario, with a smaller and inconsistent benefit from updating
the weights online.

### Trading revenue, costs, and net P&L

The main comparison uses a **1 MW / 2 MWh** battery, 90% round-trip efficiency, a 10–90%
state-of-charge range, and a 50% initial state of charge. The optimizer runs every 15 minutes
over a four-hour horizon. The index proxy includes a €2/MWh bid–ask spread, €0.50/MWh
slippage and a €0.50/MWh fee on each side, and six seconds of order latency.
Degradation costs €5/MWh of physical throughput.

| Trading strategy | Gross sales (€) | Purchases (€) | Fees (€) | Degradation (€) | Inventory adjustment (€) | Net P&L (€) |
|---|---:|---:|---:|---:|---:|---:|
| Persistence (T03) | 1,892.35 | 1,134.09 | 30.83 | 86.34 | −4.42 | **636.67** |
| Pooled XGBoost (T04) | 2,452.39 | 1,883.39 | 37.19 | 87.26 | +31.15 | **475.70** |
| Preselected static expert (T05) | 2,461.55 | 1,880.70 | 37.07 | 78.88 | +19.29 | **484.19** |
| Equal-weight ensemble (T06) | 1,359.53 | 905.42 | 25.24 | 66.83 | −40.00 | **322.04** |
| Combined hard selection (T09) | 1,407.44 | 974.47 | 27.97 | 69.01 | −40.00 | **295.99** |
| Combined soft mixture (T10) | 1,418.49 | 966.12 | 25.74 | 66.83 | −40.00 | **319.81** |
| Drift-aware soft mixture (T13) | 1,396.57 | 941.72 | 25.98 | 69.20 | −40.00 | **319.67** |

Operating P&L is sales less purchases, fees, and degradation. Net P&L additionally values
the change in stored energy at €50/MWh. The soft mixture (T10) earned **€359.81 operating
P&L** before the **€40.00 inventory deduction**. It finished **€164.38 below** the
preselected static expert and **€155.89 below** pooled XGBoost. Persistence earned the
highest net P&L among policies using information available at decision time in the 2 MWh
demonstration despite its higher forecast MAE. The hindsight bound was **€1,143.20** under
the index-proxy assumptions.

### Battery throughput and utilization

Physical throughput is grid-side charge plus discharge. Equivalent full cycles divide
throughput by twice nameplate energy. Active intervals count delivery periods with physical
dispatch. Multiple fills can change the position for one product before delivery, so total
financial trading volume can exceed physical throughput.

| Trading strategy | Charge (MWh) | Discharge (MWh) | Throughput (MWh) | Equivalent cycles | Active intervals |
|---|---:|---:|---:|---:|---:|
| Persistence | 9.04 | 8.22 | 17.27 | 4.32 | 28.5% |
| Pooled XGBoost | 9.50 | 7.96 | 17.45 | 4.36 | 28.5% |
| Preselected static expert | 8.50 | 7.28 | 15.78 | 3.94 | 25.0% |
| Equal-weight ensemble | 6.64 | 6.73 | 13.37 | 3.34 | 23.6% |
| Combined hard selection | 6.87 | 6.94 | 13.80 | 3.45 | 22.9% |
| Combined soft mixture | 6.64 | 6.73 | 13.37 | 3.34 | 23.3% |
| Drift-aware soft mixture | 6.89 | 6.96 | 13.84 | 3.46 | 24.3% |

The soft mixture dispatched the battery in **67 of 288 intervals**. It averaged **37.4%
state of charge**, ended at **10.0%**, and recorded **0.70 MWh** of efficiency losses. The
simulator recorded **275 fills from 278 orders**.

For example, the soft strategy filled a **0.25 MWh buy** at **09:30:06 UTC on 20 November**
for 10:30–10:45 UTC delivery. Its eventual simulated settlement price was **−€85.46/MWh**,
so the purchase generated a **€21.37 credit** before fees and degradation. At delivery, stored
energy increased from **1.56 to 1.80 MWh**, after charging losses.

### How the battery size changes the result

All three capacities use the same scenario and a 1 MW power limit. The benchmark column
shows the highest net P&L among persistence, pooled XGBoost, and the preselected static expert.

| Battery | Soft mixture net P&L | Soft mixture throughput | Preselected static expert net P&L | Strongest benchmark net P&L |
|---|---:|---:|---:|---|
| 1 MWh | €249.79 | 12.47 MWh | €158.17 | €158.17 (static expert) |
| 2 MWh | €319.81 | 13.37 MWh | €484.19 | €636.67 (persistence) |
| 4 MWh | €1,236.19 | 29.34 MWh | €1,113.43 | €1,336.71 (persistence) |

The soft mixture earned **€91.62 more** than the preselected expert at 1 MWh and
**€122.76 more** at 4 MWh. Persistence earned more at 4 MWh. The capacity-dependent ranking
is a reason to compare forecasting and dispatch metrics separately.

To reproduce the figures, run `python -m electricity_moe.terminal.demo_cache`. In Gridpulse,
select **Demonstration** and the relevant battery size, then open **Research → Forecast
accuracy** or **Research → Battery economics** and export the CSV. The underlying run stores
quarter-hour dispatch and settled fills alongside the summary. [Terminal setup](terminal/README.md)

## Research workflow

![Research workflow from timestamped market and fundamental inputs through forecasting, adaptive selection, and battery evaluation](paper/figures/research_architecture.svg)

## Research questions

1. Do wind, solar, scarcity, market-dynamics, and interaction experts exhibit different
   conditional accuracy across regimes identifiable at issuance?
2. Do combined hard selection and soft weighting reduce paired absolute forecast error
   relative to pooled XGBoost and the validation-selected static expert?
3. Do forecast differences translate into higher inventory-adjusted simulated battery P&L
   under matched execution rules, costs, and asset constraints?

The confirmatory forecast family comprises four comparisons on a reserved chronological
period. Regime, drift, and sensitivity analyses are exploratory. The economic hypothesis is
evaluated separately because trading outcomes also depend on timing, liquidity, reversals, and
remaining battery flexibility. [Research hypotheses](docs/research_hypotheses.md) ·
[Statistical evaluation](docs/statistical_evaluation.md)

## Target and information set

For a 15-minute delivery product beginning at $D$, the forecast is issued at $t=D-60$ minutes.
The primary target is a reconstructed ID1-style volume-weighted price in EUR/MWh. It uses
eligible continuous trades for that product executed in $[D-60\mathrm{m}, D-30\mathrm{m})$.

$$
y_D=\frac{\sum_{j\in\mathcal T_D}p_jv_j}{\sum_{j\in\mathcal T_D}v_j},
\qquad \mathcal T_D=\{j:\; D-60\mathrm{m}\le\tau_j<D-30\mathrm{m}\}.
$$

An untraded window yields a missing target. Each feature must have
`available_at <= forecast_issued_at`, including forecast vintage selection and the last
observable comparable intraday price. The online learner can use an outcome only at or after
`target_observed_at`, which accounts for target completion and publication delay. The pipeline
uses timezone-aware UTC for chronology and Europe/Berlin for market calendars and display.
The reconstructed target and any licensed official index retain their own methodology and
provenance. [Forecast timing contract](docs/forecasting_problem.md) ·
[Data dictionary](docs/data_dictionary.md)

## Forecasting and adaptation

| Expert | Main inputs | Hypothesized relevance |
|---|---|---|
| Wind | Onshore and offshore forecasts, penetration, revisions, ramps | Large or rapidly changing wind supply |
| Solar | PV forecasts, irradiance, daylight, revisions, ramps | Daylight oversupply and sunrise or sunset ramps |
| Scarcity | Load, residual load, outages, capacity, imports | Tight forecast supply conditions |
| Momentum | Observable price lags, spread, volatility, trade activity | Rapid market moves and changing liquidity |
| Multivariate | Feature union and explicit cross-market interactions | Simultaneous or interacting fundamental drivers |

Each expert has an explicit feature contract and can use regime-relevance sample weights
estimated on training data. The pooled XGBoost comparator has access to the feature union
and uses uniform training weights. At each issuance, the online selector blends eligible
recent expert loss with an earlier out-of-sample prior. The blending weight is
$\rho_{k,t}=n_{k,t}/(n_{k,t}+\kappa)$ for $n_{k,t}$ eligible observations. The default score
combines negative scaled loss with log fundamental relevance after normalization.

- **Hard selection** applies switching costs, hysteresis, and minimum holding rules.
- **Soft weighting** uses normalized weights over available experts and can smooth updates.
- **Drift-aware variants** use recorded CUSUM state to adjust response settings. The audit
  logs relevance, eligible losses, priors, weights, penalties, and detector state.

The experiment also includes persistence, fixed ensembles, error-only and fundamental-only
policies, and delayed Hedge. [Expert architecture](docs/expert_architecture.md) ·
[Online methodology](docs/online_learning_methodology.md) ·
[Drift methodology](docs/concept_drift_methodology.md)

## Evaluation design

| Stage | Design | Outputs |
|---|---|---|
| Forecast development | Availability-aware feature construction, purged chronological folds, and inner validation | Out-of-sample expert forecasts, model metadata, and specialization diagnostics |
| Adaptive replay | Delayed target release, development-only policy selection, and a frozen specification for the reserved period | Issued forecasts, outcomes, decision audits, and paired forecast tests |
| Battery replay | Shared constraints and cost rules, rolling optimization, and timestamped order, fill, delivery, and settlement events | Dispatch, coverage, P&L, and paired economic comparisons |

MAE is the primary loss. Paired comparisons report coverage, effect sizes, dependence-aware
uncertainty, and Holm-adjusted results. The implementation uses day-block bootstrap intervals
and a Diebold–Mariano comparison with HAC variance estimation. RMSE, directional accuracy,
negative-price errors, and extreme-price diagnostics supplement MAE. Development records fix
the analysis choices before the final period is scored.
[Backtesting protocol](docs/backtesting_protocol.md) ·
[Forecast statistics](docs/statistical_evaluation.md)

The BESS optimizer uses a rolling-horizon SciPy/HiGHS program with power and energy limits,
charge and discharge efficiency, existing commitments, and inventory valuation. The execution
simulator distinguishes quote-based fills from an index proxy and applies configurable
latency, fees, slippage, and liquidity assumptions. Net simulated P&L is sales less purchases,
fees, and degradation, with an adjustment for the change in stored energy. The perfect-foresight
strategy is a hindsight benchmark. [Battery model](docs/bess_mathematical_model.md) ·
[Execution model](docs/trading_execution_model.md) ·
[Economic evaluation](docs/economic_evaluation.md)

## Run Gridpulse locally

Python 3.11 or later and Node.js 22 or later are suitable for the local build. From the
repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,terminal]"
npm.cmd --prefix terminal ci
npm.cmd --prefix terminal run build
python -m uvicorn electricity_moe.terminal.api:app --host 127.0.0.1 --port 8765
```

Open [Gridpulse on localhost](http://127.0.0.1:8765). Press Play to watch prices become
observable, expert contributions change, and simulated orders progress to delivery and
settlement. Inspect the decision math, compare strategies, or open a case study. The
demonstration fits the experts on deterministic synthetic inputs and caches the results on
first use. Precompute all three battery sizes with
`python -m electricity_moe.terminal.demo_cache` when preparing a presentation.

Historical replay automatically discovers a completed local Phase 6 ID-AEP run. It also
supports manually registered Phase 3 artifacts with matching Phase 4 results when available.
Research tables include provenance and support CSV export, with SVG figures for supported
tables. [Terminal configuration and artifact registration](terminal/README.md)

## Reproduce and verify

For empirical work, obtain authorized transaction or official index data, archived
fundamental vintages, and quote/depth data for execution simulation. Keep licensed inputs and
generated runs in ignored local paths. Start with the [data availability audit](docs/data_availability_audit.md)
and follow the [reproduction guide](docs/reproducibility_guide.md) for audited input schemas,
chronological cutoffs, frozen specifications, and final artifact generation.

```powershell
python -m pytest -q
python -m ruff check .
npm.cmd --prefix terminal test
npm.cmd --prefix terminal run test:e2e
```

Run the browser tests while the built terminal is serving on port 8765. Tests verify software
behavior, including delayed outcomes, backward seeking, strategy controls, and exports.
They do not estimate market performance. [Browser test setup](terminal/README.md#verify)

| Path | Contents |
|---|---|
| [`src/electricity_moe/`](src/electricity_moe/) | Ingestion, features, modeling, backtesting, trading, and the terminal API |
| [`configs/`](configs/) and [`scripts/`](scripts/) | Experiment specifications and reproducible command-line entry points |
| [`terminal/`](terminal/) and [`dashboard/`](dashboard/) | Gridpulse terminal and the artifact analysis dashboard |
| [`docs/`](docs/) and [`paper/`](paper/) | Methodology, data requirements, bibliography, and manuscript sources |
| [`tests/`](tests/) | Python test suite for causal processing and replay |

For citations, use the [methods manuscript](output/pdf/adaptive-regime-aware-moe.pdf) and
record the Git commit used for a run. Related work and source provenance are documented in
the [literature review](docs/literature_review.md) and [bibliography](docs/research_references.bib).
