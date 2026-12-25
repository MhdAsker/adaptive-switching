# Adaptive Regime-Aware Mixture of Experts for German Intraday Electricity

This repository implements a point-in-time experiment for forecasting German continuous
intraday electricity prices and testing their value for battery dispatch. Five specialized
XGBoost models compete under a gate that uses fundamentals available at forecast issuance and
forecast errors available after target release. A separate rolling-horizon backtest compares
battery strategies under common execution and physical constraints. **Gridpulse** makes the
same models, decisions, and simulated trades inspectable in an interactive replay terminal.

**Evidence status.** The forecasting, replay, and optimization pipeline is implemented and
tested on controlled inputs. The project still requires authorized continuous intraday targets,
archived forecast vintages, and dated execution evidence to estimate out-of-sample forecast or
trading performance. The terminal includes a prominently labeled synthetic demonstration.

[Run Gridpulse](terminal/README.md) ·
[Reproduce the experiments](docs/reproducibility_guide.md) ·
[Methods manuscript (PDF)](output/pdf/adaptive-regime-aware-moe.pdf) ·
[Research assessment](docs/FINAL_RESEARCH_REPORT.md)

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

Historical replay reads saved Phase 3 artifacts and matching Phase 4 artifacts when
registered. Research tables include provenance and support CSV export, with SVG figures for
supported tables. Live mode is unavailable in this repository. [Terminal configuration and
artifact registration](terminal/README.md)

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
