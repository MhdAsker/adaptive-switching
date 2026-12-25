# Gridpulse Energy Intelligence Terminal

Gridpulse replays the project’s five forecasting experts, adaptive decision audit, and
battery backtest through a local FastAPI service and React interface. The terminal clock
shows Europe/Berlin time. Session dates and custom range inputs use UTC.

## Run locally

From the repository root, using PowerShell:

```powershell
python -m pip install -e ".[terminal,dev]"
npm.cmd --prefix terminal ci
npm.cmd --prefix terminal run build
python -m electricity_moe.terminal.demo_cache
python -m uvicorn electricity_moe.terminal.api:app --host 127.0.0.1 --port 8765
```

Open [Gridpulse](http://127.0.0.1:8765). Precomputing the three battery configurations is
optional. First use of an uncached configuration fits the demonstration experts and runs
the backtest, which can take about a minute. Subsequent sessions load cached Parquet tables
from `artifacts/terminal-demo`. For frontend development run
`npm.cmd --prefix terminal run dev` with the API already running.

Select a date or enter a custom range and press Play. The default opens during the first
demonstration day so the chart and decision audit already contain history. Use Restart
to begin at the left edge of the selected range. A case study replays from shortly before
its selected event. Presentation mode briefly pauses at recorded model changes and drift
alerts, then continues.

## Data modes and evidence

- **Demonstration** uses a fixed synthetic market scenario and 1, 2, or 4 MWh batteries
  rated at 1 MW. The data feeds the same XGBoost, adaptive replay, and HiGHS optimization
  code used for research. Simulated fills use an illustrative index proxy.
- **Historical replay** auto-registers the completed local ID-AEP run at
  `artifacts/phase6/idaep/final` as the default. It displays the ID-AEP index target,
  archived IFS features and the modeled D+2 release boundary. Battery execution and
  settlement are unavailable for this source.
- A selected Phase 3 development or final artifact directory can override that run.
  Supply a Phase 4 output with a matching forecast digest to expose its recorded dispatch
  and strategies. A Phase 2 output can contribute its saved SHAP summary. Historical
  index-proxy P&L requires an explicit market manifest declaration
  `settlement_uses_forecast_target: true` and a matching target release for the product.
  Enable the declaration only when the settlement proxy uses those same outcomes and their
  release timestamps. Modes, missing tables, and unavailable market streams are displayed.
- **Live data** requires a licensed live feed and is currently unavailable.

Set the relevant directories before launching the server:

```powershell
$env:MOE_TERMINAL_PHASE3 = 'C:\path\to\phase3\final'
$env:MOE_TERMINAL_PHASE4 = 'C:\path\to\phase4\final'
$env:MOE_TERMINAL_PHASE2 = 'C:\path\to\phase2'
```

Forecast samples appear as they are issued and targets only after their recorded or
modeled release. The ID-AEP chart places available points on the delivery-time axis. Orders,
fills, delivery, and settlement appear on their respective clocks. The strategy race
includes the recorded perfect-foresight bound as a hindsight benchmark when supported.
Uncertainty bounds appear only when the selected artifact explicitly marks them as
validated. Research displays saved tables, offers CSV evidence exports and SVG figures
for supported tables, and labels retrospective results with their data mode.

## Research Lab

Select **Research Lab** in the header to open six Phase 7 views. Forecast Performance
offers metric-specific rankings. Failure Analysis shows calibration, shift and error
diagnostics. Expert Arena separates forecasts and weights at issuance from outcomes
released later. Historical Replay adds Phase 7 traces and jumps to actual switches,
spikes, negative prices, large errors and drift. Before / After compares the frozen
Phase 6 experiment and day-ahead on matched products. Economic Research records the
evidence required for executable BESS returns and throughput.

The public aggregate tables load directly from `reports/phase7`. Timestamped expert rows,
largest-error details and 2026 historical day replay require the archived Phase 6 and
Phase 7 artifacts. A fresh clone can browse the public empirical tables without downloads.

[Performance screenshot](../docs/screenshots/phase7-performance.png) ·
[Failure analysis screenshot](../docs/screenshots/phase7-failures.png) ·
[Before / After screenshot](../docs/screenshots/phase7-before-after.png)

## Verify

```powershell
python -m pytest -q
npm.cmd --prefix terminal test
npm.cmd --prefix terminal run test:e2e
```

Run the end-to-end tests with the built terminal and backend running on port 8765. The
tests use installed Chrome on Windows when available. Run
`npx playwright install chromium` from `terminal` to install the fallback browser, or set
`MOE_BROWSER_EXECUTABLE` to a Chromium executable.
