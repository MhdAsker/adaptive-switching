# Phase 1 report

Date: 25 December 2026

## Readiness summary

The repository foundation, verified desk research, temporal data contract, modular ingestion,
feature infrastructure, chronological validation, guarded EDA, and automated leakage tests are
complete. Phase 2 is **conditionally ready for data onboarding, not model training**. Training
must wait for a licensed continuous-intraday dataset and researcher approval of target/index
methodology, coverage, and execution assumptions.

## Completed work

- Reviewed 15 verified core publications across electricity-price forecasting, German
  intraday modeling, regime switching, mixture-of-experts, dynamic selection, online learning,
  drift, renewable uncertainty, and BESS use.
- Documented German day-ahead, IDA1/2/3, and continuous markets and separated auction MCP,
  individual trade prices, custom VWAP, IDFull, ID3, and ID1.
- Selected a conditional 60-minute horizon and formalized a 15-minute ID1-style target over
  `[D-60m,D-30m)`.
- Audited EPEX, ENTSO-E, SMARD, Energy-Charts, Open-Meteo, German TSOs, EEX/REMIT, and ERA5.
- Built typed provenance/contracts, immutable content-addressed caching, retrying HTTP and
  local CSV/Parquet ingestion, and an explicit licensed-EPEX adapter.
- Implemented UTC/DST handling, configurable delays, forecast-vintage selection, backward
  availability joins, schema/duplicate/missing checks, and unit normalization.
- Implemented ID1-style VWAP construction that excludes pre-issuance transactions and leaves
  no-trade targets missing.
- Implemented leakage-safe wind, solar, residual-load/scarcity, market-dynamics, and
  interaction features.
- Implemented expanding/rolling walk-forward splits, label-observability checks, final
  holdout isolation, purge gaps, and explicit interval-overlap purging.
- Added publication-quality EDA entry points that reject synthetic/day-ahead/proxy targets.
- Added validated YAML loading, structured JSON logging, reproducible packaging, and usage
  instructions.

## Verified findings

1. The current EPEX German index methodology defines ID3 over D-180 to D-30 and ID1 over D-60
   to D-30 for 15/30/60-minute continuous products.
2. Pan-European IDAs clear at three stated times and yield auction prices; they are not
   continuous-trade prices.
3. ENTSO-E distinguishes day-ahead, intraday, and current wind/solar forecast processes and
   document versions; this does not by itself guarantee an easily retrievable point-in-time
   archive of every vintage.
4. Open sources provide rich fundamentals and day-ahead prices, but the primary continuous
   intraday target requires licensed EPEX/vendor data.
5. The closest empirical literature uses static regularized/econometric/neural ensembles or
   probabilistic trajectory models. The proposed integration is a candidate research gap, not
   an established novelty claim.

## Data actually obtained

No external empirical data was downloaded. No EPEX license/file or ENTSO-E token was supplied,
and the instruction prohibited unauthorized large/paid downloads. The only generated data are
small, explicitly synthetic test fixtures. They are not research evidence. Consequently, no
empirical chart, accuracy result, price statistic, or economic result is reported.

## Test and quality results

Final local environment: Python 3.12.3.

- `python -m pytest -q`: **26 passed**.
- `python -m pytest --cov=electricity_moe --cov-report=term-missing -q`: **72% statement
  coverage** overall; core timestamp/as-of modules are 95–96%, while live HTTP/EDA branches
  remain intentionally less covered without external data.
- `python -m ruff check .`: **all checks passed**.

Test coverage includes naive timestamp rejection, both DST transitions, 23/25-hour days,
as-of joins, forecast vintages, configurable delays, target observability, schema validation,
missing values, duplicates, unit conversion, target aggregation, chronological and final
holdout splits, overlap purging, licensed-source blocking, EDA blocking, and an adversarial
future-fundamental injection that is rejected.

## Assumptions

- The official/licensed methodology valid for each historical date can be mapped to versioned
  transaction filters.
- `available_at` includes a conservative operational delay; provider publication time alone is
  insufficient when dissemination timing is unknown.
- A 60-minute issuance can support a reference-price forecast and later decision at D-30, but
  this does not establish fill feasibility.
- Price is EUR/MWh, power MW, and executed energy MWh after explicit duration conversion.

## Known limitations and unresolved issues

1. Obtain licensed German 15-minute transactions and official ID1/ID3/IDFull for reconciliation.
2. Confirm academic derived-data/redistribution rights and whether artifacts may include
   aggregates or only code.
3. Establish exact sample dates from coverage, missingness, and rule changes; do not copy the
   placeholder duration settings into a final experiment blindly.
4. Audit historical methodology changes, trade corrections/cancellations, product identifiers,
   and DST conventions.
5. Determine whether ENTSO-E/TSO APIs preserve all revisions; otherwise start prospective
   snapshotting or obtain a vintage archive.
6. Calibrate publication/dissemination delays using repeated live pulls.
7. Define weather spatial aggregation and model-run availability lags; Open-Meteo's recent run
   archive may limit sample overlap.
8. License order-book or defensible liquidity data before claims about bid/ask spread, fills,
   or BESS profitability.
9. Pre-register primary metrics, hypothesis family, multiple-testing correction, benchmarks,
   gate candidates, crisis handling, and final holdout before scoring.
10. Complete formal database search and citation chaining before claiming novelty.

## Decisions requiring researcher approval

- Official ID1 field versus reconstructed ID1-style VWAP, and the precise no-trade policy.
- Whether prediction is consumed at D-60 or D-30; this changes the decision target.
- Vendor, license, sample period, market-design break handling, and publication permissions.
- Forecast-vintage fallback policy when a source has missing/revised archives.
- Final holdout dates, after the coverage audit.
- Phase 2 benchmark/model/gate registry and Phase 3 BESS execution protocol.

## Phase 2 gate

Proceed only after a raw file is placed outside version control, its checksum/provenance and
license are recorded, the target reconciles against official indices within an approved
tolerance, and timestamp/leakage audits pass. Do not start adaptive switching or BESS
optimization in the meantime.

