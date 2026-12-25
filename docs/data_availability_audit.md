# Data availability and feasibility audit

Verified 25 December 2026. The machine-readable matrix is `data_sources.csv`.

## Executive feasibility finding

The scientific target is **not obtainable from the open sources audited here**. ENTSO-E,
SMARD, and Energy-Charts provide day-ahead prices and fundamentals, not a research-grade
history of German continuous-intraday transactions or official ID1/ID3 suitable for silent
redistribution. EPEX markets the relevant indices, transactions, volumes, APIs, and historical
files. No licensed EPEX dataset was supplied, so empirical intraday EDA and Phase 2 modeling
are blocked.

The repository therefore provides `LicensedMarketDataSource` for a user-supplied CSV/Parquet
file and refuses to treat open day-ahead or synthetic prices as the target. No paid or large
download was initiated.

## Market variables

- **Continuous prices/transactions, volume, ID1/ID3/IDFull:** EPEX is the authoritative source.
  The current methodology defines the German ID windows
  ([EPEX index description](https://www.epexspot.com/sites/default/files/download_center_files/EPEX%20SPOT%20Indices%202019-05_final.pdf)).
  Historical transaction/order-book products are commercial and license-specific. Bid/ask
  spreads require order-book snapshots, not only trades or indices.
- **Day-ahead prices:** available from ENTSO-E, SMARD, and Energy-Charts. Useful as an anchor
  feature, never a substitute target.
- **Intraday auction prices:** EPEX files are authoritative; auction results and redistribution
  terms must be checked separately from continuous products.
- **Momentum/volatility:** derived only from transactions or indices that were observable by
  issuance. A full-session final index cannot create an intraday feature before it is complete.

EPEX publicly notes limited recent website history and sells broader market-data access
([EPEX market-data discussion](https://www.epexspot.com/sites/default/files/sites/annual-report-2020/innovation/indices-signals-with-purpose/)).
Exact quotation, retention, academic pricing, derived-data rights, and publication rights must
be obtained in writing.

## Fundamentals

ENTSO-E covers load forecasts, day-ahead and intraday/current wind/solar forecast processes,
actual generation, unavailability, commercial/physical flows, and transfer capacities. Access
uses the Transparency Platform and tokenized API; returned XML/document versions must be
preserved. The platform explicitly separates forecast process types and document versions
([ENTSO-E FAQ](https://eepublicdownloads.entsoe.eu/clean-documents/mc-documents/transparency-platform/Transparency_platform_FAQ.pdf)).

SMARD offers convenient validated German downloads and states that its market-data-download
content is CC BY 4.0, while also flagging an ongoing licensing review for wholesale prices
([SMARD data use](https://www.smard.de/en/datennutzung)). It receives much data from ENTSO-E.
It is a valuable cross-check, not an independent point-in-time vintage archive.

Residual load is derived from forecasts available at issuance:

\[
RL_{t,D}=L^{forecast}_{t,D}-W^{forecast}_{t,D}-S^{forecast}_{t,D}.
\]

Conventional availability can combine installed/available capacity and dated outage messages.
REMIT/EEX and TSO messages need message-time histories so later updates/cancellations do not
overwrite the information set.

## Weather and uncertainty

Open-Meteo's Single Runs API exposes exact archived runs by initialization time and states that
global output can require roughly 4–6 hours after initialization to disseminate
([Single Runs](https://open-meteo.com/en/docs/single-runs-api)). Its current documented history
is relatively short. The Previous Runs API offers fixed 1–7 day lead offsets, commonly since
2024 ([Previous Runs](https://open-meteo.com/en/docs/previous-runs-api)). These are suitable for
wind speed/direction, temperature, cloud cover, and irradiance features only after applying a
conservative run-availability delay.

Open-Meteo historical/reanalysis and ERA5 are realized/reanalyzed weather, not archived
operational forecasts. They can support diagnostics, spatial aggregation design, and lagged
observations, but using their contemporaneous final values as `X_t` would leak.

Forecast uncertainty can be represented by ensemble spread if the exact ensemble run archive
exists, by dispersion across models/runs available at `t`, or by lagged historical forecast
errors whose realization was already published. It must not be estimated from future errors.

## Point-in-time and look-ahead audit

Every source row requires:

1. `event_time`: valid/delivery/reference time;
2. `published_at`: provider release/version time;
3. `retrieved_at`: immutable acquisition time;
4. `available_at`: publication plus conservative access/processing delay;
5. source, query, license, checksum, unit, geography, and version.

APIs often return a corrected/latest view. A historical value timestamped 10:00 is not proof
that the same value was known at 10:00. Before research use, run a live capture for several
weeks and compare successive pulls to establish revision behavior and empirical latency.

## Minimum acquisition request to EPEX/vendor

Request DE-LU 15-minute continuous trades covering multiple regimes (preferably 2018 onward),
including delivery product ID/start/end, execution timestamp with timezone/precision, price,
volume/energy unit, trade status/cancellation/correction, buy/sell or aggressor if licensed,
cross-border/local qualifier if relevant, and dated methodology. Also request official ID1,
ID3, IDFull and volumes for reconciliation. Ask explicitly about academic publication of
derived aggregates and reproducibility artifacts.

## Data actually obtained

No empirical dataset was downloaded. This was deliberate: the primary market data requires a
license, ENTSO-E requires a user token for systematic API access, and the task forbids large or
paid downloads without authorization. The repository contains only empty ignored data folders
and synthetic fixtures inside tests. Accordingly, no price distribution or relationship is
reported as an empirical finding.

## Feasibility decision

- Literature, market design, schemas, ingestion, feature contracts, and validation: feasible.
- Fundamentals/weather acquisition after credentials and sample approval: feasible with a
  vintage/latency audit.
- Primary price target and market microstructure EDA: blocked pending licensed EPEX data.
- Bid/ask spread, depth, and executable BESS backtest: separately blocked unless order-book or
  defensible execution data are licensed.

