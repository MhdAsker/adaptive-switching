# Phase 6 real-data acquisition

The original target is a 15-minute German continuous-intraday ID1-style VWAP. This phase
uses the publicly available **Netztransparenz ID-AEP** as a separate empirical target.
The targets have different trade selection, fallback and release rules.

## Original continuous-intraday data

The EPEX SFTP specification lists current and historical continuous trades, indices,
statistics and orders separately from intraday auctions. An exchange-authorized archive
matching the research dates was unavailable. The older local battery project was
inspected read-only. Its 2020–2024 price Parquets are ENTSO-E day-ahead data. Its model
predictions and dispatch outputs are derived files. No local original continuous trade,
book, or archived forecast-vintage history was identified there. Public SMARD and
Energy-Charts APIs support day-ahead prices. The FETS catalog flags its German
continuous intraday price data as non-redistributable. [EPEX SFTP specification](https://www.epexspot.com/sites/default/files/download_center_files/EPEXSPOT_SFTP_file_specifications_2025-10a.pdf) ·
[EPEX market data access](https://webshop.eex-group.com/offerdescription_epex_spot_MD_ISVs) ·
[SMARD download documentation](https://www.smard.de/en/all-about-our-data-download-section-210130) ·
[FETS catalog](https://zenodo.org/records/21295408)

The exact academic data request is **DE–LU 15-minute Intraday Continuous, 2023-01-01
through 2026-12-24, raw trades and correction/cancellation history, ID1/ID3/IDFull and
volumes, product-code and UTC delivery mappings, archived listing and gate times, and
first-publication/version metadata**. For economic validation request timestamped bid/ask
and executable depth or order-book messages, historical rule versions, and permission to
publish aggregate forecast and economic results. Ask EPEX Market Data about an academic
license through the official webshop. [Market data contact and usage policies](https://webshop.eex-group.com/offerdescription_epex_spot_MD_ISVs)

## Netztransparenz ID-AEP

The official site defines a volume-weighted index drawn from recent continuous trades.
When quarter-hour volume is insufficient, it can incorporate the corresponding hourly
product. Low combined volume can leave the index undefined. The provider documents D+1
publication and does not expose each original publication time or revision history in
the public CSV. The study treats labels as available from the start of Berlin D+2.
This clock is a reconstruction with calendar-day semantics across daylight-saving changes.
[Provider methodology and CSV export](https://www.netztransparenz.de/Regelenergie/Ausgleichsenergiepreis/Index-Ausgleichsenergiepreis) ·
[D+1 publication documentation](https://www.netztransparenz.de/xspproxy/api/staticfiles/ntp-relaunch/dokumente/regelenergie/regelenergie%20%28%C3%BCs%29/rl-erlaeuterungen_ntp_20230710.pdf#page=13)

A public UTC CSV sample for 3–4 January 2023 was retrieved before downloading the annual
slices. The export accepts Berlin local calendar bounds and emits explicit UTC product
clocks. The four saved slices contain the following coverage.

| Berlin delivery year | 15-minute products | Missing values |
|---|---:|---:|
| 2023 | 35,040 | 0 |
| 2024 | 35,136 | 0 |
| 2025 | 35,040 | 0 |
| 2026 through 24 December | 34,368 | 0 |
| **Total** | **139,584** | **0** |

Export availability and research redistribution rights are separate. Raw CSV and per-row
predictions remain local. The authenticated endpoint returned HTTP 401 without OAuth.
Automated use of that endpoint requires registering through the provider portal as a
WebAPI reader and obtaining a personal OAuth client ID and secret for the client credentials
flow. These are unrelated to the ENTSO-E key. The public CSV route needed neither.
[Netztransparenz API registration and Swagger](https://www.netztransparenz.de/en/FAQ/FAQ-WebAPI) ·
[API specification and endpoint](https://www.netztransparenz.de/cdn/files/21370286-9832-472d-5388-08dedb4f1fc1/dokumentation-webserviceapi-netztransparenz_v1.25.pdf#page=15)

## ENTSO-E Transparency Platform

Authenticated samples for German day-ahead prices (A44), load forecasts (A65/A01),
wind and solar forecasts (A69/A01, A69/A40, A69/A18), and actual generation (A75/A16)
all returned XML. The A01, A40 and A18 samples were distinct process series for day-ahead,
intraday and current forecasts. Each sampled document carried a creation timestamp near
the **2026-12-25 retrieval**, even where delivery was in January. The response is evidence
of current archive contents. It does not establish historical access to the returned
forecast vintages. Load, renewable revisions, and realized generation were excluded as
issuance features.

The ingestion client supports incremental request windows, cached checksum-verified XML,
limited retries and backoff, and UTC retrieval receipts. For the day-ahead reference,
17 A44 batches preserve both native delivery resolutions. The parser retains SDAC sequence
1, excludes EXAA sequence 2, and applies the earlier hourly price within its own hour.
The primary experiment conservatively admits the auction reference from delivery-day
midnight in Berlin. The credential is read from the ignored local environment file or
process environment. The legacy `ENTSOE_API_TOKEN` spelling is supported.
[ENTSO-E REST implementation guide](https://transparency.entsoe.eu/content/static_content/download?path=%2FStatic+content%2Fweb+api%2FRestfulAPI_IG.pdf) ·
[SDAC market coupling](https://www.entsoe.eu/network_codes/cacm/implementation/sdac/) ·
[Sequence and resolution notes](https://github.com/EnergieID/entsoe-py/issues/422)

## Archived weather

Open-Meteo's Single Runs endpoint produced 338 independently initialized ECMWF IFS 00 UTC
runs between 16 March 2024 and 22 December 2026. Runs requested on 7, 10 and 13 March 2024
were absent. Each archived run records valid time, grid centroid, lead time, initialization,
and retrieval metadata. The study samples a run every third day and makes its values
eligible eight hours after initialization. The 8-hour margin is a reconstruction based on
the provider's typical 4–6-hour global dissemination estimate. The four sites represent
northern, eastern and southern Germany and the North Sea. Equal location weights avoid
assuming a historical capacity distribution. Model-cycle changes can affect comparability
and remain a sensitivity concern. [Open-Meteo Single Runs archive](https://open-meteo.com/en/docs/single-runs-api)

A trial of the fixed-lead Previous Runs endpoint returned nulls for the early March 2024
sample. The main run uses explicit initialization. UCAR's original operational GFS
forecast archive is a promising route to longer coverage. GFS and IFS outputs were kept
separate. No realized weather or reanalysis was used as a future forecast.
[Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api) ·
[Operational GFS archive](https://data.ucar.edu/dataset/ncep-gfs-0-25-degree-global-forecast-grids-historical-archive)
