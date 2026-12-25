# ID-AEP feature availability audit

Every included time-varying input carries a constructed or observed issue-time boundary.
Tier A is deterministically known or supported by exact evidence. Tier B is conservative
reconstruction. Tier C lacks sufficient vintage or market evidence and is excluded.
Missing percentages below refer to the prepared panel unless a row states otherwise.
Designed omissions are separate from physical source gaps.

| Feature or payload | Source and earliest modeled availability | Tier | Missing / disposition |
|---|---|---|---|
| Local hour, weekday, month, UTC offset, daylight, solar elevation, lead | UTC issue and Berlin delivery clocks, deterministic | A | 0% · include |
| Latest released same-clock ID-AEP, observation clock, age | Public UTC CSV · beginning of Berlin D+2 | B | 196 initial rows (0.14%), none in 2026 · include |
| Current-product SDAC day-ahead price, lag and spread | ENTSO-E A44 sequence 1 · beginning of Berlin delivery day | B | 4.43% in full 2026 raw panel, including intentional first-hour exclusion and one missing auction day · include where eligible |
| Previous-day comparable auction price | Prior delivery day SDAC · prior-day publication boundary | B | Audited in dataset · secondary baseline |
| 100 m wind speed | Identifiable IFS run at four sites · initialization + 8 h | B | 100% in 2023, 20.61% in 2024, 0% in 2025 and 2026 · include in weather run |
| Shortwave radiation, temperature, cloud cover | Same selected IFS run, hourly forecast for product hour | B | Same coverage as wind · include in weather run |
| Wind direction | Archived with the four IFS sites and the same 8-hour boundary | B | Available in raw weather runs · excluded from current model; circular/location model would require separate tuning |
| Weather resolution and uncertainty | Single deterministic IFS model, hourly valid time, equal site weights | B | Hourly values joined to covered quarter-hours; uncertainty not estimated |
| Onshore/offshore/PV power forecasts and ramps/revisions | ENTSO-E A69 processes A01/A40/A18 · retrospective response | C | Excluded, no original publication/vintage evidence |
| Load forecast, residual load, outages, capacity, imports, and flow data | ENTSO-E samples/possible market filings · original vintage unavailable | C | Excluded; weather scarcity expert uses temperature, so there is no measured residual-load regime |
| Actual generation and forecast errors | ENTSO-E A75 or derived · observation and original forecast availability unproven | C | Excluded |
| Same-day intraday lag, VWAP, trades, bid–ask spread or ID1 volatility | Licensed event feed absent | C | Excluded; the momentum expert uses delayed same-clock ID-AEP and available auction information |
| Future weather observations or retrospective reanalysis | Realized output becomes known after the forecast decision | C | Excluded |

The historical ID-AEP target's D+2 clock is distinct from its delivery start and from
millisecond-level trade availability. UTC as-of joins use the relevant product clock or
hour and choose only values available by issuance. Weather forecasts retain explicit
initialization, lead time and availability. Training labels satisfy
`target_observed_at < fit_cutoff`. Public data are retrospectively retrieved and their
original corrections cannot always be reconstructed. The Tier B classification carries
that limitation into inference.

The weather run and the longer market-only run evaluate common 2026 products. Market-only
uses the same delay for auction and ID-AEP inputs and excludes all weather. Differences
reflect both feature access and training-history length. Adversarial tests reject future
releases, future features, and weather clocks that precede dissemination. [Data acquisition](REAL_DATA_ACQUISITION_REPORT.md)
