# Legacy battery trading project audit

Reviewed `C:/Users/asker/Documents/GenAIProjects/battery_trading` read-only. The Git status
check returned no pending changes. No files or artifacts were copied into this repository.

| Resource inspected | Evidence and decision |
|---|---|
| Raw price Parquet | Five ENTSO-E annual files from 2020 through 2024 have 8,727–8,739 rows each and fields `price_eur_mwh` and `timestamp_utc`. The smoke file has 24 rows. The legacy configuration selects these files and the client requests A44 with A01 day-ahead classification. The files lack execution time, volume, index window and publication time. They are potential day-ahead controls after a separate alignment and availability audit. |
| German intraday data | The legacy product, optimization and settlement code includes an intraday field and local gate-closure assumptions. The raw directory contains day-ahead prices. No verified continuous trade or official ID1 archive was identified. Legacy optimizer inputs and synthetic cases cannot establish covered dates or exchange provenance. |
| Renewable and load forecasts | `src/bess_trading/data/entsoe.py` exposes ENTSO-E day-ahead load and wind/solar endpoints. The reviewed renewable helper pivots to delivery time, sums technologies and supplies zero for absent technology columns. A published-at history and original revisions are absent from this output. No local archive of those fundamentals was found. |
| SMARD and weather | The reviewed data inventory contained no SMARD or archived operational weather forecast files with the timing evidence needed for Phase 2. |
| Feature and validation logic | Legacy features use a prior-day decision cutoff, and legacy time utilities approximate day-ahead publication. Those concepts informed the review. The current issue-time checks and forecast-vintage interfaces are used directly for the quarter-hour target. |
| Forecast models | Checked Parquet schemas under `results/` for the Phase 1, energy benchmark and Kumo runs. They contain day-ahead forecasts and related evaluations. Neither fitted models nor forecast rows were transferred. |
| Battery logic | The legacy project includes schedule, settlement and perfect-foresight optimization. It concerns a later execution study with its own market eligibility and settlement requirements. |

EPEX documents historical German continuous transaction files on its data service. One public
processing repository labels its materials internal-use. Another public project primarily covers
intraday auctions and attributes a limited continuous sample to licensed exchange data. Their code
visibility does not establish reusable data rights or point-in-time input coverage. The most
direct acquisition remains an authorized EPEX export with documented delivery product,
trade execution, corrections, window methodology and availability. [EPEX sFTP specification](https://webshop.eex-group.com/sites/default/files/2024-07/EPEXSPOT_SFTP_file_specifications_2024-07_61.pdf), [German EPEX processing repository](https://github.com/MaykThewessen/epex-data-germany), [DA and IDA data project](https://github.com/tnechaev/forecasting-da-id-energy-markets).
