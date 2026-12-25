# Trading and execution

The simulator reads the existing Phase 3 issuance-only forecast export. An order can use a
forecast only when its issuance and availability are at or before submission. Each instrument
has a dated session open and gate. Arrival is submission plus latency and must precede the
gate. The delivery grid is a contiguous series of 15-minute UTC products. Intraday planning
uses the actually available part of the configured horizon. An optional published
`DA_REFERENCE` gives a separately attributed extension. T02 requires a separate
pre-auction `DA_FORECAST`, auction delivery products and historical clearing prices.

The quote simulator uses only the last snapshot available at arrival, with a staleness
limit and separate bid/ask sizes. A price-taker IOC consumes at most the configured fraction
of the opposite side's archived depth, debited for any other simulated fill from that
snapshot within a strategy. Price uses the relevant side plus adverse slippage. Residual
quantity expires. Queued orders, executions, open-at-end state, financial commitments and
physical dispatch are distinct. Fill quantity is conservatively clipped against the committed
physical trajectory. Holdings are advanced at delivery end using the net commitment once.

Under index-proxy mode, the fill fraction is a predeclared scenario. The realized index
enters only after the replay in the settlement calculation. Fees, half-spread and slippage
are modeled separately. A same-time index is not evidence that an executable quantity was
available. T12 is a hindsight, full-liquidity upper bound under fixed per-product proxy
prices and the same battery constraints. The runner reports it only for an optimal solve
in index mode. Quote histories with partial depth and changing prices do not support this
particular bound. The day-ahead venue is also a proxy when used, with its own gates and
clearing price. Pre-clearing acceptance is assumed and should be stress-tested.

The 2024 EPEX data specification distinguishes broad continuous trading from the later
same-delivery-area phase in Germany. The bundled model takes gates from inputs because
rules change by instrument, area and era. Quote simulation omits queue priority, hidden
depth and market impact. It does not send orders to an exchange.
[EPEX market data file specifications](https://webshop.eex-group.com/sites/default/files/2024-07/EPEXSPOT_SFTP_file_specifications_2024-07_103.pdf).

## Input contract

Each market directory has an audited `manifest.json` with `data_kind: historical`,
`market_area: DE_LU`, `provider`, `license_basis`, `rules_version`, `provenance` and
`files`, a map from exact filenames to lowercase SHA-256 digests.

| File | Required fields |
|---|---|
| `products.parquet` | `start`, `end`, `opens`, `gate`, all aware UTC |
| `quotes.parquet` in quote mode | `delivery_start`, `observed_at` (feed availability), `bid`, `ask`, `bid_mwh`, `ask_mwh` |
| `settlement.parquet` in index mode | `delivery_start`, `price_eur_mwh`, one audited value per product |
| Optional `da_products.parquet` and `da_settlement.parquet` | Same shapes as products and settlement, for a matched day-ahead grid |
| Optional `references.parquet` | Phase 4 forecast schema, with `strategy_id` equal to `DA_FORECAST` or `DA_REFERENCE` and audited issue/availability |

Use one applicable delivery area and session per product. Preserve full vendor depth, source
time, arrival assumptions, expired/cancelled quote handling and contract IDs upstream.
