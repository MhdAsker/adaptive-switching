# German short-term electricity market structure

Verified 25 December 2026. Rules can change; the versioned exchange rulebook and contract
specification in force during each historical date must govern empirical reconstruction.

## Sequential markets

### Day-ahead auction

The coupled day-ahead auction matches all submitted orders simultaneously and produces one
market-clearing price for each delivery market-time unit and bidding zone. It is not a
continuous-trade price. The July 2026 EPEX index specification lists 15-minute German-Luxembourg
day-ahead products ([EPEX index description, pp. 24–27](https://www.epexspot.com/sites/default/files/download_center_files/EPEX%20SPOT%20Indices%202019-05_final.pdf)).
The day-ahead result is an important ex-ante anchor and feature, but not the target proposed
here.

### Pan-European intraday auctions

The Single Intraday Coupling auctions allocate scarce cross-zonal capacity and energy
implicitly and yield zonal auction clearing prices. They were introduced Europe-wide in June
2024. Current gate closures are IDA1 at 15:00 D-1 for all of D, IDA2 at 22:00 D-1 for all of D,
and IDA3 at 10:00 D for 12:00–24:00 D
([ENTSO-E IDA documentation](https://www.entsoe.eu/network_codes/cacm/implementation/ida/)).
These clearing prices are neither individual continuous transactions nor ID1/ID3.

### Continuous intraday trading

Orders are matched continuously in a shared order book where compatible bids/asks and
cross-zonal capacity exist. Each execution has a price, volume, execution timestamp, delivery
product, and potentially location/contract qualifiers. SIDC supports 15-minute products and
cross-border matching ([ENTSO-E SIDC documentation](https://www.entsoe.eu/network_codes/cacm/implementation/sidc/)).
Cross-zonal gate closure and local/intrazonal contract closure are distinct. Historical German
documentation reports local trading as close as five minutes before delivery, while
cross-border capacity has had earlier closure. Do not infer executability from an index window;
check the dated EPEX contract specification, TSO scheduling rule, membership, and operational
latency for the intended strategy.

## Price definitions: not interchangeable

| Price | Formation | Meaning | Use here |
|---|---|---|---|
| Day-ahead MCP | Uniform auction clearing | Zonal reference decided D-1 | Feature/benchmark only |
| Intraday auction MCP | Uniform IDA clearing | Zonal result of IDA1/2/3 | Feature/alternative market, not target |
| Continuous transaction | Individual matched trade | Executed price at a particular instant/volume | Required to reconstruct custom targets and execution models |
| Window VWAP | `sum(price × volume) / sum(volume)` in a declared window | Aggregate of selected trades | Primary research target family |
| IDFull | Official VWAP over the exchange-defined full continuous session | Whole-session reference | Alternative target only |
| ID3 | Official exchange-defined near-delivery VWAP | For Germany in July 2026: trades from D-180m to D-30m | Benchmark/alternative target |
| ID1 | Official exchange-defined last-hour VWAP | For Germany in July 2026: trades from D-60m to D-30m | Preferred target if licensed |

The current German windows and 15/30/60-minute coverage are documented directly by EPEX
([index methodology, pp. 26–27](https://www.epexspot.com/sites/default/files/download_center_files/EPEX%20SPOT%20Indices%202019-05_final.pdf)).
Older papers may define the last boundary differently because rules and reporting conventions
changed. Every sample therefore needs a methodology-version field.

## Trading and delivery conventions

- A 15-minute product is energy delivered over `[delivery_start, delivery_start + 15m)`; MW
  orders translate to MWh over the quarter-hour.
- Execution time precedes delivery. Multiple executions for one product create a price path,
  not one natural price.
- Delivery labels in exchange files often use local clock/product identifiers. Convert them to
  unambiguous UTC intervals while preserving the original identifier.
- IDA and continuous order-book operation can interact: cross-zonal continuous allocation is
  suspended briefly around IDAs, while arrangements for intrazonal trading depend on NEMO
  structure ([ENTSO-E IDA](https://www.entsoe.eu/network_codes/cacm/implementation/ida/)).
- The four German TSOs are 50Hertz, Amprion, TenneT Germany, and TransnetBW. Germany-Luxembourg
  is the relevant bidding zone, but some operational/local cutoffs can be delivery-area based.

## Forecast revisions and price formation

Day-ahead wind, solar, and load forecasts are updated as weather and system information
changes. ENTSO-E distinguishes day-ahead (`A01`), intraday (`A40`), and current/most-recent
(`A18`) wind/solar forecast processes and separate document versions
([Transparency Platform FAQ, pp. 16–17](https://eepublicdownloads.entsoe.eu/clean-documents/mc-documents/transparency-platform/Transparency_platform_FAQ.pdf)).
For forecasting, the revision available at issuance—not the final forecast—is economically
meaningful.

Low demand plus high inflexible/renewable output can push prices below zero; high residual load,
outages, constrained imports, forecast errors, and ramp scarcity can produce spikes. SMARD
defines residual load as consumption less wind and solar and explains the negative-price
mechanism ([residual load](https://www.smard.de/blueprint/servlet/page/en/wiki-article/5834/6036),
[negative prices](https://www.smard.de/page/en/wiki-article/5884/105426)). These are descriptive
mechanisms, not proof that any feature causes price changes.

## Target recommendation for BESS research

Use the official German 15-minute ID1 index where a research license permits, or reconstruct
an explicitly labeled **ID1-style VWAP** from licensed transactions using the exchange window
and filters valid on that date. Issue at D-60m and predict the price formed over
`[D-60m,D-30m)`. This is close to delivery, matches the product resolution of a battery, and
leaves time after D-30m for a separate execution policy.

It remains a reference-price forecast, not an executable-price guarantee. A later BESS study
must use order-book/transaction liquidity, fees, spread, latency, market impact, and the actual
gate closure. If these are unavailable, economic claims must be limited accordingly.

