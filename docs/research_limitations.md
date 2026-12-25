# Research limitations

- The project lacks a verified German continuous intraday archive with matching archived
  issuance features and actual target-observation delays. The inspected legacy dataset
  contains day-ahead prices and cannot establish the intraday hypothesis.
- The target is a 15-minute delivery product's continuous-trade VWAP over a specified
  half-hour window. A prediction of that reference does not identify a live bid, ask or fill.
- A top-of-book replay models a small price taker with snapshot depth. It does not model
  queue placement, order-book interaction or all aspects of market access. The index proxy
  lacks direct execution evidence. Historical data-use rights must be documented for each run.
- Costs, inventory value and auxiliary/aging mechanisms are stylized. This phase excludes
  reserve revenues, imbalance penalties, asset-specific wear, project investment returns
  and actual live trading.
- Results could vary across market era, delivery area, asset duration, feature vintage
  coverage and tail composition. Model confidence and economic decision quality need
  separate validation on contemporaneous market evidence.
- The dashboard is a local artifact viewer. Empirical plots, significance claims and research
  abstracts require audited observations.
