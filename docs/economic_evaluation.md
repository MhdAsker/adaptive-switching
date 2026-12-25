# Economic evaluation

The economic hypothesis asks whether hard or soft regime-aware forecasts improve inventory-
adjusted battery operating profit versus static XGBoost under matched operational and execution
assumptions. Secondary tests concern directional accuracy, regime dependence, cost resilience,
asset duration, and avoidance of adverse trades. Forecast accuracy and profit can differ
because decisions depend on timing, price differences, liquidity, reversals and inventory.

T01 is idle. T02 is the independent day-ahead auction proxy when supported. T03–T10 use
persistence, pooled XGBoost, static expert, equal mixture, error-only soft, fundamental-only
soft, combined hard and combined soft. T11 selects the drift-aware Phase 3 stream from
development MAE. T12 is a hindsight upper-bound proxy. Strategies without inputs receive
an explicit coverage status. Common battery, costs and horizon rules apply to the intraday
policies, and venue-specific eligibility applies to the auction comparator.

Gross sale proceeds and buy procurement use filled quantity and simulated execution prices.
Fees use financial trade throughput. Degradation uses physical dispatch throughput. Operating
PnL is sale proceeds less procurement, fees and degradation. The inventory-adjusted PnL
adds the fixed ex-ante mark times the change in stored energy. Negative-price procurement
can be a credit. The report includes daily and monthly values, cumulative PnL,
capacity/power scaling, downside deviation, drawdown, worst day, empirical 95% loss VaR
and tail mean, SOC, cycles, efficiency losses and order fill statistics. Signed loss VaR
can be negative when the relevant daily outcomes are gains. No investment-return ratio is
reported.

Regime attribution allocates inventory changes at the fixed stored-energy mark. This
credits inventory accumulation and debits depletion where they occur, avoiding assignment
of the entire discharge revenue to its own regime. Overlapping relevance tags can count an
interval more than once. Comparisons are descriptive and differ from cost-lot or counterfactual
causal attribution.

Use matched Berlin market days for paired economic comparisons of complete runs. Reports
include average and median daily differences, worst differences, 1/3/7-day block-bootstrap
mean intervals, HAC comparisons and Holm correction. Report relative gains only when T04
has positive profit. Research results remain blocked on both historical forecasting and
execution data. Simulated operating profit omits fixed costs, capital and financing.
