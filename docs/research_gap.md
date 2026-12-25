# Research gap

## Defensible gap

Verified German continuous-intraday studies forecast recent prices, ID3 aggregates, full
price distributions, or trajectories with static regularized/econometric/neural ensembles.
Daily power-price studies examine Markov or finite-mixture regimes. General machine-learning
research supplies mixture-of-experts, dynamic selection, and online expert-advice methods.
Within the verified corpus, these strands are not integrated into a leakage-safe system with
economically pre-specified specialists, regime context, and delayed-label online selection for
15-minute German continuous-intraday prices.

The gap is therefore methodological integration and testing—not a claim that mixtures,
regimes, XGBoost, or online learning are individually novel. Before publication, the claim
must be challenged by a reproducible Scopus/Web of Science query, forward/backward citation
screening, and review of post-2025 work.

## Primary research question

Does a regime-aware, delayed-feedback online selection or weighting system over five
economically specialized forecasting experts improve out-of-sample forecasts of 15-minute
German continuous-intraday prices relative to strong static, pooled, and naive benchmarks?

## Secondary questions

1. Do wind, solar, scarcity/residual-load, market-dynamics, and multivariate experts exhibit
   statistically distinct conditional competence across ex-ante market states?
2. Does explicit regime information add value beyond recent rolling expert losses?
3. Do hard selection, convex weighting, fixed-share/discounted expert advice, and a static
   ensemble differ in forecast accuracy, tail performance, stability, and turnover?
4. Are any gains robust across seasons, negative-price periods, price spikes, energy-crisis
   periods, DST transitions, and changes in market design?
5. Do statistically better forecasts improve a feasible BESS decision metric after costs,
   liquidity, efficiency, and state-of-charge constraints?
6. How sensitive are conclusions to target definition (official ID1, reconstructed ID1-style
   VWAP, transaction buckets), forecast horizon, and data-publication delays?

## Potential contributions, conditional on results

- A timestamp-explicit protocol for German intraday forecasting with forecast vintages,
  availability-aware joins, and delayed online labels.
- A controlled comparison of economic specialization, regime conditioning, and online
  adaptation, including ablations that identify which component contributes value.
- Evidence on when different fundamental groups are predictive at 15-minute resolution.
- A reproducible link from statistical forecasts to constrained storage decisions, if licensed
  transaction and executable-price data become available.

These are planned contributions; Phase 1 contains no empirical result and makes no novelty
claim.

## Threats to validity

- **Construct:** ID1 VWAP is an aggregate reference, not necessarily the executable price for
  a battery order; transaction filtering and official-index methodology may differ.
- **Internal:** revised forecasts, publication timestamps, target overlap, regime estimation,
  and feature scaling can leak future information.
- **External:** German results may not generalize to other bidding zones, product durations,
  regulations, or liquidity regimes.
- **Statistical:** multiple expert/gate comparisons, rare spikes, dependence, and overlapping
  horizons inflate false discovery and reduce effective sample size.
- **Data:** EPEX history is licensed; vendor schema changes, missing trades, DST identifiers,
  and reconstructed indices may affect results.
- **Market evolution:** SIDC/IDA rules, renewable capacity, crisis periods, and the 15-minute
  day-ahead transition can create structural breaks.
- **Economic:** fees, spreads, depth, latency, partial fills, degradation, and imbalance
  exposure can reverse apparent paper profitability.

## Required falsification and ablation tests

- Last transaction/recent VWAP, seasonal naive, regularized linear, pooled XGBoost, equal
  weight, and static validation-weighted ensembles.
- Specialists without regimes; regimes with a pooled model; online losses without regimes;
  static oracle selected on training only; and deliberately uninformative regimes.
- Fixed versus rolling/expanding windows; alternative delay assumptions; pre-defined crisis
  exclusions/inclusions; block-bootstrap or dependence-robust uncertainty.
- A negative result is scientifically valid: if specialization does not beat the pooled/static
  benchmarks, the hypothesis is rejected.

