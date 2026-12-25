# Phase 6 empirical research assessment

The 2026 German ID-AEP exercise provides a real-market test of expert adaptation with
delayed feedback. It measures forecast performance for a separate continuous-trade-derived
index and establishes a causal replay of the declared information set.

| Acceptance target | Status |
|---|---|
| Verified actual price target | 139,584 Netztransparenz ID-AEP outcomes acquired across 2023–2026 |
| Auditable historical features | Immutable ID-AEP and ENTSO-E payloads, archived IFS runs, and availability-stamped snapshots |
| Documented information set | Conservative D+1 release-day completion, distinct day-ahead auction release boundary, and eight-hour IFS dissemination assumption |
| Fixed training through 2025 | Five separately tuned expert recipes and competitive baselines, with full settings frozen before scoring |
| Genuine 2026 out-of-sample evidence | 34,264 ID-AEP issuances scored through 23 December UTC |
| Strong benchmarks | Soft adaptation beat preselected static comparators but trailed the day-ahead price, ridge, and several simpler specialist or ensemble variants |
| Real historical replay | Gridpulse registers the local ID-AEP holdout independently of synthetic software demonstration |
| Original ID1/ID3/IDFull and executable battery validation | Unmeasured pending licensed market, publication and matching data |

The six declared paired tests yielded small MAE improvements versus the selected
XGBoost comparators. Those comparisons do not support general superiority of the combined
gate. The eligible day-ahead reference had markedly lower error on identical products,
and the selected models share a substantial negative bias. In the weather-enabled run
the simple ridge, scarcity expert and error-only soft policy all beat the combined soft
mixture on MAE. Drift-aware adjustments made little difference. The long weather and
market-only specifications compare identical test outputs; training-history differences
prevent clean causal weather attribution.

## Published work in context

| Study | Target, sample and methodological relevance | Comparability |
|---|---|---|
| Narajewski and Ziel, *Econometric modelling and forecasting of intraday electricity prices* | German continuous intraday ID3 and transaction-informed short-horizon benchmarks | Different index and information set; their executable transaction history cannot be replicated by delayed ID-AEP |
| *Bayesian hierarchical probabilistic forecasting of intraday electricity prices* | German IDFull with comparable-time live IDFull constructed from available transactions; published point and probabilistic comparisons | Different target, at-issue market inputs and forecast-distribution objective |
| *The impact of electricity price forecasting on the optimal day-ahead dispatch of battery energy storage systems*, NEIS 2025 | German pre-auction forecasts linked to mixed-integer battery dispatch and aging costs | A separate auction, pre-auction information boundary and priced dispatch benchmark |
| *When Forecast Accuracy Fails*, 2026 preprint | Multi-market German/Swiss 2020–2025 storage study comparing rank diagnostics and economic value | Motivates rank reporting; sample, markets, execution evidence and controls differ |

These settings do not support a universal “good” MAE or direct ranking of the published
methods against this ID-AEP run. [German ID3 study](https://doi.org/10.1016/j.jcomm.2019.100107) ·
[German IDFull study](https://www.sciencedirect.com/science/article/pii/S0306261924023596) ·
[Battery dispatch study](https://www.dfki.de/en/web/research/projects-and-publications/publication/16172) ·
[Rank and decision quality preprint](https://arxiv.org/abs/2604.12082)

The original continuous target and trading questions require the [specified market archive](REAL_DATA_ACQUISITION_REPORT.md).
The empirical [forecast tables](2026_FORECASTING_RESULTS.md) and
[battery status](2026_BESS_RESULTS.md) preserve that distinction.
