# Literature review

Status: verified desk review, 25 December 2026. Bibliographic metadata in
`research_references.bib` was checked against publisher or institutional pages. The compact
study-by-study fields requested for objective, dataset, horizon, method, findings, limitations,
and relevance are in `literature_comparison.csv`.

## Electricity-price forecasting and evaluation

Weron's review establishes the standard distinction between fundamental, reduced-form,
statistical, and computational electricity-price models ([DOI](https://doi.org/10.1016/j.ijforecast.2014.08.008)).
Lago et al. show why credible claims require strong naive/statistical benchmarks, long test
periods, multiple market conditions, and statistical comparison rather than one favorable
split ([DOI](https://doi.org/10.1016/j.apenergy.2021.116983)). Those recommendations are
especially important here because a flexible gate can overfit rare price spikes.

## German continuous-intraday forecasting

The nearest empirical literature is small but demanding. Uniejewski, Marcjasz and Weron use
high-dimensional LASSO on German EPEX continuous trades and find that recent market
information is difficult to beat ([DOI](https://doi.org/10.1016/j.ijforecast.2019.02.001)).
Narajewski and Ziel model hourly and quarter-hourly German ID3 prices with regularized
multivariate econometrics ([DOI](https://doi.org/10.1016/j.jcomm.2019.100107)). Janke and
Steinke forecast the whole transaction-price distribution; improvements over good naive
benchmarks are limited centrally but clearer in the tails
([DOI](https://doi.org/10.3390/en12224262)). Narajewski and Ziel's later trajectory ensemble
combines conditional price/volatility and no-trade components rather than five economically
specialized experts ([DOI](https://doi.org/10.1016/j.apenergy.2020.115801)).

These papers imply three design requirements: preserve transaction-time structure where the
license allows it; benchmark against last price/recent VWAP and regularized linear models; and
evaluate tails and economic utility in addition to mean error.

## Fundamentals, renewable uncertainty, and price formation

Kiesel and Paraschiv provide direct German 15-minute evidence that renewable forecast errors
and demand/supply conditions have nonlinear and asymmetric relationships with intraday prices
([DOI](https://doi.org/10.1016/j.eneco.2017.03.002)). This supports, but does not prove, the
proposed wind/solar/scarcity specialization. Pinson explains why renewable forecasts are
vintage-dependent uncertain inputs rather than realized covariates
([DOI](https://doi.org/10.1214/13-STS445)). Consequently, a forecast made at time `t` must use
the latest renewable forecast actually available at `t`; ex-post generation or a final revised
forecast changes the estimand and leaks future information.

## Regime switching, hidden states, and recurrent conditions

Kosater and Mosler compare autoregression with Markov-switching models on German daily EEX
prices ([DOI](https://doi.org/10.1016/j.apenergy.2005.10.007)). Chen and Bunn compare finite
mixture and regime-switching formulations for daily power prices
([DOI](https://doi.org/10.1002/for.2297)). These studies support nonlinear/state-dependent
price formation but operate at daily resolution, not on 15-minute continuous trading with
delayed labels. A hidden Markov state is also not automatically an economically interpretable
wind or scarcity regime. In this project, any latent-state comparator must be estimated inside
each training fold; state labels cannot be assigned using the full sample.

## Mixtures, dynamic selection, and online expert advice

Jacobs et al. formalize specialist networks and a learned gate
([DOI](https://doi.org/10.1162/neco.1991.3.1.79)). Dynamic ensemble selection chooses models
per case using estimated local competence, surveyed by Cruz, Sabourin and Cavalcanti
([DOI](https://doi.org/10.1016/j.inffus.2017.09.010)); most results are classification-based and
do not address serial dependence or delayed market labels. Hoi et al. survey sequential online
learning ([DOI](https://doi.org/10.1016/j.neucom.2021.04.112)). For expert advice here, Hedge,
Exponentially Weighted Average, fixed-share, and discounted-loss gates are Phase 2 candidates,
but their loss may be updated only after the target window is complete and published.

Gama et al. distinguish drift detection, adaptation, memory, and stream evaluation
([DOI](https://doi.org/10.1145/2523813)). Electricity-market changes may be gradual, abrupt,
recurrent, or feature drift. A regime-aware gate and a drift detector answer different
questions and must be ablated separately.

## BESS relevance

Wilz and Lackes examine German continuous-intraday storage optimization under price
uncertainty ([DOI](https://doi.org/10.7250/csimq.2025-45.01)). It motivates decision-based
evaluation but does not establish that lower MAE guarantees higher storage profit. Phase 2 must
include efficiency, state of charge, power/energy limits, fees, liquidity, partial fills, and
slippage. Perfect-foresight results are upper bounds, not deployable baselines.

## Closest studies and synthesis

The closest empirical forecasting studies are Uniejewski et al.; Narajewski and Ziel (both
papers); and Janke and Steinke. Chen and Bunn are closest to the regime/mixture idea; Jacobs et
al. provide the gating architecture; Hoi et al. and Gama et al. provide sequential adaptation
principles. In the verified set, none simultaneously combines (i) five pre-specified,
economically distinct fundamental specialists, (ii) regime covariates or latent state, (iii)
delayed-label online expert weighting, and (iv) German 15-minute continuous-intraday prices.
That is a *candidate gap*, not a proven novelty claim; a formal Scopus/Web of Science search
and backward/forward citation screening remain required before submission.

## Verification boundary

Only entries in the CSV/BibTeX files are treated as verified. Recent preprints surfaced during
search were excluded from the core evidence unless peer-reviewed. Publisher abstracts were
used where full texts were inaccessible; detailed numerical claims should be rechecked against
the full paper during manuscript preparation.

