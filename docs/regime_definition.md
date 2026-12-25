# Regime relevance

Each component is oriented so larger values mean increased relevance. Ramps, revisions and
price changes use absolute values where direction is immaterial. The scarcity score uses an
upward residual-load ramp and negated supply margin.

| Score | Components |
|---|---|
| Wind | Penetration, absolute ramp and revision, forecast uncertainty |
| Solar | Penetration, absolute ramp and revision, solar elevation |
| Scarcity | Demand, residual load, upward residual-load ramp, low margin |
| Momentum | Volatility, absolute one-hour price change, count and volume |
| Mixed | Second-highest fundamental score multiplied by one minus the gap between the top two |

The primary quantile score clips each oriented component's position between its training
median and 90th percentile to [0,1]. A binary rule uses fixed economic thresholds, and a
continuous rule scales exceedance above the same fixed threshold. See `COMPONENTS` in
`sample_weighting.py` for MW, EUR/MWh and fractional cutoffs. All methods omit constant or
unavailable training columns and average observed components. Missing aggregate scores stay
missing for reporting and contribute zero excess weight. Mixed requires two available
fundamental scores.

Weight strengths are 0, 0.5, 1.5 and 3. Each training vector is
\(w_i=(1+\alpha r_i)/\operatorname{mean}_{train}(1+\alpha r)\).
Relevance ranges from zero to one per expert. Scores may overlap and carry no probability
calibration. The reporting threshold defaults to 0.5. The three regime formulations are
compared on outer-validation slices and can cover different samples. The separate
high-residual-load slice uses the fold's training 80th percentile.
