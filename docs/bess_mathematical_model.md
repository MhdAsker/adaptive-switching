# Battery mathematical model

The reference asset is 2 MWh and 1 MW in each direction, 90% round-trip efficiency split
symmetrically, 10–90% SOC, 50% initial energy and 15-minute products. All costs and asset
settings are configurable scenario parameters. The 5 EUR/MWh throughput charge is retained
from the legacy project's illustrative configuration. The 0.5 EUR/MWh fees and slippage,
2 EUR/MWh proxy spread and 50 EUR/MWh inventory mark are scenario assumptions.

For duration Δ, the optimizer applies

`E_next = (1 - self_discharge_per_hour)^Δ E + η_c c Δ - d Δ/η_d - P_aux Δ`.

The auxiliary draw is stored-energy-side. Charge and discharge are grid-side MW.
Time-indexed binary modes impose `c ≤ Cmax u` and `d ≤ Dmax (1-u)`, including negative
prices. Stored energy stays within configured bounds. A Berlin-day throughput ceiling,
when present, caps grid-side charge plus discharge energy at twice capacity times
permitted cycles. Equivalent full cycles use this same convention.

For already committed net export `q`, the identity `d - c = q + sell_adjustment -
buy_adjustment` links physical dispatch to incremental orders. The objective maximizes
forecast net adjustment proceeds, subtracts variable grid-side degradation, and marks
terminal energy or applies the configured minimum or fixed terminal constraint.
Previously paid contract cash is sunk for the decision.

The implementation uses sparse SciPy MILP over HiGHS for adjustable products and HiGHS LP
when all positions are fixed and each mode is implied by its commitment. The solver receives
time and gap settings. Candidate solutions face bounds, equality, exclusivity and independent
energy checks. On failure it holds commitments when feasible. The run flags physical or
terminal failure and excludes incomplete paths from economic tests. An exact terminal target
can become infeasible after a partial fill. The default inventory-valued mode marks both
initial and end energy at the same frozen scenario value.
[SciPy MILP reference](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html).
