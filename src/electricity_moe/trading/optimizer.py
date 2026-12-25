"""Sparse HiGHS program for physical dispatch and incremental market positions."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
from pydantic import BaseModel, Field
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import lil_matrix, vstack

from electricity_moe.trading.battery import Battery
from electricity_moe.trading.constraints import Product, project


class Policy(BaseModel, frozen=True, extra="forbid", allow_inf_nan=False):
    horizon_hours: float = Field(default=1, gt=0)
    decision_minutes: int = Field(default=15, ge=1)
    use_day_ahead_reference: bool = False
    risk_margin: float = Field(default=0, ge=0)
    use_intervals: bool = False
    time_limit_seconds: float = Field(default=5, gt=0)
    mip_gap: float = Field(default=0.0001, ge=0)


@dataclass(frozen=True)
class Price:
    buy: float
    sell: float
    source: str

    def __post_init__(self):
        if not (isfinite(self.buy) and isfinite(self.sell) and self.sell <= self.buy):
            raise ValueError("expected finite reservation prices with buy >= sell")


@dataclass(frozen=True)
class Plan:
    net_mw: dict
    status: str
    solver_message: str
    objective_eur: float | None = None


def optimize(
    products: list[Product],
    prices: dict,
    committed: dict,
    energy: float,
    battery: Battery,
    policy: Policy,
    used: dict,
    *,
    final: bool = False,
) -> Plan:
    if not products:
        return Plan({}, "idle", "No products in planning interval")
    n = len(products)
    charge, discharge, buy, sell, soc, mode = np.arange(6 * n).reshape(6, n)
    cost = np.zeros(6 * n)
    upper = np.zeros(6 * n)
    lower = np.zeros(6 * n)
    fixed = np.array([committed.get(p.start, 0.0) for p in products])
    lower[soc], upper[soc] = battery.lower, battery.upper
    upper[charge], upper[discharge] = battery.charge_mw, battery.discharge_mw
    upper[mode] = 1
    days = {p.day: j for j, p in enumerate(dict.fromkeys(p.day for p in products))}
    cycle_rows = len(days) if battery.max_daily_cycles is not None else 0
    equal = lil_matrix((2 * n, 6 * n))
    limit = lil_matrix((2 * n + cycle_rows, 6 * n))
    rhs = np.zeros(2 * n)
    caps = np.zeros(2 * n + cycle_rows)
    for i, p in enumerate(products):
        dt = p.hours
        retain = battery.retention(dt)
        quote = prices.get(p.start)
        cost[charge[i]] = cost[discharge[i]] = battery.degradation_eur_mwh * dt
        if quote is not None:
            upper[buy[i]] = battery.charge_mw + fixed[i]
            upper[sell[i]] = battery.discharge_mw - fixed[i]
            cost[buy[i]], cost[sell[i]] = quote.buy * dt, -quote.sell * dt
        equal[i, soc[i]] = 1
        equal[i, charge[i]] = -battery.eta_charge * dt
        equal[i, discharge[i]] = dt / battery.eta_discharge
        rhs[i] = -battery.auxiliary_mw * dt
        if i:
            equal[i, soc[i - 1]] = -retain
        else:
            rhs[i] += retain * energy
        equal[n + i, [charge[i], discharge[i], buy[i], sell[i]]] = [-1, 1, 1, -1]
        rhs[n + i] = fixed[i]
        limit[i, [charge[i], mode[i]]] = [1, -battery.charge_mw]
        limit[n + i, [discharge[i], mode[i]]] = [1, battery.discharge_mw]
        caps[n + i] = battery.discharge_mw
        if cycle_rows:
            j = 2 * n + days[p.day]
            limit[j, [charge[i], discharge[i]]] = [dt, dt]
            caps[j] = 2 * battery.capacity_mwh * battery.max_daily_cycles - used.get(p.day, 0.0)
    if final and battery.terminal in {"fixed", "minimum"}:
        lower[soc[-1]] = battery.capacity_mwh * battery.terminal_soc
        if battery.terminal == "fixed":
            upper[soc[-1]] = lower[soc[-1]]
    else:
        cost[soc[-1]] = -battery.inventory_eur_mwh
    if not prices:
        # All net positions are fixed. Fix physical mode accordingly and solve as an LP.
        upper[mode] = lower[mode] = (fixed < 0).astype(float)
        solver = linprog(
            cost,
            A_ub=limit.tocsr(),
            b_ub=caps,
            A_eq=equal.tocsr(),
            b_eq=rhs,
            bounds=list(zip(lower, upper, strict=True)),
            method="highs",
            options={"time_limit": policy.time_limit_seconds},
        )
    else:
        integer = np.zeros(6 * n)
        integer[mode] = 1
        solver = milp(
            cost,
            integrality=integer,
            bounds=Bounds(lower, upper),
            constraints=LinearConstraint(
                vstack([equal, limit]).tocsr(),
                np.r_[rhs, np.full(len(caps), -np.inf)],
                np.r_[rhs, caps],
            ),
            options={"time_limit": policy.time_limit_seconds, "mip_rel_gap": policy.mip_gap},
        )
    if solver.x is not None and solver.status in (0, 1):
        x = solver.x
        if not (
            (x < lower - 1e-6).any()
            or (x > upper + 1e-6).any()
            or np.max(np.abs(equal @ x - rhs)) > 1e-6
            or (limit @ x - caps > 1e-6).any()
            or ((x[charge] > 1e-7) & (x[discharge] > 1e-7)).any()
        ):
            net = dict(zip((p.start for p in products), x[discharge] - x[charge], strict=True))
            try:
                project(products, net, energy, battery, used, final=final)
            except ValueError:
                pass
            else:
                return Plan(
                    net,
                    "optimal" if solver.status == 0 else "feasible_limit",
                    solver.message,
                    float(-solver.fun),
                )
    fallback = {p.start: committed.get(p.start, 0.0) for p in products}
    try:
        project(products, fallback, energy, battery, used, final=final)
    except ValueError as exc:
        return Plan({}, "infeasible", f"{solver.message}. Hold infeasible: {exc}")
    return Plan(fallback, "hold_fallback", solver.message)
