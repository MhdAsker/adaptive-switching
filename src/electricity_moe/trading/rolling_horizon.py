"""Causal re-optimization with separate orders, fills, commitments and dispatch."""

from bisect import bisect_right
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from heapq import heappop, heappush
from itertools import pairwise

import numpy as np
import pandas as pd

from electricity_moe.data.time import to_utc
from electricity_moe.trading.battery import Battery
from electricity_moe.trading.constraints import Product, project
from electricity_moe.trading.execution import Execution, ExecutionBook, Order
from electricity_moe.trading.optimizer import Policy, Price, optimize

ISSUED = "forecast_issued_at"
PREDICTION = "predicted_price_eur_mwh"


class ForecastBook:
    def __init__(self, data: pd.DataFrame):
        forbidden = {"actual_price", "target_observed_at", "oracle_prediction"}
        if forbidden & set(data):
            raise ValueError("use an issuance-only forecast export")
        self.versions: dict[tuple, list[dict]] = {}
        self.times: dict[tuple, list[datetime]] = {}
        if data.empty:
            return
        columns = ["delivery_start", ISSUED, "available_at"]
        rows = data.copy()
        for col in columns:
            rows[col] = to_utc(rows[col])
        if (
            rows[columns].isna().any().any()
            or (rows["available_at"] < rows[ISSUED]).any()
            or (rows[ISSUED] >= rows["delivery_start"]).any()
        ):
            raise ValueError("invalid forecast timestamps")
        keys = ["strategy_id", "delivery_start", "available_at", ISSUED]
        if rows.duplicated(keys).any():
            raise ValueError("multiple eligible forecast streams for the same product and clocks")
        rows = rows.loc[np.isfinite(pd.to_numeric(rows[PREDICTION], errors="raise"))]
        for row in rows.sort_values(keys).to_dict("records"):
            key = row["strategy_id"], row["delivery_start"]
            self.versions.setdefault(key, []).append(row)
            self.times.setdefault(key, []).append(row["available_at"])

    def get(self, strategy: str, delivery: datetime, at: datetime) -> dict | None:
        key = strategy, delivery
        index = bisect_right(self.times.get(key, []), at) - 1
        if index < 0:
            return None
        # A late-arriving older vintage cannot roll back a forecast already available.
        eligible = self.versions[key][: index + 1]
        return max(eligible, key=lambda x: (x[ISSUED], x["available_at"]))

    def has(self, strategy: str) -> bool:
        return any(key[0] == strategy for key in self.times)


def grid(products: list[Product]) -> list[Product]:
    result = sorted(products, key=lambda p: p.start)
    if not result or any(a.end != b.start for a, b in pairwise(result)):
        raise ValueError("delivery grid must be nonempty and contiguous")
    return result


def forecast_price(row: dict, execution: Execution, policy: Policy, spread: float) -> Price:
    value = float(row[PREDICTION])
    lower = upper = value
    if policy.use_intervals:
        if row.get("interval_validated") is not True:
            raise ValueError(
                "interval policy requires chronologically validated forecast intervals"
            )
        lower = float(row["prediction_lower_eur_mwh"])
        upper = float(row["prediction_upper_eur_mwh"])
        if not lower <= value <= upper:
            raise ValueError("forecast interval must enclose the point forecast")
    edge = spread / 2 + execution.slippage + policy.risk_margin
    return Price(
        upper + edge + execution.buy_fee, lower - edge - execution.sell_fee, row["strategy_id"]
    )


@dataclass
class Replay:
    orders: pd.DataFrame
    fills: pd.DataFrame
    commitments: pd.DataFrame
    dispatch: pd.DataFrame
    solver: pd.DataFrame
    status: str


class RollingReplay:
    def __init__(self, products, forecasts, quotes, battery, execution, policy):
        self.products = grid(products)
        self.starts = [p.start for p in self.products]
        self.forecasts: ForecastBook = forecasts
        self.book = ExecutionBook(execution, quotes)
        self.battery: Battery = battery
        self.policy: Policy = policy
        self.energy = battery.initial
        self.used: dict = {}
        self.net: dict = {}
        self.cursor = 0
        self.pending: list = []
        self.pending_products: set = set()
        self.orders: list[dict] = []
        self.fills: list[dict] = []
        self.commitments: list[dict] = []
        self.dispatch: list[dict] = []
        self.statuses: list[dict] = []

    def deliver(self, at):
        while self.cursor < len(self.products) and self.products[self.cursor].end <= at:
            p = self.products[self.cursor]
            net = self.net.pop(p.start, 0.0)
            charge, discharge = max(0.0, -net), max(0.0, net)
            start = self.energy
            self.energy = self.battery.step(start, charge, discharge, p.hours)
            self.used[p.day] = self.used.get(p.day, 0.0) + abs(net) * p.hours
            self.dispatch.append(
                {
                    "delivery_start": p.start,
                    "delivery_end": p.end,
                    "energy_start": start,
                    "energy_end": self.energy,
                    "charge_mw": charge,
                    "discharge_mw": discharge,
                    "charge_mwh": charge * p.hours,
                    "discharge_mwh": discharge * p.hours,
                    "committed_mw": net,
                    "loss_mwh": start + (charge - discharge) * p.hours - self.energy,
                }
            )
            self.cursor += 1

    def _limit(self, order: Order):
        """Clip the order against the entire already committed physical trajectory."""
        p = order.product
        end = max(p.start, max(self.net, default=p.start))
        products = self.products[self.cursor : bisect_right(self.starts, end)]
        existing = self.net.get(p.start, 0.0)

        def feasible(fraction):
            test = {**self.net, p.start: existing + fraction * order.delta_mw}
            try:
                project(products, test, self.energy, self.battery, self.used)
            except ValueError:
                return False
            return True

        if feasible(1):
            return abs(order.delta_mw) * p.hours
        if not feasible(0):
            return 0.0
        lo, hi = 0.0, 1.0
        for _ in range(24):
            mid = (lo + hi) / 2
            if feasible(mid):
                lo = mid
            else:
                hi = mid
        return lo * abs(order.delta_mw) * p.hours

    def _advance(self, at):
        while self.pending and self.pending[0][0] <= at:
            arrival, _, order = heappop(self.pending)
            self.deliver(arrival)
            p = order.product
            self.pending_products.discard(p.start)
            fill = self.book.execute(order, self._limit(order) if arrival < p.gate else 0.0)
            self.fills.append(asdict(fill))
            if fill.mwh:
                before = self.net.get(p.start, 0.0)
                after = before + (-1 if fill.side == "buy" else 1) * fill.mwh / p.hours
                self.net[p.start] = after
                self.commitments.append(
                    {
                        "order_id": order.id,
                        "executed_at": arrival,
                        "delivery_start": p.start,
                        "prior_mw": before,
                        "committed_mw": after,
                    }
                )
        self.deliver(at)

    def _decide(self, at, strategy, reference):
        execution = self.book.config
        arrival = at + timedelta(seconds=execution.latency_seconds)
        horizon = at + timedelta(hours=self.policy.horizon_hours)
        eligible, prices = {}, {}
        last_commitment = max(self.net, default=at)
        products = []
        last = bisect_right(self.starts, max(horizon, last_commitment))
        for p in self.products[self.cursor : last]:
            products.append(p)
            if not (
                p.start <= horizon
                and p.opens <= at
                and arrival < p.gate
                and p.start not in self.pending_products
            ):
                continue
            row = self.forecasts.get(strategy, p.start, at)
            if row is None and reference:
                row = self.forecasts.get("DA_REFERENCE", p.start, at)
            if row is None:
                continue
            quote = self.book.snapshot(at, p) if execution.mode == "quotes" else None
            spread = quote.ask - quote.bid if quote is not None else execution.proxy_spread
            prices[p.start] = forecast_price(row, execution, self.policy, spread)
            eligible[p.start] = row
        if not prices:
            return
        plan = optimize(
            products,
            prices,
            self.net,
            self.energy,
            self.battery,
            self.policy,
            self.used,
            final=products[-1] == self.products[-1],
        )
        self.statuses.append(
            {
                "decision_at": at,
                "status": plan.status,
                "message": plan.solver_message,
                "priced_products": len(prices),
                "objective_eur": plan.objective_eur,
            }
        )
        if plan.status == "infeasible":
            # Keep existing irrevocable commitments and check each delivery independently.
            return
        for p in products:
            if p.start not in eligible:
                continue
            delta = plan.net_mw[p.start] - self.net.get(p.start, 0.0)
            if abs(delta) < 1e-6:
                continue
            row = eligible[p.start]
            order = Order(
                len(self.orders),
                p,
                at,
                delta,
                row.get("forecast_id"),
                row["strategy_id"],
                row[ISSUED],
                float(row[PREDICTION]),
            )
            data = asdict(order)
            data.pop("product")
            self.orders.append(
                {
                    **data,
                    "delivery_start": p.start,
                    "delivery_end": p.end,
                    "gate_at": p.gate,
                    "scheduled_arrival": arrival,
                }
            )
            self.pending_products.add(p.start)
            heappush(self.pending, (arrival, order.id, order))
        self._advance(at)

    def run(self, start: datetime, strategy: str | None, *, reference: bool = False) -> Replay:
        if start.tzinfo is None or start >= self.products[0].start:
            raise ValueError("decision clock must be aware and precede the delivery sample")
        label = "complete"
        try:
            for at in pd.date_range(
                start,
                self.products[-1].start,
                freq=pd.Timedelta(minutes=self.policy.decision_minutes),
            ):
                self._advance(at)
                if strategy is not None:
                    self._decide(at, strategy, reference)
            self._advance(self.products[-1].end)
            project([], {}, self.energy, self.battery, self.used, final=True)
            if strategy is not None and not self.statuses:
                label = "no_eligible_forecasts"
        except ValueError as exc:
            if not str(exc).startswith(("end energy", "terminal energy")):
                raise
            label = "physical_failure"
            self.statuses.append({"status": label, "message": str(exc)})
        return Replay(
            pd.DataFrame(self.orders),
            pd.DataFrame(self.fills),
            pd.DataFrame(self.commitments),
            pd.DataFrame(self.dispatch),
            pd.DataFrame(self.statuses),
            label,
        )
