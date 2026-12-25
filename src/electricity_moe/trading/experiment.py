"""Economic comparison under one shared battery and execution policy."""

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from electricity_moe.evaluation.economics import CASH, account, compare_daily
from electricity_moe.trading.battery import Battery
from electricity_moe.trading.constraints import Product
from electricity_moe.trading.execution import Execution, Quote
from electricity_moe.trading.optimizer import Policy, Price, optimize
from electricity_moe.trading.rolling_horizon import ForecastBook, Replay, RollingReplay, grid

STRATEGIES = {
    "T01": None,
    "T02": "DA_FORECAST",
    "T03": "B01",
    "T04": "B04",
    "T05": "B05",
    "T06": "B06",
    "T07": "B10",
    "T08": "B11",
    "T09": "B12",
    "T10": "B13",
}


class TradingConfig(BaseModel, frozen=True, extra="forbid"):
    battery: Battery = Field(default_factory=Battery)
    execution: Execution = Field(default_factory=Execution)
    policy: Policy = Field(default_factory=Policy)


@dataclass(frozen=True)
class Market:
    products: list[Product]
    quotes: list[Quote]
    settlement: dict


def oracle_bound(market: Market, cfg: TradingConfig) -> Replay | None:
    """Full-liquidity, single-index-price upper bound for the declared proxy only."""
    if cfg.execution.mode != "index_proxy":
        return None
    prices = {}
    ex = cfg.execution
    for p in market.products:
        price = float(market.settlement[p.start])
        edge = ex.proxy_spread / 2 + ex.slippage
        prices[p.start] = Price(price + edge + ex.buy_fee, price - edge - ex.sell_fee, "oracle")
    products = grid(market.products)
    plan = optimize(
        products, prices, {}, cfg.battery.initial, cfg.battery, cfg.policy, {}, final=True
    )
    if plan.status != "optimal":
        return None
    dispatch = RollingReplay(
        products, ForecastBook(pd.DataFrame()), [], cfg.battery, ex, cfg.policy
    )
    dispatch.net.update(plan.net_mw)
    dispatch.deliver(products[-1].end)
    fills = []
    for i, p in enumerate(products):
        power = plan.net_mw[p.start]
        if abs(power) < 1e-8:
            continue
        side = "sell" if power > 0 else "buy"
        mwh = abs(power) * p.hours
        fills.append(
            {
                "order_id": i,
                "delivery_start": p.start,
                "executed_at": p.gate,
                "side": side,
                "mwh": mwh,
                "price": None,
                "fee_eur": mwh * (ex.sell_fee if power > 0 else ex.buy_fee),
                "status": "oracle_allocation",
            }
        )
    return Replay(
        pd.DataFrame(),
        pd.DataFrame(fills),
        pd.DataFrame(),
        pd.DataFrame(dispatch.dispatch),
        pd.DataFrame([{"status": plan.status, "message": plan.solver_message}]),
        "complete",
    )


def compare_strategies(
    market: Market,
    forecasts: pd.DataFrame,
    config: TradingConfig,
    start: datetime,
    *,
    drift: str | None = None,
    alternate_drift: str | None = None,
    day_ahead: Market | None = None,
    scored: pd.DataFrame | None = None,
    bound: bool = True,
) -> dict[str, pd.DataFrame]:
    book = ForecastBook(forecasts)
    strategies = {**STRATEGIES, "T11": drift}
    if alternate_drift:
        strategies["T13"] = alternate_drift
    tables: dict[str, list[pd.DataFrame]] = {}
    summary, coverage = [], []
    for name in (*strategies, "T12"):
        use_market = day_ahead if name == "T02" else market
        source = strategies.get(name)
        if name == "T12":
            replay = oracle_bound(market, config) if bound else None
            unavailable = "requires an optimal index-proxy bound"
        elif name == "T02" and (use_market is None or config.execution.mode != "index_proxy"):
            replay, unavailable = None, "needs distinct pre-auction forecasts and clearing proxy"
        elif name != "T01" and (source is None or not book.has(source)):
            replay, unavailable = None, "forecast stream unavailable or drift policy not frozen"
        else:
            policy = config.policy
            if name == "T02":
                # The day-ahead auction prices its next-day grid at a separate session.
                policy = policy.model_copy(update={"horizon_hours": 48.0})
            simulator = RollingReplay(
                use_market.products,
                book,
                use_market.quotes,
                config.battery,
                config.execution,
                policy,
            )
            replay = simulator.run(
                start,
                source,
                reference=(name not in {"T01", "T02"} and config.policy.use_day_ahead_reference),
            )
            unavailable = ""
        if replay is None:
            coverage.append({"strategy": name, "status": "unsupported", "reason": unavailable})
            continue
        fills, dispatch, daily, metrics = account(
            replay, config.battery, config.execution, use_market.settlement
        )
        basis = (
            "oracle_index_bound"
            if name == "T12"
            else (
                "historical_quote_simulation"
                if config.execution.mode == "quotes"
                else "index_proxy"
            )
        )
        coverage.append({"strategy": name, "status": replay.status, "reason": ""})
        summary.append({"strategy": name, "basis": basis, **metrics})
        outstanding = pd.DataFrame()
        if not replay.orders.empty:
            outstanding = replay.orders[
                ["id", "submitted_at", "scheduled_arrival", "delivery_start"]
            ].rename(columns={"id": "order_id"})
            if not replay.fills.empty:
                outstanding = outstanding.merge(
                    replay.fills[["order_id", "executed_at", "status"]].rename(
                        columns={"executed_at": "resolved_at"}
                    ),
                    on="order_id",
                    how="left",
                    validate="one_to_one",
                )
            else:
                outstanding["resolved_at"] = pd.NaT
                outstanding["status"] = None
            outstanding["open_at_end"] = outstanding["resolved_at"].isna()
        parts = {
            "orders": replay.orders,
            "outstanding": outstanding,
            "fills": fills,
            "order_events": replay.fills,
            "commitments": replay.commitments,
            "dispatch": dispatch,
            "daily": daily,
            "solver": replay.solver,
        }
        if not daily.empty:
            monthly = daily.assign(month=daily["day"].dt.to_period("M").astype(str))
            parts["monthly"] = monthly.groupby("month", as_index=False)[CASH].sum()
        for key, table in parts.items():
            if not table.empty:
                tables.setdefault(key, []).append(table.assign(strategy=name, basis=basis))
    result = {key: pd.concat(values, ignore_index=True) for key, values in tables.items()}
    result["summary"] = pd.DataFrame(summary)
    result["coverage"] = pd.DataFrame(coverage)
    if "daily" in result:
        complete = set(
            result["summary"].loc[result["summary"]["status"].eq("complete"), "strategy"]
        )
        daily = result["daily"].loc[result["daily"]["strategy"].isin(complete)]
        result["economic_tests"] = compare_daily(daily)
        base = result["summary"].loc[result["summary"]["strategy"].eq("T04")]
        if "T04" in complete and not base.empty:
            profit = base["profit_eur"].iloc[0]
            diff = (result["summary"]["profit_eur"] - profit).where(
                result["summary"]["strategy"].isin(complete)
            )
            result["summary"]["increment_vs_T04_eur"] = diff
            result["summary"]["relative_vs_T04"] = diff / profit if profit > 0 else np.nan
    if scored is not None and "dispatch" in result:
        result.update(_analysis(result["dispatch"], scored, strategies))
    return result


def _analysis(dispatch, scored, strategies):
    allowed = [
        "delivery_start",
        "actual_price",
        "extreme_low",
        "extreme_high",
        "high_residual_load",
        "persistence_prediction",
        *(c for c in scored if c.endswith("_relevance")),
        *(s for s in strategies.values() if s),
    ]
    source = scored.loc[:, [c for c in dict.fromkeys(allowed) if c in scored]]
    if source["delivery_start"].duplicated().any():
        raise ValueError(
            "use one fixed-horizon evaluation row per delivery for economic attribution"
        )
    joined = dispatch.merge(source, on="delivery_start", how="left", validate="many_to_one")
    subsets = {
        c.removesuffix("_relevance"): joined[c].ge(0.5)
        for c in source
        if c.endswith("_relevance") and not c.startswith(("rule_", "ramp_"))
    }
    actual = joined["actual_price"]
    subsets["negative"] = actual.lt(0)
    if {"extreme_low", "extreme_high"} <= set(joined):
        subsets["extreme"] = actual.lt(joined["extreme_low"]) | actual.gt(joined["extreme_high"])
    if "high_residual_load" in joined:
        subsets["high_residual_load"] = joined["high_residual_load"].eq(True)
    regime, accuracy = [], []
    for name, mask in subsets.items():
        for strategy, part in joined.loc[mask].groupby("strategy"):
            regime.append(
                {
                    "regime": name,
                    "strategy": strategy,
                    "intervals": len(part),
                    "profit_eur": part["profit_eur"].sum(),
                }
            )
    for strategy, group in joined.groupby("strategy"):
        column = strategies.get(strategy)
        if column not in group:
            continue
        group = group.dropna(subset=[column, "actual_price"])
        if group.empty:
            continue
        error = group[column] - group["actual_price"]
        row = {
            "strategy": strategy,
            "mae": error.abs().mean(),
            "profit_eur": group["profit_eur"].sum(),
            "intervals": len(group),
        }
        if "persistence_prediction" in group:
            aligned = group.dropna(subset=["persistence_prediction"])
            ref = aligned["persistence_prediction"]
            row["directional_accuracy"] = (
                np.sign(aligned[column] - ref).eq(np.sign(aligned["actual_price"] - ref)).mean()
            )
        accuracy.append(row)
    return {"regime_economics": pd.DataFrame(regime), "accuracy_economics": pd.DataFrame(accuracy)}
