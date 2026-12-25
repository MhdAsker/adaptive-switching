"""Synthetic software cases with independently calculable dispatch and settlement."""

from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from electricity_moe.evaluation.economics import account, compare_daily
from electricity_moe.trading.battery import Battery
from electricity_moe.trading.constraints import Product
from electricity_moe.trading.execution import Execution, ExecutionBook, Order, Quote
from electricity_moe.trading.experiment import Market, TradingConfig, compare_strategies
from electricity_moe.trading.optimizer import Policy, Price, optimize
from electricity_moe.trading.rolling_horizon import ForecastBook, RollingReplay

START = datetime(2025, 1, 1, 10, tzinfo=UTC)


def product(i):
    start = START + timedelta(minutes=15 * i)
    return Product(
        start=start,
        end=start + timedelta(minutes=15),
        opens=START - timedelta(days=1),
        gate=start - timedelta(minutes=5),
    )


def battery(**changes):
    return Battery(
        capacity_mwh=1,
        eta_charge=1,
        eta_discharge=1,
        round_trip_efficiency=1,
        degradation_eur_mwh=2,
        terminal="fixed",
        **changes,
    )


def test_battery_balance_efficiency_and_limits():
    b = Battery(
        eta_charge=0.8,
        eta_discharge=0.9,
        round_trip_efficiency=0.72,
        self_discharge_per_hour=0.01,
        auxiliary_mw=0.02,
    )
    e = 1 * 0.99**0.25 + 0.8 * 0.25 - 0.02 * 0.25
    assert b.step(1, 1, 0, 0.25) == pytest.approx(e)
    assert b.step(e, 0, 0.5, 0.25) == pytest.approx(e * 0.99**0.25 - 0.125 / 0.9 - 0.005)
    for args in [
        (1, 1, 0.5, 0.25),
        (1, 1.1, 0, 0.25),
        (1, 0, 1.1, 0.25),
        (0.2, 0, 1, 0.25),
        (1.8, 1, 0, 0.25),
    ]:
        with pytest.raises(ValueError):
            b.step(*args)


def test_negative_prices_terminal_and_unavailable_fallback():
    p, q = product(0), product(1)
    b = battery()
    a = optimize(
        [p, q],
        {p.start: Price(-50, -50, "test"), q.start: Price(50, 50, "test")},
        {},
        b.initial,
        b,
        Policy(),
        {},
        final=True,
    )
    assert a.status == "optimal"
    assert a.net_mw == {p.start: -1, q.start: 1}
    assert a.objective_eur == pytest.approx(24)
    negative = {p.start: Price(-400, -400, "test")}
    one = optimize([p], negative, {}, b.initial, b, Policy(), {}, final=True)
    assert one.net_mw[p.start] == pytest.approx(0)
    locked = optimize([p], {}, {p.start: 1.0}, b.lower, b, Policy(), {})
    assert locked.status == "infeasible"


def test_ioc_depth_latency_and_gate():
    p = product(0)
    at = START - timedelta(minutes=6)
    quote = Quote(delivery_start=p.start, observed_at=at, ask=20, bid=10, ask_mwh=0.4, bid_mwh=0.5)
    future = quote.model_copy(update={"observed_at": at + timedelta(seconds=30), "ask": 100.0})
    book = ExecutionBook(Execution(latency_seconds=10, participation=0.25), [future, quote])
    trade = book.execute(Order(0, p, at, -1), 1)
    assert (trade.status, trade.price, trade.mwh) == ("partial", 20.5, 0.1)
    assert book.execute(Order(1, p, at, -1), 1).status == "no_liquidity"
    assert book.execute(Order(2, p, p.gate - timedelta(seconds=10), -1), 1).status == "outside_gate"


def forecasts(p, q):
    return pd.DataFrame(
        [
            {
                "forecast_id": str(i),
                "strategy_id": "B04",
                "delivery_start": x.start,
                "forecast_issued_at": START - timedelta(hours=1),
                "available_at": START - timedelta(hours=1),
                "predicted_price_eur_mwh": y,
            }
            for i, (x, y) in enumerate([(p, -50.0), (q, 75.0)])
        ]
    )


def test_rolling_accounting_and_no_future_forecasts():
    p, q = product(0), product(1)
    data = forecasts(p, q)
    hidden = data.copy()
    hidden.loc[1, "available_at"] = q.gate
    assert ForecastBook(hidden).get("B04", q.start, START) is None
    with pytest.raises(ValueError, match="issuance-only"):
        ForecastBook(data.assign(actual_price=5.0))
    b = battery()
    e = Execution(mode="index_proxy", buy_fee=1, sell_fee=2, slippage=0, proxy_spread=0)
    replay = RollingReplay([p, q], ForecastBook(data), [], b, e, Policy(horizon_hours=2)).run(
        START - timedelta(hours=1), "B04"
    )
    index = {p.start: -20, q.start: 60}
    fills, dispatch, _, summary = account(replay, b, e, index)
    assert replay.status == "complete"
    assert dispatch["energy_end"].tolist() == pytest.approx([0.75, 0.5])
    assert fills["price"].tolist() == [-20, 60]
    assert summary["fees_eur"] == pytest.approx(0.75)
    assert summary["degradation_eur"] == pytest.approx(1)
    assert summary["operating_eur"] == pytest.approx(18.25)
    assert summary["inventory_eur"] == 0


def test_rebalance_is_financial_and_dispatch_occurs_once():
    p = product(0)
    b = Battery()
    replay = RollingReplay(
        [p],
        ForecastBook(pd.DataFrame()),
        [],
        b,
        Execution(mode="index_proxy", latency_seconds=0),
        Policy(),
    )
    from heapq import heappush

    for i, delta in enumerate((-1.0, 0.4)):
        t = START - timedelta(minutes=15 - i)
        heappush(replay.pending, (t, i, Order(i, p, t, delta)))
    replay._advance(START)
    assert replay.energy == b.initial
    replay._advance(p.end)
    assert len(replay.fills) == 2 and len(replay.dispatch) == 1
    assert replay.energy == pytest.approx(b.initial + 0.15 * b.eta_charge)


def test_same_grid_strategy_comparison_and_proxy_only_bound():
    p, q = product(0), product(1)
    frame = forecasts(p, q)
    same = frame.assign(strategy_id="B13", forecast_id=["a", "b"])
    m = Market([p, q], [], {p.start: -20.0, q.start: 60.0})
    cfg = TradingConfig(
        battery=battery(), execution=Execution(mode="index_proxy"), policy=Policy(horizon_hours=2)
    )
    result = compare_strategies(m, pd.concat([frame, same]), cfg, START - timedelta(hours=1))
    report = result["summary"].set_index("strategy")
    assert report.loc["T04", "profit_eur"] == report.loc["T10", "profit_eur"]
    assert report.loc["T12", "basis"] == "oracle_index_bound"
    assert report.loc["T01", "profit_eur"] == 0
    assert "T02" not in report.index
    assert (
        compare_daily(result["daily"])
        .loc[lambda x: x["strategy"].eq("T10"), "mean_difference_eur"]
        .eq(0)
        .all()
    )


def test_research_market_loader_rejects_software_fixtures(tmp_path):
    import json

    from scripts.run_phase4 import load_market

    receipt = {
        "provider": "unit test",
        "license_basis": "fixture",
        "market_area": "DE_LU",
        "rules_version": "fixture",
        "provenance": "synthetic software check",
        "data_kind": "synthetic_test",
    }
    (tmp_path / "manifest.json").write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match="historical DE-LU"):
        load_market(tmp_path, "index_proxy")


def test_unavailable_curve_is_not_reported_as_an_economic_comparison():
    p, q = product(0), product(1)
    frame = forecasts(p, q).assign(available_at=START + timedelta(minutes=15))
    run = RollingReplay(
        [p, q], ForecastBook(frame), [], battery(), Execution(mode="index_proxy"), Policy()
    ).run(START - timedelta(hours=1), "B04")
    assert run.status == "no_eligible_forecasts"
    assert run.orders.empty
