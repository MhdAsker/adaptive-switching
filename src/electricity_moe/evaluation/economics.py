"""Settlement, inventory-adjusted P&L, and paired economic inference."""

import numpy as np
import pandas as pd

from electricity_moe.evaluation.statistical_tests import diebold_mariano, holm
from electricity_moe.trading.battery import Battery
from electricity_moe.trading.execution import Execution, Fill, settlement_price
from electricity_moe.trading.rolling_horizon import Replay

CASH = [
    "sell_eur",
    "buy_eur",
    "fees_eur",
    "degradation_eur",
    "operating_eur",
    "inventory_eur",
    "profit_eur",
]


def account(replay: Replay, battery: Battery, execution: Execution, index: dict):
    executed = replay.fills.copy()
    if not executed.empty:
        executed = executed.loc[executed["mwh"] > 0].copy()
    if not executed.empty:
        executed["price"] = [
            settlement_price(
                Fill(**{**row, "price": None if pd.isna(row["price"]) else row["price"]}),
                execution,
                index,
            )
            for row in executed.to_dict("records")
        ]
        executed["sell_eur"] = (executed["mwh"] * executed["price"]).where(
            executed["side"].eq("sell"), 0.0
        )
        executed["buy_eur"] = (executed["mwh"] * executed["price"]).where(
            executed["side"].eq("buy"), 0.0
        )
        cash = executed.groupby("delivery_start")[["sell_eur", "buy_eur", "fee_eur"]].sum()
    else:
        cash = pd.DataFrame(
            columns=["sell_eur", "buy_eur", "fee_eur"],
            index=pd.DatetimeIndex([], tz="UTC", name="delivery_start"),
        )
    if replay.dispatch.empty:
        return executed, pd.DataFrame(), pd.DataFrame(), {"status": replay.status}
    view = replay.dispatch.join(cash, on="delivery_start")
    for column in cash:
        view[column] = pd.to_numeric(view[column]).fillna(0.0)
    view = view.rename(columns={"fee_eur": "fees_eur"})
    view["throughput_mwh"] = view["charge_mwh"] + view["discharge_mwh"]
    view["degradation_eur"] = battery.degradation_eur_mwh * view["throughput_mwh"]
    view["operating_eur"] = (
        view["sell_eur"] - view["buy_eur"] - view["fees_eur"] - view["degradation_eur"]
    )
    view["inventory_eur"] = battery.inventory_eur_mwh * (view["energy_end"] - view["energy_start"])
    view["profit_eur"] = view["operating_eur"] + view["inventory_eur"]
    view["day"] = (
        view["delivery_start"].dt.tz_convert("Europe/Berlin").dt.tz_localize(None).dt.normalize()
    )
    view["cumulative_eur"] = view["profit_eur"].cumsum()
    daily = view.groupby("day", as_index=False)[CASH].sum()
    daily["cumulative_eur"] = daily["profit_eur"].cumsum()
    profit = daily["profit_eur"]
    path = np.r_[0.0, daily["cumulative_eur"].to_numpy()]
    totals = view[CASH].sum().to_dict()
    var = float(np.quantile(profit, 0.05))
    summary = {
        **totals,
        "status": replay.status,
        "days": len(daily),
        "average_daily_eur": profit.mean(),
        "daily_volatility_eur": profit.std(),
        "worst_daily_eur": profit.min(),
        "var_loss_eur_95": -var,
        "cvar_loss_eur_95": -profit.loc[profit <= var].mean(),
        "max_drawdown_eur": float((np.maximum.accumulate(path) - path).max()),
        "downside_deviation_eur": np.sqrt(np.mean(np.minimum(profit, 0.0) ** 2)),
        "profitable_day_share": (profit > 0).mean(),
        "profit_per_capacity_mwh": totals["profit_eur"] / battery.capacity_mwh,
        "profit_per_rated_mw": totals["profit_eur"] / max(battery.charge_mw, battery.discharge_mw),
        **view[["charge_mwh", "discharge_mwh", "throughput_mwh", "loss_mwh"]].sum().to_dict(),
        "cycles": view["throughput_mwh"].sum() / (2 * battery.capacity_mwh),
        "average_soc": view["energy_end"].mean() / battery.capacity_mwh,
        "minimum_soc": min(view["energy_start"].min(), view["energy_end"].min())
        / battery.capacity_mwh,
        "maximum_soc": max(view["energy_start"].max(), view["energy_end"].max())
        / battery.capacity_mwh,
        "utilization": (view["throughput_mwh"] > 1e-8).mean(),
        "executed_trades": len(executed),
        "submitted_orders": len(replay.orders),
        "order_fill_rate": len(executed) / len(replay.orders) if len(replay.orders) else np.nan,
        "constraint_violations": int(replay.status != "complete"),
    }
    return executed, view, daily, summary


def compare_daily(daily: pd.DataFrame, *, baseline="T04", seed=20261225, draws=500):
    if daily.empty or baseline not in set(daily["strategy"]):
        return pd.DataFrame()
    wide = daily.pivot(index="day", columns="strategy", values="profit_eur")
    if "T12" in wide:
        wide = wide.drop(columns="T12")
    rng = np.random.default_rng(seed)
    rows = []
    for name in wide.drop(columns=baseline):
        paired = wide[[name, baseline]].dropna()
        if paired.empty:
            continue
        diff = paired[name] - paired[baseline]
        # Preserve calendar gaps as zero counts in HAC and contiguous-day bootstrap.
        blocks = pd.DataFrame({"n": 1, "abs_a": paired[name], "abs_b": paired[baseline]}).asfreq(
            "D", fill_value=0
        )
        test = diebold_mariano(blocks, lag=7)
        values = (blocks["abs_a"] - blocks["abs_b"]).to_numpy()
        counts = blocks["n"].to_numpy()
        for length in (1, 3, 7):
            means = []
            if len(diff) >= 3 and len(values) >= 2 * length:
                for _ in range(draws):
                    starts = rng.integers(len(values), size=int(np.ceil(len(values) / length)))
                    ids = ((starts[:, None] + np.arange(length)) % len(values)).ravel()[
                        : len(values)
                    ]
                    if counts[ids].sum():
                        means.append(values[ids].sum() / counts[ids].sum())
            low, high = np.quantile(means, [0.025, 0.975]) if means else (np.nan, np.nan)
            rows.append(
                {
                    "strategy": name,
                    "baseline": baseline,
                    "days": len(diff),
                    "mean_difference_eur": diff.mean(),
                    "median_difference_eur": diff.median(),
                    "worst_difference_eur": diff.min(),
                    "block_days": length,
                    "mean_low_eur": low,
                    "mean_high_eur": high,
                    "hac_p": test["p_value"],
                }
            )
    result = pd.DataFrame(rows)
    if not result.empty:
        p = result.drop_duplicates("strategy").set_index("strategy")["hac_p"]
        result["holm_p"] = result["strategy"].map(pd.Series(holm(p.tolist()), index=p.index))
    return result
