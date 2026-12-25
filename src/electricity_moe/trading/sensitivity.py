"""Predeclared scenario grids and discrete break-even brackets."""

import numpy as np
import pandas as pd

from electricity_moe.trading.experiment import TradingConfig


def scenarios(base: TradingConfig):
    yield "base", 0.0, base
    for hours in (1, 2, 4):
        yield (
            "storage_hours",
            hours,
            base.model_copy(
                update={
                    "battery": base.battery.model_copy(
                        update={
                            "capacity_mwh": hours
                            * max(base.battery.charge_mw, base.battery.discharge_mw)
                        }
                    )
                }
            ),
        )
    for power in (0.5, 1.0, 2.0):
        yield (
            "power_mw",
            power,
            base.model_copy(
                update={
                    "battery": base.battery.model_copy(
                        update={"charge_mw": power, "discharge_mw": power}
                    )
                }
            ),
        )
    for efficiency in (0.8, 0.9, 0.95):
        yield (
            "rt_efficiency",
            efficiency,
            base.model_copy(
                update={
                    "battery": base.battery.model_copy(
                        update={
                            "eta_charge": efficiency**0.5,
                            "eta_discharge": efficiency**0.5,
                            "round_trip_efficiency": efficiency,
                        }
                    )
                }
            ),
        )
    for low, high in ((0.05, 0.95), (0.1, 0.9), (0.2, 0.8)):
        if all(low <= x <= high for x in (base.battery.initial_soc, base.battery.terminal_soc)):
            yield (
                "usable_soc",
                high - low,
                base.model_copy(
                    update={
                        "battery": base.battery.model_copy(update={"min_soc": low, "max_soc": high})
                    }
                ),
            )
    groups = {
        "battery": {"degradation_eur_mwh": (0, 5, 15), "inventory_eur_mwh": (25, 50, 100)},
        "execution": {
            "slippage": (0, 0.5, 2, 5),
            "latency_seconds": (0, 10, 60),
            **(
                {"proxy_spread": (0, 2, 6), "proxy_fill_fraction": (0.25, 0.5, 1)}
                if base.execution.mode == "index_proxy"
                else {"participation": (0.1, 0.25, 0.5)}
            ),
        },
        "policy": {
            "horizon_hours": (1, 3, 6, 12, 24),
            "decision_minutes": (5, 15, 30),
            "risk_margin": (0, 2, 5),
        },
    }
    for name in ("buy_fee", "sell_fee"):
        groups["execution"][name] = (0.0, 0.5, 2.0)
    for group, parameters in groups.items():
        for field, values in parameters.items():
            for value in values:
                updated = getattr(base, group).model_copy(update={field: value})
                yield field, value, base.model_copy(update={group: updated})


def break_even(results: pd.DataFrame) -> pd.DataFrame:
    columns = ["factor", "strategy", "lower", "upper", "gain_lower", "gain_upper"]
    brackets = []
    for (factor, strategy), group in results.groupby(["factor", "strategy"]):
        x = group.dropna(subset=["increment_vs_T04_eur"]).sort_values("value")
        for a, b in zip(x.itertuples(), x.iloc[1:].itertuples(), strict=False):
            low, high = a.increment_vs_T04_eur, b.increment_vs_T04_eur
            if a.value != b.value and np.sign(low) != np.sign(high):
                brackets.append((factor, strategy, a.value, b.value, low, high))
    return pd.DataFrame(brackets, columns=columns)
