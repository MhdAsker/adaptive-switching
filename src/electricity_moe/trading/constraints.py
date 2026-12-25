"""Validated market products and feasibility of committed physical dispatch."""

from datetime import UTC, datetime, timedelta
from math import isfinite
from zoneinfo import ZoneInfo

from pydantic import AwareDatetime, BaseModel, model_validator

from electricity_moe.trading.battery import TOL, Battery

BERLIN = ZoneInfo("Europe/Berlin")


class Product(BaseModel, frozen=True, extra="forbid"):
    start: AwareDatetime
    end: AwareDatetime
    opens: AwareDatetime
    gate: AwareDatetime

    @model_validator(mode="after")
    def ordered(self):
        if not self.opens < self.gate <= self.start < self.end:
            raise ValueError("invalid opening, gate or delivery timestamps")
        if self.end.astimezone(UTC) - self.start.astimezone(UTC) != timedelta(minutes=15):
            raise ValueError("Phase 4 requires 15-minute physical delivery products")
        return self

    @property
    def hours(self) -> float:
        return (self.end.astimezone(UTC) - self.start.astimezone(UTC)).total_seconds() / 3600

    @property
    def day(self):
        return self.start.astimezone(BERLIN).date()


def project(
    products: list[Product],
    committed: dict[datetime, float],
    energy: float,
    battery: Battery,
    used: dict,
    *,
    final: bool = False,
) -> list[float]:
    """Return post-interval energy for fixed grid-side net positions in MW."""
    stored = []
    throughput = used.copy()
    for product in products:
        net = committed.get(product.start, 0.0)
        if not isfinite(net):
            raise ValueError("nonfinite commitment")
        energy = battery.step(energy, max(-net, 0.0), max(net, 0.0), product.hours)
        stored.append(energy)
        throughput[product.day] = throughput.get(product.day, 0.0) + abs(net) * product.hours
        if (
            battery.max_daily_cycles is not None
            and throughput[product.day] > 2 * battery.capacity_mwh * battery.max_daily_cycles + TOL
        ):
            raise ValueError("daily cycling limit exceeded")
    if final:
        target = battery.capacity_mwh * battery.terminal_soc
        if (battery.terminal == "fixed" and abs(energy - target) > TOL) or (
            battery.terminal == "minimum" and energy < target - TOL
        ):
            raise ValueError("terminal energy requirement violated")
    return stored
