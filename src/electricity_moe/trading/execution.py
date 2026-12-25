"""Latency-aware IOC execution and explicitly labeled index-proxy settlement."""

from bisect import bisect_right
from dataclasses import dataclass
from datetime import datetime, timedelta
from math import isfinite
from typing import Literal

from pydantic import AwareDatetime, BaseModel, Field, model_validator

from electricity_moe.trading.constraints import Product


class Execution(BaseModel, frozen=True, extra="forbid", allow_inf_nan=False):
    mode: Literal["quotes", "index_proxy"] = "quotes"
    buy_fee: float = Field(default=0.5, ge=0)
    sell_fee: float = Field(default=0.5, ge=0)
    slippage: float = Field(default=0.5, ge=0)
    latency_seconds: float = Field(default=10, ge=0)
    max_quote_age_seconds: float = Field(default=60, gt=0)
    participation: float = Field(default=0.25, gt=0, le=1)
    proxy_spread: float = Field(default=2, ge=0)
    proxy_fill_fraction: float = Field(default=1, ge=0, le=1)


class Quote(BaseModel, frozen=True, extra="forbid", allow_inf_nan=False):
    delivery_start: AwareDatetime
    observed_at: AwareDatetime
    bid: float
    ask: float
    bid_mwh: float = Field(ge=0)
    ask_mwh: float = Field(ge=0)

    @model_validator(mode="after")
    def ordered(self):
        if self.bid > self.ask or self.observed_at >= self.delivery_start:
            raise ValueError("invalid quote spread or clock")
        return self


@dataclass(frozen=True)
class Order:
    id: int
    product: Product
    submitted_at: datetime
    delta_mw: float
    forecast_id: str | None = None
    price_source: str = ""
    forecast_issued_at: datetime | None = None
    forecast_price: float | None = None


@dataclass(frozen=True)
class Fill:
    order_id: int
    executed_at: datetime
    delivery_start: datetime
    side: Literal["buy", "sell"]
    mwh: float
    price: float | None
    fee_eur: float
    status: str


class ExecutionBook:
    def __init__(self, config: Execution, quotes: list[Quote]) -> None:
        self.config = config
        self.quotes: dict[datetime, list[Quote]] = {}
        self.times: dict[datetime, list[datetime]] = {}
        self.consumed: dict[tuple, float] = {}
        for quote in sorted(quotes, key=lambda x: x.observed_at):
            stamps = self.times.setdefault(quote.delivery_start, [])
            if stamps and stamps[-1] == quote.observed_at:
                raise ValueError("duplicate top-of-book timestamp for delivery")
            stamps.append(quote.observed_at)
            self.quotes.setdefault(quote.delivery_start, []).append(quote)

    def arrival(self, order: Order) -> datetime:
        return order.submitted_at + timedelta(seconds=self.config.latency_seconds)

    def snapshot(self, at: datetime, product: Product) -> Quote | None:
        index = bisect_right(self.times.get(product.start, []), at) - 1
        if index < 0:
            return None
        quote = self.quotes[product.start][index]
        age = (at - quote.observed_at).total_seconds()
        if age > self.config.max_quote_age_seconds or quote.observed_at < product.opens:
            return None
        return quote

    def execute(self, order: Order, limit_mwh: float) -> Fill:
        p, cfg = order.product, self.config
        at = self.arrival(order)
        side = "buy" if order.delta_mw < 0 else "sell"
        requested = abs(order.delta_mw) * p.hours
        fee = cfg.buy_fee if side == "buy" else cfg.sell_fee

        def result(status, amount=0.0, price=None):
            return Fill(order.id, at, p.start, side, amount, price, amount * fee, status)

        if not p.opens <= order.submitted_at <= at < p.gate:
            return result("outside_gate")
        if limit_mwh <= 1e-8:
            return result("physical_limit")
        amount = min(requested, limit_mwh)
        price = None
        if cfg.mode == "quotes":
            quote = self.snapshot(at, p)
            if quote is None:
                return result("no_fresh_quote")
            depth = quote.ask_mwh if side == "buy" else quote.bid_mwh
            price = quote.ask + cfg.slippage if side == "buy" else quote.bid - cfg.slippage
            key = (p.start, quote.observed_at, side)
            used = self.consumed.get(key, 0.0)
            amount = min(amount, max(0.0, depth * cfg.participation - used))
            self.consumed[key] = used + amount
        else:
            amount = min(amount, requested * cfg.proxy_fill_fraction)
        if amount <= 1e-8:
            return result("no_liquidity")
        return result("filled" if amount >= requested - 1e-8 else "partial", amount, price)


def settlement_price(fill: Fill, config: Execution, index: dict) -> float:
    if fill.price is not None:
        return fill.price
    if config.mode != "index_proxy" or fill.delivery_start not in index:
        raise ValueError("execution price absent from settlement inputs")
    base = float(index[fill.delivery_start])
    if not isfinite(base):
        raise ValueError("nonfinite proxy settlement price")
    edge = config.proxy_spread / 2 + config.slippage
    return base + edge if fill.side == "buy" else base - edge
