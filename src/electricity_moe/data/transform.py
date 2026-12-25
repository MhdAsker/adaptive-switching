"""Unit normalization and continuous-intraday target construction."""

from __future__ import annotations

import numpy as np
import pandas as pd

from electricity_moe.data.errors import DataContractError, FutureInformationError
from electricity_moe.data.time import to_utc


def power_to_energy_mwh(power_mw: pd.Series, duration_minutes: int) -> pd.Series:
    if duration_minutes <= 0:
        raise DataContractError("duration_minutes must be positive")
    return pd.to_numeric(power_mw, errors="raise") * (duration_minutes / 60.0)


def normalize_energy_to_mwh(values: pd.Series, unit: str) -> pd.Series:
    factors = {"MWh": 1.0, "kWh": 1e-3, "GWh": 1e3}
    if unit not in factors:
        raise DataContractError(f"unsupported energy unit: {unit}")
    return pd.to_numeric(values, errors="raise") * factors[unit]


def build_id1_style_targets(
    products: pd.DataFrame,
    transactions: pd.DataFrame,
    *,
    issue_minutes_before_delivery: int = 60,
    window_end_minutes_before_delivery: int = 30,
    publication_delay_minutes: int = 0,
) -> pd.DataFrame:
    """Aggregate future transactions into a declared ID1-style VWAP.

    `products` requires product_id, delivery_start, and delivery_end. `transactions` requires
    product_id, execution_time, price_eur_mwh, and volume_mwh. Empty windows remain NaN.
    """
    product_required = {"product_id", "delivery_start", "delivery_end"}
    trade_required = {"product_id", "execution_time", "price_eur_mwh", "volume_mwh"}
    if product_required - set(products) or trade_required - set(transactions):
        raise DataContractError("product or transaction schema is incomplete")
    if issue_minutes_before_delivery <= window_end_minutes_before_delivery:
        raise DataContractError("target window must have positive duration")

    product_frame = products.copy()
    trade_frame = transactions.copy()
    product_frame["delivery_start"] = to_utc(product_frame["delivery_start"])
    product_frame["delivery_end"] = to_utc(product_frame["delivery_end"])
    trade_frame["execution_time"] = to_utc(trade_frame["execution_time"])
    if (pd.to_numeric(trade_frame["volume_mwh"], errors="raise") <= 0).any():
        raise DataContractError("transaction volume must be positive")

    product_frame["forecast_issued_at"] = product_frame["delivery_start"] - pd.to_timedelta(
        issue_minutes_before_delivery, unit="m"
    )
    product_frame["target_window_end"] = product_frame["delivery_start"] - pd.to_timedelta(
        window_end_minutes_before_delivery, unit="m"
    )
    product_frame["target_observed_at"] = product_frame["target_window_end"] + pd.to_timedelta(
        publication_delay_minutes, unit="m"
    )
    merged = trade_frame.merge(
        product_frame[["product_id", "forecast_issued_at", "target_window_end"]],
        on="product_id",
        how="inner",
        validate="many_to_one",
    )
    eligible = merged[
        (merged["execution_time"] >= merged["forecast_issued_at"])
        & (merged["execution_time"] < merged["target_window_end"])
    ].copy()
    if not eligible.empty and (
        eligible["execution_time"] < eligible["forecast_issued_at"]
    ).any():
        raise FutureInformationError("target unexpectedly includes pre-issuance transactions")
    eligible["turnover"] = eligible["price_eur_mwh"] * eligible["volume_mwh"]
    aggregate = eligible.groupby("product_id", as_index=False).agg(
        target_turnover=("turnover", "sum"),
        target_volume_mwh=("volume_mwh", "sum"),
        target_trade_count=("execution_time", "size"),
    )
    result = product_frame.merge(aggregate, on="product_id", how="left", validate="one_to_one")
    result["target_price_eur_mwh"] = result["target_turnover"] / result["target_volume_mwh"]
    result["target_trade_count"] = result["target_trade_count"].fillna(0).astype("int64")
    result["no_trade"] = result["target_trade_count"].eq(0)
    result.loc[result["no_trade"], "target_price_eur_mwh"] = np.nan
    return result

