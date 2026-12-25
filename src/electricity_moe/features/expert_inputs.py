"""Build expert matrices from audited, availability-stamped issue snapshots."""

from __future__ import annotations

import numpy as np
import pandas as pd

from electricity_moe.data.errors import DataContractError, FutureInformationError
from electricity_moe.data.time import to_utc

ISSUE = "forecast_issued_at"
ID_PRICE = "observable_price_eur_mwh"
DA_PRICE = "day_ahead_price_eur_mwh"
MARKET_RAW = (ID_PRICE, DA_PRICE, "trading_volume_mwh", "transaction_count", "bid_ask_eur_mwh")
WIND_RAW = (
    "wind_onshore_forecast_mw",
    "wind_offshore_forecast_mw",
    "wind_forecast_mw",
    "wind_forecast_revision_mw",
    "historical_wind_error_mw",
    "wind_speed_ms",
    "wind_forecast_uncertainty_mw",
    "wind_prev_delivery_mw",
)
SOLAR_RAW = (
    "solar_forecast_mw",
    "shortwave_radiation_wm2",
    "cloud_cover_pct",
    "solar_forecast_revision_mw",
    "historical_solar_error_mw",
    "solar_prev_delivery_mw",
)
SCARCITY_RAW = (
    "load_forecast_mw",
    "demand_revision_mw",
    "load_prev_delivery_mw",
    "conventional_available_mw",
    "outage_mw",
    "import_available_mw",
    "temperature_c",
    "cross_border_flow_mw",
)
INPUTS = (*MARKET_RAW, *WIND_RAW, *SOLAR_RAW, *SCARCITY_RAW)
CONTROL = (
    ID_PRICE,
    DA_PRICE,
    "local_hour_sin",
    "local_hour_cos",
    "local_weekday",
    "local_month",
    "utc_offset_minutes",
)
GROUPS = {
    "wind": (*WIND_RAW, "wind_penetration", "wind_ramp_mw", "wind_residual_mw", "wind_x_da"),
    "solar": (
        *SOLAR_RAW,
        "solar_penetration",
        "solar_ramp_mw",
        "solar_residual_mw",
        "solar_x_load",
        "daylight_hours",
        "solar_elevation_deg",
    ),
    "scarcity": (
        *SCARCITY_RAW,
        "load_ramp_mw",
        "residual_load_mw",
        "residual_load_ramp_mw",
        "supply_margin_mw",
        "residual_x_conventional",
    ),
    "momentum": (
        *MARKET_RAW,
        "id_lag_15m",
        "id_lag_60m",
        "da_lag_60m",
        "price_change_15m",
        "price_change_60m",
        "price_acceleration",
        "price_volatility",
        "price_ewm",
        "price_obs_count",
        "price_age_minutes",
        "id_da_spread",
        "minutes_to_delivery",
    ),
    "interaction": (
        "wind_x_load",
        "solar_x_residual",
        "residual_x_volatility",
        "renewable_penetration",
        "renewable_x_volatility",
        "wind_x_speed",
    ),
}
BASE_FULL = tuple(
    dict.fromkeys((*CONTROL, *(c for k, g in GROUPS.items() if k != "interaction" for c in g)))
)
FULL = (*BASE_FULL, *GROUPS["interaction"])


def _known_values(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    values = pd.to_numeric(frame[column], errors="raise").astype(float)
    mask = values.notna()
    if not mask.any():
        return values
    available = f"{column}_available_at"
    if available not in frame or frame.loc[mask, available].isna().any():
        raise DataContractError(f"{column} requires its own availability timestamp")
    if (to_utc(frame.loc[mask, available]) > frame.loc[mask, ISSUE]).any():
        raise FutureInformationError(f"{column} contains information published after issuance")
    if not np.isfinite(values[mask]).all():
        raise DataContractError(f"{column} contains infinite values")
    return values


def _calendar(delivery: pd.Series) -> dict[str, pd.Series]:
    local = delivery.dt.tz_convert("Europe/Berlin")
    hour = local.dt.hour + local.dt.minute / 60
    utc_hour = delivery.dt.hour + delivery.dt.minute / 60
    # Approximate solar geometry for central Germany (51 N, 10 E), without refraction.
    phase = 2 * np.pi * (delivery.dt.dayofyear - 1 + (utc_hour - 12) / 24) / 365.2425
    declination = (
        0.006918
        - 0.399912 * np.cos(phase)
        + 0.070257 * np.sin(phase)
        - 0.006758 * np.cos(2 * phase)
        + 0.000907 * np.sin(2 * phase)
        - 0.002697 * np.cos(3 * phase)
        + 0.00148 * np.sin(3 * phase)
    )
    equation = 229.18 * (
        0.000075
        + 0.001868 * np.cos(phase)
        - 0.032077 * np.sin(phase)
        - 0.014615 * np.cos(2 * phase)
        - 0.040849 * np.sin(2 * phase)
    )
    latitude = np.deg2rad(51)
    angle = np.deg2rad((utc_hour + 10 / 15 + equation / 60 - 12) * 15)
    sin_elevation = np.sin(latitude) * np.sin(declination) + np.cos(latitude) * np.cos(
        declination
    ) * np.cos(angle)
    return {
        "local_hour_sin": np.sin(2 * np.pi * hour / 24),
        "local_hour_cos": np.cos(2 * np.pi * hour / 24),
        "local_weekday": local.dt.weekday,
        "local_month": local.dt.month,
        "utc_offset_minutes": local.map(lambda t: t.utcoffset().total_seconds() / 60),
        "daylight_hours": np.rad2deg(np.arccos(-np.tan(latitude) * np.tan(declination))) / 7.5,
        "solar_elevation_deg": np.rad2deg(np.arcsin(sin_elevation.clip(-1, 1))),
    }


def _market(frame: pd.DataFrame, price: pd.Series, da: pd.Series) -> dict[str, object]:
    issue = pd.DatetimeIndex(frame[ISSUE])
    age = pd.Series(np.nan, index=frame.index)
    traded = price.notna()
    if traded.any():
        if "observable_price_event_time" not in frame:
            raise DataContractError("observable intraday price requires its event time")
        event = to_utc(frame.loc[traded, "observable_price_event_time"])
        available = to_utc(frame.loc[traded, f"{ID_PRICE}_available_at"])
        if event.isna().any() or (event > available).any():
            raise DataContractError("intraday price event must precede or equal availability")
        age.loc[traded] = (frame.loc[traded, ISSUE] - event).dt.total_seconds() / 60
    p = pd.Series(price.to_numpy(), index=issue)
    # Exact time lags preserve gaps. Returns use only snapshots with a known price at both ends.
    lag15 = p.reindex(issue - pd.Timedelta(minutes=15)).to_numpy()
    lag60 = p.reindex(issue - pd.Timedelta(hours=1)).to_numpy()
    da_lag = pd.Series(da.to_numpy(), index=issue).reindex(issue - pd.Timedelta(hours=1)).to_numpy()
    delta = p - lag15
    prior_delta = delta.reindex(issue - pd.Timedelta(minutes=15)).to_numpy()
    return {
        "id_lag_15m": lag15,
        "id_lag_60m": lag60,
        "da_lag_60m": da_lag,
        "price_change_15m": delta.to_numpy(),
        "price_change_60m": price - lag60,
        "price_acceleration": delta.to_numpy() - prior_delta,
        "price_volatility": delta.rolling("60min", min_periods=2).std().to_numpy(),
        "price_ewm": p.ewm(halflife="30min", times=issue, min_periods=1).mean().to_numpy(),
        "price_obs_count": p.rolling("60min", min_periods=1).count().to_numpy(),
        "price_age_minutes": age,
        "id_da_spread": price - da,
    }


def build_expert_features(snapshots: pd.DataFrame) -> pd.DataFrame:
    """Return one ordered numeric issue-only row per DE-LU quarter-hour."""
    frame = snapshots.copy()
    frame[ISSUE] = to_utc(frame[ISSUE])
    delivery = to_utc(frame["delivery_start"])
    if (
        frame.empty
        or frame[ISSUE].isna().any()
        or frame[ISSUE].duplicated().any()
        or not frame[ISSUE].is_monotonic_increasing
        or delivery.isna().any()
    ):
        raise DataContractError("expected nonempty, ordered, unique issue and delivery timestamps")
    values = {column: _known_values(frame, column) for column in INPUTS}
    w, s, load = (values[c] for c in ("wind_forecast_mw", "solar_forecast_mw", "load_forecast_mw"))
    w = w.fillna(values["wind_onshore_forecast_mw"] + values["wind_offshore_forecast_mw"])
    capacity, imports = values["conventional_available_mw"], values["import_available_mw"]
    wp, sp, lp = (
        values[c]
        for c in ("wind_prev_delivery_mw", "solar_prev_delivery_mw", "load_prev_delivery_mw")
    )
    residual = load - w - s
    denom = load.where(load > 0) + 1e-6
    da = values[DA_PRICE]
    market = _market(frame, values[ID_PRICE], da)
    values.update(_calendar(delivery))
    values.update(market)
    values.update(
        {
            "wind_forecast_mw": w,
            "wind_penetration": w / denom,
            "solar_penetration": s / denom,
            "wind_ramp_mw": w - wp,
            "solar_ramp_mw": s - sp,
            "load_ramp_mw": load - lp,
            "wind_residual_mw": load - w,
            "solar_residual_mw": load - s,
            "residual_load_mw": residual,
            "residual_load_ramp_mw": residual - (lp - wp - sp),
            "supply_margin_mw": capacity + imports - residual,
            "residual_x_conventional": residual * capacity,
            "wind_x_da": w * da,
            "solar_x_load": s * load,
            "wind_x_load": w * load,
            "solar_x_residual": s * residual,
            "residual_x_volatility": residual * market["price_volatility"],
            "renewable_penetration": (w + s) / denom,
            "renewable_x_volatility": (w + s) / denom * market["price_volatility"],
            "wind_x_speed": w * values["wind_speed_ms"],
            "minutes_to_delivery": (delivery - frame[ISSUE]).dt.total_seconds() / 60,
        }
    )
    return pd.DataFrame(values, index=frame.index).loc[:, list(FULL)].astype(float)
