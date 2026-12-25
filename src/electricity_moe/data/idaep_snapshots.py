"""Causal snapshots for the distinct Netztransparenz ID-AEP experiment."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from electricity_moe.data.asof import availability_asof_join
from electricity_moe.data.contracts import ProvenanceRecord
from electricity_moe.data.entsoe import parse_market_xml
from electricity_moe.data.errors import DataContractError, FutureInformationError
from electricity_moe.data.phase6_sources import idaep_availability, parse_idaep, parse_weather
from electricity_moe.features.expert_inputs import DA_PRICE, ID_PRICE, INPUTS, ISSUE

ZONE = "Europe/Berlin"
WEATHER_FEATURES = {
    "wind_speed_ms": "wind_speed_100m",
    "temperature_c": "temperature_2m",
    "shortwave_radiation_wm2": "shortwave_radiation",
    "cloud_cover_pct": "cloud_cover",
}


def _read_receipts(root: Path, pattern: str):
    for path in sorted((root / "requests").glob(pattern)):
        record = ProvenanceRecord.model_validate_json(path.read_text(encoding="utf-8"))
        raw = root / record.source_name / record.local_path.name
        if hashlib.sha256(raw.read_bytes()).hexdigest() != record.content_sha256:
            raise DataContractError(f"Raw checksum failed for {path.name}")
        yield record.model_copy(update={"local_path": raw})


def read_auction(root: Path) -> tuple[pd.DataFrame, list[str]]:
    frames, hashes = [], []
    for record in _read_receipts(root, "day_ahead_price-*.json"):
        frame = parse_market_xml(record.local_path.read_bytes(), retrieved_at=record.retrieved_at)
        if frame.empty or not frame["document_type"].eq("A44").all():
            raise DataContractError("Unexpected ENTSO-E auction response")
        selected = frame.loc[
            frame["contract_type"].eq("A01")
            & frame["business_type"].eq("A62")
            & frame["auction_type"].eq("A01")
            & frame["auction_sequence"].eq("1")
            & frame["currency"].eq("EUR")
            & frame["price_unit"].eq("MWH")
        ]
        if selected.empty:
            raise DataContractError("ENTSO-E response does not contain sequence-1 auction prices")
        frames.append(selected[["delivery_start", "delivery_end", "value"]])
        hashes.append(record.content_sha256)
    if not frames:
        raise DataContractError("No cached ENTSO-E A44 day-ahead receipts")
    values = pd.concat(frames, ignore_index=True).dropna(subset="value").drop_duplicates()
    values["auction_duration_min"] = (
        (values["delivery_end"] - values["delivery_start"]).dt.total_seconds().div(60)
    )
    if not values["auction_duration_min"].isin([15, 60]).all():
        raise DataContractError("Unsupported auction delivery resolution")
    pieces = []
    for offset in range(0, 60, 15):
        copy = values.loc[values["auction_duration_min"] > offset].copy()
        copy["delivery_start"] += pd.Timedelta(minutes=offset)
        pieces.append(copy[["delivery_start", "value", "auction_duration_min"]])
    dense = pd.concat(pieces, ignore_index=True).drop_duplicates()
    if dense["delivery_start"].duplicated().any():
        raise DataContractError("Conflicting auction prices overlap the same product")
    local_day = dense["delivery_start"].dt.tz_convert(ZONE).dt.normalize().dt.tz_convert("UTC")
    # Full local auction day has elapsed. The original timestamp is not in the archive.
    return dense.rename(columns={"value": DA_PRICE}).assign(auction_available_at=local_day), hashes


def _local_clock(stamps):
    return stamps.dt.tz_convert(ZONE).dt.strftime("%H:%M")


def _weather(frame, weather, delay):
    rows = weather.copy()
    delay_time = pd.Timedelta(hours=delay)
    if (rows["available_at"] < rows["initialization_time"] + delay_time).any():
        raise FutureInformationError(
            "weather availability precedes initialization plus dissemination"
        )
    if (rows["valid_hour"] < rows["initialization_time"]).any():
        raise FutureInformationError("weather valid time precedes model initialization")
    fields = ["valid_hour", "initialization_time", "available_at"]
    # The four fixed sites are sampled together from one run. Require all locations for an average.
    by_run = rows.groupby(fields, as_index=False, sort=False)
    summary = by_run.agg(
        {raw: lambda series: series.mean(skipna=False) for raw in WEATHER_FEATURES.values()}
    )
    left = frame.assign(valid_hour=frame["delivery_start"].dt.floor("h"))
    joined = availability_asof_join(left, summary, by=["valid_hour"])
    for feature, raw in WEATHER_FEATURES.items():
        joined[feature] = joined.pop(raw)
        joined[f"{feature}_available_at"] = joined["available_at"].where(joined[feature].notna())
    return joined.rename(
        columns={
            "initialization_time": "weather_initialized_at",
            "available_at": "weather_available_at",
        }
    )


def snapshots(target, auction, weather=None, *, weather_delay_hours=8):
    target = target.sort_values("delivery_start").reset_index(drop=True)
    if target["delivery_start"].duplicated().any():
        raise DataContractError("Duplicate ID-AEP product across raw files")
    if (target["target_observed_at"] < target["delivery_end"]).any():
        raise FutureInformationError("ID-AEP feedback precedes product delivery")
    full_grid = pd.date_range(
        target["delivery_start"].min(),
        target["delivery_start"].max(),
        freq="15min",
        name="delivery_start",
    )
    target = target.set_index("delivery_start").reindex(full_grid).reset_index()
    target["delivery_end"] = target["delivery_start"] + pd.Timedelta(minutes=15)
    local = target["delivery_start"].dt.tz_convert(ZONE).dt.tz_localize(None).dt.normalize()
    target["target_observed_at"] = (
        (local + pd.Timedelta(days=2)).dt.tz_localize(ZONE).dt.tz_convert("UTC")
    )
    target[ISSUE] = target["delivery_start"] - pd.Timedelta(hours=1)
    target["forecast_id"] = "idaep-" + target["delivery_start"].dt.strftime("%Y%m%dT%H%MZ")
    target["product_clock"] = _local_clock(target["delivery_start"])
    released = (
        target.loc[
            target["actual_price"].notna(),
            ["product_clock", "delivery_end", "actual_price", "target_observed_at"],
        ]
        .sort_values("delivery_end")
        .drop_duplicates(["product_clock", "target_observed_at"], keep="last")
        .rename(
            columns={
                "delivery_end": "observable_price_event_time",
                "actual_price": ID_PRICE,
                "target_observed_at": "available_at",
            }
        )
    )
    data = availability_asof_join(target, released, by=["product_clock"])
    data = data.rename(columns={"available_at": f"{ID_PRICE}_available_at"})
    # If two distinct UTC products share this local clock on fall-back day, the latest
    # released observation is used for the persistence baseline and its product is retained.
    data = data.merge(auction, on="delivery_start", validate="one_to_one", how="left")
    known = data["auction_available_at"].notna() & (data["auction_available_at"] <= data[ISSUE])
    data[DA_PRICE] = data[DA_PRICE].where(known)
    data[f"{DA_PRICE}_available_at"] = data["auction_available_at"].where(data[DA_PRICE].notna())

    previous = auction.copy()
    previous["product_clock"] = _local_clock(previous["delivery_start"])
    previous["lookup_day"] = previous["delivery_start"].dt.tz_convert(ZONE).dt.tz_localize(
        None
    ).dt.normalize() + pd.Timedelta(days=1)
    previous = previous.sort_values("delivery_start").drop_duplicates(
        ["lookup_day", "product_clock"], keep="last"
    )
    data["lookup_day"] = (
        data["delivery_start"].dt.tz_convert(ZONE).dt.tz_localize(None).dt.normalize()
    )
    prior = previous.rename(
        columns={
            DA_PRICE: "previous_auction_price",
            "auction_available_at": "previous_auction_price_available_at",
        }
    )
    data = data.merge(
        prior[
            [
                "lookup_day",
                "product_clock",
                "previous_auction_price",
                "previous_auction_price_available_at",
            ]
        ],
        on=["lookup_day", "product_clock"],
        how="left",
        validate="many_to_one",
    )
    if weather is not None and not weather.empty:
        data = _weather(data, weather, weather_delay_hours)
    verify_snapshots(data)
    return data.sort_values(ISSUE, ignore_index=True)


def verify_snapshots(data):
    if (data["target_observed_at"] <= data[ISSUE]).any():
        raise FutureInformationError("ID-AEP outcome available at own issuance")
    if (
        data["target_observed_at"].isna().any()
        or (data["target_observed_at"] < idaep_availability(data["delivery_start"])).any()
    ):
        raise FutureInformationError("ID-AEP outcome precedes the conservative D+1 boundary")
    for name in (*INPUTS, "previous_auction_price"):
        if name not in data:
            continue
        present = data[name].notna()
        if not present.any():
            continue
        clock = data.loc[present, f"{name}_available_at"]
        if clock.isna().any() or (clock > data.loc[present, ISSUE]).any():
            raise FutureInformationError(f"{name} crosses its issuance boundary")
        if not np.isfinite(data.loc[present, name]).all():
            raise DataContractError(f"Nonfinite {name} in ID-AEP features")
    if (
        "weather_initialized_at" in data
        and (data["weather_initialized_at"] + pd.Timedelta(hours=8) > data[ISSUE]).any()
    ):
        raise FutureInformationError("weather initialization plus delay exceeds issuance")


def prepare(raw: Path, output: Path, *, include_weather=True):
    receipts = list(_read_receipts(raw / "idaep", "idaep-*.json"))
    if not receipts:
        raise DataContractError("No cached ID-AEP UTC export")
    target = pd.concat(
        [parse_idaep(r.local_path.read_bytes()) for r in receipts], ignore_index=True
    )
    auction, auction_hashes = read_auction(raw / "entsoe")
    weather_receipts = (
        list(_read_receipts(raw / "weather", "ifs_00z-*.json")) if include_weather else []
    )
    weather = None
    if weather_receipts:
        weather = pd.concat(
            [parse_weather(record) for record in weather_receipts], ignore_index=True
        )
    data = snapshots(target, auction, weather)
    output.mkdir(parents=True, exist_ok=True)
    if weather is not None:
        weather.to_parquet(output / "weather_runs.parquet", index=False)
    data.to_parquet(output / "snapshots.parquet", index=False)
    spec = {
        "target": "idaep",
        "timezone": ZONE,
        "source": "Netztransparenz public UTC CSV",
        "raw_price_sha256": [r.content_sha256 for r in receipts],
        "entsoe_a44_sha256": auction_hashes,
        "open_meteo_ifs_sha256": [r.content_sha256 for r in weather_receipts],
        "snapshots_sha256": hashlib.sha256((output / "snapshots.parquet").read_bytes()).hexdigest(),
        "rows": len(data),
        "weather_run_count": len(weather_receipts),
    }
    (output / "dataset.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    return spec
