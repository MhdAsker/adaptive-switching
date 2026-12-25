"""Incremental, credential-safe downloads of ENTSO-E Transparency Platform XML."""

from __future__ import annotations

import hashlib
import os
from itertools import pairwise
from pathlib import Path
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, build_opener
from xml.etree import ElementTree as ET

import pandas as pd

from electricity_moe.data.cache import ImmutableRawCache
from electricity_moe.data.contracts import DataKind, ProvenanceRecord
from electricity_moe.data.errors import DataContractError

URL = "https://web-api.tp.entsoe.eu/api"
ZONE = "10Y1001A1001A82H"
SERIES = {
    "day_ahead_price": {
        "documentType": "A44",
        "in_Domain": ZONE,
        "out_Domain": ZONE,
        "contract_MarketAgreement.Type": "A01",
    },
    "day_ahead_load": {
        "documentType": "A65",
        "processType": "A01",
        "outBiddingZone_Domain": ZONE,
    },
    "wind_solar_day_ahead": {"documentType": "A69", "processType": "A01", "in_Domain": ZONE},
    "wind_solar_intraday": {"documentType": "A69", "processType": "A40", "in_Domain": ZONE},
    "wind_solar_current": {"documentType": "A69", "processType": "A18", "in_Domain": ZONE},
    "generation": {"documentType": "A75", "processType": "A16", "in_Domain": ZONE},
    "installed_capacity": {"documentType": "A68", "processType": "A33", "in_Domain": ZONE},
    "aggregate_generation_forecast": {
        "documentType": "A71",
        "processType": "A01",
        "in_Domain": ZONE,
    },
}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def api_key(env_path: Path = Path(".env")) -> str:
    """Prefer process configuration and retain support for ENTSOE_API_TOKEN."""
    for name in ("ENTSOE_API_KEY", "ENTSOE_API_TOKEN"):
        if value := os.getenv(name, "").strip():
            return value
    settings = {}
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8-sig").splitlines():
            name, _, value = line.partition("=")
            if name.strip() in {"ENTSOE_API_KEY", "ENTSOE_API_TOKEN"}:
                settings[name.strip()] = value.strip().strip("'\042")
    if value := settings.get("ENTSOE_API_KEY") or settings.get("ENTSOE_API_TOKEN"):
        return value
    raise DataContractError("Set ENTSOE_API_KEY in the process environment or local .env")


def _download(query: dict, key: str) -> bytes:
    url = f"{URL}?{urlencode({**query, 'securityToken': key})}"
    opener = build_opener(NoRedirect())
    for attempt in range(5):
        delay = 2**attempt
        try:
            with opener.open(url, timeout=40) as response:
                return response.read()
        except HTTPError as exc:
            code = exc.code
            retry_after = exc.headers.get("Retry-After", "")
            exc.close()
            if code not in {429, 500, 502, 503, 504} or attempt == 4:
                raise DataContractError(f"ENTSO-E download failed (HTTP {code})") from None
            if retry_after.isdigit():
                delay = min(120, max(delay, int(retry_after)))
        except (URLError, TimeoutError, OSError):
            if attempt == 4:
                raise DataContractError("ENTSO-E network request failed") from None
        sleep(delay)
    raise AssertionError("request attempts exhausted")


def _utc(value) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if pd.isna(ts) or ts.tzinfo is None:
        raise DataContractError("ENTSO-E request clocks require explicit UTC offsets")
    return ts.tz_convert("UTC")


def download(
    series: str,
    start,
    end,
    raw_root: Path,
    *,
    frequency: str = "MS",
    refresh: bool = False,
) -> list[ProvenanceRecord]:
    """Save each requested window and reuse verified raw XML on subsequent runs."""
    start, end = _utc(start), _utc(end)
    if series not in SERIES or start >= end:
        raise DataContractError("Unknown ENTSO-E series or invalid request interval")
    cuts = [start, *pd.date_range(start, end, freq=frequency, inclusive="neither"), end]
    cache = ImmutableRawCache(raw_root)
    index = raw_root / "requests"
    index.mkdir(parents=True, exist_ok=True)
    results = []
    for left, right in pairwise(cuts):
        query = {
            **SERIES[series],
            "periodStart": left.strftime("%Y%m%d%H%M"),
            "periodEnd": right.strftime("%Y%m%d%H%M"),
        }
        name = f"{series}-{query['periodStart']}-{query['periodEnd']}"
        receipt = index / f"{name}.json"
        if receipt.is_file() and not refresh:
            record = ProvenanceRecord.model_validate_json(receipt.read_text(encoding="utf-8"))
            path = raw_root / series / record.local_path.name
            if (
                path.is_file()
                and (hashlib.sha256(path.read_bytes()).hexdigest() == record.content_sha256)
                and record.query == query
            ):
                results.append(record.model_copy(update={"local_path": path}))
                continue
        payload = _download(query, api_key())
        root = _document(payload)
        if root.tag.endswith("Acknowledgement_MarketDocument"):
            reason = root.findtext(".//{*}Reason/{*}code", "?")
            code = reason if reason.isdigit() else "unknown"
            raise DataContractError(f"ENTSO-E returned an acknowledgment (code {code}) for {name}")
        record = cache.store(
            payload,
            source_name=series,
            extension="xml",
            source_url=URL,
            data_kind=DataKind.FORECAST
            if "processType" in query and query["processType"] in {"A01", "A40", "A18"}
            else DataKind.OBSERVATION,
            query=query,
        )
        temporary = receipt.with_suffix(".tmp")
        temporary.write_text(record.model_dump_json(indent=2), encoding="utf-8")
        temporary.replace(receipt)
        results.append(record)
    return results


def _document(payload: bytes) -> ET.Element:
    if b"<!DOCTYPE" in payload.upper() or b"<!ENTITY" in payload.upper():
        raise DataContractError("ENTSO-E payload contains an unexpected XML declaration")
    try:
        return ET.fromstring(payload)
    except ET.ParseError:
        raise DataContractError("ENTSO-E response is not a valid XML document") from None


def parse_market_xml(payload: bytes, *, retrieved_at=None) -> pd.DataFrame:
    root = _document(payload)
    fields = {
        key: root.findtext(f"{{*}}{tag}")
        for key, tag in {
            "document_id": "mRID",
            "revision": "revisionNumber",
            "created_at": "createdDateTime",
            "process_type": "process.processType",
            "document_type": "type",
        }.items()
    }
    rows = []
    for series in root.findall("{*}TimeSeries"):
        curve = series.findtext("{*}curveType", "A01")
        if curve not in {"A01", "A03"}:
            raise DataContractError("Unsupported ENTSO-E curve type")
        descriptor = {
            **fields,
            "series_id": series.findtext("{*}mRID"),
            "resource_type": series.findtext(".//{*}psrType"),
            "contract_type": series.findtext("{*}contract_MarketAgreement.type"),
            "auction_type": series.findtext("{*}auction.type"),
            "auction_sequence": series.findtext(
                "{*}classificationSequence_AttributeInstanceComponent.position"
            ),
            "currency": series.findtext("{*}currency_Unit.name"),
            "price_unit": series.findtext("{*}price_Measure_Unit.name"),
            "business_type": series.findtext("{*}businessType"),
            "retained_curve": curve,
            "retrieved_at": retrieved_at,
        }
        for period in series.findall("{*}Period"):
            left = _utc(period.findtext("{*}timeInterval/{*}start"))
            right = _utc(period.findtext("{*}timeInterval/{*}end"))
            step = pd.Timedelta(period.findtext("{*}resolution"))
            if step <= pd.Timedelta(0) or left >= right or (right - left) % step:
                raise DataContractError("Invalid ENTSO-E period grid")
            dates = pd.date_range(left, right, freq=step, inclusive="left")
            points = {}
            for point in period.findall("{*}Point"):
                position = int(point.findtext("{*}position"))
                value = point.findtext("{*}price.amount") or point.findtext("{*}quantity")
                if position < 1 or position > len(dates) or position in points or value is None:
                    raise DataContractError("Invalid or duplicate ENTSO-E XML point")
                points[position] = float(value)
            values = pd.Series(points, dtype=float).reindex(range(1, len(dates) + 1))
            if curve == "A03":
                values = values.ffill()
            rows.extend(
                dict(descriptor, delivery_start=date, delivery_end=date + step, value=value)
                for date, value in zip(dates, values, strict=True)
            )
    return pd.DataFrame(rows)
