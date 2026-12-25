"""Public ID-AEP CSV and individually initialized weather archives."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from io import BytesIO
from itertools import pairwise
from pathlib import Path
from time import sleep

import httpx
import pandas as pd

from electricity_moe.data.cache import ImmutableRawCache
from electricity_moe.data.contracts import DataKind, ProvenanceRecord
from electricity_moe.data.errors import DataContractError

NTP = "https://www.netztransparenz.de"
ID_AEP_PAGE = NTP + "/Regelenergie/Ausgleichsenergiepreis/Index-Ausgleichsenergiepreis"
WEATHER = "https://single-runs-api.open-meteo.com/v1/forecast"
WEATHER_VARIABLES = (
    "wind_speed_100m",
    "wind_direction_100m",
    "temperature_2m",
    "shortwave_radiation",
    "cloud_cover",
)
LOCATIONS = {
    "north_onshore": (53.9, 9.5),
    "east_onshore": (51.2, 11.3),
    "south": (48.9, 11.6),
    "north_sea": (54.7, 6.8),
}


class WeatherRunUnavailable(DataContractError):
    pass


def _request(url, params, timeout=40):
    for attempt in range(4):
        delay = 2**attempt
        try:
            result = httpx.get(url, params=params, timeout=timeout, follow_redirects=False)
        except httpx.RequestError:
            if attempt == 3:
                raise DataContractError("Public data endpoint timed out") from None
        else:
            if result.is_success:
                return result
            if url == WEATHER and result.status_code == 400:
                reason = (
                    result.json().get("reason", "")
                    if "json" in result.headers.get("Content-Type", "")
                    else ""
                )
                if reason.startswith("The requested model run is not available."):
                    raise WeatherRunUnavailable("IFS archive run unavailable")
            if result.status_code not in {429, 500, 502, 503, 504} or attempt == 3:
                raise DataContractError(f"Public data endpoint returned HTTP {result.status_code}")
            hint = result.headers.get("Retry-After", "")
            if hint.isdigit():
                delay = min(120, max(delay, int(hint)))
        sleep(delay)


def _cached(root, name, stamp, url, params, extension, kind, query=None, license_name=None):
    """Keep immutable payloads alongside a resumable request-to-content index."""
    cache = ImmutableRawCache(root)
    receipts = root / "requests"
    receipts.mkdir(exist_ok=True, parents=True)
    path = receipts / f"{name}-{stamp}.json"
    if path.exists():
        record = ProvenanceRecord.model_validate_json(path.read_text(encoding="utf-8"))
        raw = root / name / record.local_path.name
        if (
            raw.is_file()
            and record.query == (query or params)
            and (hashlib.sha256(raw.read_bytes()).hexdigest() == record.content_sha256)
        ):
            return record.model_copy(update={"local_path": raw})
    response = _request(url, params)
    content = response.headers.get("Content-Type", "")
    if extension not in content.lower():
        raise DataContractError(f"Unexpected {name} response format")
    record = cache.store(
        response.content,
        source_name=name,
        extension=extension,
        source_url=url,
        data_kind=kind,
        query=query or params,
        license_name=license_name,
    )
    temp = path.with_suffix(".tmp")
    temp.write_text(record.model_dump_json(indent=2), encoding="utf-8")
    temp.replace(path)
    return record


def download_idaep(root: Path, first: date, end: date):
    """Use the provider's public CSV button with UTC format and annual export ranges."""
    if first >= end:
        raise DataContractError("ID-AEP start must precede end")
    page = _request(ID_AEP_PAGE, {}).text
    pattern = r"const downloadHandlerConfig = (\{[^\n]+?\});"
    match = re.search(pattern, page)
    if not match:
        raise DataContractError("Public ID-AEP CSV control was not found")
    config = json.loads(match[1])
    settings = config["Settings"]
    route = config["CsvDownloadApiRoute"]
    if (
        settings.get("WebApiRoute") != "IdAep"
        or route != "/DesktopModules/LotesCharts/CsvDownloadHandler.ashx"
    ):
        raise DataContractError("Public ID-AEP export route changed")
    cuts = [
        first,
        *(date(y, 1, 1) for y in range(first.year + 1, end.year + 1) if date(y, 1, 1) < end),
        end,
    ]
    for start, stop in pairwise(cuts):
        fields = {"LocalFrom": str(start), "LocalTo": str(stop), "ResultTimeZone": "utc"}
        request = json.dumps({**fields, "Settings": settings}, ensure_ascii=False).encode()
        yield _cached(
            root,
            "idaep",
            f"{start}_{stop}",
            NTP + route,
            {"request": base64.b64encode(request).decode("ascii")},
            "csv",
            DataKind.INDEX,
            query=fields,
            license_name="Public download; redistribution permission unverified",
        )


def parse_idaep(payload: bytes) -> pd.DataFrame:
    data = pd.read_csv(
        BytesIO(payload),
        sep=";",
        encoding="utf-8-sig",
        dtype=str,
        index_col=False,
        keep_default_na=False,
    )
    if len(data.columns) != 6 or "ID AEP" not in data.columns[-1].strip():
        raise DataContractError("ID-AEP CSV does not match the UTC export schema")
    day, begin, tz_from, finish, tz_to, value = (data.iloc[:, k].str.strip() for k in range(6))
    if not tz_from.eq("UTC").all() or not tz_to.eq("UTC").all():
        raise DataContractError("ID-AEP export must use UTC")
    delivery = pd.to_datetime(day + " " + begin, format="%d.%m.%Y %H:%M", utc=True)
    end = delivery + pd.Timedelta(minutes=15)
    if not finish.eq(end.dt.strftime("%H:%M")).all() or delivery.duplicated().any():
        raise DataContractError("ID-AEP timestamps are duplicated or off the quarter-hour grid")
    price = pd.to_numeric(
        value.replace({"": None, "-": None, "\u2013": None}).str.replace(",", ".")
    )
    release = idaep_availability(delivery)
    return pd.DataFrame(
        {
            "delivery_start": delivery,
            "delivery_end": end,
            "actual_price": price,
            "target_observed_at": release,
        }
    )


def idaep_availability(delivery: pd.Series) -> pd.Series:
    """Without a within-day release clock, wait until the documented D+1 day ends."""
    local = delivery.dt.tz_convert("Europe/Berlin").dt.tz_localize(None).dt.normalize()
    return (local + pd.Timedelta(days=2)).dt.tz_localize("Europe/Berlin").dt.tz_convert("UTC")


def download_weather(root: Path, first: date, end: date, *, workers=4, missing=None, step_days=3):
    """Download 00 UTC IFS runs on a defined calendar grid."""
    dates = pd.date_range(first, end, freq=f"{step_days}D", inclusive="left", tz="UTC")
    latitude, longitude = zip(*LOCATIONS.values(), strict=True)
    common = {
        "latitude": ",".join(map(str, latitude)),
        "longitude": ",".join(map(str, longitude)),
        "models": "ecmwf_ifs",
        "timezone": "GMT",
        "wind_speed_unit": "ms",
        "forecast_days": 5,
        "hourly": ",".join(WEATHER_VARIABLES),
    }

    def get(date):
        params = dict(common, run=date.strftime("%Y-%m-%dT%H:%M"))
        try:
            return _cached(
                root,
                "ifs_00z",
                date.strftime("%Y-%m-%d"),
                WEATHER,
                params,
                "json",
                DataKind.FORECAST,
                license_name="Open-Meteo attribution and API plan terms",
            )
        except WeatherRunUnavailable:
            return date.strftime("%Y-%m-%d")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(get, dates):
            if isinstance(result, str):
                if missing is not None:
                    missing.append(result)
            else:
                yield result


def parse_weather(record: ProvenanceRecord, *, delay_hours: int = 8) -> pd.DataFrame:
    bodies = json.loads(record.local_path.read_bytes())
    if len(bodies) != len(LOCATIONS) or delay_hours < 6:
        raise DataContractError("Missing IFS locations or unsupported dissemination assumption")
    initialized = pd.Timestamp(record.query["run"], tz="UTC")
    blocks = []
    for name, body in zip(LOCATIONS, bodies, strict=True):
        hourly = body["hourly"]
        valid = pd.to_datetime(hourly["time"], utc=True)
        if (valid < initialized).any() or valid.has_duplicates or body["utc_offset_seconds"] != 0:
            raise DataContractError("IFS run has invalid valid-time coordinates")
        blocks.append(
            pd.DataFrame(
                {
                    "location": name,
                    "valid_hour": valid,
                    "weather_model": "ecmwf_ifs",
                    "initialization_time": initialized,
                    "lead_hours": (valid - initialized).total_seconds() / 3600,
                    "available_at": initialized + pd.Timedelta(hours=delay_hours),
                    "grid_latitude": body["latitude"],
                    "grid_longitude": body["longitude"],
                    "retrieved_at": record.retrieved_at,
                    **{variable: hourly[variable] for variable in WEATHER_VARIABLES},
                }
            )
        )
    return pd.concat(blocks, ignore_index=True)
