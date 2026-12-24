"""Shared Open-Meteo hourly transport and normalization for Lahore."""

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from http.client import IncompleteRead
from math import isfinite
from time import sleep
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen

from atmosiq.config import LAHORE_LATITUDE, LAHORE_LONGITUDE, LAHORE_NAME, LAHORE_TIMEZONE
from atmosiq.ingestion.hourly import UtcWindow
from atmosiq.time import utc_hour, utc_key

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
MODEL = "era5"
CAPTURE_RESPONSE_LIMIT = 128 * 1024
logger = logging.getLogger(__name__)
FIELDS = {
    "temperature_2m": ("°C", None, None),
    "relative_humidity_2m": ("%", 0, 100),
    "precipitation": ("mm", 0, None),
    "wind_speed_10m": ("km/h", 0, None),
    "wind_direction_10m": ("°", 0, 360),
}

type WeatherValues = dict[str, int | float | None]
type Fields = dict[str, tuple[str, int | None, int | None]]


@dataclass(frozen=True)
class HourlySource:
    name: str
    endpoint: str
    model: str
    record_type: str
    fields: Fields
    parameters: dict[str, str]
    attribution: str
    time_basis: str
    timing_limit: str


@dataclass(frozen=True)
class HourlyResponse:
    payload: object
    body: bytes
    request_started: datetime
    received: datetime
    attempts: int


class ProviderFailure(ValueError):
    def __init__(self, message, *, attempts, status=None):
        super().__init__(message)
        self.attempts = attempts
        self.status = status


ARCHIVE = HourlySource(
    name="archive",
    endpoint=ARCHIVE_URL,
    model=MODEL,
    record_type="reanalysis",
    fields=FIELDS,
    parameters={
        "models": MODEL,
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm",
    },
    attribution="Open-Meteo and Copernicus Climate Change Service (ERA5)",
    time_basis="UTC. Precipitation is the total over the preceding hour.",
    timing_limit="ERA5 is published with a documented five-day delay.",
)


def request_url(source: HourlySource, window: UtcWindow) -> str:
    query = urlencode({
        "latitude": LAHORE_LATITUDE,
        "longitude": LAHORE_LONGITUDE,
        "hourly": ",".join(source.fields),
        "timezone": "GMT",
        "start_date": window.start_date.isoformat(),
        "end_date": window.end_date.isoformat(),
        **source.parameters,
    })
    return f"{source.endpoint}?{query}"


def fetch_hourly(
    source: HourlySource,
    window: UtcWindow,
    timeout: float,
    *,
    retries: int,
    capture_clock: Callable[[], datetime] | None = None,
) -> object:
    url = request_url(source, window)

    def failure(message, attempts, status=None):
        if capture_clock is None:
            return ValueError(message)
        return ProviderFailure(message, attempts=attempts, status=status)

    for attempt in range(retries + 1):
        delay = 2**attempt
        started = capture_clock() if capture_clock else None
        try:
            logger.info("request\t%s", url)
            with urlopen(url, timeout=timeout) as response:
                if capture_clock is None:
                    return json.load(response)
                body = response.read(CAPTURE_RESPONSE_LIMIT + 1)
                received = capture_clock()
                if len(body) > CAPTURE_RESPONSE_LIMIT:
                    raise failure("provider body exceeds capture budget", attempt + 1)
                if received < started:
                    raise ValueError("clock moved backwards during provider acquisition")
                return HourlyResponse(json.loads(body), body, started, received, attempt + 1)
        except HTTPError as error:
            retry_after = error.headers.get("Retry-After") if error.headers else None
            error.close()
            message = f"Open-Meteo {source.name} returned HTTP {error.code}"
            if (
                error.code not in {429, 500, 502, 503, 504}
                or attempt == retries
                or (capture_clock is not None and error.code == 429)
            ):
                raise failure(message, attempt + 1, error.code) from error
            if retry_after is not None:
                if not retry_after.isdecimal() or int(retry_after) > 30:
                    raise failure(
                        f"{message}. Retry after the provider's requested delay",
                        attempt + 1,
                        error.code,
                    ) from error
                delay = max(delay, int(retry_after))
        except (OSError, IncompleteRead) as error:
            if attempt == retries:
                raise failure(
                    f"could not reach Open-Meteo {source.name} ({error})", attempt + 1
                ) from error
        sleep(delay)
    raise AssertionError("retry loop did not execute")


def fetch_archive(window: UtcWindow, timeout: float) -> object:
    return fetch_hourly(ARCHIVE, window, timeout, retries=0)


def _timestamp(value: object) -> datetime:
    if not isinstance(value, str) or "T" not in value:
        raise ValueError(f"invalid hourly timestamp {value!r}")
    try:
        timestamp = datetime.fromisoformat(value)
    except ValueError as error:
        raise ValueError(f"invalid hourly timestamp {value!r}") from error
    if timestamp.utcoffset() not in (None, timedelta(0)):
        raise ValueError(f"hourly timestamp {value!r} is not UTC")
    stamp = timestamp.replace(tzinfo=UTC)
    if stamp != utc_hour(stamp):
        raise ValueError(f"hourly timestamp {value!r} is not on an hour boundary")
    return stamp


def _bounded_number(
    value: object, name: str, lower: int | None, upper: int | None
) -> int | float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be numeric")
    if isinstance(value, float) and not isfinite(value):
        raise ValueError(f"{name} must be finite")
    if (lower is not None and value < lower) or (upper is not None and value > upper):
        raise ValueError(f"{name} is outside its accepted range")
    return value


def normalize_hourly(
    payload: object, window: UtcWindow, source: HourlySource, *, input_mode: str
) -> dict:
    if not isinstance(payload, dict) or payload.get("error"):
        raise ValueError("expected a successful Open-Meteo response object")
    offset = payload.get("utc_offset_seconds")
    if type(offset) is not int or offset != 0:
        raise ValueError("Open-Meteo response must declare utc_offset_seconds=0")

    grid_latitude = _bounded_number(payload.get("latitude"), "grid latitude", -90, 90)
    grid_longitude = _bounded_number(payload.get("longitude"), "grid longitude", -180, 180)
    hourly = payload.get("hourly")
    units = payload.get("hourly_units")
    if not isinstance(hourly, dict) or not isinstance(units, dict):
        raise ValueError("response must contain hourly and hourly_units objects")
    if units.get("time") != "iso8601" or not isinstance(hourly.get("time"), list):
        raise ValueError("response must contain an ISO 8601 hourly time array")
    raw_times = hourly["time"]
    for name, (unit, _, _) in source.fields.items():
        if units.get(name) != unit:
            raise ValueError(f"{name} must declare unit {unit!r}")
        values = hourly.get(name)
        if not isinstance(values, list) or len(values) != len(raw_times):
            raise ValueError(f"{name} must have one value per timestamp")

    rows: dict[datetime, WeatherValues] = {}
    duplicates = 0
    for index, raw_time in enumerate(raw_times):
        timestamp = _timestamp(raw_time)
        if not window.start_date <= timestamp.date() <= window.end_date:
            raise ValueError(f"timestamp {utc_key(timestamp)} is outside the requested UTC window")
        row = {}
        for name, (_, lower, upper) in source.fields.items():
            value = hourly[name][index]
            row[name] = (
                None if value is None else _bounded_number(value, name, lower, upper)
            )
        if timestamp in rows:
            if row != rows[timestamp]:
                raise ValueError(f"conflicting duplicate timestamp {utc_key(timestamp)}")
            duplicates += 1
        else:
            rows[timestamp] = row

    records = []
    missing_hours = []
    incomplete_records = []
    for hour in window.hours():
        timestamp = utc_key(hour)
        if hour not in rows:
            missing_hours.append(timestamp)
            continue
        row = rows[hour]
        records.append({"timestamp_utc": timestamp, **row})
        missing_fields = [name for name, value in row.items() if value is None]
        if missing_fields:
            incomplete_records.append({"timestamp_utc": timestamp, "fields": missing_fields})

    return {
        "location": {
            "name": LAHORE_NAME,
            "latitude": LAHORE_LATITUDE,
            "longitude": LAHORE_LONGITUDE,
            "display_timezone": LAHORE_TIMEZONE,
        },
        "window_utc": {
            "start_date": window.start_date.isoformat(),
            "end_date_inclusive": window.end_date.isoformat(),
        },
        "provenance": {
            "provider": "Open-Meteo",
            "endpoint": source.endpoint,
            "model": source.model,
            "record_type": source.record_type,
            "input_mode": input_mode,
            "grid_latitude": grid_latitude,
            "grid_longitude": grid_longitude,
            "availability_time_utc": None,
            "attribution": source.attribution,
            "license": "CC BY 4.0",
            "time_basis": source.time_basis,
        },
        "units": {name: unit for name, (unit, _, _) in source.fields.items()},
        "quality": {
            "expected_hours": len(records) + len(missing_hours),
            "received_rows": len(raw_times),
            "duplicate_rows": duplicates,
            "missing_hours_utc": missing_hours,
            "incomplete_records": incomplete_records,
        },
        "records": records,
    }


def normalize_archive(payload: object, window: UtcWindow, *, input_mode: str) -> dict:
    return normalize_hourly(payload, window, ARCHIVE, input_mode=input_mode)
