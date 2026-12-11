"""Causal archive features and deterministic forecast-time geometry for Lahore."""

from calendar import isleap
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime
from math import asin, cos, degrees, radians, sin, tau

import numpy as np

from atmosiq.analysis import FIELDS, timestamp
from atmosiq.config import LAHORE_LATITUDE, LAHORE_LONGITUDE
from atmosiq.evaluation import DIRECTION
from atmosiq.features import (
    CARRY_LIMIT_HOURS,
    LAGS,
    LOCAL_TIME,
    METRICS,
    WINDOWS,
    Record,
    archive_feature_row,
)
from atmosiq.ingestion.operational import HOUR
from atmosiq.targets import OUTPUTS

SCHEMA_VERSION = 1
DEEP_NIGHT = -6.0
ORIGIN_CALENDAR = ("hour", "month", "daily_sin", "daily_cos", "annual_sin", "annual_cos")
TARGET_COLUMNS = (
    "target_daily_sin",
    "target_daily_cos",
    "target_annual_sin",
    "target_annual_cos",
    "target_solar_elevation",
    "target_daylight",
    "target_deep_night",
)
CROSS_COLUMNS = ("humidity_temperature", "humidity_wind", "wind_adjusted_aqi")
WIND_COLUMNS = (f"{DIRECTION}_sin", f"{DIRECTION}_cos", f"{DIRECTION}_missing")
ENVIRONMENT = tuple(field for field in METRICS if field != DIRECTION)


def solar_elevation(valid: datetime) -> float:
    """NOAA fractional-year approximation, evaluated at a UTC instant."""
    if valid.utcoffset() is None:
        raise ValueError("solar position requires a timezone")
    utc = valid.astimezone(UTC)
    hour = utc.hour + utc.minute / 60 + (utc.second + utc.microsecond / 1e6) / 3600
    phase = tau * (utc.timetuple().tm_yday - 1 + (hour - 12) / 24) / (365 + isleap(utc.year))
    equation = 229.18 * (
        0.000075
        + 0.001868 * cos(phase)
        - 0.032077 * sin(phase)
        - 0.014615 * cos(2 * phase)
        - 0.040849 * sin(2 * phase)
    )
    declination = (
        0.006918
        - 0.399912 * cos(phase)
        + 0.070257 * sin(phase)
        - 0.006758 * cos(2 * phase)
        + 0.000907 * sin(2 * phase)
        - 0.002697 * cos(3 * phase)
        + 0.00148 * sin(3 * phase)
    )
    hour_angle = radians(((hour * 60 + equation + 4 * LAHORE_LONGITUDE) % 1440) / 4 - 180)
    latitude = radians(LAHORE_LATITUDE)
    elevation = sin(latitude) * sin(declination) + cos(latitude) * cos(declination) * cos(
        hour_angle
    )
    return degrees(asin(max(-1.0, min(1.0, elevation))))


def calendar_row(valid: datetime, elevation: float, previous_elevation: float) -> list[float]:
    local = valid.astimezone(LOCAL_TIME)
    daily = tau * local.hour / 24
    annual = tau * (local.timetuple().tm_yday - 1 + local.hour / 24) / (365 + isleap(local.year))
    return [
        sin(daily),
        cos(daily),
        sin(annual),
        cos(annual),
        elevation,
        elevation >= 0,
        max(elevation, previous_elevation) <= DEEP_NIGHT,
    ]


def feature_schema(snapshot: dict) -> dict:
    columns = {}
    for name in ORIGIN_CALENDAR:
        unit = {"hour": "hour", "month": "month"}.get(name, "dimensionless")
        columns[name] = {"group": "issue_calendar", "unit": unit, "availability": "deterministic"}
    for field in ENVIRONMENT:
        units = FIELDS[field][0]
        source = snapshot["field_sources"][field]
        specs = {field: units, f"{field}_missing": "binary", f"{field}_change_1h": units}
        specs.update({f"{field}_lag_{lag}h": units for lag in LAGS})
        specs.update({f"{field}_rolling_{width}h_mean": units for width in WINDOWS})
        for name, unit in specs.items():
            columns[name] = {
                "group": "environmental_history",
                "unit": unit,
                "source": source,
                "availability": "retrospective valid time only",
            }
    for name in WIND_COLUMNS:
        columns[name] = {
            "group": "wind_geometry",
            "unit": "binary" if name.endswith("missing") else "dimensionless",
            "source": snapshot["field_sources"][DIRECTION],
            "availability": "retrospective valid time only",
        }
    for name, unit in zip(CROSS_COLUMNS, ("°C", "km/h", "US AQI scaled by wind"), strict=True):
        columns[name] = {
            "group": "environmental_interactions",
            "unit": unit,
            "source": "ERA5 weather and CAMS AQI",
            "availability": "retrospective valid time only",
        }
    columns["horizon_hours"] = {
        "group": "target_calendar",
        "unit": "hour",
        "availability": "deterministic",
    }
    for name in TARGET_COLUMNS:
        unit = (
            "degrees"
            if name.endswith("elevation")
            else "binary"
            if name.endswith(("daylight", "night"))
            else "dimensionless"
        )
        columns[name] = {"group": "target_calendar", "unit": unit, "availability": "deterministic"}
    return {"version": SCHEMA_VERSION, "ordered_names": list(columns), "columns": columns}


def _origin_values(records: list[Record], hour: datetime, names: list[str]) -> list:
    fields = archive_feature_row(records, hour)["features"]
    rh, temp, speed, aqi = (
        fields[name]
        for name in ("relative_humidity_2m", "temperature_2m", "wind_speed_10m", "us_aqi")
    )
    fields.update(
        humidity_temperature=None if rh is None or temp is None else rh * temp / 100,
        humidity_wind=None if rh is None or speed is None else rh * speed / 100,
        wind_adjusted_aqi=None if speed is None or aqi is None else aqi / (1 + speed),
    )
    return [fields[name] for name in names]


@dataclass
class FeatureGrid:
    start: datetime
    origins: np.ndarray
    calendar: np.ndarray
    targets: dict[str, np.ndarray]
    months: np.ndarray
    schema: dict

    def index(self, time: datetime) -> int:
        return (time - self.start) // HOUR

    def matrix(self, origins: np.ndarray, horizons: np.ndarray) -> np.ndarray:
        valid = origins + horizons
        return np.column_stack(
            (self.origins[origins], horizons.astype(np.float32), self.calendar[valid])
        )

    def night(self, valid: np.ndarray) -> np.ndarray:
        return self.target_feature("target_deep_night", valid).astype(bool)

    def target_feature(self, name: str, valid: np.ndarray) -> np.ndarray:
        target_names = self.schema["ordered_names"][self.origins.shape[1] + 1 :]
        return self.calendar[valid, target_names.index(name)]


def build_grid(snapshot: dict, targets: dict, start: datetime, end: datetime) -> FeatureGrid:
    schema = feature_schema(snapshot)
    names = schema["ordered_names"][: -len(TARGET_COLUMNS) - 1]
    source_of = snapshot["field_sources"]
    source_kind = {
        tag: rows[0]["record_type"] for tag, rows in snapshot["source_provenance"].items()
    }
    hours = (end - start) // HOUR
    raw = {
        timestamp(row["timestamp_utc"]): row
        for row in snapshot["records"]
        if start <= timestamp(row["timestamp_utc"]) < end
    }
    origins = np.empty((hours, len(names)), dtype=np.float32)
    calendar = np.empty((hours, len(TARGET_COLUMNS)), dtype=np.float32)
    y = {output: np.full(hours, np.nan) for output in OUTPUTS}
    months = np.empty(hours, dtype=np.int8)
    recent = deque(maxlen=max(LAGS) + max(CARRY_LIMIT_HOURS.values()) + 1)
    previous = solar_elevation(start - HOUR)
    for index in range(hours):
        hour = start + index * HOUR
        current = raw.get(hour, {})
        recent.append(
            [
                Record(
                    field, current.get(field), hour, source_of[field], source_kind[source_of[field]]
                )
                for field in METRICS
                if field in current
            ]
        )
        origins[index] = _origin_values(
            [record for group in recent for record in group], hour, names
        )
        elevation = solar_elevation(hour)
        calendar[index] = calendar_row(hour, elevation, previous)
        previous = elevation
        months[index] = hour.astimezone(LOCAL_TIME).month
        for output, value in targets.get(hour, {}).items():
            if value is not None:
                y[output][index] = value
    return FeatureGrid(start, origins, calendar, y, months, schema)
