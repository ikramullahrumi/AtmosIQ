"""Quality checks and exploratory summaries for hourly Lahore data."""

import csv
import gzip
from collections import Counter
from collections.abc import Iterable
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from itertools import combinations, groupby
from math import atan2, cos, degrees, hypot, isfinite, radians, sin
from pathlib import Path
from statistics import correlation, mean, quantiles
from unicodedata import normalize

from atmosiq.ingestion.hourly import UtcWindow, utc_key
from atmosiq.ingestion.providers.historical_sources import AQI
from atmosiq.ingestion.providers.open_meteo import normalize_hourly

FIELDS = {
    "temperature_2m": ("°C", -273.15, None),
    "relative_humidity_2m": ("%", 0, 100),
    "precipitation": ("mm", 0, None),
    "rain": ("mm", 0, None),
    "wind_speed_10m": ("km/h", 0, None),
    "wind_direction_10m": ("°", 0, 360),
    "uv_index": ("dimensionless", 0, None),
    "us_aqi": ("USAQI", 0, None),
    "rain_event": ("binary", 0, 1),
}
LAGS = (1, 24, 168)
CALM_WIND_LIMIT = 1.0

type Series = dict[datetime, int | float]


def timestamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.utcoffset() is None:
        raise ValueError(f"timestamp needs a timezone: {value}")
    return parsed.astimezone(UTC)


def available_at_issue(
    issue: datetime, available: datetime | None, *, run: datetime | None = None, forecast=False
) -> bool:
    times = (issue, available, run)
    if any(value is not None and value.utcoffset() is None for value in times):
        raise ValueError("availability and issue times must include timezones")
    if forecast:
        return run is not None and available is not None and run <= available <= issue
    return available is not None and available <= issue


def rain_events(values: Iterable[float]) -> dict:
    amounts = list(values)
    thresholds = {">0": sum(value > 0 for value in amounts)}
    thresholds.update(
        {f">={limit:g}": sum(value >= limit for value in amounts) for limit in (0.1, 0.2, 1.0)}
    )
    return {
        "hours": len(amounts),
        "thresholds_mm": {
            label: {"events": count, "percent": 100 * count / len(amounts) if amounts else None}
            for label, count in thresholds.items()
        },
    }


def circular_summary(bearings: Iterable[float]) -> dict:
    angles = [radians(angle % 360) for angle in bearings]
    if not angles:
        return {"hours": 0, "mean_degrees": None, "resultant_length": None}
    x = mean(map(cos, angles))
    y = mean(map(sin, angles))
    strength = hypot(x, y)
    direction = round(degrees(atan2(y, x)) % 360, 8) % 360 if strength > 1e-12 else None
    return {"hours": len(angles), "mean_degrees": direction, "resultant_length": strength}


def _correlation(pairs: Iterable[tuple[float, float]]) -> dict:
    pairs = list(pairs)
    result = None
    if len(pairs) >= 3:
        x, y = zip(*pairs, strict=True)
        if min(x) != max(x) and min(y) != max(y):
            result = correlation(x, y)
    return {"pairs": len(pairs), "pearson_r": result}


def lag_correlation(series: Series, hours: int) -> dict:
    lag = timedelta(hours=hours)
    return _correlation(
        (value, series[stamp + lag]) for stamp, value in series.items() if stamp + lag in series
    )


def _constant_runs(series: Series) -> list[dict]:
    runs = []

    # Missing hours break a run even if the surrounding values agree.
    def run_key(item):
        index, (stamp, value) = item
        return value, stamp - timedelta(hours=index)

    indexed = enumerate(sorted(series.items()))
    for (value, _), same in groupby(indexed, run_key):
        run = list(same)
        if len(run) >= 24:
            runs.append({"value": value, "hours": len(run), "start": utc_key(run[0][1][0])})
    return runs


def _distribution(series: Series, expected: int, missing: int, invalid: list[str]) -> dict:
    values = list(series.values())
    result = {
        "expected": expected,
        "usable": len(values),
        "missing": missing,
        "invalid": invalid,
        "zeros": values.count(0),
        "constant_runs": _constant_runs(series),
        "outliers": None,
    }
    if not values:
        return result
    cuts = quantiles(values, n=100, method="inclusive")
    p05, p25, p50, p75, p95 = (cuts[i - 1] for i in (5, 25, 50, 75, 95))
    iqr = p75 - p25
    result.update(
        minimum=min(values), maximum=max(values), mean=mean(values), p05=p05, median=p50, p95=p95
    )
    if iqr > 0:
        result["outliers"] = sum(
            value < p25 - 1.5 * iqr or value > p75 + 1.5 * iqr for value in values
        )
    return result


def _group_profile(series: Series, *, daily: bool, total: bool = False) -> dict:
    groups = {}
    for stamp, value in series.items():
        key = stamp.date().isoformat() if daily else f"{stamp.hour:02d}"
        groups.setdefault(key, []).append(value)
    return {
        key: {"hours": len(values), "value": sum(values) if total else mean(values)}
        for key, values in sorted(groups.items())
    }


def _rows(snapshot: dict) -> tuple[UtcWindow, dict]:
    window = snapshot["window_utc"]
    span = UtcWindow(
        date.fromisoformat(window["start_date"]), date.fromisoformat(window["end_date_inclusive"])
    )
    rows = {}
    for row in snapshot["records"]:
        hour = timestamp(row["timestamp_utc"])
        if (
            hour.minute
            or hour.second
            or hour.microsecond
            or not (span.start_date <= hour.date() <= span.end_date)
        ):
            raise ValueError(f"out-of-window or off-hour record: {row['timestamp_utc']}")
        if hour in rows:
            raise ValueError(f"duplicate integrated hour: {utc_key(hour)}")
        rows[hour] = row
    return span, rows


def profile(snapshot: dict, *, hours: Iterable[datetime] | None = None) -> dict:
    span, rows = _rows(snapshot)
    expected = list(span.hours() if hours is None else hours)
    by_field = {}
    metrics = {}
    for field, (unit, low, high) in FIELDS.items():
        if snapshot["units"].get(field) != unit:
            raise ValueError(f"{field} must use {unit}")
        series: Series = {}
        missing = 0
        invalid = []
        for hour in expected:
            value = rows.get(hour, {}).get(field)
            if value is None:
                missing += 1
            elif (
                isinstance(value, bool)
                or not isinstance(value, int | float)
                or not isfinite(value)
                or (low is not None and value < low)
                or (high is not None and value > high)
                or (field == "rain_event" and value not in (0, 1))
            ):
                invalid.append(utc_key(hour))
            else:
                series[hour] = value
        by_field[field] = series
        metrics[field] = _distribution(series, len(expected), missing, invalid)
        metrics[field]["unit"] = unit
        if field in ("rain", "precipitation"):
            metrics[field]["total"] = sum(series.values()) if series else None

    speed = by_field["wind_speed_10m"]
    bearing = by_field["wind_direction_10m"]
    wind = circular_summary(
        value for hour, value in bearing.items() if speed.get(hour, -1) >= CALM_WIND_LIMIT
    )
    wind["calm_hours"] = sum(value < CALM_WIND_LIMIT for value in speed.values())
    wind["calm_limit_kmh"] = CALM_WIND_LIMIT
    sectors = Counter(
        int(((value % 360) + 22.5) % 360 // 45)
        for hour, value in bearing.items()
        if speed.get(hour, -1) >= CALM_WIND_LIMIT
    )
    wind["sectors"] = list(sectors[i] for i in range(8))
    # Bearings are circular: linear summary fields would put 359° and 1° around 180°.
    for key in ("mean", "median", "p05", "p95", "minimum", "maximum", "outliers"):
        metrics["wind_direction_10m"].pop(key, None)
    linear = {
        field: series
        for field, series in by_field.items()
        if field not in ("wind_direction_10m", "rain_event")
    }
    return {
        "window": snapshot["window_utc"],
        "expected_hours": len(expected),
        "missing_hours": [utc_key(hour) for hour in expected if hour not in rows],
        "complete_hours": sum(
            all(hour in series for series in by_field.values()) for hour in expected
        ),
        "rain_exceeds_total": [
            utc_key(hour)
            for hour, rain in by_field["rain"].items()
            if hour in by_field["precipitation"] and rain > by_field["precipitation"][hour] + 0.1
        ],
        "coverage": snapshot["coverage"],
        "source_provenance": snapshot["source_provenance"],
        "fields": metrics,
        "rain_events": rain_events(by_field["rain"].values()),
        "wind": wind,
        "hourly_utc": {
            field: _group_profile(series, daily=False) for field, series in linear.items()
        },
        "daily_utc": {
            field: _group_profile(series, daily=True, total=field in ("rain", "precipitation"))
            for field, series in linear.items()
        },
        "autocorrelation": {
            field: {str(lag): lag_correlation(series, lag) for lag in LAGS}
            for field, series in linear.items()
        },
        "correlation": {
            f"{left}/{right}": _correlation(
                (value, linear[right][stamp])
                for stamp, value in linear[left].items()
                if stamp in linear[right]
            )
            for left, right in combinations(linear, 2)
        },
    }


def compare_pm25(window: UtcWindow, paths: Iterable[Path], cams: dict) -> dict:
    model = replace(
        AQI, fields={"pm2_5": ("μg/m³", 0, None)}, time_basis="UTC model concentration valid time."
    )
    batch = normalize_hourly(cams, window, model, input_mode="station_comparison")
    model_values = {
        timestamp(row["timestamp_utc"]): row["pm2_5"]
        for row in batch["records"]
        if row["pm2_5"] is not None
    }
    return compare_station(
        window,
        paths,
        model_values,
        parameter="pm25",
        station_unit="μg/m3",
        unit="μg/m³",
        limits=(0, None),
        provenance=batch["provenance"],
        model_key="cams",
    )


def compare_station(
    window: UtcWindow,
    paths: Iterable[Path],
    model_values: dict[datetime, float],
    *,
    parameter: str,
    station_unit: str,
    unit: str,
    limits: tuple[float | None, float | None],
    provenance: dict,
    model_key: str = "modeled",
) -> dict:
    """Match one station sensor and model series on exact UTC valid hours."""
    low, high = limits
    measured = {}
    sensors = set()
    locations = set()
    grids = set()
    duplicates = 0
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row["parameter"] != parameter:
                    continue
                hour = timestamp(row["datetime"])
                if not window.start_date <= hour.date() <= window.end_date:
                    continue
                if hour.minute or hour.second or hour.microsecond:
                    raise ValueError("station comparison requires hourly measurements")
                if normalize("NFKC", row["units"]) != station_unit:
                    raise ValueError(f"unexpected station {parameter} units: {row['units']}")
                value = float(row["value"])
                if (
                    not isfinite(value)
                    or (low is not None and value < low)
                    or (high is not None and value > high)
                ):
                    raise ValueError(f"invalid station {parameter}")
                sensors.add(row["sensors_id"])
                locations.add(row["location_id"])
                grids.add((float(row["lat"]), float(row["lon"])))
                if hour in measured:
                    if measured[hour] != value:
                        raise ValueError(f"conflicting station {parameter} at {utc_key(hour)}")
                    duplicates += 1
                measured[hour] = value
    if len(sensors) > 1 or len(locations) > 1 or len(grids) > 1:
        raise ValueError("station comparison requires a single fixed site and sensor")

    overlap = sorted(measured.keys() & model_values.keys())
    pairs = [(measured[hour], model_values[hour]) for hour in overlap]
    errors = [modeled - observed for observed, modeled in pairs]
    return {
        "unit": unit,
        "location_id": next(iter(locations), None),
        "sensor_id": next(iter(sensors), None),
        "station_grid": next(iter(grids), None),
        "station_hours": len(measured),
        "station_duplicate_rows": duplicates,
        "modeled_hours": len(model_values),
        "model_provenance": provenance,
        **_correlation(pairs),
        "first_pair_utc": utc_key(overlap[0]) if overlap else None,
        "last_pair_utc": utc_key(overlap[-1]) if overlap else None,
        "mean_bias": mean(errors) if errors else None,
        "mae": mean(map(abs, errors)) if errors else None,
        "matched": [
            {"timestamp_utc": utc_key(hour), "station": observed, model_key: modeled}
            for hour, (observed, modeled) in zip(overlap, pairs, strict=True)
        ],
    }
