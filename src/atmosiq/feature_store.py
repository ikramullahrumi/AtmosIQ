"""Versioned offline Feature Store contracts and a small readback check."""

import os
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from math import isfinite
from pathlib import Path

from atmosiq.domain import CITY
from atmosiq.features import CARRY_LIMIT_HOURS, LAGS, METRICS, WINDOWS, physical_value
from atmosiq.ingestion.operational import LIVE_SOURCES, read_issue
from atmosiq.time import as_utc, timestamp, utc_hour


@dataclass(frozen=True)
class Group:
    name: str
    version: int
    primary_key: tuple[str, ...]
    event_time: str
    columns: dict[str, str]
    nullable: tuple[str, ...]


RAW = Group(
    "lahore_operational_raw",
    1,
    ("location_id", "source", "field", "valid_time", "acquired_at"),
    "valid_time",
    {
        "location_id": "string",
        "source": "string",
        "field": "string",
        "valid_time": "timestamp",
        "acquired_at": "timestamp",
        "available_at": "timestamp",
        "provider_run": "timestamp",
        "issued_at": "timestamp",
        "evidence": "string",
        "model": "string",
        "record_type": "string",
        "unit": "string",
        "grid_latitude": "float",
        "grid_longitude": "float",
        "value": "float",
    },
    ("provider_run", "value"),
)


def _feature_schema() -> tuple[dict[str, str], tuple[str, ...]]:
    columns = {
        "location_id": "string",
        "issue_hour": "timestamp",
        "issued_at": "timestamp",
        "track": "string",
        **dict.fromkeys(("hour", "day", "weekday", "month"), "integer"),
        **dict.fromkeys(("daily_sin", "daily_cos", "annual_sin", "annual_cos"), "float"),
    }
    nullable = []
    for field in METRICS:
        columns.update({
            field: "float", f"{field}_missing": "boolean", f"{field}_imputed": "boolean",
            f"{field}_age_hours": "integer", f"{field}_availability": "string",
            f"{field}_source": "string",
        })
        nullable.extend((field, f"{field}_age_hours", f"{field}_source"))
        for lag in LAGS:
            name = f"{field}_lag_{lag}h"
            columns.update({
                name: "float", f"{name}_imputed": "boolean",
                f"{name}_availability": "string", f"{name}_source": "string",
            })
            nullable.extend((name, f"{name}_source"))
        change = f"{field}_change_1h"
        columns[change] = "float"
        nullable.append(change)
        for hours in WINDOWS:
            prefix = f"{field}_rolling_{hours}h"
            for count in ("count", "imputed_count", "assumed_count"):
                columns[f"{prefix}_{count}"] = "integer"
            columns[f"{prefix}_mean"] = "float"
            nullable.append(f"{prefix}_mean")
        if field == "wind_direction_10m":
            for name in (f"{field}_sin", f"{field}_cos"):
                columns[name] = "float"
                nullable.append(name)
    return columns, tuple(nullable)


FEATURES = Group(
    "lahore_hourly_features",
    1,
    ("location_id", "issue_hour", "issued_at", "track"),
    "issued_at",
    *_feature_schema(),
)


def feature_record(row: dict) -> dict:
    return {
        "location_id": row["location_id"],
        "issue_hour": row["issue_hour_utc"],
        "issued_at": row["issued_at_utc"],
        "track": row["track"],
        **row["features"],
    }


def raw_at_issue(issue_path: Path, *, include_legacy: bool = False) -> list[dict]:
    saved = read_issue(issue_path, include_legacy=include_legacy)
    if saved is None:
        return []
    issue, snapshots = saved
    rows = []
    for snapshot in snapshots:
        source = snapshot["source"]
        provenance = snapshot["provenance"]
        for record in snapshot["records"]:
            if record["timestamp_utc"] != issue["issue_hour_utc"]:
                continue
            rows.extend(
                {
                    "location_id": CITY,
                    "source": source,
                    "field": field,
                    "valid_time": record["timestamp_utc"],
                    "acquired_at": snapshot["acquired_at_utc"],
                    "available_at": snapshot["available_at_utc"],
                    "provider_run": snapshot["provider_run_utc"],
                    "issued_at": issue["issued_at_utc"],
                    "evidence": snapshot["availability_evidence"],
                    "model": provenance["model"],
                    "record_type": provenance["record_type"],
                    "unit": unit,
                    "grid_latitude": provenance["grid_latitude"],
                    "grid_longitude": provenance["grid_longitude"],
                    "value": record[field],
                }
                for field, unit in snapshot["units"].items()
            )
    return rows


def _matches_type(kind: str, value) -> bool:
    if kind == "string":
        return isinstance(value, str) and bool(value.strip())
    if kind == "integer":
        return type(value) is int
    if kind == "boolean":
        return type(value) is bool
    if kind == "float":
        return type(value) in (int, float) and isfinite(value)
    return isinstance(value, datetime)


def checked_rows(group: Group, rows: list[dict]) -> list[dict]:
    """Validate schema and domain values before handing a batch to the SDK."""
    checked = {}
    for row in rows:
        if row.keys() != group.columns.keys():
            raise ValueError(f"row differs from {group.name} v{group.version} schema")
        typed = {}
        for name, kind in group.columns.items():
            value = row[name]
            if value is None and name in group.nullable:
                typed[name] = None
                continue
            if kind == "timestamp" and isinstance(value, str | datetime):
                typed[name] = timestamp(value) if isinstance(value, str) else as_utc(value)
                continue
            if not _matches_type(kind, value):
                raise ValueError(f"{group.name}.{name} requires a non-null {kind}")
            typed[name] = value
        _validate_domain(group, typed)
        for name, kind in group.columns.items():
            if kind == "timestamp" and typed[name] is not None:
                typed[name] = _store_time(typed[name])
        key = tuple(typed[field] for field in group.primary_key)
        if None in key or typed[group.event_time] is None:
            raise ValueError(f"missing key or event time in {group.name}")
        if key in checked and checked[key] != typed:
            raise ValueError(f"conflicting primary key in {group.name}")
        checked[key] = typed
    return list(checked.values())


def _validate_domain(group: Group, row: dict) -> None:
    if row["location_id"] != CITY:
        raise ValueError("feature-store location must be Lahore")
    if group == RAW:
        source = next((item for item in LIVE_SOURCES if item.name == row["source"]), None)
        if source is None or row["field"] not in source.fields:
            raise ValueError("raw feature-store source or field is unknown")
        unit, low, high = source.fields[row["field"]]
        if (row["model"], row["record_type"], row["unit"]) != (
            source.model, source.record_type, unit or "dimensionless"
        ):
            raise ValueError("raw feature-store product or unit differs from its source")
        value = row["value"]
        if value is not None and ((low is not None and value < low)
                                  or (high is not None and value > high)):
            raise ValueError("raw feature-store value is outside source bounds")
        if not -90 <= row["grid_latitude"] <= 90 or not -180 <= row["grid_longitude"] <= 180:
            raise ValueError("raw feature-store grid is outside coordinate bounds")
        run = row["provider_run"]
        if (
            row["evidence"] != "acquisition" or row["valid_time"] != utc_hour(row["issued_at"])
            or not row["acquired_at"] == row["available_at"] <= row["issued_at"]
            or (run is not None and run > row["acquired_at"])
        ):
            raise ValueError("raw feature-store times do not match acquisition evidence")
    elif (
        row["track"] not in {"verified", "assumed", "retrospective"}
        or row["issue_hour"] != utc_hour(row["issued_at"])
        or not (0 <= row["hour"] <= 23 and 1 <= row["day"] <= 31
                and 0 <= row["weekday"] <= 6 and 1 <= row["month"] <= 12)
    ):
        raise ValueError("engineered feature-store calendar or issue metadata is invalid")
    else:
        for field in METRICS:
            names = (field, *(f"{field}_lag_{lag}h" for lag in LAGS))
            for name in names:
                value = row[name]
                if value is not None and physical_value(field, value) is None:
                    raise ValueError(f"engineered feature {name} is outside physical bounds")
                if row[f"{name}_availability"] not in (
                    "verified", "assumed", "retrospective", "missing"
                ):
                    raise ValueError(f"engineered feature {name} has invalid availability")
            age = row[f"{field}_age_hours"]
            if age is not None and not 0 <= age <= CARRY_LIMIT_HOURS.get(field, 0):
                raise ValueError(f"engineered feature {field} has an invalid age")
            for hours in WINDOWS:
                count = row[f"{field}_rolling_{hours}h_count"]
                flags = (row[f"{field}_rolling_{hours}h_{name}_count"]
                         for name in ("imputed", "assumed"))
                if not 0 <= count <= hours or any(not 0 <= flag <= count for flag in flags):
                    raise ValueError(f"engineered feature {field} has invalid rolling counts")


def _store_time(stamp: datetime) -> datetime:
    # Hopsworks timestamps use millisecond precision. Rounding up keeps evidence conservative.
    return stamp + timedelta(microseconds=(-stamp.microsecond) % 1000)


def publish_sample(store, group: Group, rows: list[dict], make_frame) -> dict:
    """Write the same bounded batch twice, then check its exact keys on readback."""
    checked = checked_rows(group, rows)
    if not checked:
        raise ValueError(f"empty {group.name} sample")
    remote = store.get_or_create_feature_group(
        name=group.name,
        version=group.version,
        primary_key=list(group.primary_key),
        event_time=group.event_time,
        online_enabled=False,
    )
    frame = make_frame(checked, group.columns)
    for _ in range(2):
        remote.insert(frame, operation="upsert", write_options={"wait_for_job": True})
    stamps = [row[group.event_time] for row in checked]
    saved = remote.read(
        start_time=min(stamps) - timedelta(seconds=1), end_time=max(stamps) + timedelta(seconds=1)
    )
    columns = group.primary_key
    expected = {tuple(row[name] for name in columns): row for row in checked}
    returned = set()
    for row in saved[list(group.columns)].to_dict(orient="records"):
        for name, value in row.items():
            if value is not None and value != value:
                row[name] = None
            elif group.columns[name] == "timestamp" and isinstance(value, datetime):
                row[name] = value.replace(tzinfo=UTC) if value.tzinfo is None else as_utc(value)
        key = tuple(row[name] for name in columns)
        if key in expected:
            invalid = any(
                value is not None and not _matches_type(group.columns[name], value)
                for name, value in row.items()
            )
            if invalid or key in returned or row != expected[key]:
                raise ValueError(f"{group.name} readback has a duplicate or altered sample")
            returned.add(key)
    if returned != expected.keys():
        raise ValueError(f"{group.name} readback is missing expected samples")
    return {
        "group": group.name,
        "version": group.version,
        "sample_keys": len(expected),
        "verified_upserts": 2,
    }


def hosted_smoke(raw: list[dict], features: list[dict]) -> list[dict]:
    key = os.getenv("HOPSWORKS_API_KEY")
    project = os.getenv("HOPSWORKS_PROJECT")
    if not key or not project:
        raise ValueError("hosted smoke test requires HOPSWORKS_API_KEY and HOPSWORKS_PROJECT")
    import hopsworks
    import pandas as pd

    def make_frame(rows, columns):
        frame = pd.DataFrame(rows, columns=columns)
        types = {"string": "string", "integer": "Int64", "float": "Float64", "boolean": "boolean"}
        for name, dtype in columns.items():
            frame[name] = (
                pd.to_datetime(frame[name], utc=True)
                if dtype == "timestamp"
                else frame[name].astype(types[dtype])
            )
        return frame

    kwargs = {"host": os.environ["HOPSWORKS_HOST"]} if os.getenv("HOPSWORKS_HOST") else {}
    connection = hopsworks.login(project=project, api_key_value=key, **kwargs)
    store = connection.get_feature_store()
    return [
        publish_sample(store, RAW, raw, make_frame),
        publish_sample(store, FEATURES, features, make_frame),
    ]
