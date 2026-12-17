"""Versioned offline Feature Store contracts and a small readback check."""

import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from math import isfinite
from pathlib import Path

from atmosiq.domain import CITY
from atmosiq.features import CARRY_LIMIT_HOURS, LAGS, METRICS, WINDOWS, Record, physical_value
from atmosiq.ingestion.operational import LIVE_SOURCES, read_issue
from atmosiq.model_selection import document_hash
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
        columns.update(
            {
                field: "float",
                f"{field}_missing": "boolean",
                f"{field}_imputed": "boolean",
                f"{field}_age_hours": "integer",
                f"{field}_availability": "string",
                f"{field}_source": "string",
            }
        )
        nullable.extend((field, f"{field}_age_hours", f"{field}_source"))
        for lag in LAGS:
            name = f"{field}_lag_{lag}h"
            columns.update(
                {
                    name: "float",
                    f"{name}_imputed": "boolean",
                    f"{name}_availability": "string",
                    f"{name}_source": "string",
                }
            )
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


CAPTURES = Group(
    "lahore_operational_captures",
    1,
    (*RAW.primary_key, "issue_hour"),
    "valid_time",
    {**RAW.columns, "issue_hour": "timestamp", "capture_id": "string"},
    RAW.nullable,
)
LEDGER_ROWS = Group(
    "lahore_forecast_ledger",
    1,
    ("location_id", "issue_time", "output", "horizon", "portfolio_version"),
    "issue_time",
    {
        "location_id": "string",
        "issue_time": "timestamp",
        "valid_time": "timestamp",
        "acquisition_cutoff": "timestamp",
        "output": "string",
        "horizon": "integer",
        "portfolio_version": "string",
        "model": "string",
        "model_version": "string",
        "value": "float",
        "unit": "string",
        "status": "string",
        "provenance": "string",
        "reason": "string",
        "fallback_reason": "string",
    },
    ("value", "reason", "fallback_reason"),
)
LEDGER_ISSUES = Group(
    "lahore_forecast_issues",
    1,
    ("location_id", "issue_time", "portfolio_version"),
    "issue_time",
    {
        "location_id": "string",
        "issue_time": "timestamp",
        "acquisition_cutoff": "timestamp",
        "portfolio_version": "string",
        "schema_version": "integer",
        "state": "string",
        "health": "string",
        "record_count": "integer",
        "rows_sha256": "string",
    },
    (),
)


def feature_record(row: dict) -> dict:
    return {
        "location_id": row["location_id"],
        "issue_hour": row["issue_hour_utc"],
        "issued_at": row["issued_at_utc"],
        "track": row["track"],
        **row["features"],
    }


def raw_at_issue(
    issue_path: Path, *, include_legacy: bool = False, include_horizons: bool = False
) -> list[dict]:
    saved = read_issue(issue_path, include_legacy=include_legacy)
    if saved is None:
        return []
    issue, snapshots = saved
    rows = []
    for snapshot in snapshots:
        source = snapshot["source"]
        provenance = snapshot["provenance"]
        hour = timestamp(issue["issue_hour_utc"])
        capture_id = document_hash(
            {
                "issue": issue["issued_at_utc"],
                "source": source,
                "available": snapshot["available_at_utc"],
                "records": snapshot["records"],
            }
        )
        for record in snapshot["records"]:
            valid = timestamp(record["timestamp_utc"])
            if not (
                hour <= valid <= hour + timedelta(hours=24) if include_horizons else valid == hour
            ):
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
                    **(
                        {"issue_hour": issue["issue_hour_utc"], "capture_id": capture_id}
                        if include_horizons
                        else {}
                    ),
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
    if group in (LEDGER_ROWS, LEDGER_ISSUES):
        from atmosiq.forecast import COMPLETE_STATUSES, ISSUE_KEYS, unit

        if (
            row["issue_time"] != utc_hour(row["issue_time"])
            or utc_hour(row["acquisition_cutoff"]) != row["issue_time"]
        ):
            raise ValueError("ledger issue timestamps are invalid")
        if group == LEDGER_ROWS and (
            (row["output"], row["horizon"]) not in ISSUE_KEYS
            or row["valid_time"] != row["issue_time"] + timedelta(hours=row["horizon"])
            or row["unit"] != unit(row["output"])
            or row["status"] not in COMPLETE_STATUSES
        ):
            raise ValueError("ledger forecast metadata is invalid")
        if group == LEDGER_ISSUES and (
            row["record_count"] != len(ISSUE_KEYS)
            or row["state"] != "completed"
            or row["health"] not in ("healthy", "degraded")
            or row["schema_version"] != 1
        ):
            raise ValueError("ledger issue marker requires complete readback")
        return
    if group in (RAW, CAPTURES):
        source = next((item for item in LIVE_SOURCES if item.name == row["source"]), None)
        if source is None or row["field"] not in source.fields:
            raise ValueError("raw feature-store source or field is unknown")
        unit, low, high = source.fields[row["field"]]
        if (row["model"], row["record_type"], row["unit"]) != (
            source.model,
            source.record_type,
            unit or "dimensionless",
        ):
            raise ValueError("raw feature-store product or unit differs from its source")
        value = row["value"]
        if value is not None and (
            (low is not None and value < low) or (high is not None and value > high)
        ):
            raise ValueError("raw feature-store value is outside source bounds")
        if not -90 <= row["grid_latitude"] <= 90 or not -180 <= row["grid_longitude"] <= 180:
            raise ValueError("raw feature-store grid is outside coordinate bounds")
        run = row["provider_run"]
        hour = utc_hour(row["issued_at"])
        valid = row["valid_time"]
        aligned = valid == hour
        if group == CAPTURES:
            aligned = (
                row["issue_hour"] == hour
                and valid == utc_hour(valid)
                and hour <= valid <= hour + timedelta(hours=24)
            )
        if (
            row["evidence"] != "acquisition"
            or not aligned
            or not row["acquired_at"] == row["available_at"] <= row["issued_at"]
            or (run is not None and run > row["acquired_at"])
        ):
            raise ValueError("raw feature-store times do not match acquisition evidence")
    elif (
        row["track"] not in {"verified", "assumed", "retrospective"}
        or row["issue_hour"] != utc_hour(row["issued_at"])
        or not (
            0 <= row["hour"] <= 23
            and 1 <= row["day"] <= 31
            and 0 <= row["weekday"] <= 6
            and 1 <= row["month"] <= 12
        )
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
                    "verified",
                    "assumed",
                    "retrospective",
                    "missing",
                ):
                    raise ValueError(f"engineered feature {name} has invalid availability")
            age = row[f"{field}_age_hours"]
            if age is not None and not 0 <= age <= CARRY_LIMIT_HOURS.get(field, 0):
                raise ValueError(f"engineered feature {field} has an invalid age")
            for hours in WINDOWS:
                count = row[f"{field}_rolling_{hours}h_count"]
                flags = (
                    row[f"{field}_rolling_{hours}h_{name}_count"] for name in ("imputed", "assumed")
                )
                if not 0 <= count <= hours or any(not 0 <= flag <= count for flag in flags):
                    raise ValueError(f"engineered feature {field} has invalid rolling counts")


def _store_time(stamp: datetime) -> datetime:
    # Hopsworks timestamps use millisecond precision. Rounding up keeps evidence conservative.
    return stamp + timedelta(microseconds=(-stamp.microsecond) % 1000)


def publish_sample(
    store, group: Group, rows: list[dict], make_frame, *, fresh_store=None, verify_repeat=False
) -> dict:
    """Verify the exact stored batch after the routine write or explicit replay probe."""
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
    writes = 2 if verify_repeat else 1
    for _ in range(writes):
        remote.insert(frame, operation="upsert", write_options={"wait_for_job": True})
    stamps = [row[group.event_time] for row in checked]
    if fresh_store is not None:
        remote = fresh_store().get_feature_group(name=group.name, version=group.version)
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
        "verified_upserts": writes,
    }


def hosted_project():
    key = os.getenv("HOPSWORKS_API_KEY")
    project = os.getenv("HOPSWORKS_PROJECT")
    if not key or not project:
        raise ValueError("hosted access requires HOPSWORKS_API_KEY and HOPSWORKS_PROJECT")
    try:
        import hopsworks

        kwargs = {"host": os.environ["HOPSWORKS_HOST"]} if os.getenv("HOPSWORKS_HOST") else {}
        connected = hopsworks.login(
            project=project,
            api_key_value=key,
            hostname_verification=True,
            engine="python",
            **kwargs,
        )
        if connected is None:
            raise RuntimeError("Hopsworks project is unavailable")
        return connected
    except Exception as error:
        raise RuntimeError(f"Hopsworks connection failed ({type(error).__name__})") from None


def make_frame(rows, columns):
    import pandas as pd

    frame = pd.DataFrame(rows, columns=columns)
    types = {"string": "string", "integer": "Int64", "float": "Float64", "boolean": "boolean"}
    for name, dtype in columns.items():
        frame[name] = (
            pd.to_datetime(frame[name], utc=True)
            if dtype == "timestamp"
            else frame[name].astype(types[dtype])
        )
    return frame


def hosted_smoke(raw: list[dict], features: list[dict]) -> list[dict]:
    return hosted_samples(((RAW, raw), (FEATURES, features)), verify_repeat=True)


def hosted_feature_store():
    try:
        return hosted_project().get_feature_store()
    except (ValueError, RuntimeError):
        raise
    except Exception as error:
        raise RuntimeError(
            f"Hopsworks Feature Store unavailable ({type(error).__name__})"
        ) from None


def hosted_samples(groups, *, verify_repeat=False):
    store = hosted_feature_store()
    evidence = []
    for group, rows in groups:
        if not 0 < len(rows) <= 500:
            raise ValueError("hosted publication requires a bounded nonempty sample")
        try:
            evidence.append(
                publish_sample(
                    store,
                    group,
                    rows,
                    make_frame,
                    fresh_store=hosted_feature_store,
                    verify_repeat=verify_repeat,
                )
            )
        except Exception as error:
            raise RuntimeError(
                f"Hopsworks write/readback failed for {group.name} ({type(error).__name__})"
            ) from None
    return evidence


def read_at_cutoff(store, group, *, start, end, cutoff):
    """Read a bounded event-time window and filter on the independent cutoff."""
    if group not in (CAPTURES, FEATURES):
        raise ValueError("point-in-time inputs require an operational feature group")
    start, end, cutoff = map(as_utc, (start, end, cutoff))
    if not start < end or end - start > timedelta(days=7):
        raise ValueError("use a bounded operational read of at most seven days")
    try:
        remote = store.get_feature_group(name=group.name, version=group.version)
        data = remote.read(start_time=start, end_time=end)
    except Exception as error:
        raise RuntimeError(
            f"Hopsworks point-in-time read failed ({type(error).__name__})"
        ) from None
    rows = []
    for row in data[list(group.columns)].to_dict(orient="records"):
        for name, value in row.items():
            if value is not None and value != value:
                row[name] = None
            elif group.columns[name] == "timestamp" and isinstance(value, datetime):
                row[name] = value.replace(tzinfo=UTC) if value.tzinfo is None else as_utc(value)
        if (
            start <= row[group.event_time] < end
            and row["issued_at"] <= cutoff
            and (group != CAPTURES or max(row["acquired_at"], row["available_at"]) <= cutoff)
            and (group != FEATURES or row["track"] == "verified")
        ):
            rows.append(row)
    return checked_rows(group, rows)


def capture_inputs(rows):
    return [
        Record(
            row["field"],
            row["value"],
            row["valid_time"],
            row["source"],
            row["record_type"],
            row["acquired_at"],
            row["available_at"],
            row["provider_run"],
            "acquisition",
            row["capture_id"],
            row["issued_at"],
        )
        for row in checked_rows(CAPTURES, rows)
    ]


def ledger_sample(metadata, records):
    from atmosiq.forecast import COMPLETE_STATUSES, ISSUE_KEYS
    from atmosiq.ledger import issue_health

    keys = {(row["output"], row["horizon"]) for row in records}
    if (
        metadata["state"] != "completed"
        or len(records) != len(ISSUE_KEYS)
        or keys != ISSUE_KEYS
        or any(
            row["status"] not in COMPLETE_STATUSES
            or row["location"] != metadata["location"]
            or row["issue_time"] != metadata["issue"]
            or row["portfolio_version"] != metadata["portfolio"]
            or row["acquisition_cutoff"] != metadata["cutoff"]
            for row in records
        )
    ):
        raise ValueError("hosted ledger smoke requires one complete, internally consistent issue")
    rows = [
        {
            **{name: val for name, val in row.items() if name != "location"},
            "location_id": row["location"],
            "provenance": json.dumps(row["provenance"]),
        }
        for row in sorted(records, key=lambda item: (item["output"], item["horizon"]))
    ]
    marker = {
        "location_id": metadata["location"],
        "issue_time": metadata["issue"],
        "acquisition_cutoff": metadata["cutoff"],
        "portfolio_version": metadata["portfolio"],
        "schema_version": metadata["schema_version"],
        "state": metadata["state"],
        "health": issue_health(metadata["state"], records),
        "record_count": len(rows),
        "rows_sha256": document_hash(rows),
    }
    return (LEDGER_ROWS, rows), (LEDGER_ISSUES, [marker])
