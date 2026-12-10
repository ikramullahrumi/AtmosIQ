"""Versioned offline Feature Store contracts and a small readback check."""

import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from atmosiq.analysis import timestamp
from atmosiq.features import CITY, feature_row


@dataclass(frozen=True)
class Group:
    name: str
    version: int
    primary_key: tuple[str, ...]
    event_time: str
    columns: dict[str, str]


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
)


def _feature_type(name: str) -> str:
    if name.endswith(("_source", "_availability")):
        return "string"
    if name.endswith(("_missing", "_imputed")):
        return "boolean"
    if name in {"hour", "day", "weekday", "month"} or name.endswith(("_hours", "_count")):
        return "integer"
    return "float"


def _feature_columns() -> dict[str, str]:
    hour = datetime(2025, 1, 1, tzinfo=UTC)
    fields = feature_row([], hour, hour)["features"]
    return {
        "location_id": "string",
        "issue_hour": "timestamp",
        "issued_at": "timestamp",
        "track": "string",
        **{name: _feature_type(name) for name in fields},
    }


FEATURES = Group(
    "lahore_hourly_features",
    1,
    ("location_id", "issue_hour", "issued_at", "track"),
    "issued_at",
    _feature_columns(),
)


def feature_record(row: dict) -> dict:
    return {
        "location_id": row["location_id"],
        "issue_hour": row["issue_hour_utc"],
        "issued_at": row["issued_at_utc"],
        "track": row["track"],
        **row["features"],
    }


def raw_at_issue(issue_path: Path) -> list[dict]:
    issue = json.loads(issue_path.read_text(encoding="utf-8"))
    rows = []
    for source, entry in issue["sources"].items():
        if entry["file"] != f"{source}.json" or Path(entry["file"]).name != entry["file"]:
            raise ValueError("invalid source checkpoint identity")
        snapshot = json.loads((issue_path.parent / entry["file"]).read_text(encoding="utf-8"))
        if snapshot["source"] != source:
            raise ValueError("source checkpoint does not match its issue manifest")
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


def checked_rows(group: Group, rows: list[dict]) -> list[dict]:
    """Validate timestamps and keys before handing a small batch to the SDK."""
    checked = {}
    for row in rows:
        if row.keys() != group.columns.keys():
            raise ValueError(f"row differs from {group.name} v{group.version} schema")
        typed = {
            field: _store_time(value)
            if value is not None and group.columns[field] == "timestamp"
            else value
            for field, value in row.items()
        }
        key = tuple(typed[field] for field in group.primary_key)
        if None in key or typed[group.event_time] is None:
            raise ValueError(f"missing key or event time in {group.name}")
        if key in checked and checked[key] != typed:
            raise ValueError(f"conflicting primary key in {group.name}")
        checked[key] = typed
    return list(checked.values())


def _store_time(value: str) -> datetime:
    stamp = timestamp(value)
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
    columns = list(group.primary_key)
    keys = [
        tuple(
            value.replace(tzinfo=UTC)
            if group.columns[name] == "timestamp" and value.tzinfo is None
            else value
            for name, value in zip(columns, row, strict=True)
        )
        for row in saved[columns].itertuples(index=False, name=None)
    ]
    expected = {tuple(row[name] for name in columns) for row in checked}
    if any(keys.count(key) != 1 for key in expected):
        raise ValueError(f"{group.name} readback did not return each sample key exactly once")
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
