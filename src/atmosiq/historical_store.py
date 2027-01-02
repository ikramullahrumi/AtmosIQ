"""Plan a historical backfill and retrieve the pinned shadow training cohort."""

import argparse
import csv
import json
import os
from collections import deque
from hashlib import sha256
from io import StringIO
from pathlib import Path

from atmosiq.feature_store import (
    FEATURES,
    Group,
    StoreFailure,
    _lookup_group,
    _normalized_rows,
    _store_stage,
    _validate_group_metadata,
    _verify_rows,
    checked_rows,
    feature_record,
    hosted_feature_store,
    make_frame,
    quiet_sdk_output,
)
from atmosiq.features import CITY, FEATURE_LOOKBACK, METRICS, Record, archive_feature_row
from atmosiq.publication import canonical, digest
from atmosiq.shadow_training import cohort
from atmosiq.targets import load_archive
from atmosiq.time import HOUR, timestamp, utc_hour


def validate_raw(row):
    if (
        row["location_id"] != CITY
        or row["field"] not in METRICS
        or row["valid_time"] != utc_hour(row["valid_time"])
        or not -90 <= row["grid_latitude"] <= 90
        or not -180 <= row["grid_longitude"] <= 180
    ):
        raise ValueError("Invalid historical source identity")


def validate_training(row):
    if (
        row["location_id"] != CITY
        or row["issue_hour"] != utc_hour(row["issue_hour"])
        or not 1 <= row["horizon"] <= 24
        or row["valid_time"] != row["issue_hour"] + row["horizon"] * HOUR
        or row["position"] < 0
    ):
        raise ValueError("Invalid hosted training row identity")


def validate_station(row):
    if row["location_id"] != CITY or row["station"] != "OPLA":
        raise ValueError("Unexpected station in the historical receipt")


STATION_FIELDS = ("tmpf", "dwpf", "relh", "drct", "sknt", "p01i")
ARCHIVE_STATION = Group(
    "lahore_historical_station",
    1,
    ("location_id", "station", "observed_at", "report_sha256"),
    "observed_at",
    {
        **dict.fromkeys(
            ("location_id", "station", "report_sha256", "archive_sha256", "metar", "wxcodes"),
            "string",
        ),
        "observed_at": "timestamp",
        **dict.fromkeys(STATION_FIELDS, "float"),
    },
    ("metar", "wxcodes", *STATION_FIELDS),
    validate_station,
)


ARCHIVE_RAW = Group(
    "lahore_historical_raw",
    1,
    ("location_id", "source", "field", "valid_time", "archive_sha256"),
    "valid_time",
    {
        **dict.fromkeys(
            (
                "location_id",
                "source",
                "field",
                "archive_sha256",
                "provider",
                "product",
                "source_kind",
                "unit",
                "source_endpoint",
                "source_batch",
                "known_by_utc",
                "provider_issue_utc",
                "provider_available_utc",
            ),
            "string",
        ),
        "valid_time": "timestamp",
        **dict.fromkeys(("value", "grid_latitude", "grid_longitude"), "float"),
    },
    ("value", "known_by_utc", "provider_issue_utc", "provider_available_utc"),
    validate_raw,
)
ARCHIVE_FEATURES = Group(
    "lahore_historical_features",
    1,
    (*FEATURES.primary_key, "archive_sha256"),
    FEATURES.event_time,
    {**FEATURES.columns, "archive_sha256": "string"},
    FEATURES.nullable,
)
SHADOW_COHORT = Group(
    "lahore_gfs_shadow_training",
    1,
    ("location_id", "issue_hour", "output", "horizon", "cohort_sha256"),
    "issue_hour",
    {
        **dict.fromkeys(
            ("location_id", "output", "partition", "cohort_sha256", "payload", "header"),
            "string",
        ),
        "issue_hour": "timestamp",
        "valid_time": "timestamp",
        "horizon": "integer",
        "position": "integer",
        **dict.fromkeys(("provider", "target", "persistence"), "float"),
    },
    ("persistence", "header"),
    validate_training,
)

# Caps keep reads finite even when an existing group has unexpected contents.
ROW_LIMITS = {
    ARCHIVE_RAW.name: 150_000,
    ARCHIVE_STATION.name: 65_000,
    ARCHIVE_FEATURES.name: 20_000,
    SHADOW_COHORT.name: 15_000,
}
HOST = "eu-west.cloud.hopsworks.ai"
PROJECT = "atmosiq_pilot"
PARQUET_LIMIT = 8 * 1024**2
ARROW_LIMIT = 112 * 1024**2


def archive_tables(dataset, checksum, known_by):
    sources = dataset["field_sources"]
    batches = {}
    for source, entries in dataset["source_provenance"].items():
        for batch in entries:
            start = timestamp(batch["start_date"] + "T00:00:00Z")
            end = timestamp(batch["end_date_inclusive"] + "T00:00:00Z") + 24 * HOUR
            for hour in range((end - start) // HOUR):
                key = source, start + hour * HOUR
                if key in batches:
                    raise ValueError("Overlapping historical source batches")
                batches[key] = batch
    history = deque()
    previous = None
    raw, features = [], []
    for row in dataset["records"]:
        valid = timestamp(row["timestamp_utc"])
        if (
            valid.minute
            or valid.second
            or valid.microsecond
            or (previous is not None and valid != previous + HOUR)
        ):
            raise ValueError("Historical archive is not a unique and contiguous hourly series")
        previous = valid
        while history and history[0].valid_at < valid - FEATURE_LOOKBACK * HOUR:
            history.popleft()
        for field in METRICS:
            source = sources[field]
            batch = batches[source, valid]
            value = row[field]
            raw.append(
                {
                    "location_id": CITY,
                    "source": source,
                    "field": field,
                    "valid_time": valid,
                    "archive_sha256": checksum,
                    "provider": batch["provider"],
                    "product": batch["model"],
                    "source_kind": batch["record_type"],
                    "source_endpoint": batch["endpoint"],
                    "source_batch": f"{batch['start_date']}_{batch['end_date_inclusive']}",
                    "unit": dataset["units"][field],
                    "grid_latitude": batch["grid_latitude"],
                    "grid_longitude": batch["grid_longitude"],
                    "known_by_utc": known_by.isoformat() if known_by else None,
                    "provider_issue_utc": batch["issue_time_utc"],
                    "provider_available_utc": batch["availability_time_utc"],
                    "value": value,
                }
            )
            history.append(Record(field, value, valid, source, batch["record_type"]))
        features.append(
            feature_record(archive_feature_row(history, valid)) | {"archive_sha256": checksum}
        )
    if len(features) != dataset["coverage"]["expected_hours"]:
        raise ValueError("Historical archive does not cover its declared window")
    return raw, features


def shadow_rows(raw, checksum):
    cohort(raw, checksum)
    value = json.loads(raw)
    if canonical(value) != raw:
        raise ValueError("Shadow cohort must be in its original canonical representation")
    rows = value.pop("rows")
    header = canonical(value).decode()
    return [
        {
            "location_id": CITY,
            "issue_hour": row["issue"],
            "valid_time": row["valid"],
            "output": row["output"],
            "horizon": row["horizon"],
            "partition": row["partition"],
            "provider": row["provider"],
            "target": row["target"],
            "persistence": row["persistence"],
            "position": position,
            "cohort_sha256": checksum,
            "payload": canonical(row).decode(),
            "header": header if position == 0 else None,
        }
        for position, row in enumerate(rows)
    ]


def station_rows(raw, checksum):
    if sha256(raw).hexdigest() != checksum:
        raise ValueError("Station archive differs from the shadow training source receipt")
    source = csv.DictReader(StringIO(raw.decode("utf-8-sig")))
    if set(source.fieldnames or ()) != {"station", "valid", "metar", "wxcodes", *STATION_FIELDS}:
        raise ValueError("Unexpected station archive schema")
    unique = {}
    for record in source:
        report_sha = digest(record)
        unique[report_sha] = {
            "location_id": CITY,
            "station": record["station"],
            "observed_at": timestamp(record["valid"].replace(" ", "T") + ":00Z"),
            "report_sha256": report_sha,
            "archive_sha256": checksum,
            "metar": record["metar"] if record["metar"] not in ("", "M") else None,
            "wxcodes": record["wxcodes"] if record["wxcodes"] not in ("", "M") else None,
            **{
                field: float(record[field]) if record[field] not in ("", "M") else None
                for field in STATION_FIELDS
            },
        }
    return list(unique.values())


def restore_shadow(rows, checksum, expected_count):
    rows.sort(key=lambda row: row["position"])
    if len(rows) != expected_count or not rows or rows[0]["header"] is None:
        raise ValueError("Feature Store shadow cohort has missing rows or header")
    content = json.loads(rows[0]["header"])
    content["rows"] = [json.loads(row["payload"]) for row in rows]
    raw = canonical(content)
    expected = checked_rows(SHADOW_COHORT, shadow_rows(raw, checksum))
    if rows != expected:
        raise ValueError("Feature Store shadow columns differ from the pinned cohort")
    return raw


def frames(args):
    from pyarrow import BufferOutputStream, Table, parquet

    archive, archive_sha, known_by = load_archive(args.archive, args.manifest)
    raw, engineered = archive_tables(archive, archive_sha, known_by)
    cohort_bytes = args.cohort.read_bytes()
    training = shadow_rows(cohort_bytes, args.cohort_sha)
    station_sha = json.loads(cohort_bytes)["station_sha256"]
    stations = station_rows(args.station.read_bytes(), station_sha)
    for group, rows, source in (
        (ARCHIVE_RAW, raw, archive_sha),
        (ARCHIVE_STATION, stations, station_sha),
        (ARCHIVE_FEATURES, engineered, archive_sha),
        (SHADOW_COHORT, training, args.cohort_sha),
    ):
        checked = checked_rows(group, rows)
        if len(checked) != len(rows) or not 0 < len(checked) <= ROW_LIMITS[group.name]:
            raise ValueError(f"Unexpected cardinality for {group.name}")
        frame = make_frame(checked, group.columns)
        arrow = Table.from_pandas(frame, preserve_index=False)
        wire = BufferOutputStream()
        parquet.write_table(arrow, wire, compression="snappy")
        yield (
            group,
            checked,
            frame,
            {
                "name": group.name,
                "version": group.version,
                "rows": len(checked),
                "parquet_bytes": wire.getvalue().size,
                "arrow_data_bytes": arrow.nbytes,
                "input_sha256": source,
            },
        )


def read_frame(remote, group, count):
    with _store_stage("readback_query", group):
        return (
            remote.select_all()
            .limit(count + 1)
            .read(read_options={"arrow_flight_config": {"timeout": 90}})
        )


def backfill_scope(tables):
    if (
        sum(item["parquet_bytes"] for item in tables) > PARQUET_LIMIT
        or sum(item["arrow_data_bytes"] for item in tables) > ARROW_LIMIT
    ):
        raise ValueError("Backfill exceeds its bounded payload size")
    return {
        "host": HOST,
        "project": PROJECT,
        "parquet_limit_bytes": PARQUET_LIMIT,
        "arrow_limit_bytes": ARROW_LIMIT,
        "tables": [
            {field: item[field] for field in ("name", "version", "rows", "input_sha256")}
            for item in tables
        ],
    }


def connect():
    if os.getenv("HOPSWORKS_HOST") != HOST or os.getenv("HOPSWORKS_PROJECT") != PROJECT:
        raise ValueError("Hopsworks host or project differs from the approved backfill")
    return hosted_feature_store(expected_project=PROJECT)


def publish_table(store, group, checked, frame):
    remote = _lookup_group(store, group, allow_missing=True)
    if remote is not None:
        _validate_group_metadata(remote, group)
        _verify_rows(group, checked, read_frame(remote, group, len(checked)), exact=True)
        return 0
    with _store_stage("feature_group_creation", group):
        remote = store.get_or_create_feature_group(
            name=group.name,
            version=group.version,
            primary_key=list(group.primary_key),
            event_time=group.event_time,
            online_enabled=False,
        )
    with _store_stage("upsert_execution", group):
        remote.insert(frame, operation="upsert", write_options={"wait_for_job": True})
    with _store_stage("fresh_connection", group):
        reader = connect()
    remote = _lookup_group(reader, group)
    _validate_group_metadata(remote, group)
    _verify_rows(group, checked, read_frame(remote, group, len(checked)), exact=True)
    return 1


def inputs(parser):
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--station", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--cohort-sha", required=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    inputs(sub.add_parser("plan"))
    upload = sub.add_parser("publish")
    inputs(upload)
    upload.add_argument("--approved-scope", required=True)
    read = sub.add_parser("retrieve-shadow")
    read.add_argument("cohort_sha")
    read.add_argument(
        "row_count",
        type=int,
        choices=range(1, ROW_LIMITS[SHADOW_COHORT.name] + 1),
        metavar="ROW_COUNT",
    )
    read.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "retrieve-shadow":
            with quiet_sdk_output(close_connection=True):
                remote = _lookup_group(connect(), SHADOW_COHORT)
                _validate_group_metadata(remote, SHADOW_COHORT)
                saved = read_frame(remote, SHADOW_COHORT, args.row_count)
                raw = restore_shadow(
                    _normalized_rows(saved, SHADOW_COHORT), args.cohort_sha, args.row_count
                )
            with args.destination.open("xb") as output:
                output.write(raw)
            print(json.dumps({"hopsworks_rows": args.row_count, "cohort_sha256": args.cohort_sha}))
            return
        prepared = list(frames(args))
        estimates = [item[3] for item in prepared]
        scope = backfill_scope(estimates)
        scope_sha = digest(scope)
        if args.action == "publish":
            if args.approved_scope != scope_sha:
                raise ValueError("Backfill differs from the exact approved scope")
            for group, checked, frame, _ in prepared:
                with quiet_sdk_output(close_connection=True):
                    writes = publish_table(connect(), group, checked, frame)
                print(
                    json.dumps(
                        {"group": group.name, "verified_rows": len(checked), "upserts": writes}
                    )
                )
        print(
            json.dumps(
                {"scope": scope, "scope_sha256": scope_sha, "estimates": estimates}, indent=2
            )
        )
    except StoreFailure as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
