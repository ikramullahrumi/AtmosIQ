"""Persist one reviewed live handoff without running acquisition or forecasting."""

import base64
import gzip
import json
import os
import re
from collections import Counter
from datetime import UTC, datetime
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from atmosiq.dashboard_feed import verified_snapshot
from atmosiq.feature_store import (
    CAPTURES,
    FEATURES,
    _lookup_group,
    _store_stage,
    _validate_group_metadata,
    _verify_rows,
    checked_rows,
    exception_context,
    feature_record,
    hosted_feature_store,
    make_frame,
    quiet_sdk_output,
    raw_at_issue,
)
from atmosiq.ledger import Ledger
from atmosiq.ledger_checkpoint import restore_ledger
from atmosiq.mlops import PUBLIC_FIELDS, key, publication_result, restore_capture, validate_handoff
from atmosiq.pipeline_store import marker_batches, publication_batches
from atmosiq.prospective import (
    PILOT_DATASET,
    PILOT_HOST,
    PILOT_PROJECT,
    _bundle_evidence,
    _connect,
    _dataset_metadata,
    _download,
)
from atmosiq.publication import canonical, digest, load
from atmosiq.time import timestamp

SLOT = timestamp("2026-12-30T18:00:00Z")
CUTOFF = timestamp("2026-12-30T18:17:06.996357Z")
LATEST_START = timestamp("2026-12-30T19:52:06Z")
DEADLINE = timestamp("2026-12-30T20:17:06Z")
CAPTURE_SHA = "ccc068cbc2007a4af99bb43756011f1871459267f6418035cd716d0fec774191"
CAPTURE_SIZE = 62_507
PUBLICATION_ID = "5b21f5118b5eeb25e4c459c3a07e328d761fa735c8854adf5eeb6a6766288a82"
OBJECT_SHA = {
    "ledger.sqlite.gz": "80982178a5f68ba4afb2fdb6d4ab1f4e506bb7c2b7c211f4f0cd861efd0c6ade",
    "handoff.json": "c489b12fde9fbc5abce98ba1ef5c145cc4a674f4bcf506fbd72fdd0d67acccf2",
    "public.json": "c248ce2c61dc1ec015705c52c35baae24af7f1560007b847cfa6cbc2f25ed4d5",
    "complete.json": "edc6edbb9bd2118ee74fe7e8b65fc717c7d93547a20515b6e5405ef3559c105d",
}
FOLDER = f"{PILOT_DATASET}/{key(SLOT, '')}".rstrip("/")
HISTORY_LIMIT = 64


def now():
    return datetime.now(UTC)


def check_clock(latest=DEADLINE):
    if not CUTOFF <= now() < latest:
        raise ValueError("approved publication window is closed")


def reviewed_objects(encoded, scratch):
    if not 0 < len(encoded) <= 48_000:
        raise ValueError("reviewed private package missing or oversized")
    with gzip.GzipFile(fileobj=BytesIO(base64.b64decode(encoded, validate=True))) as package:
        packet = package.read(300_001)
    if len(packet) > 300_000:
        raise ValueError("reviewed private package oversized")
    value = json.loads(packet)
    if set(value) != {"handoff", "checkpoint"}:
        raise ValueError("reviewed private package schema differs")
    handoff = value["handoff"]
    issue = validate_handoff(handoff, SLOT)
    objects = {
        "ledger.sqlite.gz": base64.b64decode(value["checkpoint"], validate=True),
        "handoff.json": canonical(handoff),
        "public.json": canonical(handoff["public"]),
        "complete.json": canonical(publication_result(handoff)),
    }
    if any(sha256(blob).hexdigest() != OBJECT_SHA[name] for name, blob in objects.items()):
        raise ValueError("reviewed object digest differs")
    public = load(
        verified_snapshot(
            SLOT, objects["handoff.json"], objects["complete.json"], objects["public.json"]
        )
    )
    if (
        issue.cutoff != CUTOFF
        or handoff["publication_id"] != PUBLICATION_ID
        or public["issue"]["health"] != "degraded"
        or Counter(row["method"] for row in public["forecasts"] if row["value"] is not None)
        != {"provider_fallback": 189, "persistence": 3}
    ):
        raise ValueError("reviewed issue health, cutoff, identity or forecast methods differ")
    database = scratch / "ledger.sqlite"
    restore_ledger(database, objects["ledger.sqlite.gz"], slot=SLOT)
    ledger = Ledger(database)
    metadata, forecasts = ledger.read(issue)
    run_id = handoff["result"]["run_id"]
    events = [event for kind in PUBLIC_FIELDS for event in ledger.activities(kind, run_id=run_id)]
    with ledger.connect() as db:
        single_issue = db.execute("SELECT count(*) FROM issues").fetchone()[0] == 1
        no_archive = db.execute("SELECT count(*) FROM forecast_archive").fetchone()[0] == 0
    if (
        not single_issue
        or not no_archive
        or metadata != handoff["metadata"]
        or forecasts != handoff["forecasts"]
        or events != handoff["activity"]
    ):
        raise ValueError("reviewed checkpoint and handoff differ")
    return handoff, objects


def pinned_capture(client, scratch, handoff):
    path = f"{FOLDER}/capture.json"
    metadata = _dataset_metadata(client, path)
    if metadata is None or int(metadata["attributes"]["size"]) != CAPTURE_SIZE:
        raise ValueError("pinned hosted seed missing or wrong size")
    raw = _download(client, path, metadata, limit=CAPTURE_SIZE)
    evidence = _bundle_evidence(raw, SLOT, expected=CAPTURE_SHA, limit=CAPTURE_SIZE)
    capture = json.loads(raw)
    marker = restore_capture(scratch / "capture", SLOT, capture)
    feature = feature_record(json.loads(base64.b64decode(capture["files"]["features.json"])))
    if timestamp(evidence["issued_at_utc"]) != CUTOFF or digest(feature) != handoff["feature_key"]:
        raise ValueError("hosted seed differs from reviewed cutoff or feature key")
    return [(CAPTURES, raw_at_issue(marker, include_horizons=True)), (FEATURES, [feature])]


def first_publication(api, client):
    with _store_stage("retention_preflight"):
        children = api.list(PILOT_DATASET, limit=HISTORY_LIMIT + 1)
        if len(children) > HISTORY_LIMIT or FOLDER not in [item.strip("/") for item in children]:
            raise ValueError("cannot verify complete hosted ledger inventory")
        for item in children:
            path = PurePosixPath(item.strip("/"))
            if str(path.parent) != PILOT_DATASET:
                raise ValueError("unexpected hosted inventory path")
            if str(path) == FOLDER or not re.fullmatch(r"[0-9]{8}T[0-9]{2}Z", path.name):
                continue
            check_clock()
            objects = api.list(str(path), limit=13)
            if len(objects) >= 13 or any(
                str(PurePosixPath(name.strip("/")).parent) != str(path) for name in objects
            ):
                raise ValueError("cannot verify complete slot inventory")
            if any(PurePosixPath(name).name in OBJECT_SHA for name in objects):
                raise ValueError("existing durable history requires a reviewed merged checkpoint")
        for name in (*OBJECT_SHA, "missed.json"):
            if _dataset_metadata(client, f"{FOLDER}/{name}") is not None:
                raise ValueError("same-slot publication or attempt evidence already exists")


def read_slot(remote, group, rows, *, allow_empty):
    _validate_group_metadata(remote, group)
    field = "issue_hour" if group in (CAPTURES, FEATURES) else "issue_time"
    with _store_stage("readback_query", group):
        query = remote.filter(remote.get_feature(field) == SLOT).limit(len(rows) + 1)
        frame = query.read(read_options={"arrow_flight_config": {"timeout": 35}})
    return _verify_rows(group, rows, frame, exact=True, allow_empty=allow_empty)


def store_connection():
    return hosted_feature_store(expected_project=PILOT_PROJECT)


def prepare_batches(store, batches):
    checked = []
    for group, rows in batches:
        check_clock()
        rows = checked_rows(group, rows)
        if not 0 < len(rows) <= 500:
            raise ValueError("hosted row budget exceeded")
        scoped = "issue_hour" if group in (CAPTURES, FEATURES) else "issue_time"
        if any(row[scoped] != SLOT for row in rows):
            raise ValueError("cross-slot Feature Store row rejected")
        remote = _lookup_group(store, group, allow_missing=True)
        exists = remote is not None and bool(read_slot(remote, group, rows, allow_empty=True))
        frame = None if exists else make_frame(rows, group.columns)
        checked.append((group, rows, frame))
    return checked


def persist_rows(store, batches):
    counts = {}
    for group, rows, frame in batches:
        check_clock()
        if frame is not None:
            with _store_stage("feature_group_lookup", group):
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
            reader = store_connection()
        remote = _lookup_group(reader, group)
        read_slot(remote, group, rows, allow_empty=False)
        counts[group.name] = {"verified_rows": len(rows), "upserts": int(frame is not None)}
    return counts


def put_object(scratch, name, blob):
    with _store_stage("immutable_publication_upload"):
        check_clock()
        api, client = _connect()
        remote = f"{FOLDER}/{name}"
        if _dataset_metadata(client, remote) is not None:
            raise ValueError("publication destination became occupied")
        source = scratch / name
        source.write_bytes(blob)
        destination = api.upload(
            str(source), FOLDER, overwrite=False, simultaneous_chunks=1, max_chunk_retries=0
        )
        if destination != remote:
            raise ValueError("upload destination differs")
    with _store_stage("durable_publication_readback"):
        check_clock()
        _, client = _connect()
        metadata = _dataset_metadata(client, remote)
        if metadata is None or _download(client, remote, metadata, limit=len(blob)) != blob:
            raise ValueError("freshly retrieved object differs from approved bytes")
        return OBJECT_SHA[name]


def publish(encoded, scratch):
    with _store_stage("reviewed_publication_identity"):
        check_clock(LATEST_START)
        handoff, objects = reviewed_objects(encoded, scratch)
    api, client = _connect()
    first_publication(api, client)
    with _store_stage("pinned_capture_verification"):
        features = pinned_capture(client, scratch, handoff)
    with _store_stage("publication_row_preflight"):
        store = store_connection()
        record_rows = prepare_batches(store, features + publication_batches(handoff))
        markers = prepare_batches(store, marker_batches(handoff))
    counts = persist_rows(store, record_rows)
    durable = {}
    for name in ("ledger.sqlite.gz", "handoff.json", "public.json"):
        durable[name] = put_object(scratch, name, objects[name])
    counts.update(persist_rows(store, markers))
    durable["complete.json"] = put_object(scratch, "complete.json", objects["complete.json"])
    check_clock()
    return {
        "status": "verified",
        "publication_id": PUBLICATION_ID,
        "capture_sha256": CAPTURE_SHA,
        "durable_objects": durable,
        "feature_store": counts,
    }


def main():
    try:
        if (
            os.getenv("GITHUB_EVENT_NAME") != "workflow_dispatch"
            or os.getenv("GITHUB_REF") != "refs/heads/main"
            or os.getenv("GITHUB_RUN_ATTEMPT") != "1"
            or os.getenv("PUBLISH_CONFIRMATION") != PUBLICATION_ID
            or os.getenv("PUBLISH_SLOT") != "2026-12-30T18:00:00Z"
            or os.getenv("HOPSWORKS_HOST") != PILOT_HOST
            or os.getenv("HOPSWORKS_PROJECT") != PILOT_PROJECT
            or os.getenv("PIPELINE_DATASET") != PILOT_DATASET
        ):
            raise ValueError("publication guard rejected execution")
        with quiet_sdk_output(close_connection=True), TemporaryDirectory() as work:
            result = publish(os.environ.pop("ATMOSIQ_REVIEWED_PUBLICATION", ""), Path(work))
    except Exception as error:
        raise SystemExit(f"Protected publication failed {exception_context(error)}") from None
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
