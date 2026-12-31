"""Persist one reviewed live handoff without running acquisition or forecasting."""

import argparse
import base64
import gzip
import json
import os
import re
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from atmosiq.dashboard_feed import HANDOFF_LIMIT, MARKER_LIMIT, verified_snapshot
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
from atmosiq.ledger_checkpoint import MAX_CHECKPOINT, restore_ledger, verify_checkpoint_continuation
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
from atmosiq.publication import LIMIT, canonical, digest, load
from atmosiq.time import HOUR, timestamp, utc_hour, utc_key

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
OBJECT_NAMES = tuple(OBJECT_SHA)
SHA256 = re.compile("[0-9a-f]{64}")


@dataclass(frozen=True)
class PrecedingPublication:
    slot: datetime
    checkpoint_sha: str
    checkpoint_bytes: int
    publication_id: str

    @property
    def folder(self):
        return f"{PILOT_DATASET}/{key(self.slot, '').rstrip('/')}"


@dataclass(frozen=True)
class PublicationScope:
    slot: datetime
    cutoff: datetime
    deadline: datetime
    capture_size: int
    capture_sha: str
    publication_id: str
    objects: dict[str, str]
    methods: dict[str, int]
    preceding: PrecedingPublication | None = None

    @property
    def folder(self):
        return f"{PILOT_DATASET}/{key(self.slot, '').rstrip('/')}"

    @property
    def latest_start(self):
        return self.deadline - timedelta(minutes=25)


REVIEWED = PublicationScope(
    SLOT,
    CUTOFF,
    DEADLINE,
    CAPTURE_SIZE,
    CAPTURE_SHA,
    PUBLICATION_ID,
    OBJECT_SHA,
    {"provider_fallback": 189, "persistence": 3},
)


def now():
    return datetime.now(UTC)


def check_clock(scope=REVIEWED, *, starting=False):
    limit = scope.latest_start if starting else scope.deadline
    if not scope.cutoff <= now() < limit:
        raise ValueError("approved publication window is closed")


def decoded_packet(encoded):
    if not 0 < len(encoded) <= 48_000:
        raise ValueError("reviewed private package missing or oversized")
    with gzip.GzipFile(fileobj=BytesIO(base64.b64decode(encoded, validate=True))) as package:
        packet = package.read(300_001)
    if len(packet) > 300_000:
        raise ValueError("reviewed private package oversized")
    return json.loads(packet)


def read_scope(value, slot, capture_sha, identity, scope_sha):
    required = {
        "slot",
        "cutoff",
        "deadline",
        "capture_size",
        "capture_sha256",
        "publication_id",
        "objects",
        "methods",
    }
    if digest(value) != scope_sha or set(value) - {"preceding"} != required:
        raise ValueError("protected scope differs from confirmed manifest")
    captured = timestamp(value["slot"])
    cutoff = timestamp(value["cutoff"])
    deadline = timestamp(value["deadline"])
    objects, methods = value["objects"], value["methods"]
    if (
        value["slot"] != slot
        or utc_key(captured) != slot
        or captured != utc_hour(cutoff)
        or captured != utc_hour(captured)
        or not cutoff < deadline <= cutoff + 2 * HOUR
        or type(value["capture_size"]) is not int
        or not 0 < value["capture_size"] <= 128 * 1024
        or value["capture_sha256"] != capture_sha
        or value["publication_id"] != identity
        or set(objects) != set(OBJECT_NAMES)
        or any(
            not isinstance(pin, str) or not SHA256.fullmatch(pin)
            for pin in (capture_sha, identity, *objects.values())
        )
        or set(methods) - {"provider_fallback", "persistence"}
        or any(type(count) is not int or count <= 0 for count in methods.values())
        or sum(methods.values()) != 192
    ):
        raise ValueError("protected manifest exceeds the one-slot approval contract")
    preceding = None
    if "preceding" in value:
        prior = value["preceding"]
        if set(prior) != {"slot", "checkpoint_sha256", "checkpoint_bytes", "publication_id"}:
            raise ValueError("preceding publication manifest fields differ")
        earlier = timestamp(prior["slot"])
        if (
            prior["slot"] != utc_key(earlier)
            or earlier != utc_hour(earlier)
            or earlier >= captured
            or type(prior["checkpoint_bytes"]) is not int
            or not 0 < prior["checkpoint_bytes"] <= MAX_CHECKPOINT
            or any(
                not isinstance(pin, str) or not SHA256.fullmatch(pin)
                for pin in (prior["checkpoint_sha256"], prior["publication_id"])
            )
        ):
            raise ValueError("preceding publication identity or checkpoint size differs")
        preceding = PrecedingPublication(
            earlier, prior["checkpoint_sha256"], prior["checkpoint_bytes"], prior["publication_id"]
        )
    return PublicationScope(
        captured,
        cutoff,
        deadline,
        value["capture_size"],
        capture_sha,
        identity,
        objects,
        methods,
        preceding,
    )


def reviewed_objects(encoded, scratch, scope=REVIEWED):
    value = decoded_packet(encoded)
    fields = {"handoff", "checkpoint"} if scope is REVIEWED else {"handoff", "checkpoint", "scope"}
    if set(value) != fields:
        raise ValueError("reviewed private package schema differs")
    handoff = value["handoff"]
    issue = validate_handoff(handoff, scope.slot)
    objects = {
        "ledger.sqlite.gz": base64.b64decode(value["checkpoint"], validate=True),
        "handoff.json": canonical(handoff),
        "public.json": canonical(handoff["public"]),
        "complete.json": canonical(publication_result(handoff)),
    }
    if any(sha256(blob).hexdigest() != scope.objects[name] for name, blob in objects.items()):
        raise ValueError("reviewed object digest differs")
    public = load(
        verified_snapshot(
            scope.slot, objects["handoff.json"], objects["complete.json"], objects["public.json"]
        )
    )
    if (
        issue.cutoff != scope.cutoff
        or handoff["publication_id"] != scope.publication_id
        or public["issue"]["health"] != "degraded"
        or Counter(row["method"] for row in public["forecasts"] if row["value"] is not None)
        != scope.methods
    ):
        raise ValueError("reviewed issue health, cutoff, identity or forecast methods differ")
    database = scratch / "ledger.sqlite"
    restore_ledger(database, objects["ledger.sqlite.gz"], slot=scope.slot)
    verify_issue_in_checkpoint(database, handoff, issue, first=scope.preceding is None)
    return handoff, objects


def verify_issue_in_checkpoint(database, handoff, issue, *, first=False):
    ledger = Ledger(database)
    metadata, forecasts = ledger.read(issue)
    run_id = handoff["result"]["run_id"]
    events = [event for kind in PUBLIC_FIELDS for event in ledger.activities(kind, run_id=run_id)]
    state = ledger.load_state(run_id)
    if first:
        with ledger.connect() as db:
            if (
                db.execute("SELECT count(*) FROM issues").fetchone()[0] != 1
                or db.execute("SELECT count(*) FROM forecast_archive").fetchone()[0]
            ):
                raise ValueError("first publication checkpoint contains unrelated history")
    if (
        metadata != handoff["metadata"]
        or forecasts != handoff["forecasts"]
        or events != handoff["activity"]
        or state is None
        or state.issue != issue
        or state.status != handoff["result"]["agent_status"]
    ):
        raise ValueError("reviewed checkpoint and handoff differ")


def pinned_capture(client, scratch, handoff, scope=REVIEWED):
    path = f"{scope.folder}/capture.json"
    metadata = _dataset_metadata(client, path)
    if metadata is None or int(metadata["attributes"]["size"]) != scope.capture_size:
        raise ValueError("pinned hosted seed missing or wrong size")
    raw = _download(client, path, metadata, limit=scope.capture_size)
    evidence = _bundle_evidence(
        raw, scope.slot, expected=scope.capture_sha, limit=scope.capture_size
    )
    capture = json.loads(raw)
    marker = restore_capture(scratch / "capture", scope.slot, capture)
    feature = feature_record(json.loads(base64.b64decode(capture["files"]["features.json"])))
    if (
        timestamp(evidence["issued_at_utc"]) != scope.cutoff
        or digest(feature) != handoff["feature_key"]
    ):
        raise ValueError("hosted seed differs from reviewed cutoff or feature key")
    return [(CAPTURES, raw_at_issue(marker, include_horizons=True)), (FEATURES, [feature])]


def first_publication(api, client, scope=REVIEWED):
    with _store_stage("retention_preflight"):
        children = api.list(PILOT_DATASET, limit=HISTORY_LIMIT + 1)
        if len(children) > HISTORY_LIMIT or scope.folder not in [
            item.strip("/") for item in children
        ]:
            raise ValueError("cannot verify complete hosted ledger inventory")
        previous = []
        for item in children:
            path = PurePosixPath(item.strip("/"))
            if str(path.parent) != PILOT_DATASET:
                raise ValueError("unexpected hosted inventory path")
            if str(path) == scope.folder or not re.fullmatch(r"[0-9]{8}T[0-9]{2}Z", path.name):
                continue
            check_clock(scope)
            objects = api.list(str(path), limit=13)
            if len(objects) >= 13 or any(
                str(PurePosixPath(name.strip("/")).parent) != str(path) for name in objects
            ):
                raise ValueError("cannot verify complete slot inventory")
            durable = {PurePosixPath(name).name for name in objects} & set(OBJECT_NAMES)
            if durable:
                if scope.preceding is None:
                    raise ValueError(
                        "existing durable history requires a reviewed merged checkpoint"
                    )
                if durable != set(OBJECT_NAMES) or str(path) >= scope.folder:
                    raise ValueError("partial or newer durable history blocks continuation")
                previous.append(str(path))
        if scope.preceding is not None and (
            not previous or max(previous) != scope.preceding.folder
        ):
            raise ValueError(
                "latest durable checkpoint differs from reviewed preceding publication"
            )
        for name in (*OBJECT_NAMES, "missed.json"):
            if _dataset_metadata(client, f"{scope.folder}/{name}") is not None:
                raise ValueError("same-slot publication or attempt evidence already exists")


def verify_preceding_publication(client, scratch, scope, handoff):
    if scope.preceding is None:
        return
    prior = scope.preceding
    bounds = {
        "ledger.sqlite.gz": prior.checkpoint_bytes,
        "handoff.json": HANDOFF_LIMIT,
        "complete.json": MARKER_LIMIT,
        "public.json": LIMIT,
    }
    previous = {}
    for name, limit in bounds.items():
        check_clock(scope)
        remote = f"{prior.folder}/{name}"
        metadata = _dataset_metadata(client, remote)
        if metadata is None:
            raise ValueError("preceding publication is missing a durable object")
        previous[name] = _download(client, remote, metadata, limit=limit)
    checkpoint = previous["ledger.sqlite.gz"]
    if (
        len(checkpoint) != prior.checkpoint_bytes
        or sha256(checkpoint).hexdigest() != prior.checkpoint_sha
    ):
        raise ValueError("preceding checkpoint differs from the reviewed digest")
    verified_snapshot(
        prior.slot, previous["handoff.json"], previous["complete.json"], previous["public.json"]
    )
    preceding_handoff = json.loads(previous["handoff.json"])
    if preceding_handoff["publication_id"] != prior.publication_id:
        raise ValueError("preceding handoff identity differs from the approved scope")
    database = scratch / "preceding.sqlite"
    restore_ledger(database, checkpoint, slot=prior.slot)
    preceding_issue = validate_handoff(preceding_handoff, prior.slot)
    verify_issue_in_checkpoint(database, preceding_handoff, preceding_issue)
    verify_checkpoint_continuation(
        database,
        scratch / "ledger.sqlite",
        forecast_count=len(handoff["forecasts"]),
        activity_count=len(handoff["activity"]),
    )


def read_slot(remote, group, rows, scope, *, allow_empty):
    _validate_group_metadata(remote, group)
    field = "issue_hour" if group in (CAPTURES, FEATURES) else "issue_time"
    with _store_stage("readback_query", group):
        query = remote.filter(remote.get_feature(field) == scope.slot).limit(len(rows) + 1)
        frame = query.read(read_options={"arrow_flight_config": {"timeout": 35}})
    return _verify_rows(group, rows, frame, exact=True, allow_empty=allow_empty)


def store_connection():
    return hosted_feature_store(expected_project=PILOT_PROJECT)


def prepare_batches(store, batches, scope=REVIEWED):
    checked = []
    for group, rows in batches:
        check_clock(scope)
        rows = checked_rows(group, rows)
        if not 0 < len(rows) <= 500:
            raise ValueError("hosted row budget exceeded")
        scoped = "issue_hour" if group in (CAPTURES, FEATURES) else "issue_time"
        if any(row[scoped] != scope.slot for row in rows):
            raise ValueError("cross-slot Feature Store row rejected")
        remote = _lookup_group(store, group, allow_missing=True)
        exists = remote is not None and bool(
            read_slot(remote, group, rows, scope, allow_empty=True)
        )
        frame = None if exists else make_frame(rows, group.columns)
        checked.append((group, rows, frame))
    return checked


def persist_rows(store, batches, scope=REVIEWED):
    counts = {}
    for group, rows, frame in batches:
        check_clock(scope)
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
        read_slot(remote, group, rows, scope, allow_empty=False)
        counts[group.name] = {"verified_rows": len(rows), "upserts": int(frame is not None)}
    return counts


def put_object(scratch, name, blob, scope=REVIEWED):
    with _store_stage("immutable_publication_upload"):
        check_clock(scope)
        api, client = _connect()
        remote = f"{scope.folder}/{name}"
        if _dataset_metadata(client, remote) is not None:
            raise ValueError("publication destination became occupied")
        source = scratch / name
        source.write_bytes(blob)
        destination = api.upload(
            str(source), scope.folder, overwrite=False, simultaneous_chunks=1, max_chunk_retries=0
        )
        if destination != remote:
            raise ValueError("upload destination differs")
    with _store_stage("durable_publication_readback"):
        check_clock(scope)
        _, client = _connect()
        metadata = _dataset_metadata(client, remote)
        if metadata is None or _download(client, remote, metadata, limit=len(blob)) != blob:
            raise ValueError("freshly retrieved object differs from approved bytes")
        return scope.objects[name]


def publish(encoded, scratch, scope=REVIEWED):
    with _store_stage("reviewed_publication_identity"):
        check_clock(scope, starting=True)
        handoff, objects = reviewed_objects(encoded, scratch, scope)
    api, client = _connect()
    first_publication(api, client, scope)
    with _store_stage("preceding_publication_verification"):
        verify_preceding_publication(client, scratch, scope, handoff)
    with _store_stage("pinned_capture_verification"):
        features = pinned_capture(client, scratch, handoff, scope)
    with _store_stage("publication_row_preflight"):
        store = store_connection()
        record_rows = prepare_batches(store, features + publication_batches(handoff), scope)
        markers = prepare_batches(store, marker_batches(handoff), scope)
    counts = persist_rows(store, record_rows, scope)
    durable = {}
    for name in ("ledger.sqlite.gz", "handoff.json", "public.json"):
        durable[name] = put_object(scratch, name, objects[name], scope)
    counts.update(persist_rows(store, markers, scope))
    durable["complete.json"] = put_object(scratch, "complete.json", objects["complete.json"], scope)
    check_clock(scope)
    return {
        "status": "verified",
        "publication_id": scope.publication_id,
        "capture_sha256": scope.capture_sha,
        "durable_objects": durable,
        "feature_store": counts,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh-scope", action="store_true")
    args = parser.parse_args(argv)
    try:
        if (
            os.getenv("GITHUB_EVENT_NAME") != "workflow_dispatch"
            or os.getenv("GITHUB_REF") != "refs/heads/main"
            or os.getenv("GITHUB_RUN_ATTEMPT") != "1"
            or os.getenv("HOPSWORKS_HOST") != PILOT_HOST
            or os.getenv("HOPSWORKS_PROJECT") != PILOT_PROJECT
            or os.getenv("PIPELINE_DATASET") != PILOT_DATASET
        ):
            raise ValueError("publication guard rejected execution")
        slot = os.getenv("PUBLISH_SLOT", "")
        identity = os.getenv("PUBLISH_CONFIRMATION", "")
        encoded = os.environ.pop("ATMOSIQ_REVIEWED_PUBLICATION", "")
        if args.fresh_scope:
            workflow = (
                "ikramullahrumi/AtmosIQ/.github/workflows/publish-fresh-issue.yml@refs/heads/main"
            )
            if os.getenv("GITHUB_WORKFLOW_REF") != workflow:
                raise ValueError("fresh scope requires the dedicated protected workflow")
            scope = read_scope(
                decoded_packet(encoded)["scope"],
                slot,
                os.getenv("PUBLISH_CAPTURE_SHA256", ""),
                identity,
                os.getenv("PUBLISH_SCOPE_SHA256", ""),
            )
        else:
            if identity != REVIEWED.publication_id or slot != utc_key(REVIEWED.slot):
                raise ValueError("publication guard rejected the pinned issue")
            scope = REVIEWED
        with quiet_sdk_output(close_connection=True), TemporaryDirectory() as work:
            result = publish(encoded, Path(work), scope)
    except Exception as error:
        raise SystemExit(f"Protected publication failed {exception_context(error)}") from None
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
