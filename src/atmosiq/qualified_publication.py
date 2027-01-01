"""Persist one reviewed live handoff without running acquisition or forecasting."""

import argparse
import base64
import gzip
import json
import lzma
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
from atmosiq.forecast import time_key
from atmosiq.ledger import Ledger
from atmosiq.ledger_checkpoint import (
    MAX_CHECKPOINT,
    MAX_LEDGER,
    restore_ledger,
    verify_checkpoint_continuation,
)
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
CONTINUATION_INVENTORY_LIMIT = 256
OBJECT_NAMES = tuple(OBJECT_SHA)
SHA256 = re.compile("[0-9a-f]{64}")
PRIVATE_PACKET_LIMIT = 512 * 1024
PRIVATE_PACKET_EXPANDED_LIMIT = 2 * 1024 * 1024
PRIVATE_LEDGER_LIMIT = 2 * 1024 * 1024
PRIVATE_REFERENCE_LIMIT = 4096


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
    checkpoint_xz: dict | None = None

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


def read_packet_reference(secret, packet_sha, slot, capture_sha, identity, scope_sha):
    if not 0 < len(secret) <= PRIVATE_REFERENCE_LIMIT or not SHA256.fullmatch(packet_sha):
        raise ValueError("private publication reference is missing or invalid")
    reference = json.loads(secret)
    if (
        not isinstance(reference, dict)
        or reference.keys() != {"scope", "packet_sha256", "packet_bytes", "checkpoint_bytes"}
        or reference["packet_sha256"] != packet_sha
        or type(reference["packet_bytes"]) is not int
        or not 0 < reference["packet_bytes"] <= PRIVATE_PACKET_LIMIT
        or type(reference["checkpoint_bytes"]) is not int
        or not 0 < reference["checkpoint_bytes"] <= PRIVATE_LEDGER_LIMIT
    ):
        raise ValueError("private publication reference differs from the approved payload")
    scope = read_scope(reference["scope"], slot, capture_sha, identity, scope_sha, private=True)
    if scope.preceding is None:
        raise ValueError("a private payload requires a reviewed preceding publication")
    if scope.checkpoint_xz and scope.checkpoint_xz["bytes"] != reference["checkpoint_bytes"]:
        raise ValueError("private checkpoint size differs from the reviewed XZ object")
    return scope, reference


def private_packet_bytes(scope, handoff, checkpoint):
    """Prepare the immutable bytes and small authorization reference for a successor."""
    if "preceding" not in scope:
        raise ValueError("a private payload requires a reviewed preceding publication")
    if not 0 < len(checkpoint) <= PRIVATE_LEDGER_LIMIT:
        raise ValueError("private checkpoint exceeds the reviewed transport limit")
    if "checkpoint_xz" in scope:
        expected = {"sha256": sha256(checkpoint).hexdigest(), "bytes": len(checkpoint)}
        if scope["checkpoint_xz"] != expected:
            raise ValueError("private XZ checkpoint differs from the reviewed object")
    elif sha256(checkpoint).hexdigest() != scope["objects"]["ledger.sqlite.gz"]:
        raise ValueError("private checkpoint differs from the reviewed digest")
    content = canonical({"scope": scope, "handoff": handoff})
    if len(content) > PRIVATE_PACKET_EXPANDED_LIMIT:
        raise ValueError("private publication payload exceeds the expanded limit")
    raw = gzip.compress(content, mtime=0)
    if len(raw) > PRIVATE_PACKET_LIMIT:
        raise ValueError("private publication payload exceeds the transport limit")
    return raw, {
        "scope": scope,
        "packet_sha256": sha256(raw).hexdigest(),
        "packet_bytes": len(raw),
        "checkpoint_bytes": len(checkpoint),
    }


def read_private_object(client, path, size, expected_sha):
    metadata = _dataset_metadata(client, path)
    if metadata is None or int(metadata["attributes"]["size"]) != size:
        raise ValueError("reviewed private publication object is missing or the size differs")
    raw = _download(client, path, metadata, limit=size)
    if len(raw) != size or sha256(raw).hexdigest() != expected_sha:
        raise ValueError("reviewed private publication object checksum differs")
    return raw


def download_reviewed_packet(client, scope, reference):
    """Retrieve one immutable private object, bound to the protected dispatch and scope."""
    check_clock(scope, starting=True)
    sha = reference["packet_sha256"]
    size = reference["packet_bytes"]
    path = f"{scope.folder}/reviewed-{sha}.json.gz"
    raw = read_private_object(client, path, size, sha)
    with gzip.GzipFile(fileobj=BytesIO(raw)) as compressed:
        content = compressed.read(PRIVATE_PACKET_EXPANDED_LIMIT + 1)
    if len(content) > PRIVATE_PACKET_EXPANDED_LIMIT:
        raise ValueError("private publication payload exceeds the expanded limit")
    packet = json.loads(content)
    if (
        not isinstance(packet, dict)
        or canonical(packet) != content
        or packet.get("scope") != reference["scope"]
    ):
        raise ValueError("private publication payload differs from the protected scope")
    return packet


def private_checkpoint_path(scope):
    if scope.checkpoint_xz is not None:
        return f"{scope.folder}/reviewed-ledger-{scope.checkpoint_xz['sha256']}.sqlite.xz"
    return f"{scope.folder}/reviewed-ledger-{scope.objects['ledger.sqlite.gz']}.sqlite.gz"


def restore_checkpoint_transport(data, expected_sha):
    """Reproduce the exact reviewed gzip checkpoint from a bounded XZ SQLite object."""
    if not 0 < len(data) <= PRIVATE_LEDGER_LIMIT:
        raise ValueError("private XZ checkpoint exceeds the reviewed transport limit")
    decoder = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=24 * 1024 * 1024)
    raw = decoder.decompress(data, max_length=MAX_LEDGER + 1)
    if (
        len(raw) > MAX_LEDGER
        or not raw.startswith(b"SQLite format 3\0")
        or not decoder.eof
        or decoder.unused_data
    ):
        raise ValueError("private XZ checkpoint is oversized or has an invalid SQLite payload")
    canonical_gzip = gzip.compress(raw, mtime=0)
    if len(canonical_gzip) > MAX_CHECKPOINT or sha256(canonical_gzip).hexdigest() != expected_sha:
        raise ValueError("reconstructed checkpoint differs from the approved gzip digest")
    return canonical_gzip


def read_scope(value, slot, capture_sha, identity, scope_sha, *, private=False):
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
    optional = {"preceding", "checkpoint_xz"} if private else {"preceding"}
    if (
        not isinstance(value, dict)
        or digest(value) != scope_sha
        or set(value) - optional != required
    ):
        raise ValueError("protected scope differs from confirmed manifest")
    captured = timestamp(value["slot"])
    cutoff = timestamp(value["cutoff"])
    deadline = timestamp(value["deadline"])
    objects, methods = value["objects"], value["methods"]
    checkpoint_xz = value.get("checkpoint_xz")
    if "checkpoint_xz" in value and (
        not isinstance(checkpoint_xz, dict)
        or checkpoint_xz.keys() != {"bytes", "sha256"}
        or type(checkpoint_xz["bytes"]) is not int
        or not 0 < checkpoint_xz["bytes"] <= PRIVATE_LEDGER_LIMIT
        or not isinstance(checkpoint_xz["sha256"], str)
        or not SHA256.fullmatch(checkpoint_xz["sha256"])
    ):
        raise ValueError("invalid reviewed XZ checkpoint object")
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
        checkpoint_xz,
    )


def reviewed_objects(encoded, scratch, scope=REVIEWED):
    return validate_reviewed_objects(decoded_packet(encoded), scratch, scope)


def validate_reviewed_objects(value, scratch, scope, *, checkpoint=None):
    fields = {"handoff"} if scope is REVIEWED else {"handoff", "scope"}
    if checkpoint is None:
        fields.add("checkpoint")
    if set(value) != fields:
        raise ValueError("reviewed private package schema differs")
    handoff = value["handoff"]
    issue = validate_handoff(handoff, scope.slot)
    objects = {
        "ledger.sqlite.gz": (
            base64.b64decode(value["checkpoint"], validate=True)
            if checkpoint is None
            else checkpoint
        ),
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


def continuation_inventory(api, scope):
    children = []
    while len(children) <= CONTINUATION_INVENTORY_LIMIT:
        check_clock(scope)
        page = api.list(PILOT_DATASET, offset=len(children), limit=HISTORY_LIMIT)
        if len(page) > HISTORY_LIMIT or len(set(page)) != len(page) or set(children) & set(page):
            raise ValueError("hosted ledger inventory changed during pagination")
        children.extend(page)
        if len(page) < HISTORY_LIMIT:
            break
    if len(children) > CONTINUATION_INVENTORY_LIMIT:
        raise ValueError("hosted ledger inventory exceeds the reviewed continuation bound")
    return children


def first_publication(api, client, scope=REVIEWED, verified_history=()):
    with _store_stage("retention_preflight"):
        children = (
            api.list(PILOT_DATASET, limit=HISTORY_LIMIT + 1)
            if scope.preceding is None
            else continuation_inventory(api, scope)
        )
        if (scope.preceding is None and len(children) > HISTORY_LIMIT) or scope.folder not in [
            item.strip("/") for item in children
        ]:
            raise ValueError("cannot verify complete hosted ledger inventory")
        previous = []
        for item in children:
            path = PurePosixPath(item.strip("/"))
            if str(path.parent) != PILOT_DATASET:
                raise ValueError("unexpected hosted inventory path")
            if (
                str(path) == scope.folder
                or str(path) in verified_history
                or not re.fullmatch(r"[0-9]{8}T[0-9]{2}Z", path.name)
            ):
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
    # A verified completion and its retained ledger establish the prior published slots.
    # Still inspect the immediate predecessor and any folder outside that verified history.
    with Ledger(database).connect() as ledger:
        return {
            f"{PILOT_DATASET}/{key(timestamp(row['issue']), '').rstrip('/')}"
            for row in ledger.execute(
                "SELECT issue FROM issues WHERE state = 'completed' AND location = ? AND issue < ?",
                (preceding_issue.location, time_key(prior.slot)),
            )
        }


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
    return publish_verified_objects(scratch, scope, handoff, objects)


def publish_verified_objects(scratch, scope, handoff, objects):
    api, client = _connect()
    with _store_stage("preceding_publication_verification"):
        verified_history = verify_preceding_publication(client, scratch, scope, handoff)
    first_publication(api, client, scope, verified_history or ())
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


def publish_private_packet(scratch, scope, reference):
    check_clock(scope, starting=True)
    with _store_stage("reviewed_private_payload_readback"):
        _, client = _connect()
        packet = download_reviewed_packet(client, scope, reference)
        check_clock(scope, starting=True)
        checkpoint = read_private_object(
            client,
            private_checkpoint_path(scope),
            reference["checkpoint_bytes"],
            scope.checkpoint_xz["sha256"]
            if scope.checkpoint_xz is not None
            else scope.objects["ledger.sqlite.gz"],
        )
        if scope.checkpoint_xz is not None:
            checkpoint = restore_checkpoint_transport(checkpoint, scope.objects["ledger.sqlite.gz"])
    with _store_stage("reviewed_publication_identity"):
        handoff, objects = validate_reviewed_objects(packet, scratch, scope, checkpoint=checkpoint)
        check_clock(scope, starting=True)
    return publish_verified_objects(scratch, scope, handoff, objects)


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
        packet_sha = os.getenv("PUBLISH_PACKET_SHA256", "")
        reference = None
        if args.fresh_scope:
            workflow = (
                "ikramullahrumi/AtmosIQ/.github/workflows/publish-fresh-issue.yml@refs/heads/main"
            )
            if os.getenv("GITHUB_WORKFLOW_REF") != workflow:
                raise ValueError("fresh scope requires the dedicated protected workflow")
            binding = (
                slot,
                os.getenv("PUBLISH_CAPTURE_SHA256", ""),
                identity,
                os.getenv("PUBLISH_SCOPE_SHA256", ""),
            )
            if packet_sha:
                scope, reference = read_packet_reference(encoded, packet_sha, *binding)
            else:
                scope = read_scope(decoded_packet(encoded)["scope"], *binding)
        else:
            if packet_sha or identity != REVIEWED.publication_id or slot != utc_key(REVIEWED.slot):
                raise ValueError("publication guard rejected the pinned issue")
            scope = REVIEWED
        with quiet_sdk_output(close_connection=True), TemporaryDirectory() as work:
            scratch = Path(work)
            if reference is None:
                result = publish(encoded, scratch, scope)
            else:
                result = publish_private_packet(scratch, scope, reference)
    except Exception as error:
        raise SystemExit(f"Protected publication failed {exception_context(error)}") from None
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
