"""Hopsworks worker for durable pipeline snapshots and readback-verified publication."""

import argparse
import json
import os
import re
from contextlib import contextmanager
from functools import partial
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from atmosiq.feature_store import (
    ACTIVITY,
    ATTEMPTS,
    CAPTURES,
    FEATURES,
    ISSUE_ROWS,
    StoreFailure,
    StoreValidationFailure,
    _store_stage,
    checked_rows,
    exception_context,
    feature_record,
    hosted_feature_store,
    hosted_project,
    hosted_samples,
    inspect_hourly_feature,
    ledger_sample,
    qualify_hourly_feature,
    quiet_sdk_output,
    raw_at_issue,
    read_capture_rows,
)
from atmosiq.ledger_checkpoint import MAX_CHECKPOINT, CheckpointError, restore_ledger
from atmosiq.mlops import capture_bundle, key, publication_result, restore_capture, validate_handoff
from atmosiq.publication import canonical
from atmosiq.time import HOUR, timestamp

ROOT = re.compile(r"Resources/[a-zA-Z0-9_-]{1,48}")
KEY = re.compile(r"[0-9]{8}T[0-9]{2}Z/[a-z.]{3,24}")
READBACK_SLOT = "2026-12-23T03:00:00Z"
READBACK_DATASET = "Resources/atmosiq-pilot"
READBACK_PROJECT = "atmosiq_pilot"
READBACK_HOST = "eu-west.cloud.hopsworks.ai"
CAPTURE_SIZE = 53686
CAPTURE_SHA256 = "11b2e3e45cfebfbd276ea483f665cb04aeb3324e0d73a6ebb51fdfc2c01f2ca6"
CAPTURE_ROWS = 225
CAPTURE_ROWS_SHA256 = "1eeb47acaf7d98c5608bb1aa24833f6bf08381314ce2282fcdb06e7e90354484"
FEATURE_SHA256 = "da2b1bc5328ae66fc467447e85aa9cf422c28ceff4792b6ca8537c7023f658ba"


class Dataset:
    def __init__(self, root, connect):
        if not ROOT.fullmatch(root):
            raise ValueError("use a dedicated project Resources directory")
        self.root = root
        self.connect = connect
        self.api = None

    def client(self):
        if self.api is None:
            self.api = self.connect()
        return self.api

    def remote(self, identity):
        if not KEY.fullmatch(identity):
            raise ValueError("invalid durable checkpoint key")
        return f"{self.root}/{identity}"

    def get(self, identity, path):
        remote = self.remote(identity)
        api = self.client()
        if not api.exists(remote):
            return False
        saved = Path(api.download(remote, local_path=str(path.resolve()), overwrite=True))
        if saved.stat().st_size > MAX_CHECKPOINT:
            raise ValueError("durable object exceeds the transfer budget")
        return True

    def put(self, identity, source, expected):
        data = source.read_bytes()
        if len(data) > MAX_CHECKPOINT or sha256(data).hexdigest() != expected:
            raise ValueError("invalid durable checkpoint size or digest")
        remote = self.remote(identity)
        folder, filename = remote.rsplit("/", 1)
        api = self.client()
        with TemporaryDirectory() as scratch:
            path = Path(scratch)
            if not api.exists(remote):
                for directory in (self.root, folder):
                    if not api.exists(directory):
                        api.mkdir(directory)
                upload = path / filename
                upload.write_bytes(data)
                api.upload(str(upload), folder, overwrite=False, simultaneous_chunks=1)
            downloaded = path / "readback.bin"
            if (
                not self.get(identity, downloaded)
                or sha256(downloaded.read_bytes()).hexdigest() != expected
            ):
                raise ValueError("durable object readback differs")


def recover(store, slot, root, database, hours):
    if not 0 <= hours <= 48:
        raise ValueError("invalid recovery window")
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as scratch:
        path = Path(scratch) / "download.bin"
        restored = False
        for n in range(hours + 1):
            when = slot - n * HOUR
            if store.get(key(when, "capture.json"), path):
                restore_capture(root, when, json.loads(path.read_bytes()))
            if not restored and store.get(key(when, "ledger.sqlite.gz"), path):
                restore_ledger(database, path.read_bytes(), slot=when)
                restored = True


def publication_batches(handoff):
    metadata, rows = handoff["metadata"], handoff["forecasts"]
    result = publication_result(handoff)
    run_id = result["run_id"]
    activities = [
        {
            "event_id": item["event_id"],
            "run_id": item["run_id"],
            "kind": item["kind"],
            "issue_time": item["issue"],
            "recorded_at": item["recorded_at"],
            "payload": canonical(item["record"]).decode(),
        }
        for item in handoff["activity"]
    ]
    row_records = [
        {
            "run_id": run_id,
            "output": row["output"],
            "horizon": row["horizon"],
            "issue_time": metadata["issue"],
            "payload": canonical(row).decode(),
        }
        for row in rows
    ]
    groups = []
    if row_records:
        groups.append((ISSUE_ROWS, row_records))
    if activities:
        groups.append((ACTIVITY, activities))
    if metadata["state"] == "completed":
        records, _ = ledger_sample(metadata, rows)
        groups.append(records)
    return groups


def publish_issue(handoff, *, verify_repeat=False):
    validate_handoff(handoff)
    return hosted_samples(publication_batches(handoff), verify_repeat=verify_repeat)


def publish_markers(dataset, handoff):
    issue = validate_handoff(handoff)
    with TemporaryDirectory() as scratch:
        snapshot = Path(scratch) / "public.json"
        if not dataset.get(key(issue.issue, "public.json"), snapshot) or (
            snapshot.read_bytes() != canonical(handoff["public"])
        ):
            raise ValueError("verified public snapshot required before issue markers")
    return hosted_samples(marker_batches(handoff))


def marker_batches(handoff):
    result = publication_result(handoff)
    metadata = handoff["metadata"]
    marker = {
        "run_id": result["run_id"],
        "issue_time": metadata["issue"],
        "status": metadata["state"],
        "health": metadata["health"],
        "payload": canonical(result).decode(),
    }
    groups = []
    if metadata["state"] == "completed":
        _, completed = ledger_sample(metadata, handoff["forecasts"])
        groups.append(completed)
    groups.append((ATTEMPTS, [marker]))
    return groups


def _readback_slot(value):
    if value != READBACK_SLOT:
        raise argparse.ArgumentTypeError("Supply the exact approved UTC slot")
    return timestamp(value)


def _capture_rows_digest(rows):
    import pandas as pd

    ordered = sorted(rows, key=lambda row: tuple(row[name] for name in CAPTURES.primary_key))
    normalized = []
    for row in ordered:
        values = dict(row)
        for name, kind in CAPTURES.columns.items():
            value = row[name]
            if value is not None and kind == "timestamp":
                values[name] = pd.Timestamp(value).isoformat(timespec="nanoseconds")
            elif value is not None and kind == "float":
                values[name] = float(value)
        normalized.append(values)
    return sha256(canonical(normalized)).hexdigest()


@contextmanager
def _qualification_capture(dataset, slot, group):
    if (
        dataset != READBACK_DATASET
        or slot != timestamp(READBACK_SLOT)
        or os.getenv("HOPSWORKS_HOST") != READBACK_HOST
        or os.getenv("HOPSWORKS_PROJECT") != READBACK_PROJECT
    ):
        raise StoreValidationFailure(
            "verification_scope", ValueError(), group, "approved pilot target and slot required"
        )
    remote = f"{dataset}/{key(slot, 'capture.json')}"
    with _store_stage("capture_metadata", group):
        project = hosted_project()
        if project.name != READBACK_PROJECT:
            raise StoreValidationFailure(
                "verification_scope", ValueError(), group, "authenticated project mismatch"
            )
        api = project.get_dataset_api()
        if int(api.get(remote)["attributes"]["size"]) != CAPTURE_SIZE:
            raise StoreValidationFailure(
                "capture_metadata", ValueError(), group, "remote capture size mismatch"
            )
    with TemporaryDirectory() as scratch:
        root = Path(scratch)
        target = (root / "capture.json").resolve()
        with _store_stage("capture_download", group):
            saved = Path(api.download(remote, local_path=str(target), overwrite=False)).resolve()
            if saved != target or saved.stat().st_size != CAPTURE_SIZE:
                raise ValueError("Unexpected downloaded capture path or size")
            blob = saved.read_bytes()
        with _store_stage("capture_integrity", group):
            if sha256(blob).hexdigest() != CAPTURE_SHA256:
                raise StoreValidationFailure(
                    "capture_integrity", ValueError(), group, "capture SHA-256 mismatch"
                )
        with _store_stage("capture_provenance", group):
            marker = restore_capture(root, slot, json.loads(blob))
        yield marker


def verify_capture(dataset, slot):
    started = monotonic()
    with (
        _qualification_capture(dataset, slot, CAPTURES) as marker,
        _store_stage("capture_provenance", CAPTURES),
    ):
        rows = raw_at_issue(marker, include_horizons=True)
        expected = checked_rows(CAPTURES, rows)
        if (
            len(rows) != CAPTURE_ROWS
            or len(expected) != CAPTURE_ROWS
            or _capture_rows_digest(expected) != CAPTURE_ROWS_SHA256
        ):
            raise StoreValidationFailure(
                "capture_provenance", ValueError(), CAPTURES, "canonical capture rows mismatch"
            )
    verified = read_capture_rows(slot, expected)
    with _store_stage("durable_readback", CAPTURES):
        digest = _capture_rows_digest(verified)
        if digest != CAPTURE_ROWS_SHA256:
            raise StoreValidationFailure(
                "durable_readback", ValueError(), CAPTURES, "verified row SHA-256 mismatch"
            )
    return {
        "slot": READBACK_SLOT,
        "group": CAPTURES.name,
        "version": CAPTURES.version,
        "expected_rows": CAPTURE_ROWS,
        "verified_rows": len(verified),
        "capture_sha256": CAPTURE_SHA256,
        "canonical_sha256": digest,
        "timestamps_verified": True,
        "provenance_verified": True,
        "duplicate_rows": 0,
        "missing_rows": 0,
        "unexpected_rows": 0,
        "hosted_writes": 0,
        "elapsed_seconds": round(monotonic() - started, 3),
    }


def verify_hourly_feature(dataset, slot, *, allow_create=False, read_only=False):
    started = monotonic()
    with (
        _qualification_capture(dataset, slot, FEATURES) as marker,
        _store_stage("capture_provenance", FEATURES),
    ):
        attempt = json.loads(marker.read_bytes())["attempt"]
        data = (marker.parent / "attempts" / attempt / "features.json").read_bytes()
        if sha256(data).hexdigest() != FEATURE_SHA256:
            raise StoreValidationFailure(
                "capture_provenance", ValueError(), FEATURES, "engineered feature SHA-256 mismatch"
            )
        row = feature_record(json.loads(data))
    connect = partial(hosted_feature_store, expected_project=READBACK_PROJECT)
    if read_only:
        result = inspect_hourly_feature(slot, row, connect)
    else:
        result = qualify_hourly_feature(slot, row, connect, allow_create=allow_create)
    return {
        **result,
        "slot": READBACK_SLOT,
        "expected_rows": 1,
        "capture_sha256": CAPTURE_SHA256,
        "feature_sha256": FEATURE_SHA256,
        "capture_group_writes": 0,
        "elapsed_seconds": round(monotonic() - started, 3),
    }


def _run_command(args):
    if args.command == "operational-registry":
        from atmosiq.operational_inference import RegistryPin, read_operational_registry_artifact
        from atmosiq.prospective import PILOT_DATASET

        if args.dataset != PILOT_DATASET:
            raise ValueError("operational Registry lookup requires the approved project scope")
        with args.pin.open("rb") as source:
            payload = source.read(4097)
        if not 0 < len(payload) <= 4096:
            raise ValueError("operational Registry pin exceeds its byte limit")
        raw = read_operational_registry_artifact(RegistryPin.deserialize(payload))
        with args.path.open("xb") as target:
            target.write(raw)
        return 0
    if args.command == "verify-capture":
        return verify_capture(args.dataset, args.slot)
    if args.command == "verify-hourly-feature":
        return verify_hourly_feature(args.dataset, args.slot, allow_create=args.allow_create)
    if args.command == "inspect-hourly-feature":
        return verify_hourly_feature(args.dataset, args.slot, read_only=True)
    if args.command == "capture":
        from atmosiq.prospective import capture

        return capture(args)
    dataset = Dataset(args.dataset, lambda: hosted_project().get_dataset_api())
    if args.command == "get":
        return 0 if dataset.get(args.identity, args.path) else 3
    if args.command == "put":
        dataset.put(args.identity, args.path, args.checksum)
    elif args.command == "recover":
        recover(dataset, args.slot, args.root, args.ledger, args.hours)
    elif args.command in ("features", "smoke"):
        from atmosiq.operations import hosted_features

        capture_bundle(args.path)
        hosted_features(args.path, verify_repeat=args.command == "smoke")
    elif args.command == "check":
        from atmosiq.operations import hosted_features

        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            data = root / "capture.json"
            if not dataset.get(key(args.slot, "capture.json"), data):
                raise ValueError("verified capture is required for the hosted smoke test")
            marker = restore_capture(root, args.slot, json.loads(data.read_bytes()))
            handoff = None
            if dataset.get(key(args.slot, "handoff.json"), data):
                handoff = json.loads(data.read_bytes())
                validate_handoff(handoff, args.slot)
            hosted_features(marker, verify_repeat=True)
            if handoff is not None:
                publish_issue(handoff, verify_repeat=True)
    elif args.command == "issue":
        publish_issue(json.loads(args.path.read_bytes()))
    elif args.command == "issue-marker":
        publish_markers(dataset, json.loads(args.path.read_bytes()))
    return 0


def main(argv=None):
    from atmosiq.prospective import capture_slot

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--owner-confirmed", action="store_true")
    subcommands = parser.add_subparsers(dest="command", required=True)
    download = subcommands.add_parser("get")
    download.add_argument("identity")
    download.add_argument("path", type=Path)
    operational_registry = subcommands.add_parser("operational-registry")
    operational_registry.add_argument("pin", type=Path)
    operational_registry.add_argument("path", type=Path)
    upload = subcommands.add_parser("put")
    upload.add_argument("identity")
    upload.add_argument("path", type=Path)
    upload.add_argument("checksum")
    recovery = subcommands.add_parser("recover")
    recovery.add_argument("slot", type=timestamp)
    recovery.add_argument("root", type=Path)
    recovery.add_argument("ledger", type=Path)
    recovery.add_argument("hours", type=int)
    probe = subcommands.add_parser("check")
    probe.add_argument("slot", type=timestamp)
    verifier = subcommands.add_parser("verify-capture")
    verifier.add_argument("slot", type=_readback_slot)
    hourly = subcommands.add_parser("verify-hourly-feature")
    hourly.add_argument("slot", type=_readback_slot)
    hourly.add_argument("--allow-create", action="store_true")
    inspect = subcommands.add_parser("inspect-hourly-feature")
    inspect.add_argument("slot", type=_readback_slot)
    capture = subcommands.add_parser("capture")
    capture.add_argument("phase", choices=("inspect", "collect", "store"))
    capture.add_argument("slot", type=capture_slot)
    capture.add_argument("work", type=Path)
    capture.add_argument("--first-slot", type=capture_slot, required=True)
    capture.add_argument("--expected-sha256")
    capture.add_argument("--scheduled-pilot", action="store_true")
    for command in ("features", "issue", "issue-marker", "smoke"):
        subcommands.add_parser(command).add_argument("path", type=Path)
    args = parser.parse_args(argv)
    if args.command not in ("get", "recover") and not args.owner_confirmed:
        if args.command in ("verify-capture", "inspect-hourly-feature", "operational-registry"):
            parser.error("read-only qualification requires confirmed owner authorization")
        parser.error("hosted writes require confirmed owner authorization")
    try:
        # The SDK can print URLs or log exceptions before returning control to the CLI.
        with quiet_sdk_output(
            close_connection=args.command in ("verify-hourly-feature", "inspect-hourly-feature")
        ):
            result = _run_command(args)
        if isinstance(result, dict):
            print(json.dumps(result, sort_keys=True))
            return 0
        return result
    except CheckpointError as exc:
        parser.exit(1, f"ledger_checkpoint:{exc.reason}\n")
    except Exception as exc:
        slot = f" slot={args.slot.isoformat()}" if hasattr(args, "slot") else ""
        stage = "" if isinstance(exc, StoreFailure) else "stage=pipeline_command "
        parser.exit(
            1, f"Hosted pipeline {args.command} failed{slot} {stage}{exception_context(exc)}\n"
        )


if __name__ == "__main__":
    raise SystemExit(main())
