"""Hopsworks worker for durable pipeline snapshots and readback-verified publication."""

import argparse
import json
import logging
import os
import re
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from atmosiq.feature_store import (
    Group,
    StoreFailure,
    exception_context,
    hosted_project,
    hosted_samples,
    ledger_sample,
)
from atmosiq.ledger_checkpoint import MAX_CHECKPOINT, CheckpointError, restore_ledger
from atmosiq.mlops import capture_bundle, key, publication_result, restore_capture, validate_handoff
from atmosiq.publication import canonical
from atmosiq.time import HOUR, timestamp

ROOT = re.compile(r"Resources/[a-zA-Z0-9_-]{1,48}")
KEY = re.compile(r"[0-9]{8}T[0-9]{2}Z/[a-z.]{3,24}")
ACTIVITY = Group(
    "lahore_agent_activity",
    1,
    ("event_id",),
    "issue_time",
    {
        "event_id": "string",
        "run_id": "string",
        "kind": "string",
        "issue_time": "timestamp",
        "recorded_at": "timestamp",
        "payload": "string",
    },
    (),
)
ATTEMPTS = Group(
    "lahore_operational_issues",
    1,
    ("run_id",),
    "issue_time",
    {
        "run_id": "string",
        "issue_time": "timestamp",
        "status": "string",
        "health": "string",
        "payload": "string",
    },
    (),
)
ISSUE_ROWS = Group(
    "lahore_operational_forecasts",
    1,
    ("run_id", "output", "horizon"),
    "issue_time",
    {
        "run_id": "string",
        "output": "string",
        "horizon": "integer",
        "issue_time": "timestamp",
        "payload": "string",
    },
    (),
)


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


def publish_issue(handoff, *, verify_repeat=False):
    validate_handoff(handoff)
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
    return hosted_samples(groups, verify_repeat=verify_repeat)


def publish_markers(dataset, handoff):
    issue = validate_handoff(handoff)
    with TemporaryDirectory() as scratch:
        snapshot = Path(scratch) / "public.json"
        if not dataset.get(key(issue.issue, "public.json"), snapshot) or (
            snapshot.read_bytes() != canonical(handoff["public"])
        ):
            raise ValueError("verified public snapshot required before issue markers")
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
    return hosted_samples(groups)


def _run_command(args):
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--owner-confirmed", action="store_true")
    subcommands = parser.add_subparsers(dest="command", required=True)
    download = subcommands.add_parser("get")
    download.add_argument("identity")
    download.add_argument("path", type=Path)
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
    for command in ("features", "issue", "issue-marker", "smoke"):
        subcommands.add_parser(command).add_argument("path", type=Path)
    args = parser.parse_args(argv)
    if args.command not in ("get", "recover") and not args.owner_confirmed:
        parser.error("hosted writes require confirmed owner authorization")
    previous_logging = logging.root.manager.disable
    try:
        # The SDK can print URLs or log exceptions before returning control to the CLI.
        logging.disable(logging.CRITICAL)
        with (
            open(os.devnull, "w", encoding="utf-8") as sink,
            redirect_stdout(sink),
            redirect_stderr(sink),
        ):
            return _run_command(args)
    except CheckpointError as exc:
        parser.exit(1, f"ledger_checkpoint:{exc.reason}\n")
    except Exception as exc:
        slot = f" slot={args.slot.isoformat()}" if hasattr(args, "slot") else ""
        stage = "" if isinstance(exc, StoreFailure) else "stage=pipeline_command "
        parser.exit(
            1, f"Hosted pipeline {args.command} failed{slot} {stage}{exception_context(exc)}\n"
        )
    finally:
        logging.disable(previous_logging)


if __name__ == "__main__":
    raise SystemExit(main())
