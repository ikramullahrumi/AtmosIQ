"""Collect and verify one private capture within the two-slot qualification pilot."""

import argparse
import json
import os
import re
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from atmosiq import capture_pilot
from atmosiq.feature_store import (
    StoreValidationFailure,
    _store_stage,
    exception_context,
    hosted_project,
)
from atmosiq.ingestion.operational import (
    LIVE_SOURCES,
    PROSPECTIVE_CAPTURE,
    IncompleteCapture,
    collect_hour,
    read_issue,
)
from atmosiq.ingestion.storage import write_snapshot
from atmosiq.mlops import capture_bundle, key, restore_capture
from atmosiq.publication import canonical
from atmosiq.time import HOUR, timestamp, utc_hour, utc_key

BUNDLE_LIMIT = 1024 * 1024
PILOT_DATASET = "Resources/atmosiq-pilot"
PILOT_HOST = "eu-west.cloud.hopsworks.ai"
PILOT_PROJECT = "atmosiq_pilot"
VERIFIED_CAPTURE_SLOT = datetime(2026, 12, 23, 3, tzinfo=UTC)


def capture_slot(value):
    try:
        slot = timestamp(value)
        if slot == utc_hour(slot) and utc_key(slot) == value:
            return slot
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Supply a canonical UTC hour")


def _missing(error):
    # The SDK's exists() treats all REST failures as absence. Only accept documented file errors.
    return (error.response.status_code, str(getattr(error, "error_code", ""))) in {
        (400, "110018"),
        (404, "110008"),
    }


def _dataset_metadata(client, path):
    from hopsworks_common.client.exceptions import RestAPIError

    with _store_stage("capture_lookup"):
        try:
            value = client._send_request(
                "GET", ["project", client._project_id, "dataset", path], timeout=15
            )
        except RestAPIError as error:
            if not _missing(error):
                raise
            return None
        if not isinstance(value, dict) or "attributes" not in value:
            raise ValueError("invalid dataset metadata")
        return value


def _download(client, path, metadata, *, limit=BUNDLE_LIMIT):
    with _store_stage("capture_download"):
        size = int(metadata["attributes"]["size"])
        if not 0 < size <= limit:
            raise ValueError("remote capture exceeds the bundle budget or is empty")
        # Use the pinned SDK's authenticated download endpoint with a bounded stream.
        route = ["project", client._project_id, "dataset", "download", "with_auth", path]
        data = bytearray()
        with client._send_request(
            "GET", route, query_params={"type": "DATASET"}, stream=True, timeout=15
        ) as response:
            for chunk in response.iter_content(chunk_size=64 * 1024):
                if len(data) + len(chunk) > size:
                    raise ValueError("capture stream exceeds the declared size")
                data.extend(chunk)
        if len(data) != size:
            raise ValueError("capture stream differs from the declared size")
        return bytes(data)


def _connect():
    from hopsworks_common import client

    with _store_stage("capture_connection"):
        project = hosted_project()
        if project.name != PILOT_PROJECT:
            raise ValueError("authenticated project differs from the approved pilot")
        return project.get_dataset_api(), client._get_instance()


def _bundle_evidence(data, slot, *, expected=None, limit=BUNDLE_LIMIT):
    with _store_stage("capture_integrity"):
        if not 0 < len(data) <= limit:
            raise ValueError("capture exceeds the bundle budget or is empty")
        digest = sha256(data).hexdigest()
        if expected is not None and digest != expected:
            raise StoreValidationFailure(
                "capture_integrity", ValueError(), detail="digest mismatch"
            )
        bundle = json.loads(data)
        if (
            bundle["issue"].get("capture_profile") != PROSPECTIVE_CAPTURE
            or canonical(bundle) != data
        ):
            raise ValueError("expected a canonical prospective capture")
    with _store_stage("capture_provenance"), TemporaryDirectory() as scratch:
        marker = restore_capture(Path(scratch), slot, bundle)
        issue, sources = read_issue(marker)
        feature_file = marker.parent / "attempts" / issue["attempt"] / "features.json"
        features = json.loads(feature_file.read_bytes())["features"]
        return {
            "sha256": digest,
            "bytes": len(data),
            "started_at_utc": issue["started_at_utc"],
            "issued_at_utc": issue["issued_at_utc"],
            "prepared_at_utc": issue["prepared_at_utc"],
            "availability_evidence": "acquisition",
            "sources": {
                source["source"]: {
                    "status": "complete",
                    "request_started_at_utc": source["request_started_at_utc"],
                    "received_at_utc": source["received_at_utc"],
                    "request_attempts": source["request_attempts"],
                    "response_sha256": source["response_sha256"],
                }
                for source in sources
            },
            "complete_24h_features": sum(
                count == 24
                for name, count in features.items()
                if name.endswith("_rolling_24h_count")
            ),
        }


def _receipt(work, phase, slot, **expected):
    try:
        value = json.loads((work / f"{phase}.json").read_bytes())
    except FileNotFoundError:
        raise ValueError(f"missing successful {phase} receipt") from None
    if value.get("slot") != utc_key(slot) or any(value.get(k) != v for k, v in expected.items()):
        raise ValueError(f"invalid {phase} receipt for the approved slot")
    return value


def _inspect(remote, slot, expected, result, clock, *, limit):
    _, client = _connect()
    metadata = _dataset_metadata(client, remote)
    if metadata is not None:
        data = _download(client, remote, metadata, limit=limit)
        result["readback_bytes"] = len(data)
        result.update(_bundle_evidence(data, slot, expected=expected))
        result.update(acquisition="reused", validation="verified", storage="verified_reuse")
        return
    if expected is not None:
        raise StoreValidationFailure(
            "capture_lookup", LookupError(), detail="pinned capture absent"
        )
    if utc_hour(clock()) != slot:
        result["acquisition"] = "missed"
        raise StoreValidationFailure("capture_window", ValueError(), detail="approved slot expired")
    result["storage"] = "absent"


def _collect(work, slot, result, clock, *, limit):
    with _store_stage("capture_admission"):
        _receipt(work, "inspect", slot, storage="absent")
    with _store_stage("capture_collection"), TemporaryDirectory(dir=work) as scratch:
        root = Path(scratch)
        try:
            issue = collect_hour(root, scheduled=slot, timeout=15, clock=clock, prospective=True)
        except (OSError, ValueError) as error:
            reports = list(root.glob("*/attempts/*/attempt.json"))
            if reports:
                report = json.loads(reports[0].read_bytes())
                failed = report.get("failed_source")
                result["http_status"] = report.get("http_status")
                result["sources"] = {
                    source.name: (
                        {
                            "status": report["status"],
                            "request_attempts": report.get("request_attempts"),
                        }
                        if source.name == failed
                        else {
                            "status": "complete"
                            if (reports[0].parent / f"{source.name}.json").is_file()
                            else "not_attempted"
                        }
                    )
                    for source in LIVE_SOURCES
                }
            status = "incomplete" if isinstance(error, IncompleteCapture) else "failed"
            result["acquisition"] = (
                "missed" if not reports and utc_hour(clock()) != slot else status
            )
            raise
        result["acquisition"] = "complete"
        if issue["issue_hour_utc"] != result["slot"]:
            raise ValueError("collector returned an unexpected issue hour")
        data = canonical(capture_bundle(root / key(slot, "issue.json")))
        result.update(_bundle_evidence(data, slot, limit=limit))
        with (work / "capture.json").open("xb") as file:
            file.write(data)
        result["validation"] = "verified"


def _store(work, remote, slot, result, *, limit, check_write):
    with _store_stage("capture_admission"):
        _receipt(work, "inspect", slot, storage="absent")
        collected = _receipt(work, "collect", slot, acquisition="complete", validation="verified")
        expected = collected["sha256"]
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ValueError("invalid collected capture digest")
    file = work / "capture.json"
    with _store_stage("capture_integrity"):
        with file.open("rb") as stream:
            evidence = _bundle_evidence(
                stream.read(limit + 1), slot, expected=expected, limit=limit
            )
        result.update(evidence, acquisition="complete", validation="verified")
    api, client = _connect()
    metadata = _dataset_metadata(client, remote)
    if metadata is not None:
        data = _download(client, remote, metadata, limit=limit)
        result["readback_bytes"] = len(data)
        _bundle_evidence(data, slot, expected=expected)
        result["storage"] = "verified_reuse"
        return
    parent = remote.rsplit("/", 1)[0]
    with _store_stage("capture_upload"):
        for folder in (PILOT_DATASET, parent):
            if _dataset_metadata(client, folder) is None:
                check_write()
                api.mkdir(folder)
        check_write()
        result["upload_attempted"] = True
        api.upload(
            str(file.resolve()), parent, overwrite=False, simultaneous_chunks=1, max_chunk_retries=0
        )
    with _store_stage("capture_readback"):
        _, reader = _connect()
        metadata = _dataset_metadata(reader, remote)
        if metadata is None:
            raise LookupError("uploaded capture is absent")
        data = _download(reader, remote, metadata, limit=limit)
        result["readback_bytes"] = len(data)
        _bundle_evidence(data, slot, expected=expected)
    result["storage"] = "verified_upload"


def capture(args, *, clock=lambda: datetime.now(UTC)):
    slot, first, phase, work = args.slot, args.first_slot, args.phase, args.work
    started = monotonic()
    info = {
        "slot": utc_key(slot),
        "phase": phase,
        "acquisition": "not_attempted",
        "validation": "unverified",
        "storage": "unverified",
        "upload_attempted": False,
    }
    run = os.getenv("GITHUB_RUN_ID", "")
    if run.isascii() and run.isdecimal():
        info["run_id"] = run
    scheduled = getattr(args, "scheduled_pilot", False)
    limit = capture_pilot.BUNDLE_LIMIT if scheduled else BUNDLE_LIMIT

    def check_write():
        if scheduled:
            capture_pilot.check_slot(os.environ, slot, clock())

    work.mkdir(parents=True, exist_ok=True)
    try:
        with _store_stage("capture_scope"):
            if (
                args.dataset != PILOT_DATASET
                or os.getenv("HOPSWORKS_PROJECT") != PILOT_PROJECT
                or os.getenv("HOPSWORKS_HOST") != PILOT_HOST
                or first <= VERIFIED_CAPTURE_SLOT
                or (not scheduled and slot not in (first, first + HOUR))
                or slot > utc_hour(clock())
                or (
                    args.expected_sha256 is not None
                    and (
                        phase != "inspect"
                        or not re.fullmatch(r"[0-9a-f]{64}", args.expected_sha256)
                    )
                )
            ):
                raise ValueError("approved pilot target, slot and digest required")
            if scheduled:
                check_write()
                execution_sha = os.getenv("CAPTURE_PILOT_EXECUTION_SHA")
                if (
                    first != capture_pilot.window(os.environ)[0]
                    or args.expected_sha256 is not None
                    or execution_sha != os.getenv("ATMOSIQ_CAPTURE_PILOT_RELEASE")
                ):
                    raise ValueError("scheduled collection requires the admitted pilot release")
                info["execution_sha"] = execution_sha
        remote = f"{args.dataset}/{key(slot, 'capture.json')}"
        if phase == "inspect":
            _inspect(remote, slot, args.expected_sha256, info, clock, limit=limit)
        elif phase == "collect":
            _collect(work, slot, info, clock, limit=limit)
        else:
            _store(work, remote, slot, info, limit=limit, check_write=check_write)
    except Exception as error:
        info["failure"] = exception_context(error)
        raise
    finally:
        info["elapsed_seconds"] = round(monotonic() - started, 3)
        write_snapshot(work / f"{phase}.json", info)
    return info
