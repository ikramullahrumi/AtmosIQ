"""Bind a historical snapshot to the exact checkpoints used to build it."""

import json
from datetime import datetime
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from atmosiq.analysis import timestamp
from atmosiq.ingestion.storage import write_snapshot

PROVENANCE_VERSION = 1


def checksum(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def manifest_path(output: Path) -> Path:
    return output.with_suffix(".manifest.json")


def _acquisition(dataset: dict, digest: str, checkpoints: list[dict]) -> dict:
    expected = {}
    for name, batches in dataset["source_provenance"].items():
        for batch in batches:
            start, end = batch["start_date"], batch["end_date_inclusive"]
            path = f"{name}/{start}_{end}.json"
            expected[path] = {
                field: batch[field] for field in ("provider", "model", "endpoint", "record_type")
            }

    if not expected or sorted(expected) != sorted(entry["path"] for entry in checkpoints):
        raise ValueError("archive provenance does not cover the dataset checkpoint set")
    snapshots = []
    received = []
    for item in sorted(checkpoints, key=lambda entry: entry["path"]):
        path, fingerprint = item["path"], item["sha256"]
        request = item["request_url"]
        source = expected[path]
        if (
            len(fingerprint) != 64
            or any(char not in "0123456789abcdef" for char in fingerprint)
            or request.partition("?")[0] != source["endpoint"]
        ):
            raise ValueError(f"invalid archive checkpoint identity for {path}")
        receipt = item["retrieved_at_utc"]
        instant = timestamp(receipt) if receipt is not None else None
        if instant is not None:
            received.append(instant)
        snapshots.append(
            {
                "path": path,
                "sha256": fingerprint,
                "request_url": request,
                "retrieved_at_utc": instant.isoformat() if instant else None,
                "source": source,
            }
        )

    completed = max(received) if len(received) == len(snapshots) else None
    expected_hours = dataset["coverage"]["expected_hours"]
    covered_hours = dataset["coverage"]["alignment"]["hours_with_all_variables"]
    binding = {
        "version": PROVENANCE_VERSION,
        "dataset_sha256": digest,
        "window_utc": dataset["window_utc"],
        "status": "complete" if covered_hours == expected_hours else "partial",
        "completed_at_utc": completed.isoformat() if completed else None,
        "timing_evidence": "checkpoint_receipts" if completed else "unknown_checkpoint_receipts",
        "checkpoints": snapshots,
    }
    canonical = json.dumps(binding, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {**binding, "id": sha256(canonical).hexdigest()}


def publish_archive(
    output: Path, manifest: Path, dataset: dict, checkpoints: list[dict]
) -> tuple[dict, bool]:
    """Publish immutable evidence files and reuse an exact existing generation."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        staged = Path(folder) / "archive.json"
        write_snapshot(staged, dataset)
        digest = checksum(staged)
        acquisition = _acquisition(dataset, digest, checkpoints)
        metadata = {"dataset_sha256": digest, "acquisition": acquisition}
        existed = manifest.is_file()
        if existed:
            prior = json.loads(manifest.read_text(encoding="utf-8-sig"))
            if prior != metadata:
                raise ValueError("existing archive manifest differs; use a new output and manifest")
        try:
            output.hardlink_to(staged)
        except FileExistsError:
            if checksum(output) != digest:
                raise ValueError("existing archive dataset differs; use a new output") from None
        if not existed:
            try:
                write_snapshot(manifest, metadata, overwrite=False)
            except FileExistsError:
                if json.loads(manifest.read_text(encoding="utf-8-sig")) != metadata:
                    raise ValueError("archive manifest differs; use a new output") from None
        return acquisition, existed


def archive_cutoff(metadata: dict, dataset: dict, digest: str) -> datetime | None:
    """Return an evidenced archive receipt bound without inferring publication time."""
    try:
        if metadata.get("dataset_sha256") != digest:
            raise ValueError("historical snapshot differs from its acquisition manifest")
        if "acquisition" in metadata:
            acquisition = metadata["acquisition"]
            if acquisition["version"] != PROVENANCE_VERSION:
                raise ValueError("unsupported archive provenance version")
            expected = _acquisition(dataset, digest, acquisition["checkpoints"])
            if acquisition != expected:
                raise ValueError("archive provenance binding differs from its evidence")
            finished = expected["completed_at_utc"]
            return timestamp(finished) if finished is not None else None

        # An original legacy report can attest to one successful request-bearing run.
        if metadata.get("legacy_acquisition_evidence") == "unbound":
            return None
        runs = metadata["acquisition_runs"]
        completed = [run for run in runs if run["status"] == "complete"]
        if any(type(run.get("requests")) is not int or run["requests"] < 0 for run in completed):
            return None
        original = [run for run in completed if run["requests"] > 0]
        if len(original) != 1:
            return None
        run = original[0]
        finished = timestamp(run["finished_at_utc"])
        started = run.get("started_at_utc")
        if started is not None and timestamp(started) > finished:
            raise ValueError("legacy archive completion precedes its start")
        return finished
    except (AttributeError, KeyError, TypeError) as error:
        raise ValueError("invalid archive provenance metadata") from error
