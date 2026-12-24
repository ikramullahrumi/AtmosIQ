"""Capture the Lahore provider responses actually observed during each hourly run."""

import base64
import json
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, time
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from atmosiq.domain import CITY
from atmosiq.ingestion.capture_index import INDEX, SLOT_FORMAT, indexed_marker, issue_index
from atmosiq.ingestion.hourly import UtcWindow
from atmosiq.ingestion.providers.historical_sources import AQI, UV, WEATHER
from atmosiq.ingestion.providers.open_meteo import (
    CAPTURE_RESPONSE_LIMIT,
    HourlyResponse,
    HourlySource,
    ProviderFailure,
    fetch_hourly,
    normalize_hourly,
    request_url,
)
from atmosiq.ingestion.storage import write_snapshot
from atmosiq.time import HOUR as HOUR
from atmosiq.time import as_utc, timestamp, utc_key
from atmosiq.time import utc_hour as utc_hour

LIVE_WEATHER = replace(
    WEATHER,
    name="gfs_live",
    endpoint="https://api.open-meteo.com/v1/forecast",
    model=UV.model,
    record_type="provider_forecast",
    fields={**WEATHER.fields, **UV.fields, "precipitation_probability": ("%", 0, 100)},
    parameters={**WEATHER.parameters, **UV.parameters},
    attribution=UV.attribution,
    time_basis="UTC forecast valid time. Rain and precipitation cover the preceding hour.",
    timing_limit="Stitched forecast response. Capture time is evidence for this exact version.",
)
LIVE_AQI = replace(AQI, name="cams_live")
LIVE_SOURCES = (LIVE_WEATHER, LIVE_AQI)
FORECAST_HOURS = 24
PROSPECTIVE_CAPTURE = "prospective"


class IncompleteCapture(ValueError):
    """Coverage or freshness prevents publication of an otherwise usable capture."""


def _window(anchor: datetime) -> UtcWindow:
    return UtcWindow((anchor - HOUR).date(), (anchor + FORECAST_HOURS * HOUR).date())


def _coverage(record: dict, source: HourlySource, anchor: datetime) -> None:
    hours = {row["timestamp_utc"]: row for row in record["records"]}
    for offset in range(FORECAST_HOURS + 1):
        key = utc_key(anchor + offset * HOUR)
        if key not in hours:
            raise IncompleteCapture(f"{source.name} is missing valid hour {key}")
        for field in source.fields:
            if field not in hours[key]:
                raise IncompleteCapture(f"{source.name} is missing field {field} at {key}")
            if hours[key][field] is None:
                raise IncompleteCapture(f"{source.name} has null {field} at {key}")


def _capture(
    source: HourlySource,
    directory: Path,
    started: datetime,
    timeout: float,
    clock: Callable[[], datetime],
    *,
    prospective: bool,
) -> dict:
    path = directory / f"{source.name}.json"
    anchor = utc_hour(started)
    window = _window(anchor)
    url = request_url(source, window)

    def capture_clock():
        instant = as_utc(clock())
        if instant < started or utc_hour(instant) != anchor:
            raise IncompleteCapture("provider request crossed the approved UTC hour")
        return instant

    options = {"capture_clock": capture_clock} if prospective else {}
    response = fetch_hourly(source, window, timeout, retries=2, **options)
    payload = response.payload if isinstance(response, HourlyResponse) else response
    acquired = response.received if isinstance(response, HourlyResponse) else as_utc(clock())
    evidence = {
        "source": source.name,
        "request_url": url,
        "acquired_at_utc": acquired.isoformat(),
        "response": payload,
    }
    if prospective:
        if not isinstance(response, HourlyResponse):
            raise ValueError("prospective capture requires original provider bytes")
        evidence.update(
            response_body_base64=base64.b64encode(response.body).decode("ascii"),
            response_sha256=sha256(response.body).hexdigest(),
            request_started_at_utc=response.request_started.isoformat(),
            received_at_utc=response.received.isoformat(),
            request_attempts=response.attempts,
        )
    write_snapshot(path, evidence)
    if acquired < started:
        raise ValueError("clock moved backwards during collection")
    if utc_hour(acquired) != anchor:
        raise IncompleteCapture(f"{source.name} acquisition crossed the UTC forecast hour")
    hourly = payload.get("hourly") if isinstance(payload, dict) else None
    if isinstance(hourly, dict):
        missing = source.fields.keys() - hourly.keys()
        if missing:
            fields = ", ".join(sorted(missing))
            raise IncompleteCapture(f"{source.name} missing field arrays: {fields}")
    batch = normalize_hourly(payload, window, source, input_mode="operational")
    run = payload.get("forecast_reference_time")
    if run is not None:
        run = timestamp(run)
        if run > acquired:
            raise ValueError(f"{source.name} returned a run initialized after acquisition")

    # The hourly endpoint can stitch runs. Its generation duration is not a publication time.
    record = {
        **evidence,
        "provider_run_utc": run.isoformat() if run else None,
        "available_at_utc": acquired.isoformat(),
        "availability_evidence": "acquisition",
        "provenance": batch["provenance"],
        "units": {key: unit or "dimensionless" for key, unit in batch["units"].items()},
        "quality": batch["quality"],
        "records": batch["records"],
    }
    write_snapshot(path, record)
    _coverage(record, source, anchor)
    return record


def _file_digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _verify_response(snapshot, source, window, started, acquired):
    body = base64.b64decode(snapshot["response_body_base64"], validate=True)
    requested = timestamp(snapshot["request_started_at_utc"])
    raw_run = snapshot["response"].get("forecast_reference_time")
    attempts = snapshot["request_attempts"]
    if (
        not 0 < len(body) <= CAPTURE_RESPONSE_LIMIT
        or sha256(body).hexdigest() != snapshot["response_sha256"]
        or json.loads(body) != snapshot["response"]
        or not started <= requested <= acquired == timestamp(snapshot["received_at_utc"])
        or snapshot["provider_run_utc"] != (timestamp(raw_run).isoformat() if raw_run else None)
        or type(attempts) is not int
        or not 1 <= attempts <= 3
    ):
        raise ValueError("invalid provider response evidence")
    normalized = normalize_hourly(snapshot["response"], window, source, input_mode="operational")
    units = {name: unit or "dimensionless" for name, unit in normalized["units"].items()}
    if snapshot["units"] != units or any(
        snapshot[field] != normalized[field] for field in ("records", "quality", "provenance")
    ):
        raise ValueError("provider response and canonical source records differ")


def read_issue(path: Path, *, include_legacy: bool = False) -> tuple[dict, list[dict]] | None:
    """Validate a published issue and its captures, with opt-in pilot replay."""
    try:
        return _read_issue(path, include_legacy)
    except (KeyError, TypeError) as error:
        raise ValueError(f"invalid published issue at {path}") from error


def _read_issue(path: Path, include_legacy: bool) -> tuple[dict, list[dict]] | None:
    issue = json.loads(path.read_text(encoding="utf-8"))
    legacy = issue["schema_version"] == 1
    if legacy and not include_legacy:
        return None
    if not legacy and (issue["schema_version"] != 2 or issue["status"] != "complete"):
        raise ValueError(f"unknown published issue format at {path}")
    issued = timestamp(issue["issued_at_utc"])
    hour = utc_hour(issued)
    slot = timestamp(issue["scheduled_hour_utc"])
    if timestamp(issue["issue_hour_utc"]) != hour or slot != utc_hour(slot) or slot > hour:
        raise ValueError("published issue has inconsistent slot or cutoff")
    if set(issue["sources"]) != {source.name for source in LIVE_SOURCES}:
        raise ValueError("published issue does not identify both live sources")
    prospective = issue.get("capture_profile") == PROSPECTIVE_CAPTURE
    if prospective and (
        legacy or slot != hour or not issued <= timestamp(issue["prepared_at_utc"]) < hour + HOUR
    ):
        raise ValueError("prospective issue was not prepared inside its approved UTC hour")

    directory = path.parent
    if not legacy:
        attempt = issue["attempt"]
        started = timestamp(issue["started_at_utc"])
        if (
            len(attempt) != 32
            or any(char not in "0123456789abcdef" for char in attempt)
            or not hour <= started <= issued
        ):
            raise ValueError("invalid published attempt identity")
        directory = directory / "attempts" / attempt
        feature_path = directory / "features.json"
        if _file_digest(feature_path) != issue["features_sha256"]:
            raise ValueError("published feature snapshot differs from its issue manifest")

    records = []
    for source in LIVE_SOURCES:
        info = issue["sources"][source.name]
        if info["file"] != f"{source.name}.json":
            raise ValueError("invalid source checkpoint identity")
        source_path = directory / info["file"]
        content = source_path.read_bytes()
        if not legacy and sha256(content).hexdigest() != info["sha256"]:
            raise ValueError(f"{source.name} snapshot differs from its issue manifest")
        snapshot = json.loads(content)
        provenance = snapshot["provenance"]
        if (
            snapshot["source"] != source.name
            or provenance["model"] != source.model
            or provenance["endpoint"] != source.endpoint
            or provenance["record_type"] != source.record_type
            or snapshot["availability_evidence"] != "acquisition"
        ):
            raise ValueError("source checkpoint does not match its issue manifest")
        acquired = timestamp(snapshot["acquired_at_utc"])
        available = timestamp(snapshot["available_at_utc"])
        run = snapshot["provider_run_utc"]
        if (
            acquired != timestamp(info["acquired_at_utc"])
            or not acquired == available <= issued
            or (run is not None and timestamp(run) > acquired)
        ):
            raise ValueError("source timing differs from its completed issue")
        if not legacy:
            if acquired < started or snapshot["request_url"] != request_url(source, _window(hour)):
                raise ValueError("source belongs to an incompatible attempt")
            _coverage(snapshot, source, hour)
        if prospective:
            _verify_response(snapshot, source, _window(hour), started, acquired)
        records.append(snapshot)
    return issue, records


def collect_hour(
    root: Path,
    *,
    scheduled: datetime | None = None,
    timeout: float = 15,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    prospective: bool = False,
) -> dict:
    """Collect one same-hour attempt, then expose its validated features and sources."""
    from atmosiq.features import FEATURE_LOOKBACK, capture_records, feature_row

    started = as_utc(clock())
    slot = utc_hour(scheduled if scheduled is not None else started)
    if scheduled is not None and scheduled != slot:
        raise ValueError("scheduled slot must be an exact UTC hour")
    if slot > utc_hour(started):
        raise ValueError("scheduled slot is in the future")
    if prospective and slot != utc_hour(started):
        raise IncompleteCapture("approved prospective slot has expired")

    directory = root / slot.strftime(SLOT_FORMAT)
    path = directory / "issue.json"
    if path.is_file():
        saved = read_issue(path)
        if saved is None:
            raise ValueError(f"legacy pilot issue already exists for {utc_key(slot)}")
        if prospective and saved[0].get("capture_profile") != PROSPECTIVE_CAPTURE:
            raise ValueError("existing capture lacks prospective response evidence")
        return saved[0]

    hour = utc_hour(started)
    attempt = directory / "attempts" / uuid4().hex
    report = attempt / "attempt.json"
    metadata = {
        "attempt": attempt.name,
        "scheduled_hour_utc": utc_key(slot),
        "issue_hour_utc": utc_key(hour),
        "started_at_utc": started.isoformat(),
    }
    write_snapshot(report, {**metadata, "status": "started"})
    failed_source = None
    try:
        sources = []
        for source in LIVE_SOURCES:
            failed_source = source.name
            sources.append(
                _capture(source, attempt, started, timeout, clock, prospective=prospective)
            )
        failed_source = None
        issued = as_utc(clock())
        if issued < max(timestamp(record["acquired_at_utc"]) for record in sources):
            raise ValueError("issue cutoff precedes source acquisition")
        if utc_hour(issued) != hour:
            raise IncompleteCapture("issue cutoff crossed the UTC forecast hour")
        index = issue_index(root)
        issue_key = utc_key(hour)
        if indexed_marker(root, index, issue_key) is not None:
            raise ValueError(f"an issue was already recorded for {issue_key}")
        last = next(
            (timestamp(key) for key in sorted(index, reverse=True)
             if key < issue_key and indexed_marker(root, index, key) is not None),
            None,
        )
        earliest_valid = hour - FEATURE_LOOKBACK * HOUR
        earliest_anchor = datetime.combine(earliest_valid.date(), time.min, UTC)
        earliest_anchor -= FORECAST_HOURS * HOUR
        records = []
        for offset in range((hour - earliest_anchor) // HOUR):
            key = utc_key(earliest_anchor + offset * HOUR)
            previous = indexed_marker(root, index, key)
            if previous is None:
                continue
            saved = read_issue(previous)
            if saved is None:
                continue
            old_issue, old_sources = saved
            old_cutoff = timestamp(old_issue["issued_at_utc"])
            old_attempt = previous.parent / "attempts" / old_issue["attempt"]
            for source in old_sources:
                source_path = old_attempt / f"{source['source']}.json"
                records.extend(capture_records(source, old_cutoff, source_path))
        start = last + HOUR if last is not None else slot
        missed = [utc_key(start + step * HOUR) for step in range(max(0, (hour - start) // HOUR))]
        for record in sources:
            records.extend(capture_records(record, issued, attempt / f"{record['source']}.json"))
        features = feature_row(records, hour, issued)
        if (
            features["location_id"] != CITY
            or features["issue_hour_utc"] != utc_key(hour)
            or timestamp(features["issued_at_utc"]) != issued
            or features["track"] != "verified"
            or not features["features"]
        ):
            raise ValueError("generated features do not match the verified issue")
        feature_path = attempt / "features.json"
        write_snapshot(feature_path, features)
        prepared = as_utc(clock())
        if prepared < issued:
            raise ValueError("clock moved backwards during feature preparation")
        if utc_hour(prepared) != hour:
            raise IncompleteCapture("feature preparation crossed the UTC forecast hour")
        entries = {}
        for record in sources:
            name = f"{record['source']}.json"
            entries[record["source"]] = {
                "file": name,
                "sha256": _file_digest(attempt / name),
                "acquired_at_utc": record["acquired_at_utc"],
                "quality": record["quality"],
            }
        issue = {
            **metadata,
            "schema_version": 2,
            "status": "complete",
            "issued_at_utc": issued.isoformat(),
            "missed_hours_utc": missed,
            "features_sha256": _file_digest(feature_path),
            "sources": entries,
        }
        if prospective:
            issue.update(capture_profile=PROSPECTIVE_CAPTURE, prepared_at_utc=prepared.isoformat())
        write_snapshot(root / INDEX, {**index, issue_key: directory.name})
        write_snapshot(path, issue)
    except Exception as error:
        status = "degraded" if isinstance(error, IncompleteCapture) else "failed"
        failure = {
            **metadata,
            "status": status,
            "error": type(error).__name__ if prospective else str(error),
        }
        if prospective:
            failure["failed_source"] = failed_source
            if isinstance(error, ProviderFailure):
                failure.update(request_attempts=error.attempts, http_status=error.status)
        write_snapshot(report, failure)
        raise
    return issue
