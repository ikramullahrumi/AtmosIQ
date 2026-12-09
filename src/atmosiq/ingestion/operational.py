"""Capture the Lahore provider responses actually observed during each hourly run."""

import json
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

from atmosiq.analysis import timestamp
from atmosiq.ingestion.hourly import UtcWindow, utc_key
from atmosiq.ingestion.providers.historical_sources import AQI, UV, WEATHER
from atmosiq.ingestion.providers.open_meteo import (
    HourlySource,
    fetch_hourly,
    normalize_hourly,
    request_url,
)
from atmosiq.ingestion.storage import write_snapshot

HOUR = timedelta(hours=1)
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


def _utc(value: datetime) -> datetime:
    if value.utcoffset() is None:
        raise ValueError("issue time must include its timezone")
    return value.astimezone(UTC)


def utc_hour(value: datetime) -> datetime:
    return _utc(value).replace(minute=0, second=0, microsecond=0)


def _capture(
    source: HourlySource,
    directory: Path,
    started: datetime,
    timeout: float,
    clock: Callable[[], datetime],
) -> dict:
    path = directory / f"{source.name}.json"
    if path.is_file():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["provenance"]["model"] != source.model or saved["source"] != source.name:
            raise ValueError(f"unexpected source in capture {path}")
        return saved

    anchor = utc_hour(started)
    window = UtcWindow((anchor - HOUR).date(), (anchor + 25 * HOUR).date())
    payload = fetch_hourly(source, window, timeout, retries=2)
    acquired = _utc(clock())
    if acquired < started:
        raise ValueError("clock moved backwards during collection")
    batch = normalize_hourly(payload, window, source, input_mode="operational")
    run = payload.get("forecast_reference_time")
    if run is not None:
        run = timestamp(run)
        if run > acquired:
            raise ValueError(f"{source.name} returned a run initialized after acquisition")

    # The hourly endpoint can stitch runs. Its generation duration is not a publication time.
    record = {
        "source": source.name,
        "request_url": request_url(source, window),
        "provider_run_utc": run.isoformat() if run else None,
        "acquired_at_utc": acquired.isoformat(),
        "available_at_utc": acquired.isoformat(),
        "availability_evidence": "acquisition",
        "provenance": batch["provenance"],
        "units": {key: unit or "dimensionless" for key, unit in batch["units"].items()},
        "quality": batch["quality"],
        "records": batch["records"],
        "response": payload,
    }
    write_snapshot(path, record)
    return record


def collect_hour(
    root: Path,
    *,
    scheduled: datetime | None = None,
    timeout: float = 15,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> dict:
    """Reuse validated source checkpoints and publish a completed issue atomically."""
    started = _utc(clock())
    slot = utc_hour(scheduled if scheduled is not None else started)
    if scheduled is not None and scheduled != slot:
        raise ValueError("scheduled slot must be an exact UTC hour")
    if slot > utc_hour(started):
        raise ValueError("scheduled slot is in the future")

    directory = root / slot.strftime("%Y%m%dT%HZ")
    path = directory / "issue.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))

    sources = [_capture(source, directory, started, timeout, clock) for source in LIVE_SOURCES]
    issued = _utc(clock())
    if issued < max(timestamp(record["acquired_at_utc"]) for record in sources):
        raise ValueError("issue time precedes source acquisition")
    hour = utc_hour(issued)
    prior = {
        timestamp(json.loads(previous.read_text(encoding="utf-8"))["issue_hour_utc"])
        for previous in root.glob("*/issue.json")
    }
    start = max((earlier + HOUR for earlier in prior if earlier < hour), default=slot)
    missed = [
        utc_key(start + step * HOUR)
        for step in range(max(0, (hour - start) // HOUR))
        if start + step * HOUR not in prior
    ]
    # Keep the older attempt and its raw sources, but publish at most one issue per actual hour.
    if hour in prior:
        raise ValueError(f"an issue was already recorded for {utc_key(hour)}")
    issue = {
        "schema_version": 1,
        "scheduled_hour_utc": utc_key(slot),
        "issue_hour_utc": utc_key(hour),
        "issued_at_utc": issued.isoformat(),
        "missed_hours_utc": missed,
        "sources": {
            record["source"]: {
                "file": f"{record['source']}.json",
                "acquired_at_utc": record["acquired_at_utc"],
                "quality": record["quality"],
            }
            for record in sources
        },
    }
    write_snapshot(path, issue)
    return issue
