"""Checkpoint and align Lahore historical weather, UV, and AQI."""

import json
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, date, datetime
from hashlib import sha256
from pathlib import Path

from atmosiq.domain import FIELDS, RAIN_OCCURRENCE
from atmosiq.domain import RAIN_EVENT_MM as RAIN_EVENT_MM
from atmosiq.ingestion.hourly import UtcWindow
from atmosiq.ingestion.providers.historical_sources import HISTORICAL_SOURCES, WEATHER
from atmosiq.ingestion.providers.open_meteo import (
    HourlySource,
    fetch_hourly,
    normalize_hourly,
    request_url,
)
from atmosiq.ingestion.storage import write_snapshot
from atmosiq.time import utc_key

CHUNK_DAYS = 7


def chunk_windows(window: UtcWindow) -> Iterator[UtcWindow]:
    last = window.end_date.toordinal()
    for start in range(window.start_date.toordinal(), last + 1, CHUNK_DAYS):
        end = min(start + CHUNK_DAYS - 1, last)
        yield UtcWindow(date.fromordinal(start), date.fromordinal(end))


def _load_chunk(
    source: HourlySource, window: UtcWindow, checkpoints: Path, timeout: float, cache_only: bool
) -> tuple[dict, dict, bool]:
    path = checkpoints / source.name / f"{window.start_date}_{window.end_date}.json"
    url = request_url(source, window)
    downloaded = False
    try:
        content = path.read_bytes()
    except FileNotFoundError:
        if cache_only:
            raise ValueError(f"missing checkpoint {path}") from None
        payload = fetch_hourly(source, window, timeout, retries=2)
        retrieved_at = datetime.now(UTC).isoformat()
        normalize_hourly(payload, window, source, input_mode="historical_backfill")
        try:
            write_snapshot(
                path,
                {"request_url": url, "retrieved_at_utc": retrieved_at, "payload": payload},
                overwrite=False,
            )
            downloaded = True
        except FileExistsError:
            # A simultaneous acquisition already preserved the response for this request.
            pass
        content = path.read_bytes()
    try:
        cached = json.loads(content)
    except ValueError as error:
        raise ValueError(f"cannot read checkpoint {path}: {error}") from error

    if not isinstance(cached, dict) or cached.get("request_url") != url or "payload" not in cached:
        raise ValueError(f"checkpoint {path} does not match this request")
    batch = normalize_hourly(cached["payload"], window, source, input_mode="historical_backfill")
    evidence = {
        "path": path.relative_to(checkpoints).as_posix(),
        "sha256": sha256(content).hexdigest(),
        "request_url": url,
        "retrieved_at_utc": cached.get("retrieved_at_utc"),
    }
    return batch, evidence, downloaded


def collect_history(
    window: UtcWindow,
    checkpoints: Path,
    *,
    timeout: float,
    cache_only: bool = False,
    capture_log: list[tuple[dict, bool]] | None = None,
) -> dict:
    hours = [utc_key(hour) for hour in window.hours()]
    units = {
        field: unit or "dimensionless"
        for source in HISTORICAL_SOURCES
        for field, (unit, _, _) in source.fields.items()
    }
    field_sources = {field: source.name for source in HISTORICAL_SOURCES for field in source.fields}
    units[RAIN_OCCURRENCE] = FIELDS[RAIN_OCCURRENCE][0]
    field_sources[RAIN_OCCURRENCE] = WEATHER.name
    rows = {hour: dict.fromkeys(units) for hour in hours}
    aligned_counts: Counter[str] = Counter()
    source_report = {}
    sources_by_window = {}
    location = None

    for source in HISTORICAL_SOURCES:
        received_hours = set()
        received_rows = duplicates = 0
        source_windows = []
        for chunk in chunk_windows(window):
            try:
                batch, evidence, downloaded = _load_chunk(
                    source, chunk, checkpoints, timeout, cache_only
                )
            except (OSError, ValueError) as error:
                raise ValueError(
                    f"{source.name} {chunk.start_date} through {chunk.end_date}: {error}"
                ) from error
            if capture_log is not None:
                capture_log.append((evidence, downloaded))
            location = batch["location"]
            for record in batch["records"]:
                hour = record["timestamp_utc"]
                received_hours.add(hour)
                aligned_counts[hour] += 1
                rows[hour].update({field: record[field] for field in source.fields})
            quality = batch["quality"]
            received_rows += quality["received_rows"]
            duplicates += quality["duplicate_rows"]
            source_windows.append(
                {
                    **batch["window_utc"],
                    **batch["provenance"],
                    "issue_time_utc": None,
                }
            )
        sources_by_window[source.name] = source_windows
        source_report[source.name] = {
            "expected_hours": len(hours),
            "received_rows": received_rows,
            "retrieved_hours": len(received_hours),
            "duplicate_rows": duplicates,
            "earliest_timestamp_utc": min(received_hours, default=None),
            "latest_timestamp_utc": max(received_hours, default=None),
            "missing_hours_utc": [hour for hour in hours if hour not in received_hours],
            "limitation": source.timing_limit,
        }

    for row in rows.values():
        if row["rain"] is not None:
            row[RAIN_OCCURRENCE] = int(row["rain"] >= RAIN_EVENT_MM)

    variable_report = {}
    for field, source_name in field_sources.items():
        usable = [hour for hour in hours if rows[hour][field] is not None]
        retrieved = source_report[source_name]["retrieved_hours"]
        variable_report[field] = {
            "expected_hours": len(hours),
            "retrieved_hours": retrieved,
            "non_null_hours": len(usable),
            "null_values_in_retrieved_hours": retrieved - len(usable),
            "coverage_percent": round(len(usable) * 100 / len(hours), 2),
            "earliest_non_null_utc": usable[0] if usable else None,
            "latest_non_null_utc": usable[-1] if usable else None,
        }

    counts_by_hour = Counter(aligned_counts[hour] for hour in hours)
    return {
        "schema_version": 1,
        "location": location,
        "window_utc": {
            "start_date": window.start_date.isoformat(),
            "end_date_inclusive": window.end_date.isoformat(),
        },
        "units": units,
        "field_sources": field_sources,
        "source_provenance": sources_by_window,
        "rain_event_definition": {
            "input": "rain",
            "minimum_mm_in_preceding_hour": RAIN_EVENT_MM,
            "missing_input_result": None,
        },
        "intended_use": "Historical dataset for exploratory analysis. Verify issue-time "
        "availability and target suitability before training.",
        "coverage": {
            "expected_hours": len(hours),
            "sources": source_report,
            "variables": variable_report,
            "alignment": {
                "hours_by_source_count": {
                    str(count): counts_by_hour[count]
                    for count in range(len(HISTORICAL_SOURCES) + 1)
                },
                "hours_with_all_variables": sum(
                    all(value is not None for value in row.values()) for row in rows.values()
                ),
            },
        },
        "records": [{"timestamp_utc": hour, **row} for hour, row in rows.items()],
    }
