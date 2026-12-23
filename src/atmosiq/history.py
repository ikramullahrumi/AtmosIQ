"""Full-period summaries and the reproducibility manifest for a backfill."""

import json
from calendar import monthrange
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import replace
from datetime import UTC, date, datetime
from hashlib import sha256
from itertools import groupby
from pathlib import Path

from atmosiq.analysis import profile
from atmosiq.domain import FIELDS
from atmosiq.ingestion.archive import archive_cutoff, checksum, manifest_path
from atmosiq.ingestion.backfill import chunk_windows
from atmosiq.ingestion.hourly import UtcWindow
from atmosiq.ingestion.providers.historical_sources import AQI, HISTORICAL_SOURCES
from atmosiq.ingestion.providers.open_meteo import normalize_hourly, request_url
from atmosiq.time import HOUR, LOCAL_TIME, timestamp, utc_key

AQI_COMPONENTS = (
    "us_aqi_pm2_5",
    "us_aqi_pm10",
    "us_aqi_nitrogen_dioxide",
    "us_aqi_ozone",
    "us_aqi_sulphur_dioxide",
    "us_aqi_carbon_monoxide",
)


def _window(dataset: dict) -> UtcWindow:
    span = dataset["window_utc"]
    return UtcWindow(
        date.fromisoformat(span["start_date"]), date.fromisoformat(span["end_date_inclusive"])
    )


def _runs(hours: Iterable[datetime]) -> Iterator[list[datetime]]:
    for _, items in groupby(enumerate(hours), lambda item: item[1] - item[0] * HOUR):
        yield [hour for _, hour in items]


def _longest_gap(hours: Iterable[datetime]) -> dict:
    gap = max(_runs(hours), key=len, default=[])
    return {
        "hours": len(gap),
        "start_utc": utc_key(gap[0]) if gap else None,
        "end_utc": utc_key(gap[-1]) if gap else None,
    }


def _period_key(day: date) -> tuple[str, str]:
    month = day.month
    if month in (12, 1, 2):
        season = "winter"
    elif month <= 6:
        season = "pre-monsoon"
    elif month <= 9:
        season = "monsoon"
    else:
        season = "post-monsoon"
    return f"{day:%Y-%m}", f"{day.year + (month == 12)} {season}"


def _summarize_period(dataset: dict, hours: list[datetime], rows: dict) -> dict:
    span = {
        "start_date": hours[0].date().isoformat(),
        "end_date_inclusive": hours[-1].date().isoformat(),
    }
    subset = profile(
        {
            "records": [rows[hour] for hour in hours if hour in rows],
            "window_utc": span,
            "units": dataset["units"],
            "coverage": {},
            "source_provenance": {},
        },
        hours=hours,
    )
    first, last = hours[0].astimezone(LOCAL_TIME), hours[-1].astimezone(LOCAL_TIME)
    same_month = (first.year, first.month) == (last.year, last.month)
    complete = (
        same_month
        and first.day == 1
        and first.hour == 0
        and last.day == monthrange(last.year, last.month)[1]
        and last.hour == 23
    )
    summary = {
        key: subset[key]
        for key in ("window", "expected_hours", "complete_hours", "fields", "rain_events", "wind")
    }
    summary.update(
        local_start=first.strftime("%Y-%m-%d %H:%M"),
        local_end=last.strftime("%Y-%m-%d %H:%M"),
        complete_calendar_month=complete,
    )
    return summary


def assess_period(dataset: dict) -> dict:
    """Summarize coverage, Lahore calendar periods, and contiguous AQI exceedances."""
    rows = {timestamp(row["timestamp_utc"]): row for row in dataset["records"]}
    if len(rows) != len(dataset["records"]):
        raise ValueError("duplicate integrated hour in historical dataset")
    expected = list(_window(dataset).hours())
    if rows.keys() - set(expected):
        raise ValueError("historical dataset contains timestamps outside its hourly index")
    month_hours = defaultdict(list)
    season_hours = defaultdict(list)
    for hour in expected:
        # The acquisition window uses UTC. Calendar EDA uses Lahore's UTC+05:00 civil time.
        month, season = _period_key(hour.astimezone(LOCAL_TIME).date())
        month_hours[month].append(hour)
        season_hours[season].append(hour)

    # Local months meet mid-way through a UTC date. Use exact UTC keys for the grouping,
    # and summarize each period on a contiguous hourly axis with the existing profiler.
    months = {
        label: _summarize_period(dataset, hours, rows) for label, hours in month_hours.items()
    }
    seasons = {
        label: _summarize_period(dataset, hours, rows) for label, hours in season_hours.items()
    }
    year_over_year = {}
    for month, current in months.items():
        previous_key = f"{int(month[:4]) - 1}{month[4:]}"
        previous = months.get(previous_key)
        if previous is None:
            continue
        if not current["complete_calendar_month"] or not previous["complete_calendar_month"]:
            continue
        changes = {}
        for field in FIELDS:
            now = current["fields"][field].get("median")
            then = previous["fields"][field].get("median")
            if now is not None and then is not None:
                changes[field] = now - then
        year_over_year[month] = {
            "compared_to": previous_key,
            "median_change": changes,
            "rain_event_rate_change_pp": _rain_rate_change(current, previous),
        }

    departures = []
    high = (hour for hour in expected if (rows.get(hour, {}).get("us_aqi") or 0) > 500)
    for run in _runs(high):
        peak = max(run, key=lambda hour: rows[hour]["us_aqi"])
        departures.append(
            {
                "start_utc": utc_key(run[0]),
                "end_utc": utc_key(run[-1]),
                "hours": len(run),
                "peak": rows[peak]["us_aqi"],
                "peak_time_utc": utc_key(peak),
            }
        )

    return {
        "calendar_basis": "Asia/Karachi (UTC+05:00 for the studied dates)",
        "months": months,
        "seasons": seasons,
        "year_over_year": year_over_year,
        "longest_source_gaps": {
            source: _longest_gap(sorted(map(timestamp, coverage["missing_hours_utc"])))
            for source, coverage in dataset["coverage"]["sources"].items()
        },
        "longest_field_gaps": {
            field: _longest_gap(hour for hour in expected if rows.get(hour, {}).get(field) is None)
            for field in FIELDS
        },
        "aqi_above_500": {"hours": sum(run["hours"] for run in departures), "episodes": departures},
    }


def _rain_rate_change(current: dict, previous: dict) -> float | None:
    rates = [
        period["rain_events"]["thresholds_mm"][">=0.1"]["percent"] for period in (current, previous)
    ]
    return rates[0] - rates[1] if None not in rates else None


def check_aqi_components(dataset: dict, response: dict) -> list[dict]:
    """Compare raw extremes on the same provider grid to the returned component indices."""
    times = response["hourly"]["time"]
    span = UtcWindow(date.fromisoformat(times[0][:10]), date.fromisoformat(times[-1][:10]))
    source = replace(
        AQI, fields={**AQI.fields, **dict.fromkeys(AQI_COMPONENTS, ("USAQI", 0, None))}
    )
    batch = normalize_hourly(response, span, source, input_mode="aqi_investigation")
    returned = {row["timestamp_utc"]: row for row in batch["records"]}
    grid = (batch["provenance"]["grid_latitude"], batch["provenance"]["grid_longitude"])
    checks = []
    for row in dataset["records"]:
        hour, value = row["timestamp_utc"], row["us_aqi"]
        if value is None or value <= 500 or hour not in returned:
            continue
        historical = next(
            item
            for item in dataset["source_provenance"][AQI.name]
            if item["start_date"] <= hour[:10] <= item["end_date_inclusive"]
        )
        same_grid = grid == (historical["grid_latitude"], historical["grid_longitude"])
        current = returned[hour]
        components = {field: current[field] for field in AQI_COMPONENTS}
        peak = max((value for value in components.values() if value is not None), default=None)
        checks.append(
            {
                "timestamp_utc": hour,
                "dataset_aqi": value,
                "refetched_aqi": current["us_aqi"],
                "components": components,
                "grid_matches": same_grid,
                "highest_components": [
                    name for name, score in components.items() if peak is not None and score == peak
                ],
                "verified_component_maximum": same_grid
                and None not in components.values()
                and value == current["us_aqi"] == peak,
            }
        )
    return checks


def _read_requests(path: Path, span: UtcWindow) -> list[dict]:
    runs = []
    run = None
    expected = [span.start_date.isoformat(), span.end_date.isoformat()]
    for line in path.read_text(encoding="utf-8").splitlines():
        clock, event, *values = line.split("\t")
        instant = datetime.fromtimestamp(float(clock), UTC).isoformat()
        if event == "start":
            run = {"started_at_utc": instant, "status": "unfinished", "requests": 0}
            if values == expected:
                runs.append(run)
            else:
                run = None
        elif run is not None and event == "request":
            run["requests"] += 1
        elif run is not None and event in ("complete", "interrupted"):
            run.update(status=event, finished_at_utc=instant)
            if values:
                run.update(evidence=json.loads(values[0]))
            elapsed = timestamp(instant) - timestamp(run["started_at_utc"])
            run["elapsed_seconds"] = elapsed.total_seconds()
            run = None
    return runs


def manifest(dataset_path: Path, dataset: dict, checkpoints: Path, requests: Path) -> dict:
    window = _window(dataset)
    digest = checksum(dataset_path)
    provenance_path = manifest_path(dataset_path)
    acquisition = {}
    expected_hashes = {}
    if provenance_path.is_file():
        provenance = json.loads(provenance_path.read_text(encoding="utf-8-sig"))
        archive_cutoff(provenance, dataset, digest)
        acquisition = {"acquisition": provenance["acquisition"]}
        expected_hashes = {
            item["path"]: item["sha256"] for item in acquisition["acquisition"]["checkpoints"]
        }
    else:
        acquisition = {"legacy_acquisition_evidence": "unbound"}
    sources = {}
    for source in HISTORICAL_SOURCES:
        retrievals = []
        bytes_used = 0
        count = 0
        for chunk in chunk_windows(window):
            path = checkpoints / source.name / f"{chunk.start_date}_{chunk.end_date}.json"
            content = path.read_bytes()
            cached = json.loads(content)
            if cached.get("request_url") != request_url(source, chunk):
                raise ValueError(f"checkpoint does not match expected source request: {path}")
            relative = path.relative_to(checkpoints).as_posix()
            if expected_hashes and sha256(content).hexdigest() != expected_hashes.get(relative):
                raise ValueError(f"checkpoint differs from the archive manifest: {path}")
            retrieved = cached.get("retrieved_at_utc")
            if retrieved is not None:
                retrievals.append(timestamp(retrieved))
            count += 1
            bytes_used += path.stat().st_size
        sources[source.name] = {
            "provider": "Open-Meteo",
            "model": source.model,
            "endpoint": source.endpoint,
            "type": source.record_type,
            "attribution": source.attribution,
            "time_basis": source.time_basis,
            "license": "CC BY 4.0",
            "units": {field: dataset["units"][field] for field in source.fields},
            "returned_grids": sorted(
                {
                    (item["grid_latitude"], item["grid_longitude"])
                    for item in dataset["source_provenance"][source.name]
                }
            ),
            "checkpoint_count": count,
            "checkpoint_bytes": bytes_used,
            "checkpoints_without_retrieval_time": count - len(retrievals),
            "earliest_retrieval_utc": min(retrievals).isoformat() if retrievals else None,
            "latest_retrieval_utc": max(retrievals).isoformat() if retrievals else None,
            "availability_limitation": source.timing_limit,
        }
    runs = _read_requests(requests, window)
    return {
        "schema_version": dataset["schema_version"],
        "window_utc": dataset["window_utc"],
        "location": dataset["location"],
        "units": dataset["units"],
        "field_sources": dataset["field_sources"],
        "rain_event_definition": dataset["rain_event_definition"],
        "expected_hours": dataset["coverage"]["expected_hours"],
        "dataset_rows": len(dataset["records"]),
        "dataset_bytes": dataset_path.stat().st_size,
        "dataset_sha256": digest,
        **acquisition,
        "checkpoint_bytes": sum(source["checkpoint_bytes"] for source in sources.values()),
        "sources": sources,
        "acquisition_runs": runs,
        "request_attempts": sum(run["requests"] for run in runs),
        "elapsed_seconds": round(sum(run.get("elapsed_seconds", 0) for run in runs), 3),
        "timing_note": "Elapsed time sums logged runs with a known end. Retrieval times "
        "describe this acquisition and do not establish historical publication times.",
        "intended_use": dataset["intended_use"],
    }
