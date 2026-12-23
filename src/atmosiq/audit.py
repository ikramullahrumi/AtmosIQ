"""Generate the Lahore seasonal and full-period historical reports from saved evidence."""

import argparse
import json
from datetime import date
from importlib.util import find_spec
from math import ceil
from pathlib import Path

from atmosiq.analysis import compare_pm25, profile
from atmosiq.domain import FIELDS
from atmosiq.eda_report import publish_report
from atmosiq.history import assess_period, check_aqi_components, manifest
from atmosiq.ingestion.backfill import CHUNK_DAYS
from atmosiq.ingestion.hourly import UtcWindow
from atmosiq.ingestion.providers.historical_sources import HISTORICAL_SOURCES
from atmosiq.time import available_at_issue, timestamp


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _estimate(samples: dict, acquisition: dict) -> dict:
    start, end = date(2024, 12, 1), date(2026, 11, 30)
    days = (end - start).days + 1
    hours = days * 24
    requests = ceil(days / CHUNK_DAYS) * len(HISTORICAL_SOURCES)
    sampled_hours = sum(samples[name]["expected_hours"] for name in acquisition["samples"])
    scale = hours / sampled_hours
    return {
        "start": str(start),
        "end": str(end),
        "hours": hours,
        "planned_requests": requests,
        "estimated_checkpoint_bytes": round(acquisition["cache_bytes"] * scale),
        "estimated_snapshot_bytes": round(acquisition["snapshot_bytes"] * scale),
        "estimated_seconds": round(
            acquisition["elapsed_seconds"] * requests / acquisition["requests"]
        ),
        "basis": acquisition,
    }


def _eligibility(samples: dict) -> dict:
    provenance = [
        source
        for sample in samples.values()
        for windows in sample["source_provenance"].values()
        for source in windows
    ]
    known = sum(source["availability_time_utc"] is not None for source in provenance)
    available_windows = sum(
        available_at_issue(
            timestamp(f"{source['start_date']}T00:00:00Z"),
            timestamp(source["availability_time_utc"]) if source["availability_time_utc"] else None,
            run=timestamp(source["issue_time_utc"]) if source["issue_time_utc"] else None,
            forecast=source["record_type"] == "archived_forecast",
        )
        for source in provenance
    )
    target_decisions = {
        "uv_index": "Open. Archived GFS forecast proxy needs independent validation.",
        "us_aqi": "Open. CAMS-modeled target only if its accuracy and intended use are accepted.",
        "rain_event": "Candidate. Derived from liquid rain with a provisional threshold.",
    }
    return {
        "source_windows": len(provenance),
        "with_availability_timestamp": known,
        "available_by_first_hour": available_windows,
        "fields": {
            field: {
                "issue_time_input": "Unverified. Require availability by the issue cutoff.",
                "target": target_decisions.get(
                    field, "Candidate ERA5 reanalysis proxy for evaluation."
                ),
            }
            for field in FIELDS
        },
    }


def build_report(args) -> dict:
    samples = {}
    for item in args.sample or []:
        label, separator, path = item.partition("=")
        if not separator or not label or not path or label in samples:
            raise ValueError("each --sample must have a unique LABEL=PATH")
        samples[label] = profile(_read(Path(path)))
    report = {"samples": samples}
    if args.history:
        if not args.checkpoints or not args.request_log:
            raise ValueError("--history requires --checkpoints and --request-log")
        dataset = _read(args.history)
        samples["full period"] = profile(dataset)
        report["history"] = assess_period(dataset)
        if args.aqi_components:
            report["history"]["aqi_above_500"]["component_checks"] = check_aqi_components(
                dataset, _read(args.aqi_components)
            )
        report["manifest"] = manifest(args.history, dataset, args.checkpoints, args.request_log)
    report["eligibility"] = _eligibility(samples)
    if args.history:
        for field, decision in report["eligibility"]["fields"].items():
            decision["historical_source"] = dataset["field_sources"][field]
            decision["input_status"] = "unresolved" if field == "uv_index" else "retrospective_only"
    if args.evidence:
        report["evidence"] = _read(args.evidence)
    if args.probes:
        report["probes"] = _read(args.probes)
    if args.acquisition_log:
        report["acquisition"] = _estimate(samples, _read(args.acquisition_log))
    if args.station_dir:
        if args.station_sample not in samples:
            raise ValueError("--station-sample must name a supplied sample")
        window = samples[args.station_sample]["window"]
        dates = UtcWindow(
            date.fromisoformat(window["start_date"]),
            date.fromisoformat(window["end_date_inclusive"]),
        )
        report["station"] = compare_pm25(
            dates,
            sorted(args.station_dir.glob("location-*.csv.gz")),
            _read(args.station_dir / "cams-pm25.json"),
        )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--sample", action="append", metavar="LABEL=PATH")
    mode.add_argument("--history", type=Path, help="audit a complete historical snapshot")
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--request-log", type=Path)
    parser.add_argument("--evidence", type=Path, help="local AQI and issue-time investigation JSON")
    parser.add_argument("--aqi-components", type=Path, help="local CAMS AQI component response")
    parser.add_argument("--output", type=Path, default=Path("artifacts/lahore-eda"))
    parser.add_argument("--no-plots", action="store_true", help="write JSON and Markdown only")
    parser.add_argument("--probes", type=Path)
    parser.add_argument("--acquisition-log", type=Path)
    parser.add_argument("--station-dir", type=Path)
    parser.add_argument("--station-sample", default="postmonsoon")
    args = parser.parse_args(argv)

    if not args.no_plots and find_spec("matplotlib") is None:
        parser.error("install the analysis extra to plot, or pass --no-plots")
    try:
        report = build_report(args)
        publish_report(report, args.output, plots=not args.no_plots)
    except (ImportError, OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Wrote the audit report to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
