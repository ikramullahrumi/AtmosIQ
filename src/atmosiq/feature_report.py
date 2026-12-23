"""Build reproducible as-of feature samples and the historical label eligibility report."""

import argparse
import json
import sys
from dataclasses import asdict
from datetime import date
from pathlib import Path

from atmosiq.analysis import compare_pm25, compare_station
from atmosiq.config import LAHORE_TIMEZONE
from atmosiq.feature_store import FEATURES, RAW, feature_record, hosted_smoke, raw_at_issue
from atmosiq.features import captured_records, feature_row
from atmosiq.ingestion.hourly import UtcWindow
from atmosiq.ingestion.operational import read_issue
from atmosiq.ingestion.providers.historical_sources import AQI, UV, WEATHER
from atmosiq.ingestion.storage import write_snapshot
from atmosiq.targets import (
    OUTPUTS,
    SPLITS,
    historical_labels,
    load_archive,
    split_manifest,
    target_rows,
)
from atmosiq.time import timestamp


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _eligibility(history: dict, captures: list[dict]) -> dict:
    source_map = history["field_sources"]
    fields = {}
    for output, field in OUTPUTS.items():
        source = source_map[field]
        if source == WEATHER.name:
            status = "retrospective_only"
            limitation = (
                "ERA5 reanalysis. A documented typical delay is not a per-record release guarantee."
            )
        elif source == AQI.name:
            status = "retrospective_only"
            limitation = "Modeled US AQI. The station comparison covers PM2.5 at one site only."
        else:
            status = "unresolved"
            limitation = (
                "Stitched GFS UV lacks publication times. The run probes show initialization."
            )
        fields[output] = {
            "source_field": field,
            "historical_source": source,
            "historical_input_status": status,
            "target_status": "candidate_proxy",
            "operational_source": "cams_live" if source == AQI.name else "gfs_live",
            "captured_current_value_count": sum(
                row["features"].get(field) is not None
                and row["features"].get(f"{field}_availability") == "verified"
                and not row["features"].get(f"{field}_imputed")
                for row in captures
            ),
            "limitation": limitation,
        }
    return {
        "timezone": LAHORE_TIMEZONE,
        "fields": fields,
        "verified": "Calendar features and exact operational responses known by the issue cutoff.",
        "assumed": "Separate evaluation track. Historical lag rules await evidence.",
        "retrospective": "Historical data for research and candidate target validation.",
        "provider_timing": "Initialization, valid time, and publication are separate.",
    }


def _capture_report(
    captures: Path, output: Path, *, include_legacy: bool = False
) -> tuple[list[dict], list[Path]]:
    records = captured_records(captures, include_legacy=include_legacy)
    paths = []
    rows = []
    for path in sorted(captures.glob("*/issue.json")):
        saved = read_issue(path, include_legacy=include_legacy)
        if saved is None:
            continue
        issue, _ = saved
        paths.append(path)
        rows.append(
            feature_row(
                records, timestamp(issue["issue_hour_utc"]), timestamp(issue["issued_at_utc"])
            )
        )
    write_snapshot(output / "operational-features.json", {"issues": rows})
    return rows, paths


def _proxy_report(history: dict, stations: Path, window: UtcWindow) -> dict:
    paths = sorted(stations.glob("location-*.csv.gz"))
    if not paths:
        raise ValueError("station comparison directory contains no OpenAQ measurement exports")
    comparisons = {}
    for field, parameter, station_unit, unit, limits in (
        ("temperature_2m", "temperature", "c", "°C", (-273.15, None)),
        ("relative_humidity_2m", "relativehumidity", "%", "%", (0, 100)),
    ):
        modeled = {}
        for row in history["records"]:
            if row[field] is None:
                continue
            valid = timestamp(row["timestamp_utc"])
            if window.start_date <= valid.date() <= window.end_date:
                modeled[valid] = row[field]
        provenance = [
            source
            for source in history["source_provenance"][WEATHER.name]
            if source["start_date"] <= window.end_date.isoformat()
            and source["end_date_inclusive"] >= window.start_date.isoformat()
        ]
        comparisons[field] = compare_station(
            window,
            paths,
            modeled,
            parameter=parameter,
            station_unit=station_unit,
            unit=unit,
            limits=limits,
            provenance={"windows": provenance},
        )
    pm25 = stations / "cams-pm25.json"
    if pm25.is_file():
        comparisons["pm25_concentration"] = compare_pm25(window, paths, _read(pm25))
    return {
        "window": {"start": str(window.start_date), "end_inclusive": str(window.end_date)},
        "comparisons": comparisons,
        "limitation": "Single-site comparison. All proxies remain candidates for validation.",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--captures", type=Path, default=Path("artifacts/lahore-live"))
    parser.add_argument(
        "--include-legacy-captures", action="store_true", help="replay pilot issues"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/forecasting-data"))
    parser.add_argument("--stations", type=Path, help="local OpenAQ measurement exports")
    parser.add_argument("--station-start", type=date.fromisoformat, default=date(2026, 10, 5))
    parser.add_argument("--station-end", type=date.fromisoformat, default=date(2026, 10, 11))
    parser.add_argument(
        "--hosted-smoke", action="store_true", help="write and read one issue via Hopsworks"
    )
    args = parser.parse_args(argv)

    try:
        if any(
            path.resolve().parent == args.output_dir.resolve()
            for path in (args.history, args.manifest)
        ):
            raise ValueError("report directory must be separate from the historical inputs")
        history, _, known_by = load_archive(args.history, args.manifest)
        labels = historical_labels(history, known_by=known_by)
        captures, issues = _capture_report(
            args.captures, args.output_dir, include_legacy=args.include_legacy_captures
        )
        first = SPLITS[0].start
        write_snapshot(args.output_dir / "calendar-features.json", feature_row([], first, first))
        write_snapshot(
            args.output_dir / "target-example.json",
            {"targets": list(target_rows(first, SPLITS[0], labels))},
        )
        write_snapshot(args.output_dir / "splits.json", split_manifest(labels))
        write_snapshot(args.output_dir / "eligibility.json", _eligibility(history, captures))
        write_snapshot(
            args.output_dir / "feature-store.json",
            {
                "groups": [asdict(RAW), asdict(FEATURES)],
                "historical_sources": {source.name: source.model for source in (WEATHER, UV, AQI)},
            },
        )
        if args.stations:
            proxy_window = UtcWindow(args.station_start, args.station_end)
            write_snapshot(
                args.output_dir / "proxy-validation.json",
                _proxy_report(history, args.stations, proxy_window),
            )
        if args.hosted_smoke:
            if not issues:
                raise ValueError("hosted smoke test needs a completed operational capture")
            result = hosted_smoke(
                raw_at_issue(issues[-1], include_legacy=args.include_legacy_captures),
                [feature_record(captures[-1])],
            )
            write_snapshot(args.output_dir / "hosted-readback.json", {"groups": result})
    except (OSError, ValueError) as error:
        print(f"AtmosIQ feature report failed: {error}", file=sys.stderr)
        return 1

    print(f"Wrote data reports and {len(captures)} operational issues to {args.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
