"""Command-line entry point for Lahore ingestion and historical backfill."""

import argparse
import json
import logging
import os
import sys
from contextlib import contextmanager
from datetime import date
from math import isfinite
from pathlib import Path

from atmosiq.analysis import timestamp
from atmosiq.config import DEFAULT_OUTPUT, DEFAULT_TIMEOUT_SECONDS
from atmosiq.features import captured_records, feature_row
from atmosiq.ingestion.backfill import collect_history
from atmosiq.ingestion.hourly import UtcWindow
from atmosiq.ingestion.operational import collect_hour
from atmosiq.ingestion.providers.open_meteo import fetch_archive, normalize_archive
from atmosiq.ingestion.storage import write_snapshot


@contextmanager
def _record_backfill(path: Path | None, window: UtcWindow):
    if path is None:
        yield
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("atmosiq.ingestion")
    level = logger.level
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(created).6f\t%(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.info("start\t%s\t%s", window.start_date, window.end_date)
    completed = False
    try:
        yield
        completed = True
    finally:
        logger.info("complete" if completed else "interrupted")
        logger.removeHandler(handler)
        logger.setLevel(level)
        handler.close()


def _http_timeout() -> float:
    raw_timeout = os.getenv("ATMOSIQ_HTTP_TIMEOUT_SECONDS", str(DEFAULT_TIMEOUT_SECONDS))
    try:
        timeout = float(raw_timeout)
    except ValueError as error:
        raise ValueError("ATMOSIQ_HTTP_TIMEOUT_SECONDS must be positive") from error
    if not isfinite(timeout) or timeout <= 0:
        raise ValueError("ATMOSIQ_HTTP_TIMEOUT_SECONDS must be positive")
    return timeout


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="atmosiq", description="Ingest Lahore weather data")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest", help="normalize an Open-Meteo ERA5 archive window")
    source = ingest.add_mutually_exclusive_group(required=True)
    source.add_argument("--fixture", type=Path, help="read provider JSON from a local file")
    source.add_argument("--live", action="store_true", help="request the archive over HTTPS")
    backfill = commands.add_parser("backfill", help="align historical weather, UV, and US AQI")
    backfill.add_argument("--checkpoint-dir", type=Path, default=Path("artifacts/backfill-cache"))
    backfill.add_argument("--cache-only", action="store_true", help="replay without network access")
    backfill.add_argument("--request-log", type=Path, help="append acquisition timing and requests")
    collect = commands.add_parser("collect", help="capture available Lahore provider forecasts")
    collect.add_argument("--output-dir", type=Path, default=Path("artifacts/lahore-live"))
    collect.add_argument("--scheduled-hour", type=timestamp, help="intended UTC hourly slot")
    for command in (ingest, backfill):
        command.add_argument(
            "--start", type=date.fromisoformat, required=True, help="first UTC date"
        )
        command.add_argument("--end", type=date.fromisoformat, required=True, help="last UTC date")
        command.add_argument("--output", type=Path, help="destination JSON snapshot")
    args = parser.parse_args(argv)

    try:
        if args.command == "collect":
            issue = collect_hour(
                args.output_dir, scheduled=args.scheduled_hour, timeout=_http_timeout()
            )
            scheduled = timestamp(issue["scheduled_hour_utc"])
            features = feature_row(
                captured_records(args.output_dir),
                timestamp(issue["issue_hour_utc"]),
                timestamp(issue["issued_at_utc"]),
            )
            write_snapshot(
                args.output_dir / scheduled.strftime("%Y%m%dT%HZ") / "features.json", features
            )
            print(
                f"Lahore issue {issue['issue_hour_utc']} recorded at {issue['issued_at_utc']} "
                f"with {len(issue['sources'])} sources and "
                f"{len(issue['missed_hours_utc'])} missed hours."
            )
            return 0
        window = UtcWindow(args.start, args.end)
        if args.command == "backfill":
            output = args.output or Path("artifacts/lahore-history.json")
            if output.resolve().is_relative_to(args.checkpoint_dir.resolve()):
                raise ValueError("output path must be outside the checkpoint directory")
            if args.request_log and (
                args.request_log.resolve() == output.resolve()
                or args.request_log.resolve().is_relative_to(args.checkpoint_dir.resolve())
            ):
                raise ValueError("request log must be separate from the output and checkpoints")
            with _record_backfill(args.request_log, window):
                dataset = collect_history(
                    window,
                    args.checkpoint_dir,
                    timeout=DEFAULT_TIMEOUT_SECONDS if args.cache_only else _http_timeout(),
                    cache_only=args.cache_only,
                )
                write_snapshot(output, dataset)
            coverage = dataset["coverage"]["alignment"]
            print(
                f"Wrote {len(dataset['records'])} hourly records to {output} "
                f"({coverage['hours_with_all_variables']} hours with all variables)."
            )
            return 0

        output = args.output or Path(os.getenv("ATMOSIQ_OUTPUT", DEFAULT_OUTPUT))
        if args.fixture is not None:
            if args.fixture.resolve() == output.resolve():
                raise ValueError("output path must differ from the source fixture")
            with args.fixture.open(encoding="utf-8") as fixture:
                payload = json.load(fixture)
        else:
            payload = fetch_archive(window, _http_timeout())
        dataset = normalize_archive(payload, window, input_mode="live" if args.live else "fixture")
        write_snapshot(output, dataset)
    except (OSError, ValueError) as error:
        print(f"AtmosIQ ingestion failed: {error}", file=sys.stderr)
        return 1

    quality = dataset["quality"]
    print(
        f"Wrote {len(dataset['records'])}/{quality['expected_hours']} hourly records to {output} "
        f"({quality['duplicate_rows']} duplicate rows, "
        f"{len(quality['missing_hours_utc'])} missing hours, "
        f"{len(quality['incomplete_records'])} incomplete records)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
