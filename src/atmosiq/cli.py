"""Command-line entry point for Lahore weather ingestion."""

import argparse
import json
import os
import sys
from datetime import date
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

from atmosiq.config import DEFAULT_OUTPUT, DEFAULT_TIMEOUT_SECONDS
from atmosiq.ingestion.hourly import UtcWindow
from atmosiq.ingestion.providers.open_meteo import fetch_archive, normalize_archive


def _write_snapshot(path: Path, dataset: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
        ) as handle:
            temporary = Path(handle.name)
            json.dump(dataset, handle, ensure_ascii=False, allow_nan=False, indent=2)
            handle.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="atmosiq", description="Ingest Lahore weather data")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest", help="normalize an Open-Meteo ERA5 archive window")
    source = ingest.add_mutually_exclusive_group(required=True)
    source.add_argument("--fixture", type=Path, help="read provider JSON from a local file")
    source.add_argument("--live", action="store_true", help="request the archive over HTTPS")
    ingest.add_argument("--start", type=date.fromisoformat, required=True, help="first UTC date")
    ingest.add_argument("--end", type=date.fromisoformat, required=True, help="last UTC date")
    ingest.add_argument("--output", type=Path, help="destination JSON snapshot")
    args = parser.parse_args(argv)

    try:
        window = UtcWindow(args.start, args.end)
        output = args.output or Path(os.getenv("ATMOSIQ_OUTPUT", DEFAULT_OUTPUT))
        if args.fixture is not None:
            if args.fixture.resolve() == output.resolve():
                raise ValueError("output path must differ from the source fixture")
            with args.fixture.open(encoding="utf-8") as fixture:
                payload = json.load(fixture)
        else:
            raw_timeout = os.getenv("ATMOSIQ_HTTP_TIMEOUT_SECONDS", str(DEFAULT_TIMEOUT_SECONDS))
            try:
                timeout = float(raw_timeout)
            except ValueError as error:
                raise ValueError("ATMOSIQ_HTTP_TIMEOUT_SECONDS must be positive") from error
            if not isfinite(timeout) or timeout <= 0:
                raise ValueError("ATMOSIQ_HTTP_TIMEOUT_SECONDS must be positive")
            payload = fetch_archive(window, timeout)
        dataset = normalize_archive(payload, window, input_mode="live" if args.live else "fixture")
        _write_snapshot(output, dataset)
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
