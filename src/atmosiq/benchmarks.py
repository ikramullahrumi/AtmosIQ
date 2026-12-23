"""Publish and verify local retrospective benchmark generations."""

import argparse
import csv
import gzip
import json
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from atmosiq.baselines import POLICY_VERSION, issue_hours
from atmosiq.domain import RAIN_EVENT_MM
from atmosiq.evaluation import ForecastKey, _check_value
from atmosiq.features import CITY
from atmosiq.ingestion.archive import checksum
from atmosiq.ingestion.storage import write_snapshot
from atmosiq.protocol import LEGACY, EvaluationProtocol
from atmosiq.protocol import VERSION as SCIENTIFIC
from atmosiq.targets import HORIZONS, OUTPUTS, Split, load_archive
from atmosiq.time import timestamp, utc_key

VERSION = 1
MANIFEST = "manifest.json"
POINTER = "current.json"
PREDICTIONS = "validation-predictions.csv.gz"
REPORT = "validation.json"
MODELS = {
    "baselines": ("climatology", "persistence"),
    "sarimax": ("sarimax", "climatology", "persistence"),
    "random_forest": ("random_forest", "climatology", "persistence", "sarimax"),
    "lstm": ("lstm", "random_forest", "climatology", "persistence", "sarimax"),
}
MODEL_FILES = {
    "baselines": "climatology.json",
    "sarimax": "model.json",
    "random_forest": "model.joblib",
    "lstm": "model.json",
}
PARENTS = {
    "baselines": None,
    "sarimax": "baselines",
    "random_forest": "sarimax",
    "lstm": "random_forest",
}
LSTM_WEIGHTS = "weights.pt"
KEYS = ("location", "output", "horizon_hours", "issue_hour_utc", "valid_time_utc")


def _digest(value: str) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def archive_reference(path: Path, digest: str, acquired: datetime) -> dict:
    content = path.read_bytes()
    manifest = json.loads(content)
    if manifest["dataset_sha256"] != digest:
        raise ValueError("archive manifest digest changed")
    acquisition = manifest.get("acquisition")
    return {
        "dataset_sha256": digest,
        "acquired_by_utc": acquired.isoformat(),
        "acquisition_id": acquisition["id"] if acquisition else None,
        "legacy_manifest_sha256": None if acquisition else sha256(content).hexdigest(),
    }


def _policy(config: dict) -> None:
    settings = config.get("evaluation_config", config)
    if (
        config["policy_version"] != POLICY_VERSION
        or config["track"] != "retrospective"
        or settings.get("partition", "validation") != "validation"
        or settings["final_test"] != "sealed"
        or settings.get("horizons_hours", list(HORIZONS)) != list(HORIZONS)
        or settings["rain_threshold_mm"] != RAIN_EVENT_MM
    ):
        raise ValueError("benchmark policy, horizons, track or holdout seal is incompatible")
    version = protocol_version(config)
    if version == SCIENTIFIC:
        spans = config["splits"]
        names = ("train", "calibration", "selection", "validation", "test")
        if spans.keys() != set(names):
            raise ValueError("scientific benchmark is missing a protocol partition")
        EvaluationProtocol(
            *(
                Split(
                    name,
                    timestamp(spans[name]["start_utc"]),
                    timestamp(spans[name]["end_exclusive_utc"]),
                )
                for name in names
            )
        )


def protocol_version(config: dict) -> str:
    version = config.get("evaluation_protocol", LEGACY)
    if version not in (LEGACY, SCIENTIFIC):
        raise ValueError("unknown evaluation protocol")
    return version


def check_output_protocol(root: Path, family: str, version: str) -> None:
    if (root / POINTER).exists():
        current = resolve(root, family)
        if protocol_version(current.manifest["config"]) != version:
            raise ValueError("use a separate output directory for each evaluation protocol")
    elif version == SCIENTIFIC and (root / REPORT).exists():
        raise ValueError("scientific results require a separate directory from legacy evidence")


def _partition(config: dict) -> Split:
    span = config["splits"]["validation"]
    start, end = timestamp(span["start_utc"]), timestamp(span["end_exclusive_utc"])
    if start >= end or any(t.minute or t.second or t.microsecond for t in (start, end)):
        raise ValueError("invalid benchmark validation partition")
    if end != timestamp(config["splits"]["test"]["start_utc"]):
        raise ValueError("benchmark validation partition must stop at the sealed test boundary")
    return Split("validation", start, end)


@contextmanager
def _rows(content: bytes):
    with gzip.open(BytesIO(content), "rt", encoding="utf-8", newline="") as stream:
        yield csv.DictReader(stream)


def _value(row: dict, name: str) -> float | None:
    return float(row[name]) if row[name] else None


def _coverage(content: bytes, family: str, partition: Split) -> dict:
    models = MODELS[family]
    columns = {*KEYS, "proxy_target", *models}
    if family == "baselines":
        columns.add("climatology_group")
    counts = dict.fromkeys(models, 0)
    per_horizon = dict.fromkeys(map(str, HORIZONS), 0)
    with _rows(content) as rows:
        if len(rows.fieldnames or ()) != len(columns) or set(rows.fieldnames) != columns:
            raise ValueError("benchmark prediction columns do not match the model family")
        for output in OUTPUTS:
            for horizon in HORIZONS:
                for issue in issue_hours(partition, horizon):
                    key = ForecastKey(issue, output, horizon)
                    expected = (CITY, output, str(horizon), utc_key(issue), utc_key(key.valid_time))
                    row = next(rows, None)
                    if (
                        row is None
                        or None in row
                        or None in row.values()
                        or tuple(row[name] for name in KEYS) != expected
                    ):
                        raise ValueError(f"missing or unexpected benchmark key {expected}")
                    _check_value(output, _value(row, "proxy_target"), target=True)
                    for model in models:
                        value = _value(row, model)
                        _check_value(output, value)
                        counts[model] += value is not None
                    per_horizon[str(horizon)] += 1
        if next(rows, None) is not None:
            raise ValueError("unexpected benchmark keys beyond the validation partition")
    total = sum(per_horizon.values())
    if not total:
        raise ValueError("benchmark validation partition contains no prediction keys")
    return {"keys": total, "keys_per_horizon": per_horizon, "non_null_predictions": counts}


@dataclass(frozen=True)
class Benchmark:
    path: Path
    manifest: dict
    predictions: bytes

    def rows(self):
        return _rows(self.predictions)

    @property
    def reference(self) -> dict:
        return {
            "family": self.manifest["family"],
            "id": self.manifest["id"],
            "predictions_sha256": self.manifest["files"][PREDICTIONS],
        }

    def check(self, archive: dict, splits: dict, version: str = LEGACY) -> None:
        if protocol_version(self.manifest["config"]) != version:
            raise ValueError("comparison benchmark uses a different evaluation protocol")
        if self.manifest["archive"] != archive or self.manifest["config"]["splits"] != splits:
            raise ValueError("comparison benchmark archive provenance or partition does not match")


def _id(manifest: dict) -> str:
    data = {key: value for key, value in manifest.items() if key != "id"}
    return sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _inspect(path: Path, family: str, files: dict) -> tuple[dict, dict]:
    model = MODEL_FILES[family]
    required = {model, PREDICTIONS, REPORT}
    if family == "lstm":
        required.add(LSTM_WEIGHTS)
    allowed = required | ({"validation.png"} if family == "baselines" else set())
    if not required <= files.keys() <= allowed or not all(map(_digest, files.values())):
        raise ValueError("invalid benchmark artifact file metadata")
    contents = {}
    for name, expected in files.items():
        file = path / name
        if name.endswith(".json") or name == PREDICTIONS:
            contents[name] = file.read_bytes()
            actual = sha256(contents[name]).hexdigest()
        else:
            actual = checksum(file)
        if actual != expected:
            raise ValueError(f"benchmark checksum mismatch for {name} in {path}")
    report = json.loads(contents[REPORT])
    config = report["config"]
    _policy(config)
    if family != "baselines":
        expected_family = {"sarimax": "SARIMAX", "random_forest": "Random Forest", "lstm": "LSTM"}[
            family
        ]
        if config["family"] != expected_family or config["format_version"] != 1:
            raise ValueError("benchmark report family or artifact schema differs from manifest")
    if family == "lstm" and protocol_version(config) != SCIENTIFIC:
        raise ValueError("LSTM benchmarks require scientific v2")
    scores = report["validation"]
    horizons = set(map(str, HORIZONS))
    if scores.keys() != OUTPUTS.keys() or any(
        set(entry["horizons"]) != horizons for entry in scores.values()
    ):
        raise ValueError("benchmark report is missing output or horizon coverage")
    if any(files.get(name) != item["sha256"] for name, item in report.get("artifacts", {}).items()):
        raise ValueError("benchmark report and published artifact digests disagree")
    if model.endswith(".json"):
        saved = json.loads(contents[model])
        if saved.get("config") != config:
            raise ValueError("benchmark model configuration differs from the report")
        if family == "lstm" and (
            saved.get("weights_sha256") != files[LSTM_WEIGHTS]
            or saved.get("feature_schema") != report.get("feature_schema")
        ):
            raise ValueError("LSTM model schema or weight digest differs from the report")
    return report, contents


def _describe(
    path: Path, family: str, archive: dict, files: dict, comparison: dict | None, origin: str
) -> tuple[dict, bytes]:
    report, contents = _inspect(path, family, files)
    config = report["config"]
    acquisition = archive["acquisition_id"]
    legacy_digest = archive["legacy_manifest_sha256"]
    if (
        not _digest(archive["dataset_sha256"])
        or archive["dataset_sha256"] != config["dataset_sha256"]
        or archive["acquired_by_utc"] != config["archive_acquired_by_utc"]
        or (acquisition is None and not _digest(legacy_digest))
        or (acquisition is not None and (not _digest(acquisition) or legacy_digest is not None))
    ):
        raise ValueError("benchmark archive provenance differs from the report")
    parent = PARENTS[family]
    if parent is None:
        if comparison is not None:
            raise ValueError("unexpected comparison identity for baseline publication")
    elif (
        comparison is None
        or comparison["family"] != parent
        or not _digest(comparison["id"])
        or not _digest(comparison["predictions_sha256"])
        or config.get("benchmark_predictions_sha256", comparison["predictions_sha256"])
        != comparison["predictions_sha256"]
    ):
        raise ValueError("incorrect comparison benchmark identity or prediction digest")
    if family == "lstm" and config.get("parent_generation") != comparison:
        raise ValueError("LSTM model configuration differs from the pinned parent")
    if origin not in ("native", "adopted_legacy"):
        raise ValueError("invalid benchmark publication origin")
    predictions = contents[PREDICTIONS]
    data = {
        "version": VERSION,
        "family": family,
        "origin": origin,
        "models": list(MODELS[family]),
        "archive": archive,
        "config": config,
        "feature_schema": report.get("feature_schema", config.get("fourier")),
        "comparison": comparison,
        "files": files,
        "coverage": _coverage(predictions, family, _partition(config)),
    }
    return {**data, "id": _id(data)}, predictions


def _verify(path: Path, family: str, identity: str) -> Benchmark:
    try:
        manifest = json.loads((path / MANIFEST).read_bytes())
        if (
            manifest["version"] != VERSION
            or manifest["family"] != family
            or manifest["id"] != identity
            or _id(manifest) != identity
        ):
            raise ValueError("benchmark manifest does not match the expected generation identity")
        expected, content = _describe(
            path,
            family,
            manifest["archive"],
            manifest["files"],
            manifest["comparison"],
            manifest["origin"],
        )
        if manifest != expected:
            raise ValueError("benchmark manifest disagrees with verified artifact metadata")
        return Benchmark(path, manifest, content)
    except (KeyError, TypeError, EOFError) as error:
        raise ValueError(f"invalid benchmark generation {identity} at {path}") from error


def resolve(root: Path, family: str, *, expected_id: str | None = None) -> Benchmark:
    """Resolve one generation through trusted local metadata or an explicit generation pin."""
    if expected_id is None:
        try:
            pointer = json.loads((root / POINTER).read_bytes())
        except FileNotFoundError:
            raise ValueError(
                f"adopt legacy artifacts first; no benchmark pointer at {root}"
            ) from None
        if not isinstance(pointer, dict) or pointer.get("version") != VERSION:
            raise ValueError("invalid benchmark publication pointer")
        expected_id = pointer.get("id")
    if not _digest(expected_id):
        raise ValueError("invalid expected benchmark identity")
    return _verify(root / "runs" / expected_id, family, expected_id)


def verify_ancestors(benchmark: Benchmark, root: Path) -> None:
    """Validate every pinned ancestor without consulting a current pointer."""
    config = benchmark.manifest["config"]
    archive = benchmark.manifest["archive"]
    while reference := benchmark.manifest["comparison"]:
        family = reference["family"]
        benchmark = resolve(root / family.replace("_", "-"), family, expected_id=reference["id"])
        if benchmark.reference != reference:
            raise ValueError(f"{family} ancestor digest differs from the pinned comparison")
        benchmark.check(archive, config["splits"], protocol_version(config))


@contextmanager
def stage_at(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root, prefix=".benchmark-") as directory:
        stage = Path(directory) / "generation"
        stage.mkdir()
        yield stage


def publish(
    root: Path,
    stage: Path,
    family: str,
    archive: dict,
    *,
    comparison: Benchmark | None = None,
    legacy_hashes: dict | None = None,
) -> str:
    origin = "native" if legacy_hashes is None else "adopted_legacy"
    files = (
        {file.name: checksum(file) for file in stage.iterdir()}
        if legacy_hashes is None
        else (legacy_hashes)
    )
    reference = comparison.reference if comparison else None
    manifest, predictions = _describe(stage, family, archive, files, reference, origin)
    config = manifest["config"]
    protocol = protocol_version(config)
    check_output_protocol(root, family, protocol)
    if comparison is not None:
        comparison.check(archive, config["splits"], protocol)
        names = (*MODELS[comparison.manifest["family"]], "proxy_target")
        with _rows(predictions) as rows, comparison.rows() as compared:
            if any(
                any(_value(row, name) != _value(parent, name) for name in names)
                for row, parent in zip(rows, compared, strict=True)
            ):
                raise ValueError("embedded forecasts differ from the expected comparison benchmark")
    identity = manifest["id"]
    write_snapshot(stage / MANIFEST, manifest)
    destination = root / "runs" / identity
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        stage.rename(destination)
    except OSError:
        if not destination.is_dir():
            raise
        _verify(destination, family, identity)
    pointer = root / POINTER
    current = json.loads(pointer.read_bytes()) if pointer.exists() else {}
    if current.get("id") != identity or current.get("version") != VERSION:
        write_snapshot(
            pointer,
            {"version": VERSION, "id": identity, "published_at_utc": datetime.now(UTC).isoformat()},
        )
    return identity


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    adopt = commands.add_parser("adopt", help="publish an existing benchmark from trusted digests")
    adopt.add_argument(
        "--family", choices=tuple(name for name in MODELS if name != "lstm"), required=True
    )
    adopt.add_argument("--source", type=Path, required=True)
    adopt.add_argument("--output-dir", type=Path, required=True)
    adopt.add_argument(
        "--hashes", type=Path, required=True, help="trusted filename-to-SHA-256 JSON"
    )
    adopt.add_argument("--history", type=Path, required=True)
    adopt.add_argument("--manifest", type=Path, required=True)
    adopt.add_argument("--comparison", type=Path)
    adopt.add_argument("--comparison-id")
    show = commands.add_parser("verify", help="verify and print a published generation directory")
    show.add_argument("--family", choices=MODELS, required=True)
    show.add_argument("--output-dir", type=Path, required=True)
    show.add_argument("--id")
    args = parser.parse_args(argv)
    try:
        if args.command == "verify":
            benchmark = resolve(args.output_dir, args.family, expected_id=args.id)
            if args.family == "lstm":
                verify_ancestors(benchmark, args.output_dir.parent)
            print(benchmark.path)
            return 0
        _, digest, acquired = load_archive(args.history, args.manifest)
        if acquired is None:
            raise ValueError("archive manifest needs a completed acquisition")
        archive = archive_reference(args.manifest, digest, acquired)
        parent = PARENTS[args.family]
        if bool(args.comparison) != bool(parent) or (args.comparison_id and not parent):
            raise ValueError("provide the published comparison for this benchmark family")
        comparison = (
            resolve(args.comparison, parent, expected_id=args.comparison_id) if parent else None
        )
        hashes = json.loads(args.hashes.read_bytes())
        allowed = {PREDICTIONS, REPORT, MODEL_FILES[args.family], "validation.png"}
        if not isinstance(hashes, dict) or not hashes.keys() <= allowed:
            raise ValueError("invalid trusted legacy digest file")
        with stage_at(args.output_dir) as stage:
            for name in hashes:
                copyfile(args.source / name, stage / name)
            identity = publish(
                args.output_dir,
                stage,
                args.family,
                archive,
                comparison=comparison,
                legacy_hashes=hashes,
            )
        print(identity)
    except (KeyError, OSError, ValueError, TypeError, EOFError) as error:
        print(f"AtmosIQ benchmark failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
