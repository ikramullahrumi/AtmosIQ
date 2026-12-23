import csv
import gzip
import json
from datetime import UTC, datetime
from pathlib import Path
from shutil import copyfile

import numpy as np
import pytest

from atmosiq import baseline_report, baselines, benchmarks, sarimax_report
from atmosiq.ingestion.hourly import utc_key
from atmosiq.ingestion.operational import HOUR
from atmosiq.ingestion.providers.historical_sources import HISTORICAL_SOURCES
from atmosiq.ingestion.storage import write_snapshot
from atmosiq.protocol import LEGACY, VERSION, EvaluationProtocol
from atmosiq.sarimax import CHANNELS, FilterState
from atmosiq.targets import OUTPUTS, Split

START = datetime(2025, 1, 1, tzinfo=UTC)
SPLITS = (
    Split("train", START, START + 80 * HOUR),
    Split("validation", START + 80 * HOUR, START + 144 * HOUR),
    Split("test", START + 144 * HOUR, START + 150 * HOUR),
)


def read(path):
    return json.loads(path.read_bytes())


def _models(train, state_data, train_exog, state_exog, *, selection, state_start):
    assert len(train_exog) == len(train["temperature_2m"]) == 39
    assert train["temperature_2m"][0] == 21
    assert state_start == START + 40 * HOUR
    assert state_data["temperature_2m"][0] == 20
    assert selection.start == START + 80 * HOUR
    assert len(state_exog) == 104 + 24
    # A fixed scalar state exercises the real rolling filter without running model selection.
    state = FilterState(
        np.zeros(1),
        np.eye(1),
        np.ones(1),
        np.array([[0.8]]),
        np.eye(1) * 0.05,
        0.1,
        np.zeros(5),
    )
    models = {}
    for name in CHANNELS:
        saved = state.snapshot()
        saved["coefficients"][0] = {"wind_sin": -0.02, "wind_cos": 1, "wind_speed_10m": 3}.get(
            name, 0
        )
        models[name] = {
            "order": [0, 0, 0],
            "state": saved,
            "precipitation_correction": {"factor": 1},
        }
    return models, {}, {}


@pytest.fixture
def archive(tmp_path, monkeypatch):
    protocol = EvaluationProtocol(
        Split("train", START, START + 40 * HOUR),
        Split("calibration", START + 40 * HOUR, START + 80 * HOUR),
        Split("selection", START + 80 * HOUR, START + 112 * HOUR),
        Split("validation", START + 112 * HOUR, START + 144 * HOUR),
        SPLITS[2],
    )
    monkeypatch.setattr(baselines, "SPLITS", SPLITS)
    for module in (baseline_report, sarimax_report):
        monkeypatch.setattr(module, "PROTOCOL", protocol)
    fields = {name: source.name for source in HISTORICAL_SOURCES for name in source.fields}
    source_provenance = {
        source.name: [{"model": source.model, "record_type": source.record_type}]
        for source in HISTORICAL_SOURCES
    }
    units = {
        name: unit or "dimensionless"
        for source in HISTORICAL_SOURCES
        for name, (unit, _, _) in source.fields.items()
    }
    records = [
        {
            "timestamp_utc": utc_key(START + index * HOUR),
            "us_aqi": None if index % 17 == 0 else 100 + index % 11,
            "temperature_2m": 20 + index % 5,
            "precipitation": (index % 7 == 0) * 0.5,
            "rain": (index % 7 == 0) * 0.5,
            "relative_humidity_2m": 60,
            "uv_index": 1 + index % 3,
            "wind_speed_10m": 0.0 if index % 9 == 0 else 4,
            "wind_direction_10m": 359 if index % 2 == 0 else 1,
        }
        for index in range(150)
    ]
    history = tmp_path / "archive" / "history.json"
    manifest = history.with_name("manifest.json")
    write_snapshot(
        history,
        {
            "field_sources": fields,
            "source_provenance": source_provenance,
            "units": units,
            "records": records,
        },
    )
    write_snapshot(
        manifest,
        {
            "dataset_sha256": benchmarks.checksum(history),
            "acquisition_runs": [
                {"requests": 3, "status": "complete", "finished_at_utc": "2025-01-10T00:00:00Z"}
            ],
        },
    )
    return ["--history", str(history), "--manifest", str(manifest)]


@pytest.fixture
def baseline(tmp_path, archive):
    output = tmp_path / "baseline"
    assert baseline_report.main([*archive, "--output-dir", str(output), "--min-samples", "1"]) == 0
    return output, benchmarks.resolve(output, "baselines")


def _copy_generation(source, stage):
    for name in source.manifest["files"]:
        copyfile(source.path / name, stage / name)


def test_baseline_to_sarimax_cli_and_full_reload(tmp_path, monkeypatch, archive, baseline):
    root, saved = baseline
    output = tmp_path / "sarimax"
    args = [
        *archive,
        "--baselines",
        str(root),
        "--baseline-id",
        saved.reference["id"],
        "--output-dir",
        str(output),
    ]
    monkeypatch.setattr(sarimax_report, "select_models", _models)
    assert sarimax_report.main(args) == 0
    sarimax = benchmarks.resolve(output, "sarimax")
    assert sarimax.manifest["comparison"] == saved.reference
    assert sarimax.manifest["coverage"]["keys"] == len(OUTPUTS) * sum(32 - h for h in range(1, 25))
    report = read(sarimax.path / benchmarks.REPORT)
    assert report["reloaded_model_verified_origins_per_output"] == 32
    assert report["reload_parity"] == {"rtol": 1e-9, "atol": 1e-11}
    with sarimax.rows() as rows:
        rows = list(rows)
    assert {row["output"] for row in rows} == set(OUTPUTS)
    assert {int(row["horizon_hours"]) for row in rows} == set(range(1, 25))
    assert max(row["valid_time_utc"] for row in rows) == utc_key(SPLITS[1].end - HOUR)
    assert any(not row["proxy_target"] for row in rows if row["output"] == "us_aqi")
    assert any(float(row["sarimax"]) > 350 for row in rows if row["output"] == "wind_direction_10m")
    before = (output / benchmarks.POINTER).read_bytes()

    with benchmarks.stage_at(root) as stage:
        _copy_generation(saved, stage)
        predictions = stage / benchmarks.PREDICTIONS
        with gzip.open(predictions, "rt", encoding="utf-8", newline="") as stream:
            changed = list(csv.reader(stream))
        changed[1][changed[0].index("climatology")] = "999"
        with gzip.open(predictions, "wt", encoding="utf-8", newline="") as stream:
            csv.writer(stream).writerows(changed)
        benchmarks.publish(root, stage, "baselines", saved.manifest["archive"])
    alternative = benchmarks.resolve(root, "baselines")
    assert alternative.reference != saved.reference
    assert benchmarks.resolve(root, "baselines", expected_id=saved.reference["id"]) == saved
    with benchmarks.stage_at(output) as stage:
        _copy_generation(sarimax, stage)
        with pytest.raises(ValueError, match="differ from the expected comparison"):
            benchmarks.publish(
                output, stage, "sarimax", sarimax.manifest["archive"], comparison=alternative
            )

    def fail(*args, **kwargs):
        args[-1].writerow(["partial"])
        raise OSError("injected scoring interruption")

    monkeypatch.setattr(sarimax_report, "score_validation", fail)
    assert sarimax_report.main(args) == 1
    assert (output / benchmarks.POINTER).read_bytes() == before
    assert benchmarks.resolve(output, "sarimax").reference == sarimax.reference


@pytest.mark.parametrize("name", ("climatology.json", benchmarks.PREDICTIONS, benchmarks.REPORT))
def test_consumers_reject_missing_and_altered_files(baseline, name):
    root, bundle = baseline
    target = bundle.path / name
    original = target.read_bytes()
    target.unlink()
    with pytest.raises(FileNotFoundError):
        benchmarks.resolve(root, "baselines")
    target.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match=f"checksum mismatch for {name}"):
        benchmarks.resolve(root, "baselines")


def test_generation_pin_and_metadata_checks(tmp_path, baseline):
    root, bundle = baseline
    with pytest.raises(ValueError, match="expected benchmark identity"):
        benchmarks.resolve(root, "baselines", expected_id="../elsewhere")
    with pytest.raises(ValueError, match="expected generation identity"):
        benchmarks.resolve(root, "sarimax")
    with pytest.raises(ValueError, match="archive provenance or partition"):
        bundle.check(
            {**bundle.manifest["archive"], "dataset_sha256": "0" * 64},
            bundle.manifest["config"]["splits"],
            VERSION,
        )
    with pytest.raises(ValueError, match="archive provenance or partition"):
        bundle.check(bundle.manifest["archive"], {}, VERSION)
    with pytest.raises(ValueError, match="different evaluation protocol"):
        bundle.check(bundle.manifest["archive"], bundle.manifest["config"]["splits"], LEGACY)
    manifest = bundle.path / benchmarks.MANIFEST
    changed = read(manifest)
    changed["version"] += 1
    write_snapshot(manifest, changed)
    with pytest.raises(ValueError, match="expected generation identity"):
        benchmarks.resolve(root, "baselines")


@pytest.mark.parametrize("edit", ("duplicate", "missing"))
def test_publication_rejects_bad_keys(baseline, edit):
    root, bundle = baseline
    with benchmarks.stage_at(root) as stage:
        _copy_generation(bundle, stage)
        path = stage / benchmarks.PREDICTIONS
        with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
            rows = list(csv.reader(stream))
        if edit == "duplicate":
            rows[2] = rows[1]
        else:
            rows.pop(1)
        with gzip.open(path, "wt", encoding="utf-8", newline="") as stream:
            csv.writer(stream).writerows(rows)
        with pytest.raises(ValueError, match="benchmark key"):
            benchmarks.publish(root, stage, "baselines", bundle.manifest["archive"])
    assert benchmarks.resolve(root, "baselines").reference == bundle.reference


@pytest.mark.parametrize("boundary", ("manifest", "move", "pointer"))
def test_publication_failure_preserves_current(baseline, monkeypatch, boundary):
    root, bundle = baseline
    pointer = root / benchmarks.POINTER
    original = pointer.read_bytes()
    with benchmarks.stage_at(root) as stage:
        _copy_generation(bundle, stage)
        report = stage / benchmarks.REPORT
        write_snapshot(report, {**read(report), "test_generation": "new"})
        if boundary == "move":
            monkeypatch.setattr(Path, "rename", lambda *args: _fail())
        else:
            target = benchmarks.MANIFEST if boundary == "manifest" else benchmarks.POINTER

            def write(path, value):
                if path.name == target:
                    _fail()
                write_snapshot(path, value)

            monkeypatch.setattr(benchmarks, "write_snapshot", write)
        with pytest.raises(OSError, match="injected"):
            benchmarks.publish(root, stage, "baselines", bundle.manifest["archive"])
    assert pointer.read_bytes() == original
    assert benchmarks.resolve(root, "baselines").reference == bundle.reference


def _fail():
    raise OSError("injected publication failure")


def test_legacy_adoption_idempotence_and_digest_pin(tmp_path, archive, baseline):
    _, bundle = baseline
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    _copy_generation(bundle, legacy)
    hashes_by_file = {}
    for name in ("climatology.json", benchmarks.REPORT):
        path = legacy / name
        content = read(path)
        content["config"].pop("evaluation_protocol")
        write_snapshot(path, content)
    for name in bundle.manifest["files"]:
        hashes_by_file[name] = benchmarks.checksum(legacy / name)
    output = tmp_path / "adopted"
    with pytest.raises(ValueError, match="adopt legacy artifacts"):
        benchmarks.resolve(legacy, "baselines")
    hashes = tmp_path / "trusted.json"
    write_snapshot(hashes, hashes_by_file)
    args = [
        "adopt",
        "--family",
        "baselines",
        "--source",
        str(legacy),
        "--output-dir",
        str(output),
        "--hashes",
        str(hashes),
        *archive,
    ]
    assert benchmarks.main(args) == 0
    pointer = (output / benchmarks.POINTER).read_bytes()
    assert benchmarks.main(args) == 0
    assert (output / benchmarks.POINTER).read_bytes() == pointer
    adopted = benchmarks.resolve(output, "baselines")
    assert adopted.manifest["origin"] == "adopted_legacy"
    assert adopted.manifest["files"] == hashes_by_file
    assert benchmarks.protocol_version(adopted.manifest["config"]) == LEGACY
    source = legacy / benchmarks.PREDICTIONS
    content = source.read_bytes()
    with gzip.open(source, "rt", encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream))
    rows[1][rows[0].index("climatology")] = "999"
    with gzip.open(source, "wt", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows(rows)
    assert source.read_bytes() != content
    assert benchmarks.main(args) == 1
    assert (output / benchmarks.POINTER).read_bytes() == pointer
