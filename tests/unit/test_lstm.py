import csv
import gzip
import json
from datetime import UTC, datetime
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from atmosiq import benchmarks, lstm_report
from atmosiq.baselines import POLICY_VERSION, issue_hours, proxy_targets
from atmosiq.domain import FIELDS, RAIN_EVENT_MM
from atmosiq.evaluation import DIRECTION, RAIN
from atmosiq.features import CITY
from atmosiq.ingestion.archive import checksum
from atmosiq.ingestion.providers.historical_sources import AQI, UV, WEATHER
from atmosiq.ingestion.storage import write_snapshot
from atmosiq.lstm import (
    CANDIDATES,
    EPOCHS,
    ForecastLSTM,
    decode,
    fit_calibrator,
    multitask_loss,
    rank_candidates,
    selection_scores,
)
from atmosiq.lstm_data import (
    CONTINUOUS,
    OBSERVATION_COLUMNS,
    SEQUENCE_COLUMNS,
    PreparedHistory,
    build_history,
    fit_preprocessing,
    label_batch,
)
from atmosiq.protocol import EvaluationProtocol, IncompleteExperiment
from atmosiq.random_forest import PeakMemory, partition_keys
from atmosiq.targets import HORIZONS, OUTPUTS, Split, load_archive
from atmosiq.time import HOUR, utc_key

START = datetime(2025, 1, 1, tzinfo=UTC)
FIXTURE = EvaluationProtocol(
    *(
        Split(name, START + a * HOUR, START + b * HOUR)
        for name, a, b in (
            ("train", 0, 72),
            ("calibration", 72, 112),
            ("selection", 112, 152),
            ("validation", 152, 200),
            ("test", 200, 232),
        )
    )
)
ACQUIRED = START + 250 * HOUR


def archive_fixture():
    products = {field: product for product in (AQI, UV, WEATHER) for field in product.fields}
    rows = []
    for i in range(232):
        rows.append(
            {
                "timestamp_utc": utc_key(START + i * HOUR),
                "us_aqi": 40 + i % 10,
                "temperature_2m": 12 + i % 7,
                "precipitation": 1.5 if i % 4 == 0 else 0.0,
                "rain": 1 if i % 4 == 0 else 0,
                "relative_humidity_2m": 40 + i % 11,
                "uv_index": 1 + i % 4,
                "wind_speed_10m": 0 if i % 9 == 0 else 8 + i % 6,
                "wind_direction_10m": 359 if i % 2 else 3,
            }
        )
    rows[2]["temperature_2m"] = None
    return {
        "field_sources": {field: product.name for field, product in products.items()},
        "source_provenance": {
            product.name: [{"model": product.model, "record_type": product.record_type}]
            for product in (AQI, UV, WEATHER)
        },
        "units": {field: FIELDS[field][0] for field in products},
        "records": rows,
    }


def history_fixture(snapshot=None):
    source = snapshot or archive_fixture()
    targets, _ = proxy_targets(source, ACQUIRED, ACQUIRED)
    return build_history(source, targets, FIXTURE)


def test_causal_sequences_training_statistics_and_target_purges():
    original = archive_fixture()
    history = history_fixture(original)
    stats = fit_preprocessing(history, FIXTURE.fit)
    prepared = PreparedHistory.from_stats(history, stats)
    seq, future = prepared.inputs(np.array([0, 47, 48]), 72)
    assert seq.shape == (3, 48, len(SEQUENCE_COLUMNS))
    np.testing.assert_array_equal(seq[0, :-1, -1], 0)
    np.testing.assert_array_equal(seq[0, :-1, len(OBSERVATION_COLUMNS) : -1], 1)
    assert seq[0, -1, -1] == 1
    np.testing.assert_array_equal(seq[1, 0], seq[0, -1])
    np.testing.assert_array_equal(seq[2, :-1], seq[1, 1:])
    assert future[0, 0, 0] == pytest.approx(1 / 24) and future[0, -1, 0] == 1
    assert seq[1, 2, SEQUENCE_COLUMNS.index("temperature_2m_missing")] == 1
    for index in range(72, 232):
        original["records"][index]["us_aqi"] = 999
    changed = history_fixture(original)
    assert fit_preprocessing(changed, FIXTURE.fit) == stats
    [before, _] = prepared.inputs(np.array([71]), 72)
    [after, _] = PreparedHistory.from_stats(changed, stats).inputs(np.array([71]), 72)
    np.testing.assert_array_equal(before, after)
    valid, mask = label_batch(history, np.array([47, 48, 70, 71]), FIXTURE.fit, purge_rain=True)
    rain = tuple(OUTPUTS).index(RAIN)
    assert mask[0, :, rain].all()
    assert not mask[1:, :, rain].any()
    assert mask[2, 0, 0] and not mask[2, 1:, 0].any()
    assert not mask[3].any()
    assert valid[2, 0, 0] == history.targets["us_aqi"][71]
    assert np.isnan(valid[~mask]).all()
    assert len(history.present) == 200


def test_masked_multitask_loss_balances_outputs_and_has_finite_gradients():
    logits = torch.zeros((1, 2, 9), requires_grad=True)
    target = torch.full((1, 2, 8), float("nan"))
    mask = torch.zeros_like(target, dtype=torch.bool)
    target[0, 0, [0, 2, 3, 7]] = torch.tensor([2.0, 0.0, 1.0, 359.0])
    mask[0, 0, [0, 2, 3, 7]] = True
    stats = {"targets": {name: {"mean": 0, "scale": 1} for name in CONTINUOUS}}
    loss, parts = multitask_loss(logits, target, mask, stats)
    expected = (1.5 + 0 + np.log(2) + 0.5) / 4
    assert float(loss.detach()) == pytest.approx(expected)
    assert set(parts) == {"us_aqi", "precipitation", RAIN, DIRECTION}
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert (logits.grad[0, 1] == 0).all()
    assert multitask_loss(logits, target, torch.zeros_like(mask), stats) == (None, {})


def test_output_constraints_and_masked_candidate_ranking():
    history = history_fixture()
    keys = partition_keys(112, 152)
    stats = fit_preprocessing(history, FIXTURE.fit)
    raw = np.zeros((len(keys), 9), dtype=float)
    raw[:, 2] = -20
    raw[:, 4] = 99
    raw[:, 5] = 6
    raw[:, 6] = -20
    raw[:, 7] = 1
    cal = {"slope": 1.0, "intercept": 0.0, "selected": "raw"}
    values, _, _ = decode(raw, keys, history, stats, cal, comparison=True)
    assert (values["precipitation"] == 0).all()
    assert (values["relative_humidity_2m"] == 100).all()
    assert (values["uv_index"][history.night(keys.valid)] == 0).all()
    assert (values["wind_speed_10m"] == 0).all()
    assert np.isnan(values[DIRECTION]).all()
    assert ((0 <= values[RAIN]) & (values[RAIN] <= 1)).all()
    values, _, _ = decode(raw, keys, history, stats, cal, comparison=False)
    assert (values[DIRECTION] == 90).all()
    scores = selection_scores(keys, history.targets, values)
    assert scores[DIRECTION]["horizons"][24]["eligible"] < len(keys.horizon[keys.horizon == 24])
    values[DIRECTION][np.flatnonzero(np.isfinite(history.targets[DIRECTION][keys.valid]))[0]] = (
        np.nan
    )
    with pytest.raises(IncompleteExperiment, match="finite eligible"):
        selection_scores(keys, history.targets, values)
    minus = {
        name: {"score": row["score"] - int(name in tuple(OUTPUTS)[:5])}
        for name, row in scores.items()
    }
    winner, ranks, totals = rank_candidates({"compact": scores, "expanded": minus})
    assert winner == "expanded" and totals == {"compact": 13, "expanded": 8}
    assert ranks["compact"]["us_aqi"] == 2
    assert rank_candidates({"compact": scores, "expanded": scores})[0] == "compact"
    with pytest.raises(IncompleteExperiment):
        rank_candidates({"compact": scores})


def test_calibrator_rejects_single_class_or_nonfinite_logits():
    with pytest.raises(IncompleteExperiment, match="both classes"):
        fit_calibrator(np.array([0.0, 1.0]), np.array([0, 0]))
    with pytest.raises(IncompleteExperiment, match="finite logits"):
        fit_calibrator(np.array([0.0, np.nan]), np.array([0, 1]))
    clean = fit_calibrator(np.array([-2.0, 2.0, np.nan]), np.array([0, 1, np.nan]))
    assert clean["keys"] == 2 and clean["positive"] == 1


def publish_fixture_parents(root, source, manifest):
    snapshot, digest, acquired = load_archive(source, manifest)
    archive = benchmarks.archive_reference(manifest, digest, acquired)
    targets, _ = proxy_targets(snapshot, acquired, acquired)
    parent = None
    for family, display in (
        ("baselines", None),
        ("sarimax", "SARIMAX"),
        ("random_forest", "Random Forest"),
    ):
        path = root / family.replace("_", "-")
        config = {
            "family": display,
            "format_version": 1,
            "policy_version": POLICY_VERSION,
            "track": "retrospective",
            "final_test": "sealed",
            **FIXTURE.config(),
            "rain_threshold_mm": RAIN_EVENT_MM,
            "dataset_sha256": digest,
            "archive_acquired_by_utc": acquired.isoformat(),
        }
        with benchmarks.stage_at(path) as stage:
            model = stage / benchmarks.MODEL_FILES[family]
            if model.suffix == ".json":
                write_snapshot(model, {"config": config})
            else:
                model.write_bytes(b"fixture weights, never deserialized")
            write_snapshot(
                stage / benchmarks.REPORT,
                {
                    "config": config,
                    "validation": {
                        output: {"horizons": {h: {} for h in HORIZONS}} for output in OUTPUTS
                    },
                },
            )
            names = benchmarks.MODELS[family]
            with gzip.open(
                stage / benchmarks.PREDICTIONS, "wt", newline="", encoding="utf-8"
            ) as stream:
                writer = csv.writer(stream)
                columns = ["climatology_group"] if family == "baselines" else []
                writer.writerow([*benchmarks.KEYS, "proxy_target", *names, *columns])
                for output in OUTPUTS:
                    for horizon in HORIZONS:
                        for hour in issue_hours(FIXTURE.comparison, horizon):
                            valid = hour + horizon * HOUR
                            target = targets[valid][output]
                            writer.writerow(
                                [
                                    CITY,
                                    output,
                                    horizon,
                                    utc_key(hour),
                                    utc_key(valid),
                                    target,
                                    *([target] * len(names)),
                                    *(["fixture"] if columns else []),
                                ]
                            )
            identity = benchmarks.publish(path, stage, family, archive, comparison=parent)
        parent = benchmarks.resolve(path, family, expected_id=identity)
    return parent


def test_fixture_training_publication_determinism_and_isolation(tmp_path, monkeypatch):
    source = tmp_path / "inputs" / "archive.json"
    source.parent.mkdir()
    manifest = source.with_name("manifest.json")
    write_snapshot(source, archive_fixture())
    write_snapshot(
        manifest,
        {
            "dataset_sha256": checksum(source),
            "acquisition_runs": [
                {"requests": 1, "status": "complete", "finished_at_utc": utc_key(ACQUIRED)}
            ],
        },
    )
    root = tmp_path / "benchmarks"
    parent = publish_fixture_parents(root, source, manifest)
    output = root / "lstm"
    args = SimpleNamespace(
        history=source,
        manifest=manifest,
        benchmarks=root,
        parent_id=parent.reference["id"],
        output_dir=output,
    )
    times = []
    real_calibration = lstm_report.fit_calibrator
    real_predict = lstm_report.predict
    calibration_spans = []

    def record_calibration(logits, targets):
        calibration_spans.append(len(targets))
        return real_calibration(logits, targets)

    def check_partition(model, prepared, split, keys, **kwargs):
        assert split in FIXTURE.partitions[1:4]
        assert keys.valid.max() < prepared.history.index(split.end)
        return real_predict(model, prepared, split, keys, **kwargs)

    monkeypatch.setattr(lstm_report, "fit_calibrator", record_calibration)
    monkeypatch.setattr(lstm_report, "predict", check_partition)
    for _ in range(2):
        started = perf_counter()
        with PeakMemory() as memory:
            lstm_report.run(args, memory, FIXTURE)
        elapsed = perf_counter() - started
        bundle = benchmarks.resolve(output, "lstm")
        times.append((bundle.reference["id"], elapsed, memory.peak))
    assert times[0][0] == times[1][0] or (
        benchmarks.resolve(output, "lstm", expected_id=times[0][0]).predictions
        == bundle.predictions
    )
    first = benchmarks.resolve(output, "lstm", expected_id=times[0][0])
    model1, stats1, cal1 = lstm_report.load_model(first.path)
    model2, stats2, cal2 = lstm_report.load_model(bundle.path)
    assert isinstance(model2, ForecastLSTM)
    assert stats1 == stats2 and cal1 == cal2
    for name, weight in model1.state_dict().items():
        torch.testing.assert_close(weight, model2.state_dict()[name], rtol=0, atol=0)
    report = json.loads((bundle.path / benchmarks.REPORT).read_bytes())
    for name in CANDIDATES:
        history = report["training"]["candidates"][name]["training_history"]
        assert len(history) == EPOCHS and all(np.isfinite(row["loss"]) for row in history)
    assert bundle.manifest["comparison"] == parent.reference
    assert bundle.manifest["coverage"]["keys"] == 8 * sum(48 - h for h in HORIZONS)
    assert report["reloaded_keys"] == bundle.manifest["coverage"]["keys"]
    assert all(value["aggregate"]["plus_24_hours"] for value in report["validation"].values())
    assert len(calibration_spans) == 4 and set(calibration_spans) == {sum(40 - h for h in HORIZONS)}
    assert benchmarks.main(["verify", "--family", "lstm", "--output-dir", str(output)]) == 0
    print(
        "LSTM fixture seconds and peak bytes:",
        [(round(s, 3), b) for _, s, b in times],
        "candidate seconds:",
        report["runtime"]["candidate_seconds"],
    )

    pointer = (output / benchmarks.POINTER).read_bytes()

    def interrupt(*args):
        raise KeyboardInterrupt

    with monkeypatch.context() as fault:
        fault.setattr(lstm_report, "train_candidates", interrupt)
        with PeakMemory() as memory, pytest.raises(KeyboardInterrupt):
            lstm_report.run(args, memory, FIXTURE)
    assert (output / benchmarks.POINTER).read_bytes() == pointer

    real_write = benchmarks.write_snapshot

    def fail_pointer(path, data):
        if path == output / benchmarks.POINTER:
            raise OSError("fixture pointer failure")
        real_write(path, data)

    with monkeypatch.context() as fault:
        fault.setattr(benchmarks, "write_snapshot", fail_pointer)
        with PeakMemory() as memory, pytest.raises(OSError, match="fixture pointer"):
            lstm_report.run(args, memory, FIXTURE)
    assert (output / benchmarks.POINTER).read_bytes() == pointer
    assert benchmarks.resolve(output, "lstm").reference == bundle.reference

    baseline = benchmarks.resolve(root / "baselines", "baselines")
    baseline_model = baseline.path / benchmarks.MODEL_FILES["baselines"]
    contents = baseline_model.read_bytes()
    baseline_model.write_bytes(contents + b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        benchmarks.verify_ancestors(bundle, root)
    baseline_model.write_bytes(contents)

    weights = bundle.path / benchmarks.LSTM_WEIGHTS
    weights.write_bytes(weights.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="digest"):
        lstm_report.load_model(bundle.path)
