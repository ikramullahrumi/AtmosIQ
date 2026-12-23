import csv
import io
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from hashlib import sha256

import pytest

from atmosiq import baseline_report
from atmosiq.baselines import fit_climatology, persistence, proxy_counts, proxy_targets
from atmosiq.evaluation import DIRECTION, RAIN, ForecastKey, aggregate_horizons, evaluate_group
from atmosiq.features import Record
from atmosiq.ingestion.operational import HOUR
from atmosiq.ingestion.providers.historical_sources import AQI, UV, WEATHER
from atmosiq.targets import OUTPUTS, SPLITS, Split, load_archive

TRAIN, VALIDATION, TEST = SPLITS
ARCHIVE = datetime(2026, 12, 9, tzinfo=UTC)
TEMP = "temperature_2m"


def test_frozen_archive_checksums_and_availability_are_separate_from_publication(tmp_path):
    data = b'{"records": []}'
    history = tmp_path / "history.json"
    history.write_bytes(data)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "dataset_sha256": sha256(data).hexdigest(),
                "acquisition_runs": [
                    {"status": "complete", "requests": 1, "finished_at_utc": ARCHIVE.isoformat()}
                ],
            }
        )
    )
    assert load_archive(history, manifest) == ({"records": []}, sha256(data).hexdigest(), ARCHIVE)
    with pytest.raises(ValueError, match="unavailable"):
        proxy_targets({}, ARCHIVE, ARCHIVE - HOUR)
    history.write_bytes(data + b"\n")
    with pytest.raises(ValueError, match="differs from"):
        load_archive(history, manifest)


def test_legacy_archive_ignores_replays_and_keeps_ambiguous_completion_unknown(tmp_path):
    history, manifest = tmp_path / "history.json", tmp_path / "manifest.json"
    history.write_bytes(b'{"records": []}')
    initial = {"status": "complete", "requests": 2, "finished_at_utc": ARCHIVE.isoformat()}
    replay = {
        "status": "complete", "requests": 0,
        "finished_at_utc": (ARCHIVE + timedelta(days=2)).isoformat(),
    }
    metadata = {
        "dataset_sha256": sha256(history.read_bytes()).hexdigest(),
        "acquisition_runs": [initial, replay, replay],
    }
    manifest.write_text(json.dumps(metadata), encoding="utf-8")
    assert load_archive(history, manifest)[2] == ARCHIVE
    for ambiguous in (
        [replay], [initial, {**replay, "requests": 1}], [initial, {"status": "complete"}]
    ):
        manifest.write_text(
            json.dumps({**metadata, "acquisition_runs": ambiguous}), encoding="utf-8"
        )
        assert load_archive(history, manifest)[2] is None
    manifest.write_text(json.dumps({**metadata, "legacy_acquisition_evidence": "unbound"}))
    assert load_archive(history, manifest)[2] is None
    manifest.write_text(json.dumps({**metadata, "acquisition_runs": None}))
    with pytest.raises(ValueError, match="invalid archive provenance"):
        load_archive(history, manifest)


def test_research_policy_checks_products_and_masks_calm_wind():
    sources = WEATHER, UV, AQI
    fields = {name: source.name for source in sources for name in source.fields}
    units = {
        name: (spec[0] or "dimensionless")
        for source in sources
        for name, spec in source.fields.items()
    }
    provenance = {
        source.name: [{"model": source.model, "record_type": source.record_type}]
        for source in sources
    }
    valid = TRAIN.start + HOUR
    sample = {
        "timestamp_utc": valid.isoformat(),
        "rain": 0.1,
        "precipitation": 4,
        "wind_speed_10m": 0,
        DIRECTION: 65,
    }
    snapshot = {
        "field_sources": fields,
        "units": units,
        "source_provenance": provenance,
        "records": [sample],
    }
    targets, matrix = proxy_targets(snapshot, ARCHIVE, ARCHIVE)
    assert set(matrix) == OUTPUTS.keys()
    assert matrix["uv_index"]["track"] == "retrospective"
    assert matrix["us_aqi"]["source"] == AQI.name
    assert targets[valid][RAIN] == 1 and targets[valid]["precipitation"] == 4
    assert targets[valid][DIRECTION] is None
    provenance[UV.name][0]["model"] = "different_product"
    with pytest.raises(ValueError, match="unapproved product"):
        proxy_targets(snapshot, ARCHIVE, ARCHIVE)


def test_climatology_uses_only_training_and_all_levels_of_fallback():
    first = datetime(2025, 9, 1, 12, tzinfo=UTC)
    training = {
        first: {TEMP: 20, RAIN: 0, DIRECTION: 359},
        first + timedelta(days=1): {TEMP: 24, RAIN: 1, DIRECTION: 1},
        TRAIN.start: {TEMP: 222},
    }
    fit = fit_climatology(
        {**training, VALIDATION.start: {TEMP: 88}, TEST.start: {TEMP: 99}}, min_samples=2
    )
    assert fit.snapshot() == fit_climatology(training, min_samples=2).snapshot()
    assert fit.predict(ForecastKey(first - HOUR, TEMP, 1)) == (22, "month_hour")
    assert fit.predict(ForecastKey(first - HOUR, RAIN, 1)) == (0.5, "month_hour")
    assert fit.predict(ForecastKey(first - HOUR, DIRECTION, 1)) == (0, "month_hour")
    assert fit.predict(ForecastKey(first.replace(month=10) - HOUR, TEMP, 1)) == (22, "hour")
    assert fit.predict(ForecastKey(first, TEMP, 1)) == (22, "training_wide")
    undefined = fit_climatology(
        {first: {DIRECTION: 0}, first + 24 * HOUR: {DIRECTION: 180}}, min_samples=2
    )
    assert undefined.predict(ForecastKey(first - HOUR, DIRECTION, 1)) == (
        None,
        "no_supported_group",
    )
    assert undefined.groups[DIRECTION][(9, 17)]["missing_reason"] == "undefined_circular_mean"


def test_persistence_enforces_exact_reference_and_track_availability():
    issue = VALIDATION.start
    now = ForecastKey(issue, RAIN, 24)
    old = ForecastKey(issue, RAIN, 1)
    prior = old.valid_time - 24 * HOUR
    values = {issue: {RAIN: 1}, prior: {RAIN: 0}}
    assert persistence(now, track="retrospective", retrospective=values) == 1
    assert persistence(old, track="retrospective", retrospective=values) == 0
    assert persistence(now, track="verified", retrospective=values) is None
    arrived = issue + timedelta(minutes=3)
    observation = Record(
        "rain",
        0.2,
        issue,
        "station",
        "observation",
        arrived,
        arrived,
        evidence="acquisition",
        evidence_ref="receipt",
    )
    records = {issue: {"rain": observation}}
    assert persistence(now, track="verified", records=records) is None
    assert persistence(now, track="verified", records=records, issued_at=arrived) == 1
    assumed = replace(observation, evidence="assumption", evidence_ref="documented lag")
    records = {issue: {"rain": assumed}}
    assert persistence(now, track="verified", records=records, issued_at=arrived) is None
    assert persistence(now, track="assumed", records=records, issued_at=arrived) == 1


def test_persistence_wind_requires_same_source_non_calm_speed():
    issue = VALIDATION.start
    key = ForecastKey(issue, DIRECTION, 24)
    direction = Record(
        DIRECTION,
        360,
        issue,
        "station",
        "observation",
        issue,
        issue,
        evidence="acquisition",
        evidence_ref="receipt",
    )
    speed = replace(direction, field="wind_speed_10m", value=3)
    records = {issue: {DIRECTION: direction, speed.field: speed}}
    assert persistence(key, track="verified", records=records) == 0
    records[issue][speed.field] = replace(speed, value=0)
    assert persistence(key, track="verified", records=records) is None
    records[issue][speed.field] = replace(speed, source="other")
    assert persistence(key, track="verified", records=records) is None


def test_evaluation_pairs_identical_keys_and_checks_rain_probability_bounds():
    first, second, third = [ForecastKey(VALIDATION.start + i * HOUR, RAIN, 1) for i in range(3)]
    targets = {first: 0, second: 1, third: None}
    models = {"climate": {first: 0.5, second: 0.5, third: 0.5}, "prior": {second: 1}}
    result = evaluate_group(RAIN, 1, targets, models)
    assert result["models"]["climate"]["prediction_coverage"] == 1
    assert result["models"]["prior"]["evaluation_coverage"] == 0.5
    assert result["models"]["climate"]["scores"]["brier"] == 0.25
    assert result["paired"]["climate"]["scores"]["brier"] == 0.25
    assert result["paired"]["prior"]["scores"]["brier"] == 0
    assert result["paired"]["prior"]["scores"]["r2"] is None
    with pytest.raises(ValueError, match="probability"):
        evaluate_group(RAIN, 1, targets, {"bad": {first: 1.01}})
    with pytest.raises(ValueError, match="binary target"):
        evaluate_group(RAIN, 1, {first: 0.5}, {"bad": {first: 1}})


def test_wrapped_scores_and_equal_weight_horizon_aggregation():
    first, second = [ForecastKey(VALIDATION.start + i * HOUR, DIRECTION, 1) for i in range(2)]
    wrapped = evaluate_group(
        DIRECTION, 1, {first: 359, second: 1}, {"model": {first: 1, second: 359}}
    )
    scores = wrapped["paired"]["model"]["scores"]
    assert scores == pytest.approx({"rmse": 2, "mae": 2, "circular_r2": -3})
    third = ForecastKey(VALIDATION.start, DIRECTION, 2)
    one = evaluate_group(DIRECTION, 2, {third: 7}, {"model": {third: 7}})
    summary = aggregate_horizons({1: wrapped, 2: one})["paired"]["model"]
    assert summary["scores"]["rmse"] == {"mean": 1, "defined_horizons": 2}
    assert summary["scores"]["circular_r2"] == {"mean": -3, "defined_horizons": 1}


def test_split_counts_and_validation_report_keep_test_scores_sealed(monkeypatch):
    training = {TRAIN.start + HOUR: {TEMP: 20}}
    start = VALIDATION.end - 2 * HOUR
    targets = {
        **training,
        start + HOUR: {TEMP: 25},
        TEST.start: {TEMP: 99},
        TEST.start + HOUR: {TEMP: 100},
    }
    counts = proxy_counts(targets)
    assert counts["validation"]["outputs"][TEMP][1]["eligible_targets"] == 1
    assert counts["test"]["outputs"][TEMP][1]["eligible_targets"] == 1
    monkeypatch.setattr(baseline_report, "VALIDATION", Split("validation", start, VALIDATION.end))
    fit = fit_climatology(targets, min_samples=1)
    csv_file = io.StringIO()
    result = baseline_report.validation_report(targets, fit, csv_file)
    changed = {**targets, TEST.start: {TEMP: 1000}, TEST.start + HOUR: {TEMP: 2000}}
    other_csv = io.StringIO()
    assert result == baseline_report.validation_report(
        changed, fit_climatology(changed, min_samples=1), other_csv
    )
    assert csv_file.getvalue() == other_csv.getvalue()
    rows = list(csv.DictReader(io.StringIO(csv_file.getvalue())))
    assert len(rows) == 8 and {row["horizon_hours"] for row in rows} == {"1"}
    assert result[TEMP]["horizons"][24]["expected_keys"] == 0
