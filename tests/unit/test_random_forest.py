import csv
import io
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone

import joblib
import numpy as np
import pytest

from atmosiq import forest_report
from atmosiq.evaluation import DIRECTION, RAIN
from atmosiq.features import METRICS, Record, archive_feature_row, feature_row
from atmosiq.forest_evaluation import KEY_COLUMNS, score_validation
from atmosiq.forest_features import TARGET_COLUMNS, FeatureGrid, build_grid, solar_elevation
from atmosiq.forest_report import (
    development_snapshot,
    night_policy,
    predict_validation,
    rain_partitions,
)
from atmosiq.ingestion.hourly import utc_key
from atmosiq.ingestion.operational import HOUR
from atmosiq.protocol import EvaluationProtocol
from atmosiq.random_forest import (
    PRECIP,
    UV,
    FitLog,
    PeakMemory,
    constrain,
    fit_forest,
    partition_keys,
    train_sample,
)
from atmosiq.targets import HORIZONS, OUTPUTS, SPLITS, Split

START = SPLITS[0].start
SMALL = {"n_estimators": 2, "max_depth": 3, "min_samples_leaf": 2, "max_features": 0.5}


def grid_fixture(n: int) -> FeatureGrid:
    indices = np.arange(n)
    targets = {name: np.asarray(indices % 15 + 1, dtype=float) for name in OUTPUTS}
    targets[RAIN] = (indices % 5 == 0).astype(float)
    targets[PRECIP] = (indices % 13 == 0).astype(float)
    targets[UV][indices % 24 < 6] = 0
    targets[DIRECTION] = np.where(indices % 2, 359.0, 1.0)
    targets["us_aqi"][indices % 37 == 0] = 620
    calendar = np.zeros((n, len(TARGET_COLUMNS)), dtype=np.float32)
    calendar[:, TARGET_COLUMNS.index("target_deep_night")] = indices % 24 < 6
    origin = np.column_stack((indices % 20, np.where(indices % 3, indices % 10, np.nan))).astype(
        np.float32
    )
    names = ["past", "nullable", "horizon_hours", *TARGET_COLUMNS]
    return FeatureGrid(START, origin, calendar, targets, indices % 12 + 1, {"ordered_names": names})


def test_archive_window_reuses_causal_transform_with_explicit_track():
    hour = START + HOUR * 24
    records = [
        Record("temperature_2m", 25 - lag, hour - lag * HOUR, "era5", "reanalysis")
        for lag in range(25)
    ]
    later = replace(records[0], value=1000, valid_at=hour + HOUR)
    result = archive_feature_row(records, hour)
    assert result == archive_feature_row([*records, later], hour)
    features = result["features"]
    assert features["temperature_2m_lag_24h"] == 1
    assert features["temperature_2m_rolling_6h_mean"] == 22.5
    assert features["temperature_2m_change_1h"] == 1
    assert features["temperature_2m_availability"] == "retrospective"
    assert feature_row(records, hour, hour)["features"]["temperature_2m"] is None
    assert (
        feature_row(records, hour, hour, track="retrospective")["features"]["temperature_2m"]
        is None
    )


def test_grid_matrix_future_mutation_and_metadata():
    targets = {}
    snapshot = {
        "field_sources": dict.fromkeys(METRICS, "source"),
        "source_provenance": {"source": [{"record_type": "reanalysis"}]},
        "records": [],
    }
    origin = START + 24 * HOUR
    for i in range(30):
        valid = START + i * HOUR
        snapshot["records"].append({"timestamp_utc": valid.isoformat(), "temperature_2m": 10 + i})
    before = build_grid(snapshot, targets, START, START + 30 * HOUR)
    snapshot["records"][26]["temperature_2m"] = 700
    after = build_grid(snapshot, targets, START, START + 30 * HOUR)
    origins, horizons = np.array([24]), np.array([4])
    np.testing.assert_array_equal(before.matrix(origins, horizons), after.matrix(origins, horizons))
    assert (
        before.schema["columns"]["temperature_2m"]["availability"]
        == "retrospective valid time only"
    )
    assert before.schema["columns"]["target_solar_elevation"]["availability"] == "deterministic"
    assert before.index(origin) == 24


def test_solar_position_noon_midnight_leap_and_timezone():
    noon = datetime(2024, 2, 29, 7, tzinfo=UTC)
    midnight = noon - timedelta(hours=12)
    assert solar_elevation(noon) > 45
    assert solar_elevation(midnight) < -30
    assert solar_elevation(noon) == solar_elevation(noon.astimezone(timezone(timedelta(hours=5))))
    with pytest.raises(ValueError, match="timezone"):
        solar_elevation(noon.replace(tzinfo=None))


def test_solar_access_follows_schema_order():
    grid = grid_fixture(2)
    valid = np.arange(2)
    grid.calendar[:, TARGET_COLUMNS.index("target_solar_elevation")] = [-30, 42]
    expected_night = grid.night(valid)
    grid.calendar = grid.calendar[:, ::-1]
    grid.schema["ordered_names"][-len(TARGET_COLUMNS) :] = reversed(TARGET_COLUMNS)
    np.testing.assert_array_equal(grid.target_feature("target_solar_elevation", valid), [-30, 42])
    np.testing.assert_array_equal(grid.night(valid), expected_night)


def test_sampling_reproducible_and_preserves_horizons_seasons_extremes_and_wet_keys():
    grid = grid_fixture(1000)
    keys = partition_keys(0, 1000)
    a = train_sample(grid, keys, "us_aqi", 4800)
    b = train_sample(grid, keys, "us_aqi", 4800)
    np.testing.assert_array_equal(a.origin, b.origin)
    np.testing.assert_array_equal(a.horizon, b.horizon)
    assert len(a) == 4800
    assert a.origin.max() > 900 and a.origin.min() < 50
    for horizon in HORIZONS:
        valid = a.valid[a.horizon == horizon]
        assert len(valid) == 200 and set(grid.months[valid]) == set(range(1, 13))
        assert (grid.targets["us_aqi"][valid] >= 500).any()
        assert set(grid.targets[PRECIP][valid]) == {0, 1}


def test_chronology_and_calibration_have_a_full_origin_purge():
    fit, cal = rain_partitions(12456, 13128)
    assert cal.origin.min() - fit.origin.max() == 25
    assert fit.valid.max() < cal.origin.min() and cal.valid.max() == 13127
    assert set(cal.horizon) == set(HORIZONS)
    test = SPLITS[2].start
    sample = {
        "records": [
            {"timestamp_utc": (test - HOUR).isoformat()},
            {"timestamp_utc": test.isoformat()},
        ]
    }
    assert development_snapshot(sample)["records"] == sample["records"][:1]
    assert partition_keys(13128, 15336).valid.max() == 15335


def test_output_bounds_and_circular_handling():
    np.testing.assert_array_equal(constrain(RAIN, np.array([-0.1, 0.3, 1.1]))[0], [0, 0.3, 1])
    np.testing.assert_array_equal(constrain("us_aqi", np.array([-1, 625]))[0], [0, 625])
    np.testing.assert_array_equal(
        constrain("relative_humidity_2m", np.array([-10, 120]))[0], [0, 100]
    )
    np.testing.assert_array_equal(constrain(PRECIP, np.array([-1, 0, 3]))[0], [0, 0, 3])
    np.testing.assert_array_equal(
        constrain(UV, np.array([5, 5]), night=np.array([True, False]))[0], [0, 5]
    )
    x = np.array([[0.01, 1], [-0.01, 1], [0, 0], [1, 0]])
    winds, _ = constrain(DIRECTION, x, speed=np.array([4, 4, 4, 0.9]))
    assert 0 < winds[0] < 1 and 359 < winds[1] < 360 and np.isnan(winds[2:]).all()


def test_eight_models_predict_all_horizons_with_missing_features_and_reload(tmp_path):
    grid = grid_fixture(220)
    train = partition_keys(0, 120)
    cal = partition_keys(120, 160)
    valid = partition_keys(160, 220)
    log = FitLog()
    models = {output: fit_forest(grid, train, output, SMALL, log, output) for output in OUTPUTS}
    assert len(log.entries) == 8 and set(valid.horizon) == set(HORIZONS)
    rain = models[RAIN]
    matrix = grid.matrix(valid.origin, valid.horizon)
    before = matrix.copy()
    raw = rain.predict(matrix, raw=True)
    rain.calibrate(grid.matrix(cal.origin, cal.horizon), grid.targets[RAIN][cal.valid])
    rain.calibrated = True
    np.testing.assert_array_equal(matrix, before)
    np.testing.assert_allclose(rain.predict(matrix, raw=True), raw)
    assert night_policy(grid, 120)["enabled"]
    path = tmp_path / "model.joblib"
    joblib.dump(models, path)
    outputs, _, variants = predict_validation(grid, valid, joblib.load(path), True)
    assert outputs.keys() == OUTPUTS.keys() and all(len(x) == len(valid) for x in outputs.values())
    assert np.isfinite(outputs["temperature_2m"]).all()
    assert np.all((variants["sigmoid"] >= 0) & (variants["sigmoid"] <= 1))
    assert (outputs[UV][grid.night(valid.valid)] == 0).all()
    expected = predict_validation(grid, valid, models, True)[0]
    for name in OUTPUTS:
        np.testing.assert_allclose(outputs[name], expected[name], equal_nan=True)


def test_common_key_evaluation_rejects_mismatched_benchmark():
    grid = grid_fixture(5)
    keys = partition_keys(0, 5)
    predictions = {out: grid.targets[out][keys.valid].copy() for out in OUTPUTS}
    flags = {out: np.zeros(len(keys), dtype=bool) for out in OUTPUTS}
    baseline = []
    for output in OUTPUTS:
        for i in range(len(keys)):
            actual = str(predictions[output][i])
            identity = (
                "lahore",
                output,
                str(keys.horizon[i]),
                utc_key(START + int(keys.origin[i]) * HOUR),
                utc_key(START + int(keys.valid[i]) * HOUR),
            )
            baseline.append(
                {
                    **dict(zip(KEY_COLUMNS, identity, strict=True)),
                    **dict.fromkeys(
                        ("proxy_target", "climatology", "persistence", "sarimax"), actual
                    ),
                }
            )
    baseline[0]["persistence"] = ""
    result = score_validation(
        grid, keys, predictions, flags, {}, iter(baseline), csv.writer(io.StringIO())
    )
    h1 = result["us_aqi"]["horizons"][1]
    assert h1["paired"]["random_forest"]["count"] == 3
    assert h1["models"]["random_forest"]["predicted"] == 4
    baseline[0]["valid_time_utc"] = "wrong"
    with pytest.raises(ValueError, match="key mismatch"):
        score_validation(
            grid, keys, predictions, flags, {}, iter(baseline), csv.writer(io.StringIO())
        )


def test_declared_forest_fits_keep_calibration_and_comparison_disjoint(monkeypatch):
    grid = grid_fixture(340)

    def split(name, start, end):
        return Split(name, START + start * HOUR, START + end * HOUR)

    protocol = EvaluationProtocol(
        split("train", 0, 120),
        split("calibration", 120, 180),
        split("selection", 180, 240),
        split("validation", 240, 300),
        split("test", 300, 340),
    )
    monkeypatch.setattr(forest_report, "PROTOCOL", protocol)
    monkeypatch.setattr(forest_report, "CONFIGS", (SMALL, {**SMALL, "max_depth": 4}))
    fit_forest_original = forest_report.fit_forest
    calibrate_original = forest_report._calibrate
    calibration_keys = []

    def fit(g, keys, output, *args, **kwargs):
        assert keys.valid.max() < 120
        if output == RAIN:
            assert keys.origin.max() < 96
        return fit_forest_original(g, keys, output, *args, **kwargs)

    def calibrate(model, grid, calibration, selection):
        assert calibration.origin.min() == 120 and calibration.valid.max() == 179
        assert selection.origin.min() == 180 and selection.valid.max() == 239
        calibration_keys.append(len(calibration))
        return calibrate_original(model, grid, calibration, selection)

    monkeypatch.setattr(forest_report, "fit_forest", fit)
    monkeypatch.setattr(forest_report, "_calibrate", calibrate)
    log = FitLog()
    models, result = forest_report.fit_models(grid, log, PeakMemory(), 6000)
    assert result["status"] == "complete"
    assert models.keys() == OUTPUTS.keys()
    assert list(result["selection"][PRECIP]) == ["compact", "expanded", "hurdle"]
    assert len(log.entries) == 18 and len(calibration_keys) == 2
    assert all(
        sum(bool(row.get("selected")) for row in runs.values()) == 1
        for runs in result["selection"].values()
    )
