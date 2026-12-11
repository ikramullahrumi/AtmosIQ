import json
from datetime import UTC, datetime

import numpy as np
import pytest
from statsmodels.tsa.statespace.sarimax import SARIMAX

from atmosiq import sarimax_report as report
from atmosiq.evaluation import DIRECTION, RAIN
from atmosiq.ingestion.operational import HOUR
from atmosiq.sarimax import (
    CHANNELS,
    PRECIPITATION,
    SPEED,
    STEPS,
    FilterState,
    bearings,
    choose_candidate,
    constrain,
    fourier,
    regressors,
    rolling,
)
from atmosiq.targets import OUTPUTS, SPLITS

ORIGIN = datetime(2026, 6, 1, tzinfo=UTC)


@pytest.mark.parametrize("order", [(0, 0, 0), (1, 0, 0), (1, 1, 1)])
def test_stream_matches_statsmodels_with_known_exog_and_missing_data(order):
    n = 72
    valid = np.linspace(15, 20, 32)
    valid[1] = np.nan
    train = np.linspace(8, 18, n) + np.sin(np.arange(n))
    train_exog = regressors(fourier(ORIGIN - n * HOUR, n), order)
    validation_exog = regressors(fourier(ORIGIN, len(valid) + STEPS), order)
    params = [0.1] * train_exog.shape[1] + [0.45] * order[0] + [-0.15] * order[2] + [0.7]
    library = SARIMAX(train, exog=train_exog, order=order, trend="n").filter(params)
    state = FilterState.from_result(library).snapshot()
    restored = json.loads(json.dumps(state, allow_nan=False))
    actual = rolling(FilterState.restore(restored), valid, validation_exog)
    np.testing.assert_array_equal(
        actual, rolling(FilterState.restore(state), valid, validation_exog)
    )
    for index in range(4):
        library = library.extend(valid[index : index + 1], exog=validation_exog[index : index + 1])
        expected = library.get_forecast(STEPS, exog=validation_exog[index + 1 : index + 1 + STEPS])
        np.testing.assert_allclose(actual[index], expected.predicted_mean, rtol=1e-7, atol=1e-7)
    mutated = valid.copy()
    mutated[4:] = 99
    np.testing.assert_array_equal(
        actual[:4], rolling(FilterState.restore(state), mutated, validation_exog)[:4]
    )
    assert np.isfinite(actual[-2, 0]) and np.isnan(actual[-2, 1:]).all()
    assert np.isnan(actual[-1]).all()


def test_physical_constraints_and_wind_masks():
    candidates = np.array([-1.0, 0.0, 0.2, 1.0, 1.3, np.nan])
    rain, clipped = constrain(RAIN, candidates, {})
    np.testing.assert_array_equal(rain, [0, 0, 0.2, 1, 1, np.nan])
    np.testing.assert_array_equal(clipped, [True, False, False, False, True, False])
    precipitation, _ = constrain(
        PRECIPITATION,
        np.array([-1.0, 0.0, np.log1p(2)]),
        {"precipitation_correction": {"factor": 1}},
    )
    np.testing.assert_allclose(precipitation, [0, 0, 2])
    for channel, raw, expected in (
        ("us_aqi", 650, 650),
        ("temperature_2m", -400, -273.15),
        ("relative_humidity_2m", 150, 100),
        ("uv_index", -0.5, 0),
        (SPEED, -2, 0),
    ):
        assert constrain(channel, np.array([raw]), {})[0][0] == expected
    directions = bearings(
        np.array([0.0, -0.01, 0.0, 1.0]),
        np.array([1.0, 1.0, 0.0, 0.0]),
        np.array([2.0, 2.0, 2.0, 0.9]),
    )
    assert directions[0] == 0 and 359 < directions[1] < 360 and np.isnan(directions[2:]).all()


def test_candidate_fallback_uses_only_training_and_counts_pilot(monkeypatch):
    train = {channel: np.ones(300) for channel in CHANNELS}
    validation = {channel: np.ones(200) * 0.5 for channel in CHANNELS}
    calls = []

    def fit(channel, values, calendar, order):
        assert values is train[channel] and len(calendar) == len(values)
        calls.append((channel, order))
        converged = order == (0, 0, 0)
        artifact = {
            "order": order,
            "parameters": {"constant": 0.5},
            "precipitation_correction": {"factor": 1},
        }
        return artifact if converged else None, {
            "order": order,
            "fit_seconds": 0.1,
            "converged": converged,
        }

    monkeypatch.setattr(report, "fit_candidate", fit)
    monkeypatch.setattr(
        report,
        "predict",
        lambda channel, artifact, values, calendar: np.full((len(values), STEPS), 0.5),
    )
    models, _, runtime = report.select_models(
        train, validation, fourier(ORIGIN, 300), fourier(ORIGIN, 224)
    )
    assert len(calls) == runtime["total_fits"] == 27
    assert len(set(calls)) == 27 and runtime["pilot_fits"] == 3
    assert all(model["order"] == (0, 0, 0) for model in models.values())
    with pytest.raises(ValueError, match="no converged"):
        choose_candidate([])


def test_validation_exposes_eight_outputs_and_keeps_final_test_out(monkeypatch):
    first_test = SPLITS[2].start
    validate = SPLITS[1].start
    sample = {
        "records": [
            {"timestamp_utc": validate.isoformat()},
            {"timestamp_utc": first_test.isoformat(), "bad": 99},
        ]
    }
    monkeypatch.setattr(report, "proxy_targets", lambda snapshot, *cutoffs: snapshot["records"])
    assert report.research_inputs(sample, first_test + HOUR) == sample["records"][:1]
    models = {name: {"precipitation_correction": {"factor": 1}} for name in CHANNELS}
    validation = {name: np.array([1.0, 2.0, 3.0]) for name in CHANNELS}
    monkeypatch.setattr(report, "predict", lambda *args: np.full((3, STEPS), 2.0))
    values, _ = report.validation_predictions(models, validation, fourier(validate, 3 + STEPS))
    assert values.keys() == OUTPUTS.keys()
    assert all(series.shape == (3, 24) for series in values.values())
    assert np.all(values[DIRECTION] == 45)
