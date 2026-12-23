"""Measure local loading and warm one-origin forecasting on a fixed causal fixture."""

import argparse
import json
import platform
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from atmosiq.baselines import Climatology, persistence
from atmosiq.benchmarks import resolve
from atmosiq.domain import CALM_WIND_LIMIT
from atmosiq.evaluation import DIRECTION, ForecastKey
from atmosiq.explain import ORIGINS, archive_inputs
from atmosiq.forest_features import FEATURE_LOOKBACK, build_grid
from atmosiq.forest_report import predict_validation
from atmosiq.lstm import decode
from atmosiq.lstm_data import PreparedHistory, build_history
from atmosiq.lstm_report import load_model
from atmosiq.model_selection import MODELS_ORDER, PINS, ROOT
from atmosiq.protocol import PROTOCOL
from atmosiq.random_forest import Keys, PeakMemory
from atmosiq.sarimax import (
    CHANNELS,
    SPEED,
    WIND_COS,
    WIND_SIN,
    FilterState,
    bearings,
    constrain,
    fourier,
    proxy_series,
    regressors,
    transformed,
)
from atmosiq.solar import constrain_uv
from atmosiq.targets import HORIZONS, OUTPUTS, Split
from atmosiq.time import HOUR, timestamp

ORIGIN = timestamp(ORIGINS[1])
HOURS = np.array(tuple(HORIZONS))
WARMUPS = 3
REPEATS = 20
FAMILY = {"climatology": "baselines", "persistence": "baselines"}


def climate_model(path):
    payload = json.loads(path.read_bytes())
    groups = {
        output: {
            (row["month"] or 0, row["hour"] if row["hour"] is not None else -1): row for row in rows
        }
        for output, rows in payload["outputs"].items()
    }
    return Climatology(groups, payload["min_samples"])


def baseline_forecast(model, targets):
    forecast = {}
    for output in OUTPUTS:
        values = []
        for horizon in HORIZONS:
            key = ForecastKey(ORIGIN, output, horizon)
            value = (
                model.predict(key)[0]
                if model
                else persistence(key, track="retrospective", retrospective=targets)
            )
            if value is not None and output == "uv_index":
                value = constrain_uv(value, key.valid_time)
            if model and output == DIRECTION:
                speed = forecast[SPEED][horizon - 1]
                if not np.isfinite(speed) or speed < CALM_WIND_LIMIT:
                    value = None
            values.append(value)
        forecast[output] = np.array(values, dtype=float)
    return forecast


def warm_filter(payload, targets):
    start = timestamp(payload["config"]["state_replay_start_utc"])
    elapsed = (ORIGIN - start) // HOUR
    past = proxy_series(targets, Split("warmup", start, ORIGIN + HOUR))
    calendar = fourier(start, elapsed + 25)
    channels = {}
    for name in CHANNELS:
        artifact = payload["models"][name]
        state = FilterState.restore(artifact["state"])
        observed = transformed(name, past[name])
        offsets = regressors(calendar, artifact["order"]) @ state.coefficients
        for value, offset in zip(observed[:-1], offsets[:elapsed], strict=True):
            state.advance(value, offset)
        channels[name] = artifact, state, observed[-1], offsets[elapsed:]
    return channels


def filter_forecast(channels):
    forecast = {}
    for name, (artifact, state, observed, offsets) in channels.items():
        current = FilterState(
            state.mean.copy(),
            state.covariance.copy(),
            state.design,
            state.transition,
            state.process_noise,
            state.observation_variance,
            state.coefficients,
        )
        current.advance(observed, offsets[0])
        raw = current.forecast_design() @ current.mean + offsets[1:]
        forecast[name] = constrain(name, raw, artifact)[0]
    forecast[DIRECTION] = bearings(forecast.pop(WIND_SIN), forecast.pop(WIND_COS), forecast[SPEED])
    forecast["uv_index"] = np.array(
        [
            constrain_uv(value, ORIGIN + horizon * HOUR)
            for horizon, value in zip(HORIZONS, forecast["uv_index"], strict=True)
        ]
    )
    return forecast


def measure(name, bundle, snapshot, targets, peak):
    past = {hour: values for hour, values in targets.items() if hour <= ORIGIN}
    snapshot = {
        **snapshot,
        "records": [
            row for row in snapshot["records"] if timestamp(row["timestamp_utc"]) <= ORIGIN
        ],
    }
    path = bundle.path
    started = perf_counter()
    if name == "climatology":
        model = climate_model(path / "climatology.json")
    elif name == "persistence":
        model = None
    elif name == "sarimax":
        model = json.loads((path / "model.json").read_bytes())
    elif name == "random_forest":
        model = joblib.load(path / "model.joblib")
    else:
        model = load_model(path)
    load_seconds = perf_counter() - started if name != "persistence" else 0.0

    started = perf_counter()
    if name in FAMILY:

        def predict():
            return baseline_forecast(model, past)
    elif name == "sarimax":
        channels = warm_filter(model, past)

        def predict():
            return filter_forecast(channels)
    elif name == "random_forest":
        grid = build_grid(snapshot, past, ORIGIN - FEATURE_LOOKBACK * HOUR, ORIGIN + 25 * HOUR)
        if model["schema"] != grid.schema:
            raise ValueError("forest fixture does not match the fitted schema")
        keys = Keys(np.full(len(HOURS), grid.index(ORIGIN)), HOURS)

        def predict():
            return predict_validation(
                grid, keys, model["models"], model["config"]["uv_deep_night_zero"]
            )[0]
    else:
        network, stats, calibrator = model
        history = build_history(snapshot, past, PROTOCOL)
        data = PreparedHistory.from_stats(history, stats)
        origins = np.array([history.index(ORIGIN)])
        keys = Keys(np.repeat(origins, len(HOURS)), HOURS)
        sequence, future = data.inputs(origins, history.index(PROTOCOL.comparison.end))

        @torch.inference_mode()
        def predict():
            raw = network(torch.from_numpy(sequence), torch.from_numpy(future))[0].numpy()
            return decode(raw, keys, history, stats, calibrator, comparison=True)[0]

    setup_seconds = perf_counter() - started
    for _ in range(WARMUPS):
        values = predict()
    if set(values) != set(OUTPUTS) or any(len(row) != 24 for row in values.values()):
        raise ValueError("measurement fixture did not produce the complete forecast grid")
    with bundle.rows() as rows:
        expected = {
            (row["output"], int(row["horizon_hours"])): float(row[name]) if row[name] else np.nan
            for row in rows
            if timestamp(row["issue_hour_utc"]) == ORIGIN
        }
    for output, row in values.items():
        reference = [expected[output, horizon] for horizon in HORIZONS]
        np.testing.assert_allclose(row, reference, atol=1e-4, rtol=1e-5)
    timings = []
    for _ in range(REPEATS):
        started = perf_counter()
        predict()
        timings.append(perf_counter() - started)
        peak.update()
    return dict(
        model=name,
        origin_utc=ORIGIN.isoformat(),
        load_seconds=load_seconds,
        prepare_or_replay_seconds=setup_seconds,
        warm_median_seconds=median(timings),
        warm_max_seconds=max(timings),
        process_peak_bytes=peak.peak,
        warmups=WARMUPS,
        repeats=REPEATS,
        platform=platform.platform(),
        verified_forecast_keys=len(expected),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS_ORDER, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--benchmarks", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    try:
        torch.set_num_threads(2)
        with threadpool_limits(limits=2):
            family = FAMILY.get(args.model, args.model)
            bundle = resolve(
                args.benchmarks / family.replace("_", "-"), family, expected_id=PINS[family]
            )
            snapshot, targets = archive_inputs(args.history, args.manifest)
            with PeakMemory() as peak:
                result = measure(args.model, bundle, snapshot, targets, peak)
            result["process_peak_bytes"] = peak.peak
            print(json.dumps(result, indent=2))
    except (OSError, ValueError, AssertionError, KeyError) as error:
        print(f"AtmosIQ cost fixture failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
