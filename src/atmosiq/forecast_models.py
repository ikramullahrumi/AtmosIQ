"""Inference adapters for the pinned research models and verified operational inputs."""

import json

import numpy as np

from atmosiq.domain import CALM_WIND_LIMIT
from atmosiq.evaluation import DIRECTION, RAIN, ForecastKey
from atmosiq.features import FEATURE_LOOKBACK, METRICS, feature_row, physical_value
from atmosiq.forecast import SPEED, ModelUnavailable, capture_identity, reference
from atmosiq.forest_features import CROSS_COLUMNS, TARGET_COLUMNS, calendar_row
from atmosiq.lstm_data import OBSERVATION_COLUMNS, OBSERVATIONS, SEQUENCE, History
from atmosiq.model_selection import document_hash
from atmosiq.random_forest import constrain
from atmosiq.sarimax import FilterState, fourier, regressors
from atmosiq.solar import solar_elevation
from atmosiq.targets import HORIZONS
from atmosiq.time import HOUR, timestamp

WEATHER_ANCHOR = "temperature_2m"


def calendar(start, count):
    return np.asarray(
        [
            calendar_row(valid, solar_elevation(valid), solar_elevation(valid - HOUR))
            for valid in (start + index * HOUR for index in range(count))
        ],
        dtype=np.float32,
    )


def history_records(inputs, start):
    return [
        record
        for step in range((inputs.issue.issue - start) // HOUR + 1)
        for field in METRICS
        if (record := inputs.historical(field, start + step * HOUR)) is not None
    ]


def required(inputs, field, when, reason):
    record = inputs.historical(field, when)
    if record is None or physical_value(field, record.value) is None:
        raise ModelUnavailable(reason)
    return record


def provenance(records):
    return tuple(sorted({reference(row) for row in records}))


def direction(inputs, valid):
    bearing = inputs.historical(DIRECTION, valid)
    speed = inputs.historical(SPEED, valid)
    if (
        bearing is None
        or speed is None
        or capture_identity(bearing) != capture_identity(speed)
        or physical_value(SPEED, speed.value) is None
        or speed.value < CALM_WIND_LIMIT
    ):
        return None
    value = physical_value(DIRECTION, bearing.value)
    return None if value is None else value % 360


def forest_forecast(saved, output, inputs):
    origin = inputs.issue.issue
    required(inputs, WEATHER_ANCHOR, origin, "compatible_era5_history_unavailable")
    required(inputs, "us_aqi", origin, "compatible_cams_history_unavailable")
    records = history_records(inputs, origin - FEATURE_LOOKBACK * HOUR)
    fields = feature_row(records, origin, inputs.issue.cutoff)["features"]
    rh, temp, speed, aqi = (
        fields[key] for key in ("relative_humidity_2m", WEATHER_ANCHOR, SPEED, "us_aqi")
    )
    fields.update(
        zip(
            CROSS_COLUMNS,
            (
                None if rh is None or temp is None else rh * temp / 100,
                None if rh is None or speed is None else rh * speed / 100,
                None if speed is None or aqi is None else aqi / (1 + speed),
            ),
            strict=True,
        )
    )
    forest = saved["models"][output]
    names = tuple(saved["schema"]["ordered_names"])
    if tuple(forest.feature_names) != names:
        raise ValueError("fitted forest feature order differs from its saved schema")
    origin_values = [fields[name] for name in names[: -len(TARGET_COLUMNS) - 1]]
    features = np.asarray(
        [
            [*origin_values, horizon, *target]
            for horizon, target in zip(HORIZONS, calendar(origin + HOUR, 24), strict=True)
        ],
        dtype=np.float32,
    )
    values, _ = constrain(output, forest.predict(features))
    return dict(zip(HORIZONS, map(float, values), strict=True)), provenance(records)


def lstm_forecast(saved, output, inputs):
    import torch

    from atmosiq.lstm import decode
    from atmosiq.lstm_data import PreparedHistory
    from atmosiq.random_forest import Keys

    origin = inputs.issue.issue
    start = origin - (SEQUENCE - 1) * HOUR
    required(inputs, "us_aqi", origin, "compatible_cams_history_unavailable")
    required(inputs, "uv_index", origin, "compatible_gfs_uv_history_unavailable")
    records = history_records(inputs, start)
    matrix = np.full((SEQUENCE + 24, len(OBSERVATION_COLUMNS)), np.nan)
    present = np.zeros(len(matrix), dtype=bool)
    for index in range(SEQUENCE):
        valid = start + index * HOUR
        required(inputs, WEATHER_ANCHOR, valid, "compatible_48_hour_era5_history_unavailable")
        for col, field in enumerate(OBSERVATIONS):
            record = inputs.historical(field, valid)
            if record is not None and record.value is not None:
                value = physical_value(field, record.value)
                if value is not None:
                    matrix[index, col] = value
        if (bearing := direction(inputs, valid)) is not None:
            angle = np.deg2rad(bearing)
            matrix[index, -2:] = np.sin(angle), np.cos(angle)
        present[index] = True
    history = History(start, matrix, present, calendar(start, len(matrix)), {})
    model, stats, calibrator = saved
    data = PreparedHistory.from_stats(history, stats)
    positions = np.array([SEQUENCE - 1])
    sequence, future = data.inputs(positions, len(matrix))
    keys = Keys(np.repeat(positions, 24), np.asarray(list(HORIZONS)))
    with torch.inference_mode():
        raw = model(torch.from_numpy(sequence), torch.from_numpy(future))[0].numpy()
    values, _, _ = decode(raw, keys, history, stats, calibrator, comparison=True)
    return dict(zip(HORIZONS, map(float, values[output]), strict=True)), provenance(records)


def sarimax_forecast(saved, output, inputs):
    origin = inputs.issue.issue
    start = timestamp(saved["config"]["state_replay_start_utc"])
    count = (origin - start) // HOUR + 1
    if count < 1:
        raise ModelUnavailable("issue_precedes_saved_filter_state")
    channel = saved["models"][output]
    state = FilterState.restore(channel["state"])
    records = [
        required(inputs, SPEED, start + hour * HOUR, "compatible_filter_replay_history_unavailable")
        for hour in range(count)
    ]
    offsets = regressors(fourier(start, count + 24), channel["order"]) @ state.coefficients
    for record, offset in zip(records, offsets[:count], strict=True):
        state.advance(record.value, float(offset))
    raw = state.forecast_design() @ state.mean + offsets[count:]
    values = np.maximum(raw, 0)
    history_id = document_hash(provenance(records))
    trace = (f"era5_weather:filter_history:{count}:{history_id}",)
    return dict(zip(HORIZONS, map(float, values), strict=True)), trace


def load_family(family, directory):
    """Deserialize only after the caller verifies the pinned package digests."""
    if family == "random_forest":
        import joblib

        fitted = joblib.load(directory / "model.joblib")
        # Serialized estimators retain their weights. Fixed reduction order stabilizes replay.
        for forest in fitted["models"].values():
            forest.estimator.n_jobs = 1
            if forest.intensity is not None:
                forest.intensity.n_jobs = 1
        return fitted
    if family == "lstm":
        import torch

        from atmosiq.lstm_report import load_model

        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        return load_model(directory)
    if family == "sarimax":
        return json.loads((directory / "model.json").read_bytes())
    from atmosiq.model_cost import climate_model

    return climate_model(directory / "climatology.json")


ADAPTERS = {"random_forest": forest_forecast, "lstm": lstm_forecast, "sarimax": sarimax_forecast}


def fixture_predictions(family, directory):
    """Small fixed probe for a byte-verified package round trip."""
    data = load_family(family, directory)
    if family == "random_forest":
        return [
            float(model.predict(np.zeros((1, len(model.feature_names)), dtype=np.float32))[0])
            for name, model in data["models"].items()
            if name in ("us_aqi", "precipitation")
        ]
    if family == "lstm":
        import torch

        from atmosiq.lstm_data import FUTURE_COLUMNS, SEQUENCE_COLUMNS

        with torch.inference_mode():
            return (
                data[0](
                    torch.zeros(1, SEQUENCE, len(SEQUENCE_COLUMNS)),
                    torch.zeros(1, 24, len(FUTURE_COLUMNS)),
                )
                .flatten()
                .tolist()
            )
    if family == "sarimax":
        state = FilterState.restore(data["models"][SPEED]["state"])
        return (state.forecast_design() @ state.mean).tolist()
    issue = timestamp("2026-07-07T12:00:00Z")
    return [data.predict(ForecastKey(issue, output, 24))[0] for output in (SPEED, RAIN)]
