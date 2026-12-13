"""Hourly Lahore sequences and training-only preprocessing for the LSTM."""

from dataclasses import dataclass
from datetime import datetime

import numpy as np

from atmosiq.evaluation import DIRECTION, RAIN
from atmosiq.features import physical_value
from atmosiq.forest_features import TARGET_COLUMNS, calendar_row
from atmosiq.protocol import MAX_HORIZON, EvaluationProtocol
from atmosiq.solar import solar_elevation
from atmosiq.targets import HORIZONS, OUTPUTS, Split
from atmosiq.time import HOUR, timestamp

SEQUENCE = 48
PRECIP = "precipitation"
OBSERVATIONS = (
    "us_aqi",
    "temperature_2m",
    PRECIP,
    "rain",
    "relative_humidity_2m",
    "uv_index",
    "wind_speed_10m",
)
OBSERVATION_COLUMNS = (*OBSERVATIONS, "wind_direction_sin", "wind_direction_cos")
SEQUENCE_COLUMNS = (
    *OBSERVATION_COLUMNS,
    *(f"{name}_missing" for name in OBSERVATION_COLUMNS),
    "history_present",
)
FUTURE_COLUMNS = ("horizon_fraction", *TARGET_COLUMNS)
CONTINUOUS = tuple(output for output in OUTPUTS if output not in (RAIN, DIRECTION))
HOURS = np.array(tuple(HORIZONS))
OFFSETS = np.arange(1 - SEQUENCE, 1)


@dataclass
class History:
    start: datetime
    observations: np.ndarray
    present: np.ndarray
    calendar: np.ndarray
    targets: dict

    def index(self, hour: datetime) -> int:
        return (hour - self.start) // HOUR

    def target_feature(self, name: str, valid: np.ndarray) -> np.ndarray:
        return self.calendar[valid, TARGET_COLUMNS.index(name)]

    def night(self, valid: np.ndarray) -> np.ndarray:
        return self.target_feature("target_deep_night", valid).astype(bool)


def build_history(
    snapshot: dict, targets: dict, protocol: EvaluationProtocol, *, end: datetime | None = None
) -> History:
    start = protocol.fit.start
    end = protocol.comparison.end if end is None else end
    if not start < end <= protocol.test.end:
        raise ValueError("LSTM history end is outside the protocol")
    hours = (end - start) // HOUR
    values = np.full((hours, len(OBSERVATION_COLUMNS)), np.nan)
    present = np.zeros(hours, dtype=bool)
    for row in snapshot["records"]:
        hour = timestamp(row["timestamp_utc"])
        if not start <= hour < end:
            continue
        index = (hour - start) // HOUR
        if hour != start + index * HOUR or present[index]:
            raise ValueError("LSTM observations require unique UTC hours")
        direction = targets.get(hour, {}).get(DIRECTION)
        wind = (
            (np.nan, np.nan)
            if direction is None
            else (
                np.sin(np.radians(direction)),
                np.cos(np.radians(direction)),
            )
        )
        values[index] = [*(physical_value(field, row.get(field)) for field in OBSERVATIONS), *wind]
        present[index] = True
    calendar = np.empty((hours, len(TARGET_COLUMNS)), dtype=np.float32)
    outcomes = {output: np.full(hours, np.nan) for output in OUTPUTS}
    previous = solar_elevation(start - HOUR)
    for index in range(hours):
        hour = start + index * HOUR
        elevation = solar_elevation(hour)
        calendar[index] = calendar_row(hour, elevation, previous)
        previous = elevation
        for output, value in targets.get(hour, {}).items():
            if value is not None:
                outcomes[output][index] = value
    return History(start, values, present, calendar, outcomes)


def label_batch(history: History, origins: np.ndarray, split: Split, *, purge_rain=False):
    start, stop = history.index(split.start), history.index(split.end)
    if not 0 <= start < stop <= len(history.present):
        raise ValueError("label partition outside development history")
    valid = origins[:, None] + HOURS
    within = (origins[:, None] >= start) & (valid < stop)
    safe = np.where(within, valid, start)
    labels = np.stack([history.targets[name][safe] for name in OUTPUTS], axis=-1)
    mask = within[:, :, None] & np.isfinite(labels)
    if purge_rain:
        mask[:, :, tuple(OUTPUTS).index(RAIN)] &= origins[:, None] < stop - MAX_HORIZON
    labels[~mask] = np.nan
    return labels.astype(np.float32), mask


def fit_preprocessing(history: History, split: Split) -> dict:
    start, stop = history.index(split.start), history.index(split.end)
    samples = history.observations[start:stop]
    center, scale = [], []
    for column in samples.T:
        finite = column[np.isfinite(column)]
        center.append(float(np.median(finite)) if finite.size else 0.0)
        scale.append(float(finite.std() or 1.0) if finite.size else 1.0)
    labels, mask = label_batch(history, np.arange(start, stop), split, purge_rain=True)
    counts = {output: int(mask[:, :, index].sum()) for index, output in enumerate(OUTPUTS)}
    empty = [output for output, count in counts.items() if not count]
    if empty:
        raise ValueError(f"no fitting targets for {', '.join(empty)}")
    targets = {}
    for output in CONTINUOUS:
        col = tuple(OUTPUTS).index(output)
        values = labels[:, :, col][mask[:, :, col]].astype(float)
        if output == PRECIP:
            values = np.log1p(values)
        targets[output] = {"mean": float(values.mean()), "scale": float(values.std() or 1.0)}
    return {"median": center, "scale": scale, "targets": targets, "eligible_fitting_keys": counts}


@dataclass
class PreparedHistory:
    history: History
    hourly: np.ndarray

    @classmethod
    def from_stats(cls, history: History, stats: dict):
        values = history.observations
        missing = ~np.isfinite(values)
        center, scale = np.array(stats["median"]), np.array(stats["scale"])
        inputs = (np.where(missing, center, values) - center) / scale
        return cls(history, np.column_stack((inputs, missing, history.present)).astype(np.float32))

    def inputs(self, origins: np.ndarray, stop: int) -> tuple[np.ndarray, np.ndarray]:
        indices = origins[:, None] + OFFSETS
        sequence = self.hourly[np.maximum(indices, 0)]
        sequence[indices < 0] = np.asarray(
            [0] * len(OBSERVATION_COLUMNS) + [1] * len(OBSERVATION_COLUMNS) + [0]
        )
        valid = origins[:, None] + HOURS
        calendar = self.history.calendar[np.minimum(valid, stop - 1)]
        calendar[:, :, TARGET_COLUMNS.index("target_solar_elevation")] /= 90
        horizon = np.broadcast_to(HOURS / MAX_HORIZON, valid.shape)
        # Calendar features outside a partition are placeholders for purged keys.
        future = np.concatenate((horizon[:, :, None], calendar), axis=2).astype(np.float32)
        return sequence, future
