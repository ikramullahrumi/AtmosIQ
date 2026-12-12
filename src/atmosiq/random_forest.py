"""Direct horizon-conditioned forests with training-only preprocessing and calibration."""

from dataclasses import dataclass
from threading import Event, Thread
from time import perf_counter

import numpy as np
import psutil
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

from atmosiq.domain import CALM_WIND_LIMIT, FIELDS
from atmosiq.evaluation import DIRECTION, RAIN
from atmosiq.forest_features import FeatureGrid
from atmosiq.targets import HORIZONS, OUTPUTS

SEED = 20261211
MAX_ROWS = 120_000
FIT_LIMIT = 18
PRIMARY_ROWS = 60_000
PRECIP = "precipitation"
UV = "uv_index"
SPEED = "wind_speed_10m"
MIN_DIRECTION_NORM = 1e-8
CONFIGS = (
    {"n_estimators": 36, "max_depth": 11, "min_samples_leaf": 20, "max_features": 0.5},
    {"n_estimators": 64, "max_depth": 15, "min_samples_leaf": 12, "max_features": 0.65},
)


@dataclass(frozen=True)
class Keys:
    origin: np.ndarray
    horizon: np.ndarray

    @property
    def valid(self) -> np.ndarray:
        return self.origin + self.horizon

    def __len__(self) -> int:
        return len(self.origin)

    def subset(self, indices) -> "Keys":
        return Keys(self.origin[indices], self.horizon[indices])


def partition_keys(start: int, end: int, *, origin_end: int | None = None) -> Keys:
    groups = [
        np.arange(
            start, min(end - h, origin_end if origin_end is not None else end), dtype=np.int32
        )
        for h in HORIZONS
    ]
    return Keys(
        np.concatenate(groups), np.repeat(np.arange(1, 25, dtype=np.int32), list(map(len, groups)))
    )


def _stratified(indices: np.ndarray, strata: np.ndarray, quota: int, rng) -> np.ndarray:
    if len(indices) <= quota:
        return indices
    _, inverse, counts = np.unique(strata, return_inverse=True, return_counts=True)
    if quota < len(counts):
        raise ValueError("sample budget cannot represent every observed stratum")
    capacity = counts - 1
    shares = capacity * ((quota - len(counts)) / capacity.sum())
    extra = np.floor(shares).astype(int)
    remainder = quota - len(counts) - int(extra.sum())
    largest = np.argsort(-(shares - extra), kind="stable")[:remainder]
    extra[largest] += 1
    return np.sort(
        np.concatenate(
            [
                rng.choice(indices[inverse == group], size=1 + count, replace=False)
                for group, count in enumerate(extra)
            ]
        )
    )


def train_sample(grid: FeatureGrid, keys: Keys, output: str, limit: int = PRIMARY_ROWS) -> Keys:
    if not 24 <= limit <= MAX_ROWS:
        raise ValueError("training row limit is outside the approved budget")
    rng = np.random.default_rng(SEED)
    valid = keys.valid
    # Group by month and conditions at training label time. Keep these labels out of X.
    aqi = np.digitize(grid.targets["us_aqi"][valid], (200, 500))
    thermal = np.digitize(grid.targets["temperature_2m"][valid], (15, 30))
    wet = grid.targets[PRECIP][valid] > 0
    strata = ((grid.months[valid].astype(int) * 3 + aqi) * 3 + thermal) * 2 + wet
    eligible = np.isfinite(grid.targets[output][valid])
    selected = []
    for horizon in HORIZONS:
        indices = np.flatnonzero(eligible & (keys.horizon == horizon))
        selected.append(_stratified(indices, strata[indices], limit // 24, rng))
    return keys.subset(np.concatenate(selected))


def sample_summary(grid: FeatureGrid, keys: Keys, output: str) -> dict:
    valid = keys.valid
    return {
        "rows": len(keys),
        "month_counts": np.bincount(grid.months[valid], minlength=13)[1:].tolist(),
        "horizon_counts": np.bincount(keys.horizon, minlength=25)[1:].tolist(),
        "wet_total_precipitation": int(np.count_nonzero(grid.targets[PRECIP][valid] > 0)),
        "liquid_rain_events": int(np.count_nonzero(grid.targets[RAIN][valid] == 1)),
        "aqi_at_least_500": int(np.count_nonzero(grid.targets["us_aqi"][valid] >= 500)),
        "target": output,
    }


class PeakMemory:
    """Sample process RSS while fit and evaluation share the same process."""

    def __init__(self):
        self.process = psutil.Process()
        self.peak = 0
        self.finished = Event()
        self.thread = Thread(target=self._sample, daemon=True)

    def update(self):
        info = self.process.memory_info()
        self.peak = max(self.peak, info.rss, getattr(info, "peak_wset", 0))

    def _sample(self):
        while not self.finished.wait(0.05):
            self.update()

    def __enter__(self):
        self.update()
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.finished.set()
        self.thread.join()
        self.update()


class FitLog:
    def __init__(self, emit=None):
        self.entries = []
        self.emit = emit

    def fit(self, estimator, x: np.ndarray, y: np.ndarray, label: str):
        if len(self.entries) >= FIT_LIMIT:
            raise ValueError("forest fit budget exhausted")
        entry = {"fit": label, "rows": len(y), "columns": x.shape[1], "status": "started"}
        self.entries.append(entry)
        if self.emit is not None:
            self.emit({"event": "estimator_fit", **entry})
        start = perf_counter()
        try:
            estimator.fit(x, y)
            entry["status"] = "completed"
        except (Exception, KeyboardInterrupt) as error:
            entry.update(status="failed", error_type=type(error).__name__, error=str(error))
            raise
        finally:
            entry["seconds"] = perf_counter() - start
            if self.emit is not None:
                self.emit({"event": "estimator_fit", **entry})


def positive_probability(estimator, x: np.ndarray) -> np.ndarray:
    positive = np.flatnonzero(estimator.classes_ == 1)
    return estimator.predict_proba(x)[:, positive[0]] if positive.size else np.zeros(len(x))


def _logits(probability: np.ndarray) -> np.ndarray:
    bounded = np.clip(probability, 1e-6, 1 - 1e-6)
    return np.log(bounded / (1 - bounded)).reshape(-1, 1)


@dataclass
class Forest:
    output: str
    estimator: RandomForestRegressor | RandomForestClassifier
    imputer: SimpleImputer
    feature_names: tuple[str, ...]
    intensity: RandomForestRegressor | None = None
    calibrator: LogisticRegression | None = None
    calibrated: bool = False

    def predict(self, matrix: np.ndarray, *, raw: bool = False) -> np.ndarray:
        x = self.imputer.transform(matrix)
        if self.intensity is not None:
            return positive_probability(self.estimator, x) * self.intensity.predict(x)
        if self.output == RAIN:
            probability = positive_probability(self.estimator, x)
            if self.calibrated and not raw:
                return self.calibrator.predict_proba(_logits(probability))[:, 1]
            return probability
        return self.estimator.predict(x)

    def calibrate(self, matrix: np.ndarray, outcomes: np.ndarray) -> None:
        if self.output != RAIN or set(np.unique(outcomes)) != {0, 1}:
            raise ValueError("rain calibration needs a held-back block with both classes")
        raw = self.predict(matrix, raw=True)
        self.calibrator = LogisticRegression(random_state=SEED).fit(_logits(raw), outcomes)


def fit_forest(
    grid: FeatureGrid,
    keys: Keys,
    output: str,
    config: dict,
    log: FitLog,
    label: str,
    *,
    hurdle: bool = False,
) -> Forest:
    x = grid.matrix(keys.origin, keys.horizon)
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    x = imputer.fit_transform(x)
    target = grid.targets[output][keys.valid]
    if not np.all(np.isfinite(target)):
        raise ValueError("forest fitting received a missing target")
    settings = {**config, "random_state": SEED, "n_jobs": 2}
    if output == RAIN or hurdle:
        estimator = RandomForestClassifier(**settings)
        y = (target > 0).astype(np.int8)
    else:
        estimator = RandomForestRegressor(**settings)
        y = (
            np.column_stack((np.sin(np.radians(target)), np.cos(np.radians(target))))
            if output == DIRECTION
            else target
        )
    log.fit(estimator, x, y, label)
    model = Forest(output, estimator, imputer, tuple(grid.schema["ordered_names"]))
    if hurdle:
        wet = target > 0
        if not np.any(wet):
            raise ValueError("precipitation intensity requires wet training keys")
        model.intensity = RandomForestRegressor(**settings)
        log.fit(model.intensity, x[wet], target[wet], f"{label} intensity")
    return model


def constrain(
    output: str,
    values: np.ndarray,
    *,
    night: np.ndarray | None = None,
    speed: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if output == DIRECTION:
        sine, cosine = values.T
        norm = np.hypot(sine, cosine)
        angle = np.mod(np.degrees(np.arctan2(sine, cosine)), 360)
        good = np.isfinite(norm) & (norm > MIN_DIRECTION_NORM)
        if speed is not None:
            good &= np.isfinite(speed) & (speed >= CALM_WIND_LIMIT)
        return np.where(good, np.where(angle == 360, 0, angle), np.nan), ~good
    bounds = (0, 1) if output == RAIN else FIELDS[OUTPUTS[output]][1:]
    clipped = np.clip(values, *bounds)
    if output == UV and night is not None:
        clipped[night] = 0.0
    finite = np.isfinite(values)
    return np.where(finite, clipped, np.nan), finite & (clipped != values)
