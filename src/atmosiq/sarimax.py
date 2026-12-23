"""Compact SARIMAX fits and causal forecasting on hourly Lahore proxy series."""

import warnings
from dataclasses import asdict, dataclass
from datetime import datetime
from math import isfinite
from time import perf_counter

import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf

from atmosiq.domain import CALM_WIND_LIMIT
from atmosiq.evaluation import DIRECTION, RAIN
from atmosiq.features import LOCAL_TIME
from atmosiq.targets import HORIZONS, OUTPUTS, Split
from atmosiq.time import HOUR

WIND_SIN = "wind_sin"
WIND_COS = "wind_cos"
PRECIPITATION = "precipitation"
SPEED = "wind_speed_10m"
CHANNELS = tuple(out for out in OUTPUTS if out != DIRECTION) + (WIND_SIN, WIND_COS)
STEPS = max(HORIZONS)
DIAGNOSTIC_HOURS = 28 * 24
MAX_ITERATIONS = 55
MAX_CANDIDATES = 3
BOUNDS = {
    "us_aqi": (0, None),
    "temperature_2m": (-273.15, None),
    PRECIPITATION: (0, None),
    RAIN: (0, 1),
    "relative_humidity_2m": (0, 100),
    "uv_index": (0, None),
    SPEED: (0, None),
}


def proxy_series(targets: dict, split: Split) -> dict[str, np.ndarray]:
    rows = [
        targets.get(split.start + step * HOUR, {})
        for step in range((split.end - split.start) // HOUR)
    ]
    bearings = np.deg2rad(np.asarray([row.get(DIRECTION) for row in rows], dtype=float))
    series = {name: np.asarray([row.get(name) for row in rows], dtype=float) for name in BOUNDS}
    series[WIND_SIN] = np.sin(bearings)
    series[WIND_COS] = np.cos(bearings)
    return series


def fourier(start: datetime, hours: int) -> np.ndarray:
    """Calendar-only regressors for times on the UTC grid, with a Lahore phase."""
    phase = (start.astimezone(LOCAL_TIME).hour + np.arange(hours)) * (2 * np.pi / 24)
    return np.column_stack((np.sin(phase), np.cos(phase), np.sin(2 * phase), np.cos(2 * phase)))


def regressors(calendar: np.ndarray, order: tuple[int, int, int]) -> np.ndarray:
    return np.column_stack((np.ones(len(calendar)), calendar)) if order[1] == 0 else calendar


def transformed(channel: str, data: np.ndarray) -> np.ndarray:
    return np.log1p(data) if channel == PRECIPITATION else data


def _longest_block(indices: np.ndarray) -> np.ndarray:
    return max(np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1), key=len)


def diagnostics(channel: str, raw: np.ndarray) -> dict:
    values = transformed(channel, raw)
    finite = np.flatnonzero(np.isfinite(values))
    indices = _longest_block(finite)[-DIAGNOSTIC_HOURS:]
    sample = values[indices]
    result = {
        "training_hours": len(raw),
        "missing": len(raw) - len(finite),
        "zero": int(np.count_nonzero(raw == 0)),
        "quantiles_0_25_50_75_100": np.quantile(raw[finite], [0, 0.25, 0.5, 0.75, 1]).tolist()
        if len(finite)
        else None,
        "diagnostic_start_offset": int(indices[0]) if len(indices) else None,
        "diagnostic_hours": len(sample),
        "transform": "log1p" if channel == PRECIPITATION else "identity",
        "suggested_d": 0,
    }
    if len(sample) < 52 or np.ptp(sample) <= 1e-12:
        return {**result, "note": "insufficient nonconstant contiguous observations"}
    lags = min(48, len(sample) // 2 - 1)
    acfs = acf(sample, nlags=lags, fft=True)
    pacfs = pacf(sample, nlags=lags, method="ywm")
    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter("always")
        adf = adfuller(sample, maxlag=24, autolag="AIC")
        stationary = kpss(sample, regression="c", nlags="auto")
    # Require agreement plus persistent lag-one autocorrelation before trying d=1.
    difference = int(adf[1] >= 0.1 and stationary[1] < 0.05 and acfs[1] > 0.9)
    return {
        **result,
        "acf_lags_0_to_n": acfs.tolist(),
        "pacf_lags_0_to_n": pacfs.tolist(),
        "adf": {"statistic": float(adf[0]), "p_value": float(adf[1]), "lags": int(adf[2])},
        "kpss": {
            "statistic": float(stationary[0]),
            "p_value": float(stationary[1]),
            "lags": int(stationary[2]),
        },
        "warnings": sorted({str(notice.message) for notice in notices}),
        "suggested_d": difference,
    }


def candidate_orders(difference: int) -> tuple:
    return (1, difference, 0), (0, 0, 0), (1, difference, 1)


@dataclass
class FilterState:
    """One scalar SARIMAX filter with fixed matrices and known time-varying exog."""

    mean: np.ndarray
    covariance: np.ndarray
    design: np.ndarray
    transition: np.ndarray
    process_noise: np.ndarray
    observation_variance: float
    coefficients: np.ndarray

    @classmethod
    def from_result(cls, result):
        system = result.model.ssm
        selection = system["selection"]
        return cls(
            result.predicted_state[:, -1].copy(),
            result.predicted_state_cov[:, :, -1].copy(),
            system["design"].ravel().copy(),
            system["transition"].copy(),
            selection @ system["state_cov"] @ selection.T,
            float(system["obs_cov"][0, 0]),
            np.asarray(result.params[: result.model.k_exog]).copy(),
        )

    def advance(self, observed: float, offset: float) -> None:
        """Assimilate one current observation, then advance the prior by one hour."""
        if isfinite(observed):
            cross = self.covariance @ self.design
            variance = float(self.design @ cross + self.observation_variance)
            if not isfinite(variance) or variance <= 0:
                raise ValueError("nonpositive or non-finite forecast variance")
            gain = cross / variance
            self.mean = self.mean + gain * (observed - offset - self.design @ self.mean)
            correction = np.eye(len(gain)) - np.outer(gain, self.design)
            self.covariance = (
                correction @ self.covariance @ correction.T
                + self.observation_variance * np.outer(gain, gain)
            )
        self.mean = self.transition @ self.mean
        covariance = self.transition @ self.covariance @ self.transition.T + self.process_noise
        self.covariance = (covariance + covariance.T) * 0.5

    def forecast_design(self) -> np.ndarray:
        row = self.design
        rows = []
        for _ in HORIZONS:
            rows.append(row)
            row = row @ self.transition
        return np.stack(rows)

    def snapshot(self) -> dict:
        return {
            key: value.tolist() if isinstance(value, np.ndarray) else value
            for key, value in asdict(self).items()
        }

    @classmethod
    def restore(cls, data: dict):
        return cls(
            **{
                key: float(value)
                if key == "observation_variance"
                else np.asarray(value, dtype=float)
                for key, value in data.items()
            }
        )


def rolling(state: FilterState, values: np.ndarray, exog: np.ndarray) -> np.ndarray:
    """Emit +1..+24 after each origin and before assimilating the next observation."""
    if len(exog) != len(values) + STEPS:
        raise ValueError("rolling cycle needs 24 additional calendar rows")
    offsets = exog @ state.coefficients
    design = state.forecast_design()
    forecasts = np.full((len(values), STEPS), np.nan)
    for index, observed in enumerate(values):
        state.advance(observed, offsets[index])
        steps = min(STEPS, len(values) - index - 1)
        forecasts[index, :steps] = (
            design[:steps] @ state.mean + offsets[index + 1 : index + 1 + steps]
        )
    return forecasts


def fit_candidate(channel: str, train: np.ndarray, calendar: np.ndarray, order: tuple):
    started = perf_counter()
    values = transformed(channel, train)
    model = SARIMAX(values, exog=regressors(calendar, order), order=order, trend="n")
    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter("always")
        result = model.fit(method="lbfgs", maxiter=MAX_ITERATIONS, disp=False)
    finite = bool(np.all(np.isfinite(result.params)) and np.isfinite(result.llf))
    summary = {
        "order": order,
        "fit_seconds": perf_counter() - started,
        "iterations": int(result.mle_retvals.get("iterations", 0)),
        "converged": bool(result.mle_retvals.get("converged")),
        "finite_fit": finite,
        "warnings": sorted({str(notice.message) for notice in notices}),
    }
    if not summary["converged"] or not finite:
        return None, summary
    residuals = np.asarray(result.resid)[STEPS:]
    finite = np.flatnonzero(np.isfinite(residuals) & np.isfinite(values[STEPS:]))
    contiguous = residuals[_longest_block(finite)]
    summary["residuals"] = {
        "count": len(finite),
        "mean": float(residuals[finite].mean()) if len(finite) else None,
        "acf_contiguous_hours": len(contiguous),
        "acf_lags_0_to_24": acf(contiguous, nlags=STEPS, fft=True).tolist()
        if len(contiguous) > STEPS and np.ptp(contiguous) > 1e-12
        else None,
    }
    correction = (
        {"factor": 1.0, "method": "uncorrected expm1"} if channel == PRECIPITATION else None
    )
    artifact = {
        "order": order,
        "seasonal_order": [0, 0, 0, 0],
        "parameters": dict(
            zip(result.param_names, np.asarray(result.params).tolist(), strict=True)
        ),
        "state": FilterState.from_result(result).snapshot(),
        "precipitation_correction": correction,
    }
    return artifact, summary


def predict(channel: str, artifact: dict, values: np.ndarray, calendar: np.ndarray) -> np.ndarray:
    return rolling(
        FilterState.restore(artifact["state"]),
        transformed(channel, values),
        regressors(calendar, artifact["order"]),
    )


def constrain(
    channel: str, predictions: np.ndarray, artifact: dict
) -> tuple[np.ndarray, np.ndarray]:
    values = predictions
    if channel == PRECIPITATION:
        factor = artifact["precipitation_correction"]["factor"]
        if artifact["precipitation_correction"].get("method") == "uncorrected expm1":
            values = np.expm1(predictions)
        else:
            values = np.exp(predictions) * factor - 1
    if channel not in BOUNDS:
        return values, np.zeros(values.shape, dtype=bool)
    clipped = np.clip(values, *BOUNDS[channel])
    return np.where(np.isfinite(values), clipped, np.nan), np.isfinite(values) & (values != clipped)


def bearings(sine: np.ndarray, cosine: np.ndarray, speed: np.ndarray) -> np.ndarray:
    angle = np.mod(np.rad2deg(np.arctan2(sine, cosine)), 360)
    magnitude = np.hypot(sine, cosine)
    defined = np.isfinite(magnitude) & (magnitude > 1e-8) & (speed >= CALM_WIND_LIMIT)
    return np.where(defined, np.where(angle == 360, 0, angle), np.nan)
