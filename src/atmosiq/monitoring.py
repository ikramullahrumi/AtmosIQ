"""Compare compatible, point-in-time feature and forecast performance evidence."""

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from statistics import mean

import numpy as np

from atmosiq.forecast import bounded_value, time_key
from atmosiq.model_selection import document_hash
from atmosiq.targets import HORIZONS, OUTPUTS
from atmosiq.time import HOUR, timestamp, utc_hour

THRESHOLD_VERSION = "lahore-drift-v1"
WINDOW = 7 * 24 * HOUR


def finite(value):
    return type(value) in (int, float) and isfinite(value)


def error(output, prediction, actual):
    if output == "wind_direction_10m":
        return abs((prediction - actual + 180) % 360 - 180)
    if output == "rain_probability":
        return (prediction - actual) ** 2
    return abs(prediction - actual)


@dataclass(frozen=True)
class Monitor:
    name: str
    kind: str
    metric: str
    source: str
    definition: str
    unit: str
    reference: str
    values: tuple[float, ...]
    threshold: float
    minimum: int = 24
    model_version: str | None = None
    horizon: int | None = None

    def __post_init__(self):
        if (
            self.kind not in ("data", "performance")
            or type(self.minimum) is not int
            or self.minimum < 24
            or not finite(self.threshold)
            or self.threshold <= 0
            or not all(finite(value) for value in self.values)
            or not all(
                (self.name, self.metric, self.source, self.definition, self.unit, self.reference)
            )
        ):
            raise ValueError("invalid monitoring reference or threshold")
        if self.kind == "data" and self.threshold > 1:
            raise ValueError("data drift threshold must be within (0, 1]")
        if self.kind == "performance" and (
            self.metric not in OUTPUTS
            or self.horizon not in HORIZONS
            or not self.model_version
            or any(value < 0 for value in self.values)
        ):
            raise ValueError(
                "performance reference requires compatible scores and a forecast route"
            )

    def compare(self, ledger, issue, samples, observed_at):
        end = utc_hour(observed_at)
        start = end - WINDOW + HOUR
        eligible = defaultdict(set)
        compatible = 0
        for sample in samples:
            if sample["metric"] != self.metric or sample["kind"] != self.kind:
                continue
            if (sample["source"], sample["definition"], sample["unit"]) != (
                self.source,
                self.definition,
                self.unit,
            ):
                continue
            compatible += 1
            valid = timestamp(sample["valid_time"])
            acquired = timestamp(sample["acquired_at"])
            available = timestamp(sample.get("available_at", sample["acquired_at"]))
            if (
                start <= valid <= end
                and valid == utc_hour(valid)
                and valid <= acquired <= observed_at
                and available <= observed_at
                and finite(sample["value"])
                and (
                    self.kind != "performance"
                    or bounded_value(self.metric, sample["value"]) is not None
                )
                and (
                    self.kind != "performance"
                    or self.metric != "rain_probability"
                    or sample["value"] in (0, 1)
                )
            ):
                eligible[time_key(valid)].add(sample["value"])
        observed = {
            when: next(iter(values)) for when, values in eligible.items() if len(values) == 1
        }
        matched = observed
        if self.kind == "performance":
            predictions = defaultdict(set)
            for row in ledger.past_forecasts(
                issue.location, self.metric, self.horizon, start, end, self.model_version
            ):
                predictions[row["valid_time"]].add(row["value"])
            matched = {
                when: error(self.metric, next(iter(predictions[when])), value)
                for when, value in observed.items()
                if len(predictions[when]) == 1
            }

        result = {
            "monitor": self.name,
            "metric": self.metric,
            "type": self.kind,
            "reference": self.reference,
            "source": self.source,
            "definition": self.definition,
            "unit": self.unit,
            "model_version": self.model_version,
            "horizon": self.horizon,
            "threshold": self.threshold,
            "threshold_version": THRESHOLD_VERSION,
            "sample_count": len(matched),
            "reference_count": len(self.values),
            "evidence": document_hash(sorted(matched.items())),
            "detected_at": time_key(observed_at),
            "score": None,
            "action": "collect_evidence",
            "status": "insufficient_evidence",
            "reason": "minimum_sample" if compatible else "no_compatible_samples",
            "method": "ks_distance" if self.kind == "data" else "error_increase",
        }
        if min(len(matched), len(self.values)) < self.minimum:
            return result
        if self.kind == "data":
            observed = np.sort(list(matched.values()))
            reference = np.sort(self.values)
            grid = np.union1d(observed, reference)
            score = float(
                np.max(
                    np.abs(
                        np.searchsorted(observed, grid, side="right") / len(observed)
                        - np.searchsorted(reference, grid, side="right") / len(reference)
                    )
                )
            )
        else:
            score = mean(matched.values()) - mean(self.values)
        breached = score >= self.threshold
        result.update(
            score=score,
            status="breach" if breached else "within_threshold",
            reason=None,
            action="review_and_request_retraining" if breached else "continue_monitoring",
        )
        return result
