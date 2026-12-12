"""Chronological policy for prospective experiments on the frozen Lahore archive."""

from dataclasses import dataclass
from datetime import datetime
from math import isfinite
from time import perf_counter

from atmosiq.targets import HORIZONS, SPLITS, Split
from atmosiq.time import HOUR, utc_hour, utc_key

LEGACY = "lahore-retrospective-v1"
VERSION = "lahore-scientific-v2"
MAX_HORIZON = max(HORIZONS)
TRACKS = {
    "retrospective": "frozen proxy targets and valid-time causal archive inputs",
    "operational": "requires acquisition evidence at each issue and qualified outcomes",
    "independent": "requires measured outcomes with matching field, units and time support",
}


@dataclass(frozen=True)
class EvaluationProtocol:
    fit: Split
    calibration: Split
    selection: Split
    comparison: Split
    test: Split

    def __post_init__(self):
        spans = self.partitions
        for span in spans:
            if span.start >= span.end or any(
                bound.utcoffset() is None or bound != utc_hour(bound)
                for bound in (span.start, span.end)
            ):
                raise ValueError("protocol partitions require increasing hourly UTC bounds")
        for earlier, later in zip(spans, spans[1:], strict=False):
            if earlier.end != later.start:
                raise ValueError("protocol partitions must be contiguous and ordered")

    @property
    def partitions(self) -> tuple[Split, ...]:
        return self.fit, self.calibration, self.selection, self.comparison, self.test

    @property
    def state_window(self) -> Split:
        return Split("state", self.fit.end, self.comparison.end)

    def config(self) -> dict:
        return {
            "evaluation_protocol": VERSION,
            "splits": {
                span.name: {
                    "start_utc": utc_key(span.start),
                    "end_exclusive_utc": utc_key(span.end),
                }
                for span in self.partitions
            },
        }


_TRAIN, _VALIDATION, _TEST = SPLITS
_CALIBRATION_START = _TRAIN.end - 28 * 24 * HOUR
_COMPARISON_START = _VALIDATION.start + 14 * 24 * HOUR
PROTOCOL = EvaluationProtocol(
    Split("train", _TRAIN.start, _CALIBRATION_START),
    Split("calibration", _CALIBRATION_START, _TRAIN.end),
    Split("selection", _VALIDATION.start, _COMPARISON_START),
    Split("validation", _COMPARISON_START, _VALIDATION.end),
    _TEST,
)


def origin_stop(split: Split, horizon: int) -> datetime:
    """Keep the target strictly before the partition's exclusive boundary."""
    if type(horizon) is not int or horizon not in HORIZONS:
        raise ValueError("forecast horizon must be +1 through +24 hours")
    return split.end - horizon * HOUR


class IncompleteExperiment(ValueError):
    """An experiment stopped before every declared candidate was evaluated."""


class ExperimentBudget:
    def __init__(self, seconds: float, *, clock=perf_counter, memory=None, memory_limit=None):
        self.clock = clock
        self.deadline = clock() + seconds
        self.memory = memory
        self.memory_limit = memory_limit

    def check(self) -> None:
        if self.clock() >= self.deadline:
            raise IncompleteExperiment("incomplete candidate plan: elapsed limit reached")
        if self.memory is not None and self.memory() >= self.memory_limit:
            raise IncompleteExperiment("incomplete candidate plan: memory limit reached")


def select_candidate(plan: tuple, attempts: dict):
    """Require every planned attempt and break exact loss ties in plan order."""
    if not plan or len(set(plan)) != len(plan) or set(plan) != attempts.keys():
        raise IncompleteExperiment("incomplete candidate plan: missing or unexpected attempts")
    eligible = [name for name in plan if attempts[name] is not None and isfinite(attempts[name])]
    if not eligible:
        raise ValueError("no candidate with complete finite selection coverage")
    return min(eligible, key=attempts.__getitem__)
