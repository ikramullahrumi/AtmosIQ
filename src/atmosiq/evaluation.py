"""Score forecasts against explicit targets on shared issue and horizon keys."""

from dataclasses import dataclass
from datetime import datetime
from math import fsum, isfinite, sqrt

from atmosiq.features import CITY, circular_mean
from atmosiq.targets import HORIZONS, OUTPUTS
from atmosiq.time import HOUR, utc_hour

RAIN = "rain_probability"
DIRECTION = "wind_direction_10m"
AGGREGATION = "equal weight across horizons with a defined score"


@dataclass(frozen=True)
class ForecastKey:
    issue_hour: datetime
    output: str
    horizon: int
    location: str = CITY

    def __post_init__(self):
        if (
            self.issue_hour != utc_hour(self.issue_hour)
            or self.output not in OUTPUTS
            or type(self.horizon) is not int
            or self.horizon not in HORIZONS
        ):
            raise ValueError("invalid forecast key")

    @property
    def valid_time(self) -> datetime:
        return self.issue_hour + self.horizon * HOUR


def angular_error(value: float, reference: float) -> float:
    return (value - reference + 180) % 360 - 180


def selection_loss(output, targets, predictions) -> float:
    """Use squared error, balancing wet and dry keys for precipitation amount."""
    if output == "precipitation":
        strata = {True: [], False: []}
        for target, prediction in zip(targets, predictions, strict=True):
            strata[target > 0].append((prediction - target) ** 2)
        means = [fsum(errors) / len(errors) for errors in strata.values() if errors]
        return fsum(means) / len(means)
    errors = [
        (angular_error(prediction, target) if output == DIRECTION else prediction - target) ** 2
        for target, prediction in zip(targets, predictions, strict=True)
    ]
    return fsum(errors) / len(errors)


def _reliability(pairs: list[tuple[float, float]]) -> list[dict]:
    bins = [[] for _ in range(10)]
    for observed, predicted in pairs:
        bins[min(9, int(predicted * 10))].append((observed, predicted))
    return [
        {
            "lower_bound": index / 10,
            "upper_bound": (index + 1) / 10,
            "count": len(bucket),
            "mean_probability": fsum(p for _, p in bucket) / len(bucket),
            "event_rate": fsum(y for y, _ in bucket) / len(bucket),
        }
        for index, bucket in enumerate(bins)
        if bucket
    ]


def _precipitation_strata(pairs: list[tuple[float, float]]) -> dict:
    return {
        name: _scores("precipitation", [pair for pair in pairs if (pair[0] > 0) == wet])
        for name, wet in (("wet", True), ("dry", False))
    }


def _check_value(output: str, value: float | None, *, target: bool = False) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int | float) or not isfinite(value):
        raise ValueError(f"{output} contains a non-finite or non-numeric value")
    if output == RAIN and (not 0 <= value <= 1 or (target and value not in (0, 1))):
        raise ValueError("rain requires a binary target and a probability in [0, 1]")
    if output == DIRECTION and not 0 <= value < 360:
        raise ValueError("wind direction must be normalized to [0, 360)")


def _scores(output: str, pairs: list[tuple[float, float]]) -> dict:
    circular = output == DIRECTION
    skill = "circular_r2" if circular else "r2"
    scores = {"rmse": None, "mae": None, skill: None}
    if output == RAIN:
        scores["brier"] = None
    reason = "no scored samples"
    n = len(pairs)
    if n:
        observed, predictions = zip(*pairs, strict=True)
        errors = [
            angular_error(p, y) if circular else p - y
            for y, p in zip(observed, predictions, strict=True)
        ]
        squared = fsum(err**2 for err in errors)
        scores.update(rmse=sqrt(squared / n), mae=fsum(abs(err) for err in errors) / n)
        if output == RAIN:
            scores["brier"] = squared / n
        center = circular_mean(observed) if circular else fsum(observed) / n
        spread = (
            fsum((angular_error(y, center) if circular else y - center) ** 2 for y in observed)
            if center is not None
            else None
        )
        if n < 2:
            reason = "fewer than two scored samples"
        elif spread is None:
            reason = "undefined observed circular mean"
        elif spread == 0 or (circular and spread < 1e-20):
            reason = "zero observed variation"
        else:
            scores[skill] = 1 - squared / spread
            reason = None
    undefined = {name: reason for name in scores if scores[name] is None} if reason else {}
    return {"count": n, "scores": scores, "undefined": undefined}


def evaluate_group(
    output: str,
    horizon: int,
    targets: dict[ForecastKey, float | None],
    predictions: dict[str, dict[ForecastKey, float | None]],
    *,
    scientific: bool = False,
) -> dict:
    """Evaluate one output and horizon, including common-key scores for every model."""
    if (
        output not in OUTPUTS
        or type(horizon) is not int
        or horizon not in HORIZONS
        or not predictions
    ):
        raise ValueError("evaluation needs an output, horizon and at least one model")
    if any((key.output, key.horizon) != (output, horizon) for key in targets):
        raise ValueError("evaluation keys must belong to one output and horizon")
    n = len(targets)
    for observed in targets.values():
        _check_value(output, observed, target=True)
    eligible = [key for key, value in targets.items() if value is not None]
    common = set(eligible)
    models = {}
    for name, values in predictions.items():
        if not values.keys() <= targets.keys():
            raise ValueError(f"{name} has prediction keys outside the evaluation cohort")
        for value in values.values():
            _check_value(output, value)
        predicted = sum(value is not None for value in values.values())
        matched = [key for key in eligible if values.get(key) is not None]
        common.intersection_update(matched)
        models[name] = {
            "predicted": predicted,
            "missing_predictions": n - predicted,
            "prediction_coverage": predicted / n if n else None,
            "evaluation_coverage": len(matched) / len(eligible) if eligible else None,
            **_scores(output, [(targets[key], values[key]) for key in matched]),
        }
    paired_keys = [key for key in eligible if key in common]
    result = {
        "expected_keys": n,
        "eligible_targets": len(eligible),
        "models": models,
        "paired": {
            name: _scores(output, [(targets[key], values[key]) for key in paired_keys])
            for name, values in predictions.items()
        },
    }
    if scientific and output in ("precipitation", RAIN):
        paired = {
            name: [(targets[key], values[key]) for key in paired_keys]
            for name, values in predictions.items()
        }
        result["event_prevalence"] = {
            "eligible": sum(targets[key] > 0 for key in eligible) / len(eligible)
            if eligible
            else None,
            "paired": sum(targets[key] > 0 for key in paired_keys) / len(paired_keys)
            if paired_keys
            else None,
        }
        if output == RAIN:
            result["paired_reliability"] = {
                name: _reliability(rows) for name, rows in paired.items()
            }
        else:
            result["paired_precipitation"] = {
                name: _precipitation_strata(rows) for name, rows in paired.items()
            }
    return result


def scientific_summary(horizons: dict[int, dict]) -> dict:
    """Summarize one output and retain the explicit +24-hour comparison."""
    if set(horizons) != set(HORIZONS):
        raise ValueError("scientific comparison requires all 24 horizons")
    summary = aggregate_horizons(horizons)
    summary["plus_24_hours"] = horizons[24]
    for name, rows in summary["models"].items():
        rows["missing_predictions"] = sum(
            row["models"][name]["missing_predictions"] for row in horizons.values()
        )
    return summary


def aggregate_horizons(horizons: dict[int, dict]) -> dict:
    """Average each score over its defined horizons within one output."""
    if not horizons:
        raise ValueError("at least one horizon is required")
    summary = {}
    for cohort in ("models", "paired"):
        summary[cohort] = {}
        for name in next(iter(horizons.values()))[cohort]:
            rows = [row[cohort][name] for row in horizons.values()]
            scores = {}
            for metric in rows[0]["scores"]:
                defined = [
                    row["scores"][metric] for row in rows if row["scores"][metric] is not None
                ]
                scores[metric] = {
                    "mean": fsum(defined) / len(defined) if defined else None,
                    "defined_horizons": len(defined),
                }
            summary[cohort][name] = {"count": sum(row["count"] for row in rows), "scores": scores}
    return summary
