"""Score forest validation against the frozen, key-aligned benchmark predictions."""

from math import isfinite

import numpy as np

from atmosiq.evaluation import RAIN, ForecastKey, aggregate_horizons, evaluate_group
from atmosiq.forest_features import FeatureGrid
from atmosiq.ingestion.hourly import utc_key
from atmosiq.ingestion.operational import HOUR
from atmosiq.random_forest import PRECIP, UV, Keys
from atmosiq.targets import HORIZONS, OUTPUTS

MODEL = "random_forest"
BENCHMARKS = ("climatology", "persistence", "sarimax")
MODELS = (MODEL, *BENCHMARKS)
KEY_COLUMNS = ("location", "output", "horizon_hours", "issue_hour_utc", "valid_time_utc")


def rain_reliability(observed: np.ndarray, probabilities: np.ndarray) -> dict:
    eligible = np.isfinite(observed) & np.isfinite(probabilities)
    y, p = observed[eligible], probabilities[eligible]
    bins = []
    for index in range(10):
        mask = (p >= index / 10) & ((p < (index + 1) / 10) if index < 9 else (p <= 1))
        if mask.any():
            bins.append(
                {
                    "bin": index,
                    "count": int(mask.sum()),
                    "mean_probability": float(p[mask].mean()),
                    "event_rate": float(y[mask].mean()),
                }
            )
    return {
        "count": len(y),
        "brier": float(np.mean((p - y) ** 2)) if len(y) else None,
        "weighted_absolute_gap": sum(
            x["count"] * abs(x["mean_probability"] - x["event_rate"]) for x in bins
        )
        / len(y)
        if len(y)
        else None,
        "bins": bins,
    }


def _delta(score, baseline):
    return 100 * (baseline - score) / baseline if score is not None and baseline else None


def _paired_stratum(output, horizon, references, predictions, flags):
    targets = {
        key: value for (key, value), keep in zip(references.items(), flags, strict=True) if keep
    }
    models = {name: {key: values[key] for key in targets} for name, values in predictions.items()}
    return evaluate_group(output, horizon, targets, models)["paired"]


def score_validation(
    grid: FeatureGrid,
    keys: Keys,
    values: dict,
    adjustments: dict,
    rain_variants: dict,
    benchmark_rows,
    writer,
) -> dict:
    outputs = {}
    writer.writerow([*KEY_COLUMNS, "proxy_target", *MODELS])
    solar_elevation = grid.target_feature("target_solar_elevation", keys.valid)
    deep_night = grid.night(keys.valid)
    for output in OUTPUTS:
        horizons = {}
        raw_targets = grid.targets[output][keys.valid]
        metric = "brier" if output == RAIN else "rmse"
        for horizon in HORIZONS:
            mask = keys.horizon == horizon
            indices = np.flatnonzero(mask)
            references = {}
            predictions = {name: {} for name in MODELS}
            for index in indices:
                issue = grid.start + int(keys.origin[index]) * HOUR
                key = ForecastKey(issue, output, horizon)
                identity = (
                    key.location,
                    output,
                    str(horizon),
                    utc_key(issue),
                    utc_key(key.valid_time),
                )
                base = next(benchmark_rows, None)
                if base is None or tuple(base[name] for name in KEY_COLUMNS) != identity:
                    raise ValueError(f"saved benchmark key mismatch at {identity}")
                target = float(raw_targets[index]) if isfinite(raw_targets[index]) else None
                if (float(base["proxy_target"]) if base["proxy_target"] else None) != target:
                    raise ValueError(f"saved benchmark target mismatch at {identity}")
                prediction = values[output][index]
                references[key] = target
                predictions[MODEL][key] = float(prediction) if isfinite(prediction) else None
                for name in BENCHMARKS:
                    predictions[name][key] = float(base[name]) if base[name] else None
                writer.writerow([*identity, target, *(predictions[name][key] for name in MODELS)])
            result = evaluate_group(output, horizon, references, predictions)
            result["constraint_adjustments"] = int(adjustments[output][mask].sum())
            result["paired_percent_improvement"] = {
                name: _delta(
                    result["paired"][MODEL]["scores"][metric],
                    result["paired"][name]["scores"][metric],
                )
                for name in BENCHMARKS
            }
            if output in (PRECIP, UV):
                if output == PRECIP:
                    strata = {"wet": raw_targets[mask] > 0, "dry": raw_targets[mask] == 0}
                else:
                    daylight, night = solar_elevation[mask] >= 0, deep_night[mask]
                    strata = {
                        "daylight": daylight,
                        "twilight": ~(daylight | night),
                        "deep_night": night,
                    }
                result["strata"] = {
                    name: _paired_stratum(output, horizon, references, predictions, flags)
                    for name, flags in strata.items()
                }
                if output == UV:
                    flag = deep_night[mask]
                    result["deep_night"] = {
                        "keys": int(flag.sum()),
                        "positive_prediction": {
                            name: sum(
                                bool(keep and prediction is not None and prediction > 0)
                                for prediction, keep in zip(pred.values(), flag, strict=True)
                            )
                            for name, pred in predictions.items()
                        },
                    }
            if output == RAIN:
                result["calibration"] = {
                    name: rain_reliability(raw_targets[mask], probabilities[mask])
                    for name, probabilities in rain_variants.items()
                }
            horizons[horizon] = result
        aggregated = aggregate_horizons(horizons)
        aggregated["paired_percent_improvement"] = {
            name: _delta(
                aggregated["paired"][MODEL]["scores"][metric]["mean"],
                aggregated["paired"][name]["scores"][metric]["mean"],
            )
            for name in BENCHMARKS
        }
        if output == RAIN:
            aggregated["calibration"] = {
                name: rain_reliability(raw_targets, probabilities)
                for name, probabilities in rain_variants.items()
            }
        outputs[output] = {
            "horizons": horizons,
            "aggregate": aggregated,
            "horizon_bands": {
                name: aggregate_horizons({h: horizons[h] for h in range(lo, hi + 1)})
                for name, lo, hi in (("short", 1, 6), ("medium", 7, 12), ("long", 13, 24))
            },
        }
    if next(benchmark_rows, None) is not None:
        raise ValueError("saved predictions contain keys outside the validation cohort")
    return outputs
