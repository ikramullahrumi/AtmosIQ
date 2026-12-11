"""Fit Lahore Random Forests and evaluate frozen retrospective validation benchmarks."""

import argparse
import csv
import gzip
import sys
from dataclasses import replace
from hashlib import file_digest
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np

from atmosiq.analysis import timestamp
from atmosiq.baselines import POLICY_VERSION, proxy_targets
from atmosiq.benchmarks import archive_reference, publish, resolve, stage_at
from atmosiq.evaluation import DIRECTION, RAIN, angular_error
from atmosiq.forest_evaluation import score_validation
from atmosiq.forest_features import build_grid
from atmosiq.ingestion.backfill import RAIN_EVENT_MM
from atmosiq.ingestion.hourly import utc_key
from atmosiq.ingestion.operational import HOUR
from atmosiq.ingestion.storage import write_snapshot
from atmosiq.random_forest import (
    CONFIGS,
    FIT_LIMIT,
    MAX_ROWS,
    PILOT_HORIZONS,
    PRECIP,
    PRIMARY_ROWS,
    SEED,
    SPEED,
    UV,
    FitLog,
    Forest,
    Keys,
    PeakMemory,
    constrain,
    fit_forest,
    partition_keys,
    sample_summary,
    train_sample,
)
from atmosiq.targets import OUTPUTS, SPLITS, load_archive

TRAIN, VALIDATION, _ = SPLITS
CALIBRATION_HOURS = 28 * 24
SCREEN_HOURS = 14 * 24
PURGE_HOURS = 24
BUDGET_SECONDS = 45 * 60
MEMORY_LIMIT = 2 * 1024**3
PILOT_OUTPUTS = ("temperature_2m", PRECIP, RAIN)


def development_snapshot(snapshot: dict) -> dict:
    return {
        **snapshot,
        "records": [
            row
            for row in snapshot["records"]
            if TRAIN.start <= timestamp(row["timestamp_utc"]) < VALIDATION.end
        ],
    }


def rain_partitions(training_end: int) -> tuple[Keys, Keys]:
    boundary = training_end - CALIBRATION_HOURS
    return partition_keys(0, boundary, origin_end=boundary - PURGE_HOURS), partition_keys(
        boundary, training_end
    )


def _features(grid, keys):
    return grid.matrix(keys.origin, keys.horizon)


def validation_keys(grid) -> Keys:
    return partition_keys(grid.index(VALIDATION.start), grid.index(VALIDATION.end))


def night_policy(grid, train_end: int) -> dict:
    keys = np.arange(train_end)
    y = grid.targets[UV][:train_end]
    eligible = grid.night(keys) & np.isfinite(y)
    positive = int(np.count_nonzero(y[eligible] > 0))
    return {
        "training_night_hours": int(eligible.sum()),
        "positive_training_references": positive,
        "enabled": bool(eligible.any() and positive == 0),
    }


def _point_predictions(grid, keys, model, zero_at_night, *, speed=None):
    raw = model.predict(_features(grid, keys))
    night = grid.night(keys.valid) if zero_at_night and model.output == UV else None
    return constrain(model.output, raw, night=night, speed=speed)


def _loss(output: str, target: np.ndarray, values: np.ndarray) -> dict:
    eligible = np.isfinite(target)
    paired = eligible & np.isfinite(values)
    y, prediction = target[paired], values[paired]
    if output == DIRECTION:
        residual = np.asarray([angular_error(p, a) for p, a in zip(prediction, y, strict=True)])
    else:
        residual = prediction - y
    mse = float(np.mean(residual**2)) if len(residual) else None
    return {
        "eligible": int(eligible.sum()),
        "scored": int(paired.sum()),
        "mse": mse,
        "score": mse if output == RAIN or mse is None else float(np.sqrt(mse)),
    }


def _calibrate(model: Forest, grid, calibration: Keys, screen: Keys) -> dict:
    eligible = calibration.subset(np.isfinite(grid.targets[RAIN][calibration.valid]))
    y = grid.targets[RAIN][eligible.valid]
    model.calibrate(_features(grid, eligible), y)
    x = _features(grid, screen)
    target = grid.targets[RAIN][screen.valid]
    raw = _loss(RAIN, target, model.predict(x, raw=True))["mse"]
    model.calibrated = True
    calibrated = _loss(RAIN, target, model.predict(x))["mse"]
    model.calibrated = calibrated is not None and raw is not None and calibrated < raw
    return {
        "training_calibration_keys": len(y),
        "training_calibration_event_rate": float(y.mean()),
        "screen_raw_brier": raw,
        "screen_calibrated_brier": calibrated,
        "selected": "sigmoid" if model.calibrated else "raw",
    }


def _artifact_size(model) -> int:
    sink = BytesIO()
    joblib.dump(model, sink, compress=3)
    return sink.tell()


def fit_models(grid, log: FitLog, memory: PeakMemory, requested_rows: int):
    train_end = grid.index(TRAIN.end)
    validation_end = grid.index(VALIDATION.end)
    screen = partition_keys(train_end, train_end + SCREEN_HOURS)
    full_train = partition_keys(0, train_end)
    rain_fit, rain_calibration = rain_partitions(train_end)
    night = night_policy(grid, train_end)
    candidates = {}
    pilot = {}
    training = {}
    calibration = {}
    selection = {}

    def fit(output, selected, config, label, subset=screen, calibration_keys=rain_calibration):
        model = fit_forest(grid, selected, output, config, log, label)
        if output == RAIN:
            calibration[label] = _calibrate(model, grid, calibration_keys, subset)
        predictions, _ = _point_predictions(grid, subset, model, night["enabled"])
        loss = _loss(output, grid.targets[output][subset.valid], predictions)
        return model, loss

    print("Starting the pooled versus separate-horizon pilot.", flush=True)
    for output in PILOT_OUTPUTS:
        source = rain_fit if output == RAIN else full_train
        sample = train_sample(grid, source, output, requested_rows)
        training[output] = sample_summary(grid, sample, output)
        pooled, loss = fit(output, sample, CONFIGS[0], f"{output} pooled compact")
        candidates[output] = [(pooled, loss)]
        pilot[output] = {
            "pooled_fit_seconds": log.entries[-1]["seconds"],
            "pooled_rows": len(sample),
            "pooled_bytes": _artifact_size(pooled),
            "horizons": {},
        }
        for horizon in PILOT_HORIZONS:
            subset = screen.subset(screen.horizon == horizon)
            fit_keys = sample.subset(sample.horizon == horizon)
            cal_keys = rain_calibration.subset(rain_calibration.horizon == horizon)
            specialist, separate = fit(
                output, fit_keys, CONFIGS[0], f"{output} pilot +{horizon}", subset, cal_keys
            )
            prediction, _ = _point_predictions(grid, subset, pooled, night["enabled"])
            pilot[output]["horizons"][horizon] = {
                "pooled": _loss(output, grid.targets[output][subset.valid], prediction),
                "separate": separate,
                "separate_fit_seconds": log.entries[-1]["seconds"],
                "separate_rows": len(fit_keys),
                "separate_bytes": _artifact_size(specialist),
            }
        print(f"Pilot complete for {output}.", flush=True)
    memory.update()
    peak_pilot = memory.peak
    pilot_fits = len(log.entries)
    max_pooled = max(group["pooled_fit_seconds"] for group in pilot.values())
    projected_fit = sum(entry["seconds"] for entry in log.entries) + max_pooled * (5 + 3 * 8)
    compact_only = projected_fit > BUDGET_SECONDS * 0.85 or peak_pilot > MEMORY_LIMIT * 0.85
    active_rows = max(6_000, min(requested_rows, 36_000)) if compact_only else requested_rows
    print(
        f"Pilot projected {projected_fit:.1f}s for fitting and used "
        f"{peak_pilot / 1024**2:.0f} MiB. Retaining pooled forests.",
        flush=True,
    )
    models = {}
    for output in OUTPUTS:
        source = rain_fit if output == RAIN else full_train
        sample = train_sample(
            grid, source, output, requested_rows if output in pilot else active_rows
        )
        training[output] = sample_summary(grid, sample, output)
        options = candidates.pop(output, [])
        for index, config in enumerate(CONFIGS[:1] if compact_only else CONFIGS):
            if index == 0 and options:
                continue
            options.append(
                fit(output, sample, config, f"{output} pooled configuration {index + 1}")
            )
        eligible = [
            (model, score)
            for model, score in options
            if score["mse"] is not None and score["eligible"] == score["scored"]
        ]
        if not eligible:
            raise ValueError(f"no finite forest with complete screening coverage for {output}")
        winner, loss = min(eligible, key=lambda item: item[1]["mse"])
        models[output] = winner
        selection[output] = {
            "candidates": [
                {
                    "parameters": model.estimator.get_params(),
                    "screen": score,
                    "selected": model is winner,
                }
                for model, score in options
            ],
            "selected_screen": loss,
        }
        print(f"Selected {output} depth {winner.estimator.max_depth}.", flush=True)

    hurdle_results = {"evaluated": False, "reason": "pilot budget favored required model coverage"}
    measured_fits = sum(entry["seconds"] for entry in log.entries)
    if (
        not compact_only
        and measured_fits + 3 * max_pooled < BUDGET_SECONDS * 0.85
        and memory.peak < MEMORY_LIMIT * 0.85
    ):
        sample = train_sample(grid, full_train, PRECIP, active_rows)
        hurdle = fit_forest(
            grid, sample, PRECIP, CONFIGS[0], log, "precipitation hurdle", hurdle=True
        )
        single = models[PRECIP]
        screen_y = grid.targets[PRECIP][screen.valid]
        screen_p = _point_predictions(grid, screen, hurdle, night["enabled"])[0]
        hurdle_score = _loss(PRECIP, screen_y, screen_p)
        selected = (
            hurdle_score["scored"] == hurdle_score["eligible"]
            and hurdle_score["mse"] < selection[PRECIP]["selected_screen"]["mse"]
        )
        validation = partition_keys(train_end, validation_end)
        y = grid.targets[PRECIP][validation.valid]
        hurdle_results = {
            "evaluated": True,
            "selection": "hurdle" if selected else "single_regressor",
            "screen_hurdle": hurdle_score,
            "threshold": "total precipitation > 0 mm",
            "validation": {},
        }
        for name, model in (("single_regressor", single), ("hurdle", hurdle)):
            value, _ = _point_predictions(grid, validation, model, night["enabled"])
            hurdle_results["validation"][name] = {
                "overall": _loss(PRECIP, y, value),
                "wet": _loss(PRECIP, y[y > 0], value[y > 0]),
                "dry": _loss(PRECIP, y[y == 0], value[y == 0]),
            }
        if selected:
            models[PRECIP] = hurdle
        print(f"Precipitation challenger selected: {hurdle_results['selection']}.", flush=True)

    return models, {
        "pilot": pilot,
        "pilot_fits": pilot_fits,
        "pilot_peak_bytes": peak_pilot,
        "projected_fit_seconds": projected_fit,
        "requested_rows": requested_rows,
        "remaining_series_rows_cap": active_rows,
        "architecture": "pooled direct horizon-conditioned",
        "training": training,
        "selection": selection,
        "calibration": calibration,
        "uv_night_policy": night,
        "precipitation_challenger": hurdle_results,
    }


def predict_validation(grid, keys: Keys, models: dict, night: bool):
    values, adjustments = {}, {}
    for output in OUTPUTS:
        values[output], adjustments[output] = _point_predictions(
            grid,
            keys,
            models[output],
            night,
            speed=values.get(SPEED) if output == DIRECTION else None,
        )
    rain = models[RAIN]
    x = _features(grid, keys)
    raw = rain.predict(x, raw=True)
    variants = {"raw": raw, "selected": values[RAIN]}
    if rain.calibrator is not None:
        variants["sigmoid"] = replace(rain, calibrated=True).predict(x)
    return values, adjustments, variants


def _digest(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def run(args, memory: PeakMemory) -> None:
    start = perf_counter()
    output = args.output_dir.resolve()
    if output in {
        args.history.resolve().parent,
        args.manifest.resolve().parent,
        args.benchmarks.resolve(),
    }:
        raise ValueError("report directory must be separate from the archive and benchmarks")
    snapshot, digest, acquired = load_archive(args.history, args.manifest)
    if acquired is None:
        raise ValueError("archive manifest needs a completed acquisition")
    splits = {
        split.name: {"start_utc": utc_key(split.start), "end_exclusive_utc": utc_key(split.end)}
        for split in SPLITS
    }
    provenance = archive_reference(args.manifest, digest, acquired)
    benchmark = resolve(args.benchmarks, "sarimax", expected_id=args.benchmark_id)
    benchmark.check(provenance, splits)
    archive = development_snapshot(snapshot)
    targets, eligibility = proxy_targets(archive, acquired, acquired)
    grid = build_grid(archive, targets, TRAIN.start, VALIDATION.end)
    feature_seconds = perf_counter() - start
    log = FitLog()
    models, training = fit_models(grid, log, memory, args.rows)
    night = training["uv_night_policy"]["enabled"]
    keys = validation_keys(grid)
    config = {
        "format_version": 1,
        "family": "Random Forest",
        "seed": SEED,
        "dataset_sha256": digest,
        "archive_acquired_by_utc": acquired.isoformat(),
        "benchmark_predictions_sha256": benchmark.reference["predictions_sha256"],
        "policy_version": POLICY_VERSION,
        "track": "retrospective",
        "final_test": "sealed",
        "splits": splits,
        "screen_end_exclusive_utc": utc_key(VALIDATION.start + SCREEN_HOURS * HOUR),
        "rain_calibration_start_utc": utc_key(TRAIN.end - CALIBRATION_HOURS * HOUR),
        "rain_fit_origin_end_exclusive_utc": utc_key(
            TRAIN.end - (CALIBRATION_HOURS + PURGE_HOURS) * HOUR
        ),
        "rain_fit_purge_hours": PURGE_HOURS,
        "rain_threshold_mm": RAIN_EVENT_MM,
        "uv_deep_night_zero": night,
        "python": sys.version.split()[0],
        "dependencies": {
            package: version(package)
            for package in ("numpy", "scipy", "scikit-learn", "joblib", "psutil")
        },
    }
    with stage_at(output) as stage:
        model_path = stage / "model.joblib"
        joblib.dump(
            {"config": config, "schema": grid.schema, "models": models}, model_path, compress=3
        )
        # Only reload the artifact just written by this process.
        loaded = joblib.load(model_path)
        values, adjustments, rain = predict_validation(grid, keys, loaded["models"], night)
        expected, expected_adjustments, expected_rain = predict_validation(
            grid, keys, models, night
        )
        for name in OUTPUTS:
            np.testing.assert_allclose(
                values[name], expected[name], rtol=1e-10, atol=1e-12, equal_nan=True
            )
            np.testing.assert_array_equal(adjustments[name], expected_adjustments[name])
        for name, variant in rain.items():
            np.testing.assert_allclose(
                variant, expected_rain[name], rtol=1e-10, atol=1e-12, equal_nan=True
            )
        del expected, expected_adjustments, expected_rain, models, loaded
        scoring_start = perf_counter()
        with benchmark.rows() as baseline_rows:
            forecasts = stage / "validation-predictions.csv.gz"
            with gzip.open(forecasts, "wt", encoding="utf-8", newline="") as predictions:
                scores = score_validation(
                    grid,
                    keys,
                    values,
                    adjustments,
                    rain,
                    baseline_rows,
                    csv.writer(predictions, lineterminator="\n"),
                )
        memory.update()
        write_snapshot(
            stage / "validation.json",
            {
                "config": config,
                "feature_schema": grid.schema,
                "eligibility": eligibility,
                "training": training,
                "validation": scores,
                "reloaded_keys": len(keys) * len(OUTPUTS),
                "reload_parity": {"rtol": 1e-10, "atol": 1e-12},
                "runtime": {
                    "feature_seconds": feature_seconds,
                    "fit_count": len(log.entries),
                    "fit_limit": FIT_LIMIT,
                    "fits": log.entries,
                    "summed_fit_seconds": sum(item["seconds"] for item in log.entries),
                    "scoring_seconds": perf_counter() - scoring_start,
                    "elapsed_seconds": perf_counter() - start,
                    "peak_rss_bytes": memory.peak,
                },
                "artifacts": {
                    path.name: {"sha256": _digest(path), "bytes": path.stat().st_size}
                    for path in (model_path, forecasts)
                },
            },
        )
        identity = publish(output, stage, "random_forest", provenance, comparison=benchmark)
    print(f"Published Random Forest generation {identity} to {output}", flush=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--benchmarks", type=Path, default=Path("artifacts/sarimax"))
    parser.add_argument("--benchmark-id", help="pin a verified SARIMAX generation")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/random-forest"))
    parser.add_argument(
        "--rows", type=int, default=PRIMARY_ROWS, help="pooled upper limit per output"
    )
    args = parser.parse_args(argv)
    if not 6_000 <= args.rows <= MAX_ROWS:
        parser.error(f"--rows must be between 6000 and {MAX_ROWS}")
    try:
        with PeakMemory() as memory:
            run(args, memory)
    except (KeyError, OSError, ValueError, AssertionError) as error:
        print(f"AtmosIQ Random Forest report failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
