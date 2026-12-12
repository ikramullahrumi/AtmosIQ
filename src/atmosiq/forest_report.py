"""Fit Lahore Random Forests and evaluate frozen retrospective validation benchmarks."""

import argparse
import csv
import gzip
import sys
from dataclasses import replace
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np

from atmosiq.baselines import POLICY_VERSION, proxy_targets
from atmosiq.benchmarks import archive_reference, publish, resolve, stage_at
from atmosiq.domain import RAIN_EVENT_MM
from atmosiq.evaluation import DIRECTION, RAIN, angular_error, selection_loss
from atmosiq.forest_evaluation import score_validation
from atmosiq.forest_features import build_grid
from atmosiq.ingestion.storage import write_snapshot
from atmosiq.protocol import (
    MAX_HORIZON,
    PROTOCOL,
    ExperimentBudget,
    IncompleteExperiment,
    select_candidate,
)
from atmosiq.random_forest import (
    CONFIGS,
    FIT_LIMIT,
    MAX_ROWS,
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
from atmosiq.targets import OUTPUTS, load_archive
from atmosiq.time import HOUR, timestamp, utc_key

PURGE_HOURS = MAX_HORIZON
BUDGET_SECONDS = 45 * 60
MEMORY_LIMIT = 2 * 1024**3


def development_snapshot(snapshot: dict) -> dict:
    return {
        **snapshot,
        "records": [
            row
            for row in snapshot["records"]
            if PROTOCOL.fit.start <= timestamp(row["timestamp_utc"]) < PROTOCOL.test.start
        ],
    }


def rain_partitions(fit_end: int, calibration_end: int) -> tuple[Keys, Keys]:
    fit = partition_keys(0, fit_end, origin_end=fit_end - PURGE_HOURS)
    return fit, partition_keys(fit_end, calibration_end)


def _features(grid, keys):
    return grid.matrix(keys.origin, keys.horizon)


def validation_keys(grid) -> Keys:
    return partition_keys(
        grid.index(PROTOCOL.comparison.start), grid.index(PROTOCOL.comparison.end)
    )


def night_policy(grid, train_end: int) -> dict:
    keys = np.arange(train_end)
    y = grid.targets[UV][:train_end]
    eligible = grid.night(keys) & np.isfinite(y)
    positive = int(np.count_nonzero(y[eligible] > 0))
    return {
        "training_night_hours": int(eligible.sum()),
        "positive_training_references": positive,
        "enabled": True,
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


def candidate_plan() -> dict:
    return {
        output: ("compact", "expanded", "hurdle") if output == PRECIP else ("compact", "expanded")
        for output in OUTPUTS
    }


def fit_models(grid, log: FitLog, memory: PeakMemory, requested_rows: int):
    def peak():
        memory.update()
        return memory.peak

    budget = ExperimentBudget(BUDGET_SECONDS, memory=peak, memory_limit=MEMORY_LIMIT)
    fit_end = grid.index(PROTOCOL.fit.end)
    selection = partition_keys(
        grid.index(PROTOCOL.selection.start), grid.index(PROTOCOL.selection.end)
    )
    full_train = partition_keys(0, fit_end)
    rain_fit, rain_calibration = rain_partitions(fit_end, grid.index(PROTOCOL.calibration.end))
    night = night_policy(grid, fit_end)
    plan = candidate_plan()
    models, sampling, all_attempts = {}, {}, {}
    for output, names in plan.items():
        budget.check()
        source = rain_fit if output == RAIN else full_train
        sample = train_sample(grid, source, output, requested_rows)
        sampling[output] = sample_summary(grid, sample, output)
        attempts, options = {}, {}
        for name in names:
            budget.check()
            config = CONFIGS[int(name == "expanded")]
            model = fit_forest(
                grid, sample, output, config, log, f"{output} {name}", hurdle=name == "hurdle"
            )
            calibration = (
                _calibrate(model, grid, rain_calibration, selection) if output == RAIN else None
            )
            predictions, _ = _point_predictions(grid, selection, model, night["enabled"])
            targets = grid.targets[output][selection.valid]
            score = _loss(output, targets, predictions)
            attempts[name] = {"config": config, "screen": score, "calibration": calibration}
            if score["mse"] is not None and score["eligible"] == score["scored"]:
                attempts[name]["loss"] = selection_loss(output, targets, predictions)
                options[name] = model
            budget.check()
        winner = select_candidate(names, {name: row.get("loss") for name, row in attempts.items()})
        models[output] = options[winner]
        attempts[winner]["selected"] = True
        all_attempts[output] = attempts

    return models, {
        "status": "complete",
        "seed": SEED,
        "budget_seconds": BUDGET_SECONDS,
        "memory_limit_bytes": MEMORY_LIMIT,
        "requested_rows": requested_rows,
        "architecture": "pooled direct horizon-conditioned",
        "training": sampling,
        "selection": all_attempts,
        "uv_night_policy": night,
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
    protocol = PROTOCOL.config()
    provenance = archive_reference(args.manifest, digest, acquired)
    benchmark = resolve(args.benchmarks, "sarimax", expected_id=args.benchmark_id)
    benchmark.check(provenance, protocol["splits"], protocol["evaluation_protocol"])
    archive = development_snapshot(snapshot)
    targets, eligibility = proxy_targets(archive, acquired, acquired)
    grid = build_grid(archive, targets, PROTOCOL.fit.start, PROTOCOL.comparison.end)
    feature_seconds = perf_counter() - start
    log = FitLog()
    try:
        models, training = fit_models(grid, log, memory, args.rows)
    except IncompleteExperiment:
        raise
    except ValueError as error:
        raise IncompleteExperiment(
            f"candidate plan produced no complete family: {error}"
        ) from error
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
        **protocol,
        "rain_fit_origin_end_exclusive_utc": utc_key(PROTOCOL.fit.end - PURGE_HOURS * HOUR),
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
    parser.add_argument("--benchmarks", type=Path, default=Path("artifacts/scientific-v2/sarimax"))
    parser.add_argument("--benchmark-id", help="pin a verified SARIMAX generation")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/scientific-v2/random-forest")
    )
    parser.add_argument(
        "--rows", type=int, default=PRIMARY_ROWS, help="pooled upper limit per output"
    )
    args = parser.parse_args(argv)
    if not 6_000 <= args.rows <= MAX_ROWS:
        parser.error(f"--rows must be between 6000 and {MAX_ROWS}")
    try:
        with PeakMemory() as memory:
            run(args, memory)
    except KeyboardInterrupt:
        print("Incomplete experiment: Random Forest run interrupted", file=sys.stderr)
        return 130
    except (KeyError, OSError, ValueError, AssertionError) as error:
        print(f"AtmosIQ Random Forest report failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
