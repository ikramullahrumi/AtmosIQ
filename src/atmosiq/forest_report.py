"""Fit Lahore Random Forests and evaluate frozen retrospective validation benchmarks."""

import argparse
import csv
import gzip
import json
import sys
from dataclasses import replace
from hashlib import file_digest
from importlib.metadata import version
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import joblib
import numpy as np

from atmosiq.baselines import POLICY_VERSION, proxy_targets
from atmosiq.benchmarks import archive_reference, publish, resolve, stage_at
from atmosiq.domain import RAIN_EVENT_MM
from atmosiq.evaluation import DIRECTION, RAIN, angular_error, selection_loss
from atmosiq.forest_diagnostics import selection_coverage, undefined_direction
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
    raw = _loss(RAIN, target, model.predict(x, raw=True))
    model.calibrated = True
    calibrated = _loss(RAIN, target, model.predict(x))
    raw_brier, calibrated_brier = raw["mse"], calibrated["mse"]
    model.calibrated = (
        calibrated_brier is not None and raw_brier is not None and calibrated_brier < raw_brier
    )
    return {
        "training_calibration_keys": len(y),
        "training_calibration_event_rate": float(y.mean()),
        "screen_raw_brier": raw_brier,
        "screen_calibrated_brier": calibrated_brier,
        "screen_raw_scored": raw["scored"],
        "screen_calibrated_scored": calibrated["scored"],
        "selected": "sigmoid" if model.calibrated else "raw",
    }


def candidate_plan() -> dict:
    return {
        output: ("compact", "expanded", "hurdle") if output == PRECIP else ("compact", "expanded")
        for output in OUTPUTS
    }


def fit_models(grid, log: FitLog, memory: PeakMemory, requested_rows: int, emit=None):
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
    if emit is not None:
        emit(
            {
                "event": "plan_started",
                "candidates": plan,
                "splits": PROTOCOL.config()["splits"],
                "requested_rows": requested_rows,
                "seed": SEED,
                "fit_limit": FIT_LIMIT,
                "budget_seconds": BUDGET_SECONDS,
                "memory_limit_bytes": MEMORY_LIMIT,
            }
        )
    models, sampling, all_attempts = {}, {}, {}
    order = 0
    for output, names in plan.items():
        budget.check()
        source = rain_fit if output == RAIN else full_train
        sample = train_sample(grid, source, output, requested_rows)
        sampling[output] = sample_summary(grid, sample, output)
        attempts, options = {}, {}
        for name in names:
            budget.check()
            order += 1
            config = CONFIGS[int(name == "expanded")]
            model, attempt = _fit_candidate(
                grid,
                sample,
                output,
                config,
                name,
                selection,
                rain_calibration,
                night["enabled"],
                log,
                emit,
                order=order,
            )
            attempts[name] = attempt
            if "loss" in attempt:
                options[name] = model
            budget.check()
        try:
            winner = select_candidate(
                names, {name: row.get("loss") for name, row in attempts.items()}
            )
        except ValueError as error:
            raise IncompleteExperiment(f"{output}: {error}") from error
        models[output] = options[winner]
        attempts[winner]["selected"] = True
        all_attempts[output] = attempts
        if emit is not None:
            emit(
                {
                    "event": "candidate_selected",
                    "output": output,
                    "candidate": winner,
                    "selection_loss": attempts[winner]["loss"],
                }
            )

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


def _ranking_loss(output, targets, predictions, eligible):
    return selection_loss(output, targets[eligible], predictions[eligible])


def _fit_candidate(
    grid, sample, output, config, name, selection, rain_calibration, night, log, emit, *, order
):
    start = len(log.entries)
    context = {
        "output": output,
        "candidate": name,
        "config": config,
        "order": order,
        "hurdle": name == "hurdle",
    }
    phase = "fit"
    details = {}
    targets = grid.targets[output][selection.valid]
    eligible = np.isfinite(targets)
    if emit is not None:
        emit({"event": "candidate_started", **context})
    try:
        model = fit_forest(
            grid, sample, output, config, log, f"{output} {name}", hurdle=context["hurdle"]
        )
        phase = "calibration"
        calibration = (
            _calibrate(model, grid, rain_calibration, selection) if output == RAIN else None
        )
        if calibration is not None:
            details["calibration"] = calibration
        phase = "selection_prediction"
        raw = model.predict(_features(grid, selection))
        details["prediction_shape"] = list(raw.shape)
        expected_shape = (len(selection), 2) if output == DIRECTION else (len(selection),)
        if raw.shape != expected_shape:
            raise ValueError(f"selection prediction shape {raw.shape}, expected {expected_shape}")
        # The selection gate has no predicted-speed input. Comparison applies its own calm mask.
        mask = grid.night(selection.valid) if night and output == UV else None
        predictions, _ = constrain(output, raw, night=mask)
        phase = "selection_coverage"
        coverage = selection_coverage(
            grid.start,
            selection,
            eligible,
            selection,
            predictions,
            undefined=undefined_direction(raw) if output == DIRECTION else None,
        )
        details["coverage"] = coverage
        score = _loss(output, targets, predictions)
        attempt = {"config": config, "screen": score, "calibration": calibration}
        if coverage["rejection_reason"] is None:
            loss = _ranking_loss(output, targets, predictions, eligible)
            if isfinite(loss):
                attempt["loss"] = loss
            else:
                coverage["rejection_reason"] = "nonfinite_selection_loss"
        details["selection_loss"] = attempt.get("loss")
        details["status"] = "eligible" if "loss" in attempt else "rejected"
        return model, attempt
    except (Exception, KeyboardInterrupt) as error:
        if emit is not None and "coverage" not in details:
            details["coverage"] = selection_coverage(
                grid.start,
                selection,
                eligible,
                selection.subset(slice(0, 0)),
                np.empty(0),
            )
            details["coverage"]["rejection_reason"] = f"{phase}_failed"
        details.update(
            status="failed", phase=phase, error=str(error), error_type=type(error).__name__
        )
        raise
    finally:
        if emit is not None:
            entries = log.entries[start:]
            completed = sum(entry["status"] == "completed" for entry in entries)
            emit(
                {
                    "event": "candidate_finished",
                    **context,
                    **details,
                    "fit_status": (
                        "completed" if phase != "fit" else "failed" if entries else "not_started"
                    ),
                    "attempted_fits": len(entries),
                    "completed_fits": completed,
                }
            )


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


def run(args, memory: PeakMemory, emit=None) -> None:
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
    log = FitLog(emit)
    try:
        models, training = fit_models(grid, log, memory, args.rows, emit)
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
        "--diagnostics-dir",
        type=Path,
        help="parent for separate per-run selection diagnostics",
    )
    parser.add_argument(
        "--rows", type=int, default=PRIMARY_ROWS, help="pooled upper limit per output"
    )
    args = parser.parse_args(argv)
    if not 6_000 <= args.rows <= MAX_ROWS:
        parser.error(f"--rows must be between 6000 and {MAX_ROWS}")
    directory = args.diagnostics_dir or args.output_dir.parent / "diagnostics" / "random-forest"
    protected = (args.output_dir, args.benchmarks, args.history.parent, args.manifest.parent)
    if any(directory.resolve().is_relative_to(path.resolve()) for path in protected):
        parser.error("selection diagnostics directory must be separate from inputs and benchmarks")
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with (
            NamedTemporaryFile(
                "w",
                encoding="utf-8",
                dir=directory,
                prefix="selection-",
                suffix=".jsonl",
                delete=False,
            ) as diagnostic,
            PeakMemory() as memory,
        ):
            print(f"Random Forest selection diagnostics {diagnostic.name}", flush=True)

            def emit(event):
                diagnostic.write(json.dumps(event) + "\n")
                diagnostic.flush()

            try:
                run(args, memory, emit)
            except (Exception, KeyboardInterrupt) as error:
                emit({"event": "run_finished", "status": "incomplete", "error": str(error)})
                raise
            emit({"event": "run_finished", "status": "complete"})
    except KeyboardInterrupt:
        print("Incomplete experiment: Random Forest run interrupted", file=sys.stderr)
        return 130
    except (KeyError, OSError, ValueError, AssertionError) as error:
        print(f"AtmosIQ Random Forest report failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
