"""Fit the fixed Lahore LSTM candidates and publish a scientific v2 benchmark."""

import argparse
import csv
import gzip
import io
import json
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from atmosiq.baselines import POLICY_VERSION, proxy_targets
from atmosiq.benchmarks import (
    LSTM_WEIGHTS,
    archive_reference,
    publish,
    resolve,
    stage_at,
    verify_ancestors,
)
from atmosiq.domain import RAIN_EVENT_MM
from atmosiq.evaluation import RAIN
from atmosiq.forest_evaluation import score_validation
from atmosiq.ingestion.archive import checksum
from atmosiq.ingestion.storage import write_snapshot
from atmosiq.lstm import (
    BATCH_SIZE,
    CALIBRATOR,
    CANDIDATES,
    DECODER_WIDTH,
    EPOCHS,
    OPTIMIZER,
    SEED,
    THREADS,
    ForecastLSTM,
    decode,
    fit_calibrator,
    fit_candidate,
    predict,
    rank_candidates,
    selection_scores,
)
from atmosiq.lstm_data import (
    CONTINUOUS,
    FUTURE_COLUMNS,
    SEQUENCE,
    SEQUENCE_COLUMNS,
    PreparedHistory,
    build_history,
    fit_preprocessing,
)
from atmosiq.protocol import MAX_HORIZON, PROTOCOL, VERSION, ExperimentBudget
from atmosiq.random_forest import PeakMemory, partition_keys
from atmosiq.targets import HORIZONS, OUTPUTS, load_archive
from atmosiq.time import HOUR, timestamp, utc_key

PARENT = "72085b332c92ac587525b85102d495c07354724d7330b6b5d657e4112abe4be2"
DEFAULT_ROOT = Path("artifacts/scientific-v2")
CANDIDATE_BUDGET = 45 * 60
MEMORY_LIMIT = 2 * 1024**3
FEATURE_SCHEMA = {
    "version": 1,
    "history_hours": SEQUENCE,
    "sequence_columns": list(SEQUENCE_COLUMNS),
    "future_columns": list(FUTURE_COLUMNS),
    "horizons_hours": list(HORIZONS),
    "outputs": list(OUTPUTS),
}
TRANSFORMS = {
    "continuous": "training target mean and population std",
    "precipitation": "training-standardized log1p, expm1 and nonnegative clamp",
    "rain_probability": "logit with selected raw or isolated sigmoid",
    "wind_direction_10m": "sine and cosine with shared physical mask",
}


def keys_for(history, split):
    return partition_keys(history.index(split.start), history.index(split.end))


def architecture(candidate):
    return {
        "hidden": CANDIDATES[candidate],
        "decoder": DECODER_WIDTH,
        "layers": 1,
        "batch_first": True,
    }


def train_candidates(data, stats, protocol, budget):
    history = data.history
    calibration = keys_for(history, protocol.calibration)
    selection = keys_for(history, protocol.selection)
    candidates, models, calibrators = {}, {}, {}
    for name, hidden in CANDIDATES.items():
        budget.check()
        print(f"Fitting LSTM candidate {name}", flush=True)
        model, losses = fit_candidate(hidden, data, stats, protocol.fit, budget)
        rain_index = tuple(OUTPUTS).index(RAIN)
        logits = predict(model, data, protocol.calibration, calibration, budget=budget)
        calibrator = fit_calibrator(logits[:, rain_index], history.targets[RAIN][calibration.valid])
        raw = predict(model, data, protocol.selection, selection, budget=budget)
        calibrator["selected"] = "raw"
        values, _, variants = decode(raw, selection, history, stats, calibrator, comparison=False)
        target = history.targets[RAIN][selection.valid]
        eligible = np.isfinite(target)
        if not eligible.any() or any(
            not np.isfinite(variants[name][eligible]).all() for name in ("raw", "sigmoid")
        ):
            raise ValueError("rain selection requires finite probabilities for both variants")
        brier = {
            variant: float(np.mean((variants[variant][eligible] - target[eligible]) ** 2))
            for variant in ("raw", "sigmoid")
        }
        if brier["sigmoid"] < brier["raw"]:
            calibrator["selected"] = "sigmoid"
            values[RAIN] = variants["sigmoid"]
        scores = selection_scores(selection, history.targets, values)
        models[name], calibrators[name] = model, calibrator
        candidates[name] = {
            "hidden": hidden,
            "training_history": losses,
            "selection": scores,
            "calibration": {**calibrator, "selection_brier": brier},
        }
        budget.check()
    selected, ranks, totals = rank_candidates(
        {name: row["selection"] for name, row in candidates.items()}
    )
    return (
        selected,
        models[selected],
        calibrators[selected],
        {
            "status": "complete",
            "candidates": candidates,
            "ranks": ranks,
            "rank_totals": totals,
            "selected": selected,
        },
    )


def write_model(stage, model, config, stats, calibrator):
    weights = stage / LSTM_WEIGHTS
    torch.save(model.state_dict(), weights)
    write_snapshot(
        stage / "model.json",
        {
            "config": config,
            "feature_schema": FEATURE_SCHEMA,
            "preprocessing": stats,
            "calibration": calibrator,
            "transforms": TRANSFORMS,
            "weights_sha256": checksum(weights),
        },
    )


def load_model(stage):
    payload = json.loads((stage / "model.json").read_bytes())
    config = payload["config"]
    candidate = config["candidate"]
    weights = stage / LSTM_WEIGHTS
    if (
        config["family"] != "LSTM"
        or config["format_version"] != 1
        or config["evaluation_protocol"] != VERSION
        or config["architecture"] != architecture(candidate)
        or payload["feature_schema"] != FEATURE_SCHEMA
        or payload["transforms"] != TRANSFORMS
        or payload["weights_sha256"] != checksum(weights)
    ):
        raise ValueError("invalid LSTM model metadata or weight digest")
    stats, calibrator = payload["preprocessing"], payload["calibration"]
    center, scale = np.asarray(stats["median"]), np.asarray(stats["scale"])
    target_scale = np.asarray(
        [[stats["targets"][name][key] for key in ("mean", "scale")] for name in CONTINUOUS]
    )
    if (
        center.shape != ((len(SEQUENCE_COLUMNS) - 1) // 2,)
        or center.shape != scale.shape
        or not np.isfinite(center).all()
        or not np.isfinite(scale).all()
        or np.any(scale <= 0)
        or not np.isfinite(target_scale).all()
        or np.any(target_scale[:, 1] <= 0)
        or calibrator["selected"] not in ("raw", "sigmoid")
        or not np.isfinite([calibrator["slope"], calibrator["intercept"]]).all()
    ):
        raise ValueError("invalid LSTM preprocessing or calibration")
    model = ForecastLSTM(CANDIDATES[candidate]).cpu()
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or any(
        not isinstance(tensor, torch.Tensor)
        or tensor.dtype != torch.float32
        or not torch.isfinite(tensor).all()
        for tensor in state.values()
    ):
        raise ValueError("invalid LSTM weight state")
    model.load_state_dict(state, strict=True)
    return model.eval(), stats, calibrator


def run(args, memory, protocol=PROTOCOL):
    started = perf_counter()
    output = args.output_dir.resolve()
    excluded = (
        args.history.resolve().parent,
        args.manifest.resolve().parent,
        *(args.benchmarks.resolve() / name for name in ("baselines", "sarimax", "random-forest")),
    )
    if output == args.benchmarks.resolve() or any(output.is_relative_to(path) for path in excluded):
        raise ValueError("use a separate LSTM generation directory")
    snapshot, digest, acquired = load_archive(args.history, args.manifest)
    if acquired is None:
        raise ValueError("archive manifest needs a completed acquisition")
    archive = archive_reference(args.manifest, digest, acquired)
    parent = resolve(args.benchmarks / "random-forest", "random_forest", expected_id=args.parent_id)
    parent.check(archive, protocol.config()["splits"], VERSION)
    verify_ancestors(parent, args.benchmarks)

    snapshot = {
        **snapshot,
        "records": [
            row
            for row in snapshot["records"]
            if protocol.fit.start <= timestamp(row["timestamp_utc"]) < protocol.comparison.end
        ],
    }
    targets, _ = proxy_targets(snapshot, acquired, acquired)
    history = build_history(snapshot, targets, protocol)
    stats = fit_preprocessing(history, protocol.fit)
    data = PreparedHistory.from_stats(history, stats)
    preparation_seconds = perf_counter() - started

    def peak():
        memory.update()
        return memory.peak

    budget = ExperimentBudget(CANDIDATE_BUDGET, memory=peak, memory_limit=MEMORY_LIMIT)
    start_training = perf_counter()
    selected, model, calibrator, training = train_candidates(data, stats, protocol, budget)
    training_seconds = perf_counter() - start_training
    config = {
        "family": "LSTM",
        "format_version": 1,
        "candidate": selected,
        "architecture": architecture(selected),
        "policy_version": POLICY_VERSION,
        "track": "retrospective",
        "final_test": "sealed",
        **protocol.config(),
        "rain_threshold_mm": RAIN_EVENT_MM,
        "dataset_sha256": digest,
        "archive_acquired_by_utc": acquired.isoformat(),
        "parent_generation": parent.reference,
        "benchmark_predictions_sha256": parent.reference["predictions_sha256"],
        "seed": SEED,
        "device": "cpu",
        "threads": THREADS,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "optimizer": OPTIMIZER,
        "calibrator_settings": CALIBRATOR,
        "initialization": {"weight_uniform": [-0.1, 0.1], "bias": 0},
        "rain_fit_purge_hours": MAX_HORIZON,
        "rain_fit_origin_end_exclusive_utc": utc_key(protocol.fit.end - MAX_HORIZON * HOUR),
        "candidate_budget_seconds": CANDIDATE_BUDGET,
        "memory_limit_bytes": MEMORY_LIMIT,
        "python": sys.version.split()[0],
        "dependencies": {
            name: version(name) for name in ("torch", "numpy", "scikit-learn", "psutil")
        },
    }
    keys = keys_for(history, protocol.comparison)
    with stage_at(output) as stage:
        write_model(stage, model, config, stats, calibrator)
        loaded, loaded_stats, loaded_cal = load_model(stage)
        expected_raw = predict(model, data, protocol.comparison, keys)
        raw = predict(
            loaded, PreparedHistory.from_stats(history, loaded_stats), protocol.comparison, keys
        )
        np.testing.assert_allclose(raw, expected_raw, rtol=0, atol=0)
        values, flags, rain = decode(raw, keys, history, loaded_stats, loaded_cal, comparison=True)
        expected, expected_flags, expected_rain = decode(
            expected_raw, keys, history, stats, calibrator, comparison=True
        )
        for actual, original in (
            (values, expected),
            (flags, expected_flags),
            (rain, expected_rain),
        ):
            for name in actual:
                np.testing.assert_array_equal(actual[name], original[name])
        predictions = stage / "validation-predictions.csv.gz"
        with (
            parent.rows() as comparison,
            predictions.open("wb") as file,
            gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as compressed,
            io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream,
        ):
            scores = score_validation(
                history,
                keys,
                values,
                flags,
                rain,
                comparison,
                csv.writer(stream, lineterminator="\n"),
                family="lstm",
            )
        memory.update()
        write_snapshot(
            stage / "validation.json",
            {
                "config": config,
                "feature_schema": FEATURE_SCHEMA,
                "eligible_fitting_keys": stats["eligible_fitting_keys"],
                "training": training,
                "validation": scores,
                "reloaded_keys": len(keys) * len(OUTPUTS),
                "reload_parity": {"rtol": 0, "atol": 0},
                "runtime": {
                    "preparation_seconds": preparation_seconds,
                    "candidate_seconds": training_seconds,
                    "elapsed_before_publication_seconds": perf_counter() - started,
                    "peak_process_bytes": memory.peak,
                },
                "artifacts": {
                    path.name: {"sha256": checksum(path), "bytes": path.stat().st_size}
                    for path in (predictions, stage / "model.json", stage / LSTM_WEIGHTS)
                },
            },
        )
        identity = publish(output, stage, "lstm", archive, comparison=parent)
    print(f"Published LSTM generation {identity}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--benchmarks", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--parent-id", default=PARENT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_ROOT / "lstm")
    args = parser.parse_args(argv)
    try:
        with PeakMemory() as memory:
            run(args, memory)
    except KeyboardInterrupt:
        print("Incomplete experiment: LSTM interrupted", file=sys.stderr)
        return 130
    except (ValueError, OSError, KeyError, RuntimeError, AssertionError) as error:
        print(f"Incomplete LSTM experiment: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
