"""Bounded local TreeSHAP and Integrated Gradients for pinned Lahore models."""

import argparse
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path
from threading import Event, Thread
from time import monotonic

import joblib
import numpy as np
import psutil
import torch

from atmosiq.baselines import proxy_targets
from atmosiq.benchmarks import stage_at
from atmosiq.forest_features import build_grid
from atmosiq.forest_report import development_snapshot
from atmosiq.ingestion.archive import checksum
from atmosiq.ingestion.storage import write_snapshot
from atmosiq.lstm import OUTPUT_INDEX
from atmosiq.lstm_data import (
    FUTURE_COLUMNS,
    OBSERVATION_COLUMNS,
    OFFSETS,
    SEQUENCE_COLUMNS,
    PreparedHistory,
    build_history,
)
from atmosiq.lstm_report import load_model
from atmosiq.model_selection import (
    ACQUISITION_SHA256,
    ARCHIVE_SHA256,
    ROOT,
    load_generations,
    verify_comparison,
)
from atmosiq.protocol import PROTOCOL, VERSION
from atmosiq.random_forest import positive_probability
from atmosiq.targets import load_archive
from atmosiq.time import timestamp

ORIGINS = (
    "2026-06-15T12:00:00Z",
    "2026-07-07T12:00:00Z",
    "2026-08-01T12:00:00Z",
    "2026-08-28T12:00:00Z",
)
HORIZONS = (1, 12, 24)
FOREST_OUTPUTS = ("us_aqi", "precipitation", "rain_probability")
LSTM_OUTPUTS = ("us_aqi", "rain_probability", "uv_index")
TIME_LIMIT = 30 * 60
MEMORY_LIMIT = 2 * 1024**3


def tree_components(forest, matrix, feature_names):
    """Explain the imputed estimator input, with explicit component semantics."""
    import shap

    names = tuple(feature_names)
    if forest.feature_names != names or matrix.ndim != 2 or matrix.shape[1] != len(names):
        raise ValueError("explanation input does not match the fitted feature order")
    data = forest.imputer.transform(matrix)
    if data.shape != matrix.shape or not np.isfinite(data).all():
        raise ValueError("fitted imputer did not preserve the expected explanation schema")
    components = [(forest.estimator, "raw estimator", False)]
    if forest.intensity is not None:
        components = [
            (forest.estimator, "wet probability before the hurdle product", True),
            (forest.intensity, "wet conditional amount in mm before the hurdle product", False),
        ]
    elif forest.output == "rain_probability":
        components = [(forest.estimator, "rain probability before calibration", True)]
    elif forest.output == "precipitation":
        components = [(forest.estimator, "raw precipitation amount in mm before clipping", False)]
    elif forest.output == "us_aqi":
        components = [(forest.estimator, "raw US AQI index before clipping", False)]
    report = []
    for estimator, label, classifier in components:
        explainer = shap.TreeExplainer(estimator, feature_perturbation="tree_path_dependent")
        contribution = explainer.shap_values(data, check_additivity=False)
        baseline = explainer.expected_value
        if classifier:
            positive = np.flatnonzero(estimator.classes_ == 1)
            if positive.size != 1:
                raise ValueError("classifier explanation requires the fitted positive class")
            column = int(positive[0])
            contribution = np.asarray(contribution)[:, :, column]
            baseline = np.asarray(baseline)[column]
            prediction = positive_probability(estimator, data)
        else:
            prediction = estimator.predict(data)
        contribution = np.asarray(contribution, dtype=float)
        if contribution.shape != data.shape or not np.isfinite(contribution).all():
            raise ValueError(
                "TreeSHAP returned an unexpected attribution shape or nonfinite values"
            )
        baseline = float(np.asarray(baseline).item())
        errors = baseline + contribution.sum(axis=1) - prediction
        np.testing.assert_allclose(errors, 0, atol=1e-6, rtol=0)
        report.append(
            {
                "method": "TreeSHAP",
                "target": label,
                "background": "tree path frequencies from fitted estimator; no external background",
                "feature_order": names,
                "imputed_inputs": data.tolist(),
                "baseline": baseline,
                "prediction": prediction.tolist(),
                "contribution": contribution.tolist(),
                "mean_absolute_contribution": np.abs(contribution).mean(axis=0).tolist(),
                "maximum_additivity_error": float(np.max(np.abs(errors))),
            }
        )
    return report


def integrated_gradients(
    model, history, future, history_base, future_base, channel, horizon, steps
):
    """Integrate gradients of one raw decoder output along a straight input path."""
    actual = (history, future)
    baseline = (history_base, future_base)
    delta = tuple(value - base for value, base in zip(actual, baseline, strict=True))
    gradients = [torch.zeros_like(value) for value in actual]
    for offset in range(steps + 1):
        inputs = tuple(
            (base + offset / steps * change).detach().requires_grad_()
            for base, change in zip(baseline, delta, strict=True)
        )
        target = model(*inputs)[:, horizon - 1, channel].sum()
        for total, gradient in zip(gradients, torch.autograd.grad(target, inputs), strict=True):
            total.add_(gradient, alpha=0.5 if offset in (0, steps) else 1.0)
    values = tuple(change * total / steps for change, total in zip(delta, gradients, strict=True))
    with torch.no_grad():
        prediction = model(*actual)[:, horizon - 1, channel]
        reference = model(*baseline)[:, horizon - 1, channel]
    residual = sum(value.flatten(1).sum(dim=1) for value in values) - (prediction - reference)
    return values, prediction, reference, residual


def explain_sequence(model, sequence, future, output, horizon):
    if (
        output not in LSTM_OUTPUTS
        or horizon not in HORIZONS
        or sequence.ndim != 3
        or sequence.shape[1:] != (len(OFFSETS), len(SEQUENCE_COLUMNS))
        or future.shape != (len(sequence), 24, len(FUTURE_COLUMNS))
    ):
        raise ValueError("LSTM attribution needs a supported output and the frozen input schema")
    history, decoder = torch.from_numpy(sequence), torch.from_numpy(future)
    history_base = history.clone()
    history_base[:, :, : len(OBSERVATION_COLUMNS)] = 0
    decoder_base = torch.zeros_like(decoder)
    args = (model, history, decoder, history_base, decoder_base, OUTPUT_INDEX[output], horizon)
    coarse, *_ = integrated_gradients(*args, 64)
    values, forecast, reference, residual = integrated_gradients(*args, 128)
    completeness = float(residual.detach().abs().max())
    change = float((forecast - reference).abs().max())
    convergence = max(
        float((left - right).detach().abs().max())
        for left, right in zip(coarse, values, strict=True)
    )
    if (
        not np.isfinite([completeness, convergence, change]).all()
        or completeness > 0.005 * max(1.0, change)
        or convergence > 0.005 * max(1.0, change)
    ):
        return {
            "status": "unverified",
            "output": output,
            "horizon_hours": horizon,
            "maximum_completeness_error": completeness if np.isfinite(completeness) else None,
            "maximum_step_change": convergence if np.isfinite(convergence) else None,
        }
    seq, deterministic = (value.detach().numpy() for value in values)
    return {
        "status": "verified",
        "method": "integrated_gradients",
        "output": output,
        "horizon_hours": horizon,
        "target": "raw rain logit" if output == "rain_probability" else "raw standardized scalar",
        "baseline": "fitting medians, fixed masks, and zero decoder coordinates",
        "steps": 128,
        "coarse_steps": 64,
        "sequence_features": SEQUENCE_COLUMNS,
        "sequence_offsets_hours": OFFSETS.tolist(),
        "decoder_features": FUTURE_COLUMNS,
        "forecast": forecast.tolist(),
        "reference": reference.tolist(),
        "sequence_contribution": seq.tolist(),
        "decoder_contribution_at_horizon": deterministic[:, horizon - 1, :].tolist(),
        "mean_absolute_sequence_contribution": np.abs(seq).mean(axis=(0, 1)).tolist(),
        "mean_absolute_decoder_contribution": np.abs(deterministic[:, horizon - 1])
        .mean(0)
        .tolist(),
        "maximum_completeness_error": completeness,
        "maximum_step_change": convergence,
    }


def archive_inputs(history_path, manifest_path):
    if checksum(history_path) != ARCHIVE_SHA256 or checksum(manifest_path) != ACQUISITION_SHA256:
        raise ValueError("archive and acquisition manifest must match the frozen evidence")
    snapshot, _, acquired = load_archive(history_path, manifest_path)
    snapshot = development_snapshot(snapshot)
    targets, _ = proxy_targets(snapshot, acquired, acquired)
    return snapshot, targets


def explanations(generations, snapshot, targets):
    forest_bundle = generations["random_forest"]
    saved = joblib.load(forest_bundle.path / "model.joblib")
    grid = build_grid(snapshot, targets, PROTOCOL.fit.start, PROTOCOL.comparison.end)
    if (
        saved["config"] != forest_bundle.manifest["config"]
        or saved["schema"] != grid.schema
        or grid.schema != forest_bundle.manifest["feature_schema"]
    ):
        raise ValueError("Random Forest model schema or config differs from pinned evidence")
    origins = [timestamp(origin) for origin in ORIGINS]
    indices = np.array([grid.index(origin) for origin in origins])
    matrix = grid.matrix(np.repeat(indices, len(HORIZONS)), np.tile(HORIZONS, len(indices)))
    forest = {
        output: tree_components(saved["models"][output], matrix, grid.schema["ordered_names"])
        for output in FOREST_OUTPUTS
    }
    bundle = generations["lstm"]
    model, stats, _ = load_model(bundle.path)
    history = build_history(snapshot, targets, PROTOCOL)
    prepared = PreparedHistory.from_stats(history, stats)
    sequence, future = prepared.inputs(
        np.array([history.index(origin) for origin in origins]),
        history.index(PROTOCOL.comparison.end),
    )
    lstm = [
        explain_sequence(model, sequence, future, output, horizon)
        for output in LSTM_OUTPUTS
        for horizon in HORIZONS
    ]
    return {"random_forest": forest, "lstm": lstm}


def verify_explanations(path):
    manifest = json.loads((path / "manifest.json").read_bytes())
    artifact = path / "explanations.json"
    if manifest["version"] != 1 or manifest["explanations_sha256"] != checksum(artifact):
        raise ValueError("explanation artifact checksum or format differs")
    payload = json.loads(artifact.read_bytes())
    if payload["version"] != 1 or payload["protocol"] != VERSION:
        raise ValueError("incompatible explanation artifact")
    return payload


def watch(stop, started, process, usage):
    while not stop.wait(0.2):
        info = process.memory_info()
        usage[0] = max(usage[0], info.rss, getattr(info, "peak_wset", 0))
        if usage[0] >= MEMORY_LIMIT or monotonic() - started >= TIME_LIMIT:
            print(
                "Explanation process exceeded its time or memory limit.",
                file=sys.stderr,
                flush=True,
            )
            os._exit(1)


def check_comparison(path, identity, generations):
    manifest = verify_comparison(path)
    if manifest["id"] != identity or manifest["final_test"] != "sealed":
        raise ValueError("explanations require the pinned, sealed comparison manifest")
    if manifest["generations"].keys() != generations.keys() or any(
        manifest["generations"][family]["id"] != bundle.reference["id"]
        or manifest["generations"][family]["files"] != bundle.manifest["files"]
        or manifest["generations"][family]["manifest_sha256"]
        != checksum(bundle.path / "manifest.json")
        or manifest["archive"] != bundle.manifest["archive"]
        for family, bundle in generations.items()
    ):
        raise ValueError("comparison benchmark bindings differ from the verified generations")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--benchmarks", type=Path, default=ROOT)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--comparison-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    started, stop, usage = monotonic(), Event(), [0]
    watcher = Thread(target=watch, args=(stop, started, psutil.Process(), usage), daemon=True)
    watcher.start()
    try:
        output = args.output_dir.resolve()
        if output.exists() or output.is_relative_to(args.benchmarks.resolve()):
            raise ValueError("use a new explanation directory outside the benchmark tree")
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        generations = load_generations(args.benchmarks)
        check_comparison(args.comparison, args.comparison_id, generations)
        snapshot, targets = archive_inputs(args.history, args.manifest)
        result = explanations(generations, snapshot, targets)
        payload = {
            "version": 1,
            "protocol": VERSION,
            "track": "retrospective",
            "final_test": "sealed",
            "comparison_id": args.comparison_id,
            "origins_utc": ORIGINS,
            "horizons_hours": HORIZONS,
            "generations": [bundle.reference for bundle in generations.values()],
            "archive_sha256": ARCHIVE_SHA256,
            "dependencies": {
                name: version(name) for name in ("shap", "numpy", "torch", "scikit-learn")
            },
            "seconds": monotonic() - started,
            "peak_sampled_bytes": usage[0],
            **result,
        }
        with stage_at(output.parent) as stage:
            write_snapshot(stage / "explanations.json", payload)
            write_snapshot(
                stage / "manifest.json",
                {"version": 1, "explanations_sha256": checksum(stage / "explanations.json")},
            )
            verify_explanations(stage)
            stage.rename(output)
        print(f"Saved retrospective explanations to {output}")
    except (KeyError, AssertionError, ValueError, OSError) as error:
        print(f"AtmosIQ explanation failed: {error}", file=sys.stderr)
        return 1
    finally:
        stop.set()
        watcher.join()
    return 0


if __name__ == "__main__":
    sys.exit(main())
