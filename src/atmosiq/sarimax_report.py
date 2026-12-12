"""Train compact SARIMAX models and compare validation forecasts with frozen baselines."""

import argparse
import csv
import gzip
import json
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from atmosiq.baselines import POLICY_VERSION, issue_hours, proxy_targets
from atmosiq.benchmarks import archive_reference, publish, resolve, stage_at
from atmosiq.domain import RAIN_EVENT_MM
from atmosiq.evaluation import (
    DIRECTION,
    RAIN,
    ForecastKey,
    evaluate_group,
    scientific_summary,
    selection_loss,
)
from atmosiq.ingestion.storage import write_snapshot
from atmosiq.protocol import PROTOCOL, ExperimentBudget, select_candidate
from atmosiq.sarimax import (
    CHANNELS,
    MAX_CANDIDATES,
    MAX_ITERATIONS,
    SPEED,
    STEPS,
    WIND_COS,
    WIND_SIN,
    bearings,
    candidate_orders,
    constrain,
    diagnostics,
    fit_candidate,
    fourier,
    predict,
    proxy_series,
)
from atmosiq.solar import constrain_uv
from atmosiq.targets import HORIZONS, OUTPUTS, Split, load_archive
from atmosiq.time import HOUR, timestamp, utc_key

BUDGET_SECONDS = 30 * 60
MODELS = ("sarimax", "climatology", "persistence")
PARITY_RTOL = 1e-9
PARITY_ATOL = 1e-11


def research_inputs(snapshot: dict, acquired) -> tuple[dict, dict]:
    dev = [
        row for row in snapshot["records"] if timestamp(row["timestamp_utc"]) < PROTOCOL.test.start
    ]
    return proxy_targets({**snapshot, "records": dev}, acquired, acquired)


def _uv_constraint(values, start):
    for index, horizon_index in zip(*np.where(np.isfinite(values)), strict=True):
        valid = start + (int(index) + int(horizon_index) + 1) * HOUR
        values[index, horizon_index] = constrain_uv(float(values[index, horizon_index]), valid)


def select_models(
    train, state_data, train_exog, state_exog, *, selection, state_start, budget=None
):
    budget = budget or ExperimentBudget(BUDGET_SECONDS)
    findings = {channel: diagnostics(channel, train[channel]) for channel in CHANNELS}
    plan = {
        channel: tuple(sorted(candidate_orders(findings[channel]["suggested_d"]), key=sum))
        for channel in CHANNELS
    }
    start = (selection.start - state_start) // HOUR
    stop = (selection.end - state_start) // HOUR
    origins, steps = np.indices((stop - start, STEPS))
    indices = start + origins + steps + 1
    within = indices < stop
    attempts = {}
    fits = {}

    for channel, orders in plan.items():
        attempts[channel] = {}
        fits[channel] = {}
        target = state_data[channel][np.minimum(indices, stop - 1)]
        eligible = within & np.isfinite(target)
        for order in orders:
            budget.check()
            try:
                artifact, summary = fit_candidate(channel, train[channel], train_exog, order)
                if artifact is not None:
                    raw = predict(
                        channel, artifact, state_data[channel][:stop], state_exog[: stop + STEPS]
                    )
                    values, _ = constrain(channel, raw[start:stop], artifact)
                    if channel == "uv_index":
                        _uv_constraint(values, selection.start)
                    scored = eligible & np.isfinite(values)
                    summary.update(
                        screen_eligible=int(eligible.sum()), screen_scored=int(scored.sum())
                    )
                    if scored.any() and np.array_equal(eligible, scored):
                        summary["screen_mse"] = selection_loss(
                            channel, target[scored], values[scored]
                        )
                        fits[channel][order] = artifact
            except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
                summary = {"order": order, "failure": str(error)}
            attempts[channel][order] = summary
            budget.check()

    models = {}
    for channel, orders in plan.items():
        winner = select_candidate(
            orders, {order: row.get("screen_mse") for order, row in attempts[channel].items()}
        )
        models[channel] = fits[channel][winner]
        attempts[channel][winner]["selected"] = True
    return (
        models,
        findings,
        {
            "status": "complete",
            "budget_seconds": BUDGET_SECONDS,
            "total_fits": sum(map(len, attempts.values())),
            "candidate_limit": len(CHANNELS) * MAX_CANDIDATES,
            "attempts": {channel: list(rows.values()) for channel, rows in attempts.items()},
        },
    )


def validation_predictions(
    models: dict, validation: dict, calendar: np.ndarray, *, state_start=None
) -> tuple[dict, dict]:
    values, changes = {}, {}
    for channel in CHANNELS:
        artifact = models[channel]
        raw = predict(channel, artifact, validation[channel], calendar)
        values[channel], changes[channel] = constrain(channel, raw, artifact)
    values[DIRECTION] = bearings(values.pop(WIND_SIN), values.pop(WIND_COS), values[SPEED])
    if state_start is not None:
        uv = values["uv_index"]
        original = uv.copy()
        _uv_constraint(uv, state_start)
        changes["uv_index"] |= np.isfinite(original) & (uv != original)
    return values, changes


def _score_delta(current: float | None, baseline: float | None) -> float | None:
    return 100 * (baseline - current) / baseline if current is not None and baseline else None


def _rain_calibration(bins: dict[int, list]) -> list[dict]:
    return [
        {
            "bin": index,
            "count": len(pairs),
            "mean_probability": float(np.mean([p for p, _ in pairs])),
            "event_rate": float(np.mean([y for _, y in pairs])),
        }
        for index, pairs in sorted(bins.items())
    ]


def score_validation(
    targets: dict, values: dict, changes: dict, baseline_rows, writer, *, comparison
) -> dict:
    outputs = {}
    writer.writerow(
        [
            "location",
            "output",
            "horizon_hours",
            "issue_hour_utc",
            "valid_time_utc",
            "proxy_target",
            *MODELS,
        ]
    )
    for output in OUTPUTS:
        horizons = {}
        rain_bins = {}
        for horizon in HORIZONS:
            references = {}
            predictions = {model: {} for model in MODELS}
            clip_count = 0
            for index, hour in enumerate(issue_hours(comparison, horizon)):
                key = ForecastKey(hour, output, horizon)
                issue, valid = utc_key(hour), utc_key(key.valid_time)
                base = next(baseline_rows, None)
                identity = (key.location, output, str(horizon), issue, valid)
                columns = (
                    "location",
                    "output",
                    "horizon_hours",
                    "issue_hour_utc",
                    "valid_time_utc",
                )
                if base is None or tuple(base[name] for name in columns) != identity:
                    raise ValueError(f"baseline prediction key mismatch at {identity}")
                target = targets.get(key.valid_time, {}).get(output)
                saved_target = float(base["proxy_target"]) if base["proxy_target"] else None
                if saved_target != target:
                    raise ValueError(f"baseline target mismatch at {identity}")
                candidate = values[output][index, horizon - 1]
                predictions["sarimax"][key] = float(candidate) if np.isfinite(candidate) else None
                references[key] = target
                if output in changes:
                    clip_count += int(changes[output][index, horizon - 1])
                for name in MODELS[1:]:
                    predictions[name][key] = float(base[name]) if base[name] else None
                writer.writerow([*identity, target, *(predictions[name][key] for name in MODELS)])
            scores = evaluate_group(output, horizon, references, predictions, scientific=True)
            metric = "brier" if output == RAIN else "rmse"
            model = scores["models"]["sarimax"]
            scores["constraint_adjustments"] = clip_count
            scores["constraint_fraction_of_predictions"] = (
                clip_count / model["predicted"] if model["predicted"] else None
            )
            scores["paired_percent_improvement"] = {
                name: _score_delta(
                    scores["paired"]["sarimax"]["scores"][metric],
                    scores["paired"][name]["scores"][metric],
                )
                for name in MODELS[1:]
            }
            if output == RAIN:
                local_bins = {}
                for key, target in references.items():
                    prob = predictions["sarimax"][key]
                    if prob is None or target is None:
                        continue
                    bucket = min(9, int(prob * 10))
                    local_bins.setdefault(bucket, []).append((prob, target))
                    rain_bins.setdefault(bucket, []).append((prob, target))
                scores["calibration"] = _rain_calibration(local_bins)
            horizons[horizon] = scores
        aggregate = scientific_summary(horizons)
        metric = "brier" if output == RAIN else "rmse"
        aggregate["paired_percent_improvement"] = {
            name: _score_delta(
                aggregate["paired"]["sarimax"]["scores"][metric]["mean"],
                aggregate["paired"][name]["scores"][metric]["mean"],
            )
            for name in MODELS[1:]
        }
        if output == RAIN:
            aggregate["calibration"] = _rain_calibration(rain_bins)
        outputs[output] = {"horizons": horizons, "aggregate": aggregate}
    if next(baseline_rows, None) is not None:
        raise ValueError("saved baselines contain keys outside the validation cohort")
    return outputs


def write_validation(
    stage,
    config,
    matrix,
    models,
    findings,
    runtime,
    validation,
    calendar,
    targets,
    comparison,
    start,
):
    path = stage / "model.json"
    write_snapshot(path, {"config": config, "eligibility": matrix, "models": models})
    loaded = json.loads(path.read_text(encoding="utf-8"))["models"]
    started = perf_counter()
    state_start = PROTOCOL.state_window.start
    offset = (PROTOCOL.comparison.start - state_start) // HOUR
    values, changes = validation_predictions(loaded, validation, calendar, state_start=state_start)
    expected, expected_changes = validation_predictions(
        models, validation, calendar, state_start=state_start
    )
    for output in OUTPUTS:
        np.testing.assert_allclose(
            values[output], expected[output], rtol=PARITY_RTOL, atol=PARITY_ATOL, equal_nan=True
        )
    for channel in changes:
        np.testing.assert_array_equal(changes[channel], expected_changes[channel])
    runtime["validation_filter_seconds"] = perf_counter() - started
    started = perf_counter()
    with (
        comparison.rows() as baseline_rows,
        gzip.open(
            stage / "validation-predictions.csv.gz", "wt", encoding="utf-8", newline=""
        ) as forecasts,
    ):
        scores = score_validation(
            targets,
            {name: data[offset:] for name, data in values.items()},
            {name: flags[offset:] for name, flags in changes.items()},
            baseline_rows,
            csv.writer(forecasts, lineterminator="\n"),
            comparison=PROTOCOL.comparison,
        )
    runtime["validation_scoring_seconds"] = perf_counter() - started
    runtime["elapsed_seconds"] = perf_counter() - start
    write_snapshot(
        stage / "validation.json",
        {
            "config": config,
            "eligibility": matrix,
            "diagnostics": findings,
            "runtime": runtime,
            "model_artifact_bytes": path.stat().st_size,
            "reloaded_model_verified_origins_per_output": len(values[RAIN]) - offset,
            "reload_parity": {"rtol": PARITY_RTOL, "atol": PARITY_ATOL},
            "validation": scores,
        },
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--baselines", type=Path, default=Path("artifacts/scientific-v2/baselines"))
    parser.add_argument("--baseline-id", help="pin a verified baseline generation")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/scientific-v2/sarimax"))
    args = parser.parse_args(argv)
    start = perf_counter()
    try:
        output = args.output_dir.resolve()
        if output in {
            args.history.resolve().parent,
            args.manifest.resolve().parent,
            args.baselines.resolve(),
        }:
            raise ValueError("report directory must be separate from the archive and baselines")
        snapshot, digest, acquired = load_archive(args.history, args.manifest)
        if acquired is None:
            raise ValueError("archive manifest needs a completed acquisition")
        archive = archive_reference(args.manifest, digest, acquired)
        baseline = resolve(args.baselines, "baselines", expected_id=args.baseline_id)
        protocol = PROTOCOL.config()
        baseline.check(archive, protocol["splits"], protocol["evaluation_protocol"])
        targets, matrix = research_inputs(snapshot, acquired)
        # The first archive timestamp has no eligible +1 training origin.
        fitting = Split("train", PROTOCOL.fit.start + HOUR, PROTOCOL.fit.end)
        state = PROTOCOL.state_window
        train, validation = proxy_series(targets, fitting), proxy_series(targets, state)
        train_exog = fourier(fitting.start, (fitting.end - fitting.start) // HOUR)
        val_exog = fourier(state.start, (state.end - state.start) // HOUR + STEPS)
        models, findings, runtime = select_models(
            train,
            validation,
            train_exog,
            val_exog,
            selection=PROTOCOL.selection,
            state_start=state.start,
        )
        config = {
            "format_version": 1,
            "family": "SARIMAX",
            "dataset_sha256": digest,
            "policy_version": POLICY_VERSION,
            "archive_acquired_by_utc": acquired.isoformat(),
            "track": "retrospective",
            "final_test": "sealed",
            **protocol,
            "initial_training_target_utc": utc_key(fitting.start),
            "state_replay_start_utc": utc_key(state.start),
            "fourier": {"period_hours": 24, "harmonics": [1, 2], "phase_timezone": "Asia/Karachi"},
            "max_fit_iterations": MAX_ITERATIONS,
            "rain_threshold_mm": RAIN_EVENT_MM,
            "dependencies": {
                package: version(package) for package in ("statsmodels", "numpy", "scipy", "pandas")
            },
        }
        with stage_at(output) as stage:
            write_validation(
                stage,
                config,
                matrix,
                models,
                findings,
                runtime,
                validation,
                val_exog,
                targets,
                baseline,
                start,
            )
            identity = publish(output, stage, "sarimax", archive, comparison=baseline)
    except KeyboardInterrupt:
        print("Incomplete experiment: SARIMAX run interrupted", file=sys.stderr)
        return 130
    except (KeyError, OSError, ValueError, AssertionError) as error:
        print(f"AtmosIQ SARIMAX report failed: {error}", file=sys.stderr)
        return 1
    print(f"Published SARIMAX generation {identity} to {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
