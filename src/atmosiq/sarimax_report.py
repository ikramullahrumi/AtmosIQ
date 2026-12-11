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

from atmosiq.analysis import timestamp
from atmosiq.baselines import POLICY_VERSION, issue_hours, proxy_targets
from atmosiq.benchmarks import archive_reference, publish, resolve, stage_at
from atmosiq.evaluation import DIRECTION, RAIN, ForecastKey, aggregate_horizons, evaluate_group
from atmosiq.ingestion.backfill import RAIN_EVENT_MM
from atmosiq.ingestion.hourly import utc_key
from atmosiq.ingestion.operational import HOUR
from atmosiq.ingestion.storage import write_snapshot
from atmosiq.sarimax import (
    CHANNELS,
    MAX_CANDIDATES,
    MAX_ITERATIONS,
    PRECIPITATION,
    SPEED,
    STEPS,
    WIND_COS,
    WIND_SIN,
    bearings,
    candidate_orders,
    choose_candidate,
    constrain,
    diagnostics,
    fit_candidate,
    fourier,
    predict,
    proxy_series,
)
from atmosiq.targets import HORIZONS, OUTPUTS, SPLITS, load_archive

TRAIN, VALIDATION, _ = SPLITS
SCREEN_HOURS = 7 * 24
PILOT = ("us_aqi", PRECIPITATION, WIND_SIN)
BUDGET_SECONDS = 30 * 60
MODELS = ("sarimax", "climatology", "persistence")
PARITY_RTOL = 1e-9
PARITY_ATOL = 1e-11


def research_inputs(snapshot: dict, acquired) -> tuple[dict, dict]:
    dev = [row for row in snapshot["records"] if timestamp(row["timestamp_utc"]) < VALIDATION.end]
    return proxy_targets({**snapshot, "records": dev}, acquired, acquired)


def select_models(train: dict, validation: dict, train_exog: np.ndarray, val_exog: np.ndarray):
    findings = {channel: diagnostics(channel, train[channel]) for channel in CHANNELS}
    attempts = {channel: [] for channel in CHANNELS}
    eligible = {channel: [] for channel in CHANNELS}
    origins, horizons = np.indices((SCREEN_HOURS, STEPS))
    target_indices = origins + horizons + 1
    within = target_indices < SCREEN_HOURS

    def attempt(channel: str, order: tuple[int, int, int], *, pilot: bool = False):
        begin = perf_counter()
        try:
            artifact, summary = fit_candidate(channel, train[channel], train_exog, order)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
            artifact = None
            summary = {
                "order": order,
                "fit_seconds": perf_counter() - begin,
                "iterations": None,
                "converged": False,
                "finite_fit": False,
                "warnings": [str(error)],
            }
        summary["pilot"] = pilot
        attempts[channel].append(summary)
        if artifact is None:
            return
        started = perf_counter()
        try:
            raw = predict(
                channel,
                artifact,
                validation[channel][:SCREEN_HOURS],
                val_exog[: SCREEN_HOURS + STEPS],
            )
            values, _ = constrain(channel, raw, artifact)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
            summary["screen_failure"] = str(error)
            return
        target = validation[channel][target_indices]
        eligible_keys = within & np.isfinite(target)
        scored = eligible_keys & np.isfinite(values)
        summary.update(
            screen_seconds=perf_counter() - started,
            screen_eligible=int(eligible_keys.sum()),
            screen_scored=int(scored.sum()),
        )
        if np.any(scored) and np.array_equal(eligible_keys, scored):
            summary["screen_mse"] = float(np.mean((target[scored] - values[scored]) ** 2))
            if np.isfinite(summary["screen_mse"]):
                eligible[channel].append((artifact, summary))

    for channel in PILOT:
        attempt(channel, candidate_orders(findings[channel]["suggested_d"])[0], pilot=True)
    pilots = [attempts[channel][0] for channel in PILOT]
    fit_estimate = max(item["fit_seconds"] for item in pilots)
    screen_estimate = max(item.get("screen_seconds", 0) for item in pilots)
    projected = (fit_estimate + screen_estimate) * len(CHANNELS) * MAX_CANDIDATES
    projected += screen_estimate * len(CHANNELS) * len(val_exog) / SCREEN_HOURS
    limit = 2 if projected > BUDGET_SECONDS else MAX_CANDIDATES
    print(
        f"Pilot projected {projected:.1f}s for fitting and rolling forecasts. "
        f"Up to {limit} fits per series.",
        flush=True,
    )
    models = {}
    for channel in CHANNELS:
        orders = candidate_orders(findings[channel]["suggested_d"])[:limit]
        for order in orders[int(channel in PILOT) :]:
            attempt(channel, order)
        try:
            models[channel], winner = choose_candidate(eligible[channel])
        except ValueError as error:
            raise ValueError(f"{channel}: {error}: {attempts[channel]}") from error
        winner["selected"] = True
        print(f"Selected {channel}: {winner['order']} ({len(attempts[channel])} fits)", flush=True)
    return (
        models,
        findings,
        {
            "candidate_limit": len(CHANNELS) * MAX_CANDIDATES,
            "pilot_fits": len(pilots),
            "total_fits": sum(map(len, attempts.values())),
            "projected_fit_and_filter_seconds": projected,
            "summed_fit_seconds": sum(
                item["fit_seconds"] for group in attempts.values() for item in group
            ),
            "summed_screen_seconds": sum(
                item.get("screen_seconds", 0) for group in attempts.values() for item in group
            ),
            "attempts": attempts,
        },
    )


def validation_predictions(
    models: dict, validation: dict, calendar: np.ndarray
) -> tuple[dict, dict]:
    values, changes = {}, {}
    for channel in CHANNELS:
        artifact = models[channel]
        raw = predict(channel, artifact, validation[channel], calendar)
        values[channel], changes[channel] = constrain(channel, raw, artifact)
    values[DIRECTION] = bearings(values.pop(WIND_SIN), values.pop(WIND_COS), values[SPEED])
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


def score_validation(targets: dict, values: dict, changes: dict, baseline_rows, writer) -> dict:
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
            for index, hour in enumerate(issue_hours(VALIDATION, horizon)):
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
            scores = evaluate_group(output, horizon, references, predictions)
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
            if output == PRECIPITATION:
                scores["strata"] = {}
                for label, wet in (("wet", True), ("dry", False)):
                    cohort = {
                        key: y for key, y in references.items() if y is not None and (y > 0) == wet
                    }
                    restricted = {
                        name: {key: pred[key] for key in cohort}
                        for name, pred in predictions.items()
                    }
                    scores["strata"][label] = evaluate_group(output, horizon, cohort, restricted)[
                        "paired"
                    ]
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
        aggregate = aggregate_horizons(horizons)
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
    values, changes = validation_predictions(loaded, validation, calendar)
    expected, expected_changes = validation_predictions(models, validation, calendar)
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
            targets, values, changes, baseline_rows, csv.writer(forecasts, lineterminator="\n")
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
            "reloaded_model_verified_origins_per_output": len(values[RAIN]),
            "reload_parity": {"rtol": PARITY_RTOL, "atol": PARITY_ATOL},
            "validation": scores,
        },
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--baselines", type=Path, default=Path("artifacts/baselines"))
    parser.add_argument("--baseline-id", help="pin a verified baseline generation")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/sarimax"))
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
        splits = {
            split.name: {"start_utc": utc_key(split.start), "end_exclusive_utc": utc_key(split.end)}
            for split in SPLITS
        }
        baseline.check(archive, splits)
        targets, matrix = research_inputs(snapshot, acquired)
        train, validation = proxy_series(targets, TRAIN), proxy_series(targets, VALIDATION)
        train_exog = fourier(TRAIN.start, (TRAIN.end - TRAIN.start) // HOUR)
        val_exog = fourier(VALIDATION.start, (VALIDATION.end - VALIDATION.start) // HOUR + STEPS)
        models, findings, runtime = select_models(train, validation, train_exog, val_exog)
        config = {
            "format_version": 1,
            "family": "SARIMAX",
            "dataset_sha256": digest,
            "policy_version": POLICY_VERSION,
            "archive_acquired_by_utc": acquired.isoformat(),
            "track": "retrospective",
            "final_test": "sealed",
            "splits": splits,
            "screen_end_exclusive_utc": utc_key(VALIDATION.start + SCREEN_HOURS * HOUR),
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
    except (KeyError, OSError, ValueError, AssertionError) as error:
        print(f"AtmosIQ SARIMAX report failed: {error}", file=sys.stderr)
        return 1
    print(f"Published SARIMAX generation {identity} to {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
