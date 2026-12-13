"""Preregister and score the frozen Lahore retrospective portfolio."""

import argparse
import csv
import gzip
import io
import json
import sys
from pathlib import Path
from statistics import mean
from time import perf_counter

from atmosiq.baselines import issue_hours, persistence, proxy_targets
from atmosiq.benchmarks import KEYS, archive_reference
from atmosiq.domain import CALM_WIND_LIMIT
from atmosiq.evaluation import DIRECTION, RAIN, ForecastKey, evaluate_group, scientific_summary
from atmosiq.ingestion.archive import checksum
from atmosiq.ingestion.storage import write_snapshot
from atmosiq.model_selection import (
    ACQUISITION_SHA256,
    ARCHIVE_SHA256,
    PINS,
    calibration_error,
    document_hash,
    primary,
    verify_comparison,
)
from atmosiq.protocol import PROTOCOL, VERSION
from atmosiq.solar import constrain_uv, deep_night, solar_elevation
from atmosiq.targets import HORIZONS, load_archive
from atmosiq.time import HOUR, utc_key

COMPARISON_ID = "8e7d3f36ee679c9b102800c778206df209e37b0ff6598e0d9d3b114331130297"
PORTFOLIO = {
    "us_aqi": "random_forest",
    "temperature_2m": "persistence",
    "precipitation": "random_forest",
    "rain_probability": "lstm",
    "relative_humidity_2m": "persistence",
    "uv_index": "lstm",
    "wind_speed_10m": "sarimax",
    "wind_direction_10m": "persistence",
}
MODELS = ("portfolio", "climatology", "persistence")
PLAN_VERSION = 1
EXPECTED_KEYS = 416928
TIME_LIMIT = 30 * 60
MEMORY_LIMIT = 2 * 1024**3


def expected_keys(split):
    return {str(h): sum(1 for _ in issue_hours(split, h)) for h in HORIZONS}


def make_plan(comparison):
    manifest = verify_comparison(comparison)
    if manifest["id"] != COMPARISON_ID or manifest["final_test"] != "sealed":
        raise ValueError("final evaluation requires the frozen comparison manifest")
    if {name: row["id"] for name, row in manifest["generations"].items()} != PINS:
        raise ValueError("comparison generation pins differ from the final plan")
    if manifest["partitions"] != PROTOCOL.config()["splits"]:
        raise ValueError("comparison partitions differ from the final plan")
    if (
        manifest["archive"]["dataset_sha256"] != ARCHIVE_SHA256
        or manifest["archive"]["legacy_manifest_sha256"] != ACQUISITION_SHA256
    ):
        raise ValueError("archive identity differs from the final plan")
    decisions = json.loads((comparison / "comparison.json").read_bytes())["decisions"]
    if {name: decision["recommendation"] for name, decision in decisions.items()} != PORTFOLIO:
        raise ValueError("comparison recommendations differ from the frozen portfolio")
    split = PROTOCOL.test
    counts = expected_keys(split)
    total = len(PORTFOLIO) * sum(counts.values())
    if total != EXPECTED_KEYS:
        raise ValueError("test boundaries do not produce the preregistered key count")
    plan = {
        "version": PLAN_VERSION,
        "track": "retrospective",
        "evaluation_protocol": VERSION,
        "comparison_id": COMPARISON_ID,
        "archive": manifest["archive"],
        "generations": manifest["generations"],
        "partitions": manifest["partitions"],
        "portfolio": PORTFOLIO,
        "portfolio_id": document_hash(PORTFOLIO),
        "baselines": list(MODELS[1:]),
        "expected": {
            "hours": (split.end - split.start) // HOUR,
            "keys": total,
            "per_output_by_horizon": counts,
        },
        "eligibility": {
            "origins": "inclusive partition start through end minus horizon exclusive",
            "target": "scientific v2 approved archive proxies; finite and valid under field policy",
            "input": "retrospective valid time at or before origin; no publication-time claim",
            "missing": "keep the key, leave missing values null, disclose coverage",
            "common": "eligible reference and finite predictions from all three series",
            "persistence": "selected persistence is an identity comparison",
        },
        "metrics": {
            **manifest["metrics"],
            "at_24": "report dedicated horizon 24 metrics and coverage",
            "precipitation_primary": "balanced wet/dry MSE (mm squared), both strata required",
        },
        "physical_policy": manifest["physical_policy"],
        "publication": {
            "attempt": "reserve once before archive access; interruption requires review",
            "generation": "publish atomically after complete key and artifact verification",
            "recovery": "keep attempt logs and staging evidence; do not automatically retry",
            "selection": "final outcomes have no role in fitting, calibration or promotion",
        },
        "limits": {"seconds": TIME_LIMIT, "sampled_bytes": MEMORY_LIMIT, "cpu_threads": 2},
    }
    return {"id": document_hash(plan), **plan}


def verify_plan(path, identity, comparison):
    plan = json.loads(path.read_bytes())
    if plan["id"] != identity or plan != make_plan(comparison):
        raise ValueError("the plan differs from the preregistered identity or expected protocol")
    return plan


def baseline_values(key, climate, inputs):
    climatology, _ = climate.predict(key)
    prior = persistence(key, track="retrospective", retrospective=inputs)
    if key.output == DIRECTION:
        speed, _ = climate.predict(ForecastKey(key.issue_hour, "wind_speed_10m", key.horizon))
        if speed is None or speed < CALM_WIND_LIMIT:
            climatology = None
    elif key.output == "uv_index":
        if climatology is not None:
            climatology = constrain_uv(climatology, key.valid_time)
        if prior is not None:
            prior = constrain_uv(prior, key.valid_time)
    return climatology, prior


def replay(snapshot, inputs, generations, split, protocol=PROTOCOL):
    """Reuse fitted transforms and causal replay without fitting or calibrating."""
    import joblib
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits

    from atmosiq.forest_features import build_grid
    from atmosiq.forest_report import _point_predictions
    from atmosiq.lstm import decode, predict
    from atmosiq.lstm_data import PreparedHistory, build_history
    from atmosiq.lstm_report import load_model
    from atmosiq.model_cost import climate_model
    from atmosiq.random_forest import partition_keys
    from atmosiq.sarimax import STEPS, constrain, fourier, proxy_series
    from atmosiq.sarimax import predict as sarimax_predict
    from atmosiq.targets import Split
    from atmosiq.time import timestamp

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=2):
        base = generations["baselines"]
        climate = climate_model(base.path / "climatology.json")
        forest = generations["random_forest"]
        fitted = joblib.load(forest.path / "model.joblib")
        grid = build_grid(snapshot, inputs, protocol.fit.start, split.end)
        if fitted["schema"] != grid.schema or fitted["config"] != forest.manifest["config"]:
            raise ValueError("fitted forest schema or configuration differs from the frozen model")
        keys = partition_keys(grid.index(split.start), grid.index(split.end))
        selected = {}
        for output in ("us_aqi", "precipitation"):
            selected[output], _ = _point_predictions(
                grid, keys, fitted["models"][output], fitted["config"]["uv_deep_night_zero"]
            )
        print("Random Forest replay complete", flush=True)
        lstm, stats, calibrator = load_model(generations["lstm"].path)
        history = build_history(snapshot, inputs, protocol, end=split.end)
        prepared = PreparedHistory.from_stats(history, stats)
        raw = predict(lstm, prepared, split, keys)
        decoded, _, _ = decode(raw, keys, history, stats, calibrator, comparison=True)
        selected.update({name: decoded[name] for name in (RAIN, "uv_index")})
        print("LSTM replay complete", flush=True)
        sarimax = generations["sarimax"]
        artifact = json.loads((sarimax.path / "model.json").read_bytes())
        start = timestamp(artifact["config"]["state_replay_start_utc"])
        if start != protocol.state_window.start:
            raise ValueError("SARIMAX saved state anchor differs from the protocol")
        output = "wind_speed_10m"
        state_window = Split("state", start, split.end)
        speed = proxy_series(inputs, state_window)[output]
        channel = artifact["models"][output]
        raw = sarimax_predict(output, channel, speed, fourier(start, len(speed) + STEPS))
        estimates, _ = constrain(output, raw, channel)
        offset = (start - grid.start) // HOUR
        selected[output] = estimates[keys.origin - offset, keys.horizon - 1]
        print("SARIMAX replay complete", flush=True)
    predictions = {
        output: {
            (grid.start + int(origin) * HOUR, int(horizon)): float(value)
            if np.isfinite(value)
            else None
            for origin, horizon, value in zip(keys.origin, keys.horizon, forecast, strict=True)
        }
        for output, forecast in selected.items()
    }
    return climate, predictions


def evaluate(split, climate, inputs, targets, portfolio, writer):
    """Score eligible keys separately and intersect model coverage before comparison."""
    writer.writerow([*KEYS, "proxy_target", *MODELS])
    result = {}
    night_keys = 0
    night_positive = dict.fromkeys(MODELS, 0)
    count = 0
    night = {}
    for output, model in PORTFOLIO.items():
        horizons = {}
        for horizon in HORIZONS:
            references = {}
            forecasts = {model_name: {} for model_name in MODELS}
            for origin in issue_hours(split, horizon):
                key = ForecastKey(origin, output, horizon)
                valid = key.valid_time
                climate_value, prior = baseline_values(key, climate, inputs)
                chosen = prior if model == "persistence" else portfolio[output][origin, horizon]
                references[key] = targets.get(valid, {}).get(output)
                values = (chosen, climate_value, prior)
                for name, value in zip(MODELS, values, strict=True):
                    forecasts[name][key] = value
                if output == "uv_index":
                    if valid not in night:
                        night[valid] = deep_night(
                            solar_elevation(valid), solar_elevation(valid - HOUR)
                        )
                    if night[valid]:
                        night_keys += 1
                        for name, value in zip(MODELS, values, strict=True):
                            night_positive[name] += int(value is not None and value > 0)
                writer.writerow(
                    [
                        key.location,
                        output,
                        horizon,
                        utc_key(origin),
                        utc_key(valid),
                        references[key],
                        *values,
                    ]
                )
                count += 1
            scores = evaluate_group(output, horizon, references, forecasts, scientific=True)
            if output == RAIN:
                scores["paired_calibration_error"] = {
                    name: calibration_error(rows)
                    for name, rows in scores["paired_reliability"].items()
                }
            horizons[horizon] = scores
        aggregate = scientific_summary(horizons)
        if output == "precipitation":
            aggregate["paired_precipitation"] = {name: {} for name in MODELS}
            for name in MODELS:
                for stratum in ("wet", "dry"):
                    groups = [
                        row["paired_precipitation"][name][stratum] for row in horizons.values()
                    ]
                    values = [group["scores"]["rmse"] for group in groups if group["count"]]
                    aggregate["paired_precipitation"][name][stratum] = {
                        "count": sum(group["count"] for group in groups),
                        "rmse": mean(values) if values else None,
                        "defined_horizons": len(values),
                    }
            aggregate["paired_balanced_wet_dry_mse"] = {
                name: primary(output, list(horizons.values()), name)[0] for name in MODELS
            }
            for scores in horizons.values():
                scores["paired_balanced_wet_dry_mse"] = {
                    name: primary(output, [scores], name)[0] for name in MODELS
                }
        if output == RAIN:
            for name in MODELS:
                values = [
                    row["paired_calibration_error"][name]
                    for row in horizons.values()
                    if row["paired_calibration_error"][name] is not None
                ]
                aggregate.setdefault("paired_calibration_error", {})[name] = (
                    mean(values) if values else None
                )
        result[output] = {
            "model": model,
            "persistence_comparison": "identity" if model == "persistence" else "challenger",
            "horizons": horizons,
            "aggregate": aggregate,
        }
    return {
        "provisioned_keys": count,
        "physical": {"deep_night_keys": night_keys, "positive_uv": night_positive},
        "outputs": result,
    }


def verify_result(path):
    manifest = json.loads((path / "manifest.json").read_bytes())
    identity = manifest.pop("id")
    names = {"plan.json", "predictions.csv.gz", "evaluation.json", "execution.json"}
    if document_hash(manifest) != identity or manifest["files"].keys() != names:
        raise ValueError("final generation manifest is invalid")
    if any(checksum(path / name) != digest for name, digest in manifest["files"].items()):
        raise ValueError("final evaluation artifact checksum mismatch")
    return identity


def verify_prediction_keys(path, split):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        rows = csv.DictReader(stream)
        if rows.fieldnames != [*KEYS, "proxy_target", *MODELS]:
            raise ValueError("final prediction schema differs")
        count = 0
        for output in PORTFOLIO:
            for horizon in HORIZONS:
                for origin in issue_hours(split, horizon):
                    key = ForecastKey(origin, output, horizon)
                    identity = (
                        key.location,
                        output,
                        str(horizon),
                        utc_key(origin),
                        utc_key(key.valid_time),
                    )
                    row = next(rows, None)
                    if (
                        row is None
                        or None in row
                        or None in row.values()
                        or tuple(row[name] for name in KEYS) != identity
                    ):
                        raise ValueError("missing or misaligned final prediction key")
                    count += 1
        if next(rows, None) is not None:
            raise ValueError("extra final prediction keys")
    return count


def publish_result(stage, destination, plan, *, split=PROTOCOL.test, before_rename=None):
    files = ("plan.json", "predictions.csv.gz", "evaluation.json", "execution.json")
    report = json.loads((stage / "evaluation.json").read_bytes())
    execution = json.loads((stage / "execution.json").read_bytes())
    if execution["status"] != "complete":
        raise ValueError("incomplete evaluation cannot be published")
    if json.loads((stage / "plan.json").read_bytes()) != plan:
        raise ValueError("staged final evaluation plan differs")
    count = verify_prediction_keys(stage / "predictions.csv.gz", split)
    if count != plan["expected"]["keys"] or report["provisioned_keys"] != count:
        raise ValueError("final evaluation count differs from the preregistered plan")
    data = {
        "version": 1,
        "plan_id": plan["id"],
        "portfolio_id": plan["portfolio_id"],
        "comparison_id": plan["comparison_id"],
        "generations": plan["generations"],
        "files": {name: checksum(stage / name) for name in files},
    }
    write_snapshot(stage / "manifest.json", {"id": document_hash(data), **data}, overwrite=False)
    identity = verify_result(stage)
    if before_rename is not None:
        before_rename()
    if destination.exists():
        raise FileExistsError("final evaluation already published")
    stage.rename(destination)
    return identity


def run(args, plan, generations, stage):
    """Open the archive only after the supervisor has validated and reserved the attempt."""
    started = perf_counter()
    if checksum(args.history) != ARCHIVE_SHA256 or checksum(args.acquisition) != ACQUISITION_SHA256:
        raise ValueError("frozen archive or acquisition checksum differs")
    snapshot, digest, acquired = load_archive(args.history, args.acquisition)
    if acquired is None or archive_reference(args.acquisition, digest, acquired) != plan["archive"]:
        raise ValueError("archive provenance differs from the final evaluation plan")
    # Predictors receive a separately derived input map. The scorer owns the target map.
    inputs, eligibility = proxy_targets(snapshot, acquired, acquired)
    climate, portfolio = replay(snapshot, inputs, generations, PROTOCOL.test)
    targets = {valid: dict(row) for valid, row in inputs.items() if PROTOCOL.test.start <= valid}
    stage.mkdir()
    write_snapshot(stage / "plan.json", plan, overwrite=False)
    forecast = stage / "predictions.csv.gz"
    with (
        forecast.open("xb") as raw,
        gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as compressed,
        io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream,
    ):
        report = evaluate(PROTOCOL.test, climate, inputs, targets, portfolio, csv.writer(stream))
    if any(report["physical"]["positive_uv"].values()):
        raise ValueError("final predictions violate the preregistered nighttime UV constraint")
    report.update(
        {
            "eligibility": eligibility,
            "protocol": VERSION,
            "track": "retrospective",
            "approved_implementation": args.approved_commit,
            "seconds_before_publication": perf_counter() - started,
        }
    )
    write_snapshot(stage / "evaluation.json", report, overwrite=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        plan = make_plan(args.comparison)
        write_snapshot(args.plan, plan, overwrite=False)
        print(plan["id"])
    except (KeyError, OSError, ValueError) as error:
        print(f"AtmosIQ preregistration failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
