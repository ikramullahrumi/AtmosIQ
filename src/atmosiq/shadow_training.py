"""Fit source-matched shadow candidates without changing the operational champion."""

import argparse
import json
from collections import Counter
from datetime import UTC, datetime
from hashlib import sha256
from math import atan2, cos, degrees, isfinite, radians, sin, tau
from pathlib import Path
from secrets import token_hex

from atmosiq.evaluation import ForecastKey, evaluate_group, scientific_summary
from atmosiq.forecast import bounded_value
from atmosiq.operational_cohort import gfs_feed, read_gfs_point
from atmosiq.publication import canonical
from atmosiq.time import HOUR, timestamp, utc_hour

OUTPUTS = ("temperature_2m", "relative_humidity_2m", "wind_speed_10m", "wind_direction_10m")
PARTITIONS = ("fit", "validation", "comparison")
FIT_LIMIT = 24 * 366
SCHEMA = 1


def cohort(raw, expected):
    if sha256(raw).hexdigest() != expected:
        raise ValueError("Shadow cohort checksum differs from the requested dataset")
    dataset = json.loads(raw)
    if (
        dataset["purpose"] != "shadow_only"
        or dataset["gfs_version"] != "0.2.7"
        or dataset["grid"] != [31.5, 74.5]
        or dataset["assumed_run_age_hours"] != 14
        or dataset["assumed_station_lag_hours"] != 1
        or dataset["historical_provider_publication_verified"] is not False
    ):
        raise ValueError("Shadow cohort differs from the declared source and timing contract")
    seen = set()
    ranges = {}
    for row in dataset["rows"]:
        issue, valid = map(timestamp, (row["issue"], row["valid"]))
        partition, output, lead = row["partition"], row["output"], row["horizon"]
        key = issue, output, lead
        if (
            output not in OUTPUTS
            or partition not in PARTITIONS
            or type(lead) is not int
            or not 1 <= lead <= 24
            or issue != utc_hour(issue)
            or issue.hour != 14
            or valid != issue + lead * HOUR
            or key in seen
            or any(
                type(row[name]) not in (int, float) or bounded_value(output, row[name]) is None
                for name in ("provider", "target")
            )
            or row["target_type"]
            != ("candidate_proxy" if output == "relative_humidity_2m" else "measured")
        ):
            raise ValueError("Invalid or duplicate shadow training row")
        if row["persistence"] is not None and bounded_value(output, row["persistence"]) is None:
            raise ValueError("Invalid shadow persistence value")
        if output == "wind_direction_10m":
            for field in ("provider", "target", "persistence"):
                if row[field] is not None:
                    row[field] %= 360
        seen.add(key)
        start, end = ranges.get(partition, (issue, valid))
        ranges[partition] = min(start, issue), max(end, valid)
    for earlier, later in zip(PARTITIONS, PARTITIONS[1:], strict=False):
        if ranges[earlier][1] >= ranges[later][0]:
            raise ValueError("Shadow cohort comparison overlaps earlier outcomes")
    return dataset, ranges


def drift_replay(rows):
    """Measure a predeclared historical feature shift without issuing a live alert."""
    import numpy as np

    preferred = [row for row in rows if row["output"] == "temperature_2m" and row["horizon"] == 1]
    baseline = [
        row["provider"]
        for row in preferred
        if row["partition"] == "fit" and timestamp(row["issue"]).month <= 4
    ]
    later = [row["provider"] for row in preferred if row["partition"] == "comparison"]
    if min(len(baseline), len(later)) < 24:
        return {"status": "insufficient_evidence", "counts": [len(baseline), len(later)]}
    old, new = np.sort(baseline), np.sort(later)
    grid = np.union1d(old, new)
    score = float(
        np.max(
            np.abs(
                np.searchsorted(old, grid, side="right") / len(old)
                - np.searchsorted(new, grid, side="right") / len(new)
            )
        )
    )
    return {
        "status": "breach" if score >= 0.35 else "within_threshold",
        "score": score,
        "threshold": 0.35,
        "counts": [len(old), len(new)],
        "scope": "historical replay of GFS +1 temperature feature",
    }


def admitted_drift(raw, expected, cohort_sha, now):
    if not 0 < len(raw) <= 16 * 1024 or sha256(raw).hexdigest() != expected:
        raise ValueError("Drift request differs from its recorded checksum")
    result = json.loads(raw)
    detected = timestamp(result["detected_at"])
    threshold, score = result["threshold"], result["score"]
    evidence = result["evidence"]
    if (
        result["type"] != "data"
        or result["metric"] != "temperature_2m"
        or result["source"] != "noaa-gfs-forecast:0.2.7"
        or result["status"] != "breach"
        or result["reference"] != cohort_sha
        or result["method"] != "ks_distance"
        or type(threshold) not in (float, int)
        or type(score) not in (float, int)
        or not 0 < threshold <= score <= 1
        or any(
            type(result[key]) is not int or result[key] < 24
            for key in ("sample_count", "reference_count")
        )
        or not isinstance(evidence, str)
        or len(evidence) != 64
        or any(char not in "0123456789abcdef" for char in evidence)
        or not now - 2 * HOUR <= detected <= now
    ):
        raise ValueError("Expected a fresh, compatible data-drift breach for the selected cohort")
    return {"event_sha256": expected, "detected_at": result["detected_at"], "score": score}


def vector(output, row):
    value = row["provider"]
    phase = (timestamp(row["valid"]).hour + 5) * tau / 24
    source = (
        (sin(radians(value)), cos(radians(value))) if output == "wind_direction_10m" else (value,)
    )
    return (*source, row["horizon"], sin(phase), cos(phase))


def predict(output, state, row):
    features = [
        (x - center) / scale
        for x, center, scale in zip(
            vector(output, row), state["center"], state["scale"], strict=True
        )
    ]
    fit = [
        offset + sum(weight * value for weight, value in zip(weights, features, strict=True))
        for offset, weights in zip(state["intercept"], state["coef"], strict=True)
    ]
    if output == "wind_direction_10m":
        bearing = degrees(atan2(*fit)) % 360
        return 0.0 if bearing == 360 else bearing
    value = row["provider"] + fit[0]
    if output == "relative_humidity_2m":
        return min(100, max(0, value))
    return max(0, value) if output == "wind_speed_10m" else value


def fit_output(output, rows):
    import numpy as np
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    counts = Counter(row["horizon"] for row in rows)
    if min(counts[h] for h in range(1, 25)) < 24 or len(rows) > FIT_LIMIT:
        raise ValueError(f"Inadequate or oversized fitting coverage for {output}")
    x = [vector(output, row) for row in rows]
    if output == "wind_direction_10m":
        direction = np.deg2rad([row["target"] for row in rows])
        y = np.stack([np.sin(direction), np.cos(direction)], axis=1)
    else:
        y = [[row["target"] - row["provider"]] for row in rows]
    scaler = StandardScaler().fit(x)
    ridge = Ridge(alpha=16).fit(scaler.transform(x), y)
    return {
        "count": len(rows),
        "center": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coef": np.atleast_2d(ridge.coef_).tolist(),
        "intercept": np.atleast_1d(ridge.intercept_).tolist(),
    }


def score(output, model, rows):
    comparisons = {}
    for name in ("provider_comparison", "all_baselines"):
        by_horizon = {}
        for hour in range(1, 25):
            selected = {
                ForecastKey(timestamp(row["issue"]), output, hour): row
                for row in rows
                if row["horizon"] == hour
                and (name == "provider_comparison" or row["persistence"] is not None)
            }
            forecasts = {
                "model": {key: predict(output, model, row) for key, row in selected.items()},
                "gfs": {key: row["provider"] for key, row in selected.items()},
            }
            if name == "all_baselines":
                forecasts["persistence"] = {
                    key: row["persistence"] for key, row in selected.items()
                }
            by_horizon[hour] = evaluate_group(
                output,
                hour,
                {key: row["target"] for key, row in selected.items()},
                forecasts,
                scientific=True,
            )
        comparisons[name] = {
            "by_horizon": by_horizon,
            "summary": scientific_summary(by_horizon),
            "plus24": by_horizon[24]["paired"],
        }
    return comparisons


def write_fit(raw, expected, trigger, destination, *, drift=None):
    dataset, ranges = cohort(raw, expected)
    rows = dataset["rows"]
    receipt = {"dataset_sha256": expected, "trigger": trigger, "current_champion": False}
    if trigger == "drift":
        if drift is None:
            raise ValueError("Drift training requires the exact admitted event")
        receipt["drift"] = admitted_drift(*drift, expected, datetime.now(UTC))
    elif trigger == "drift-replay":
        receipt["drift"] = drift_replay(rows)
        if receipt["drift"]["status"] != "breach":
            return {**receipt, "status": "skipped_without_breach"}
    models, scores = {}, {}
    for output in OUTPUTS:
        inputs = [row for row in rows if row["output"] == output]
        fit = [row for row in inputs if row["partition"] == "fit"]
        models[output] = fit_output(output, fit)
        scores[output] = {
            stage: score(
                output, models[output], [row for row in inputs if row["partition"] == stage]
            )
            for stage in PARTITIONS[1:]
        }
    package = {
        "schema_version": SCHEMA,
        "mode": "shadow_only",
        "current_champion": False,
        "dataset_sha256": expected,
        "gfs_version": dataset["gfs_version"],
        "grid": dataset["grid"],
        "training_assumed_run_age_hours": dataset["assumed_run_age_hours"],
        "training_window": [time.isoformat() for time in ranges["fit"]],
        "scores_sha256": sha256(canonical(scores)).hexdigest(),
        "trained_at_utc": datetime.now(UTC).isoformat(),
        "models": models,
    }
    model_bytes = canonical(package)
    receipt.update(
        status="shadow_candidate_fitted", artifact_sha256=sha256(model_bytes).hexdigest()
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError("This shadow training destination is already reserved")
    files = {
        "model.json": model_bytes,
        "evaluation.json": canonical(scores),
        "training-receipt.json": canonical(receipt),
    }
    working = destination.parent / f".{destination.name}-{token_hex(8)}.pending"
    working.mkdir()
    try:
        for name, content in files.items():
            (working / name).write_bytes(content)
        working.rename(destination)
    except OSError:
        for name in files:
            (working / name).unlink(missing_ok=True)
        working.rmdir()
        raise
    return receipt


def load_shadow(raw, expected):
    if not 0 < len(raw) <= 64 * 1024 or sha256(raw).hexdigest() != expected:
        raise ValueError("Shadow package differs from its approved checksum")
    value = json.loads(raw)
    if (
        canonical(value) != raw
        or value["schema_version"] != SCHEMA
        or value["mode"] != "shadow_only"
        or value["current_champion"] is not False
        or value["gfs_version"] != "0.2.7"
        or value["grid"] != [31.5, 74.5]
        or value["models"].keys() != set(OUTPUTS)
    ):
        raise ValueError("Invalid shadow-only package")
    for output, state in value["models"].items():
        direction = output == "wind_direction_10m"
        columns, components = (5, 2) if direction else (4, 1)
        if (
            len(state["center"]) != columns
            or len(state["scale"]) != columns
            or len(state["coef"]) != components
            or len(state["intercept"]) != components
            or any(len(row) != columns for row in state["coef"])
            or any(not isfinite(number) or number <= 0 for number in state["scale"])
            or not all(
                isfinite(number)
                for number in (*state["center"], *state["intercept"], *sum(state["coef"], []))
            )
        ):
            raise ValueError("Invalid shadow model coefficients")
    return value


def load_registry_shadow(registry, download, name, version, path, size, expected):
    """Load a separately pinned Registry candidate without an operational route."""
    if type(version) is not int or version < 1 or not 0 < size <= 64 * 1024:
        raise ValueError("Invalid shadow Registry version or size")
    selected = registry.get_model(name, version=version)
    if selected is None or (selected.name, selected.version) != (name, version):
        raise ValueError("Approved shadow model version is absent")
    raw = download(path, size, expected)
    if len(raw) != size:
        raise ValueError("Shadow package size differs from the Registry approval")
    return load_shadow(raw, expected)


def forecast_shadow(package, raw, receipt):
    """Apply a frozen shadow fit to a genuine same-hour, source-matched receipt."""
    requested = timestamp(receipt["requested_at_utc"])
    received = timestamp(receipt["actual_received_at_utc"])
    issue = utc_hour(requested)
    if (
        not timestamp(package["trained_at_utc"]) <= requested <= received < issue + HOUR
        or len(raw) != receipt["bytes"]
    ):
        raise ValueError("Shadow input receipt must follow fitting and stay inside the issue hour")
    forecasts = read_gfs_point(raw, received, receipt["response_sha256"])
    eligible = {
        output: {
            run.initialization: run
            for run in forecasts[output]
            if run.feed == gfs_feed(output) and run.initialization <= issue
        }
        for output in OUTPUTS
    }
    common = set.intersection(*(set(runs) for runs in eligible.values()))
    if not common:
        raise ValueError("No common source-matched GFS initialization for shadow inference")
    training_age = package["training_assumed_run_age_hours"]
    initialization = min(
        common,
        key=lambda instant: (abs((issue - instant) / HOUR - training_age), -instant.timestamp()),
    )
    rows = []
    for output, model in package["models"].items():
        run = eligible[output][initialization]
        for horizon in range(1, 25):
            valid = issue + horizon * HOUR
            source = run.values.get((valid - initialization) // HOUR)
            row = {
                "output": output,
                "horizon": horizon,
                "valid": valid.isoformat(),
                "provider": source,
            }
            row["shadow"] = None if source is None else predict(output, model, row)
            rows.append(row)
    return {
        "scope": "shadow_only",
        "current_champion": False,
        "issue": issue.isoformat(),
        "cutoff": received.isoformat(),
        "gfs_initialization": initialization.isoformat(),
        "gfs_age_hours": (issue - initialization) / HOUR,
        "training_assumed_run_age_hours": training_age,
        "input_sha256": receipt["response_sha256"],
        "forecast_keys": len(rows),
        "numeric_values": sum(row["shadow"] is not None for row in rows),
        "forecasts": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--trigger", choices=("daily", "drift", "drift-replay"), required=True)
    parser.add_argument("--drift-record", type=Path)
    parser.add_argument("--drift-sha256")
    args = parser.parse_args()
    drift = None
    if args.trigger == "drift":
        if args.drift_record is None or not args.drift_sha256:
            parser.error("Drift training requires the recorded event and its exact checksum")
        with args.drift_record.open("rb") as source:
            drift = source.read(16 * 1024 + 1), args.drift_sha256
    elif args.drift_record or args.drift_sha256:
        parser.error("Supply a drift event only for the drift trigger")
    with args.dataset.open("rb") as source:
        raw = source.read(20 * 1024 * 1024 + 1)
    if len(raw) > 20 * 1024 * 1024:
        parser.error("The shadow candidate dataset exceeds the fit budget")
    result = write_fit(raw, args.sha256, args.trigger, args.destination, drift=drift)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
