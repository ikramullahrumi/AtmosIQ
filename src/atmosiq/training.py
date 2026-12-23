"""Eligibility and validation for versioned operational training requests."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from atmosiq.ingestion.storage import write_snapshot
from atmosiq.publication import UNITS, digest, finite
from atmosiq.time import HOUR, timestamp, utc_hour, utc_key

FAMILIES = {"sarimax", "random_forest", "lstm"}
PARTITIONS = ("fit", "calibration", "selection", "comparison")
BASELINES = ("persistence", "climatology", "provider")


@dataclass(frozen=True)
class Eligibility:
    status: str
    reasons: tuple[str, ...]
    keys: dict
    counts: dict


def cohort(plan, samples):
    if plan["schema_version"] != 1 or plan["family"] not in FAMILIES:
        raise ValueError("unknown operational plan or model family")
    if plan["track"] != "verified_operational" or not plan["feature_schema"]:
        raise ValueError("operational track and feature schema are required")
    cutoff = timestamp(plan["cutoff"])
    windows = {name: tuple(map(timestamp, plan["windows"][name])) for name in PARTITIONS}
    bounds = list(windows.values())
    if any(start >= end or end > cutoff for start, end in bounds) or any(
        earlier[1] > later[0] for earlier, later in zip(bounds, bounds[1:])
    ):
        raise ValueError("operational windows must be disjoint, chronological and mature")
    minimums = plan["minimums"]
    if not all(type(minimums[name]) is int and minimums[name] >= 2 for name in PARTITIONS):
        raise ValueError("declare a meaningful minimum for every partition")
    outputs = plan["outputs"]
    if not outputs or not outputs.keys() <= UNITS.keys():
        raise ValueError("declare known outputs with compatible target contracts")
    lookback_hours = plan["history_hours"]
    if type(lookback_hours) is not int or lookback_hours < 1:
        raise ValueError("declare the required history")
    # Check identity before eligibility filters can hide a conflicting row.
    identified = {}
    for row in samples:
        field, horizon = row["output"], row["horizon"]
        if field not in outputs:
            continue
        if type(horizon) is not int or not 1 <= horizon <= 24:
            raise ValueError("invalid operational forecast horizon")
        origin = timestamp(row["origin"])
        valid = timestamp(row["valid_time"])
        if origin != utc_hour(origin) or valid != origin + horizon * HOUR:
            raise ValueError("inconsistent operational forecast times")
        key = utc_key(origin), field, horizon
        if key in identified:
            raise ValueError("duplicate operational sample")
        identified[key] = origin, valid, row

    selected = {}
    coverage = Counter()
    invalid = Counter()
    for key, (origin, valid, row) in identified.items():
        field, horizon = key[1:]
        capture, label_available = (
            timestamp(row["input_acquired_at"]),
            timestamp(row["target_acquired_at"]),
        )
        origin_cutoff = timestamp(row["origin_cutoff"])
        history = timestamp(row["history_start"])
        partition = next(
            (name for name, (start, end) in windows.items() if start <= origin and valid < end),
            None,
        )
        if partition is None:
            invalid["outside_purged_windows"] += 1
            continue
        start, _ = windows[partition]
        contract = outputs[field]
        source = row["target_source"], row["target_definition"], row["unit"]
        expected = contract["source"], contract["definition"], UNITS[field]
        if (
            origin != utc_hour(origin_cutoff)
            or origin < start
            or not history <= origin - (lookback_hours - 1) * HOUR
            or row["feature_schema"] != plan["feature_schema"]
            or row["input_product"] != plan["input_product"]
            or source != expected
            or capture > origin_cutoff
            or not valid <= label_available <= cutoff
            or row["availability"] != "verified"
            or not row["origin_evidence"]
            or not row["target_evidence"]
            or not finite(row["target"])
            or not row["features"]
            or not all(finite(value) for value in row["features"])
            or any(not finite(row.get(name)) for name in BASELINES)
            or (field == "rain_probability" and row["target"] not in (0, 1))
        ):
            invalid["ineligible_source_or_cutoff"] += 1
            continue
        selected[key] = partition, row
        coverage[(partition, field, horizon)] += 1
    shortfall = [
        f"{partition}/{field}/+{hour}"
        for partition in PARTITIONS
        for field in outputs
        for hour in range(1, 25)
        if coverage[(partition, field, hour)] < minimums[partition]
    ]
    reasons = ("insufficient_eligible_cohort",) if shortfall else ()
    return Eligibility(
        "ineligible" if reasons else "eligible",
        reasons,
        selected,
        {"eligible": len(selected), "missing_cells": shortfall, "excluded": dict(invalid)},
    )


def distance(output, predicted, target):
    if output == "rain_probability":
        return (predicted - target) ** 2
    if output == "wind_direction_10m":
        return abs((predicted - target + 180) % 360 - 180)
    return abs(predicted - target)


def evaluate(eligible, predictions, incumbent):
    if eligible.status != "eligible":
        raise ValueError("candidate evaluation requires an eligible operational cohort")
    cells = defaultdict(lambda: defaultdict(list))
    for key, (partition, row) in eligible.keys.items():
        if partition != "comparison":
            continue
        value = predictions.get(key)
        output, horizon = key[1:]
        if not finite(value) or not finite(incumbent.get(key)):
            raise ValueError("candidate and incumbent must cover the same comparison keys")
        if (
            output == "rain_probability"
            and not 0 <= value <= 1
            or output in {"precipitation", "us_aqi", "uv_index", "wind_speed_10m"}
            and value < 0
            or output == "relative_humidity_2m"
            and not 0 <= value <= 100
            or output == "wind_direction_10m"
            and not 0 <= value < 360
        ):
            raise ValueError("candidate violates physical output limits")
        for name, prediction in {
            "candidate": value,
            "incumbent": incumbent[key],
            **{name: row[name] for name in BASELINES},
        }.items():
            cells[(output, horizon)][name].append(distance(output, prediction, row["target"]))
    scores = {
        f"{output}/+{horizon}": {name: mean(errors) for name, errors in comparisons.items()}
        for (output, horizon), comparisons in cells.items()
    }
    decisions = {}
    for output in {key[0] for key in cells}:
        by_horizon = [scores[f"{output}/+{horizon}"] for horizon in range(1, 25)]
        paired = {
            name: mean(horizon[name] for horizon in by_horizon)
            for name in ("candidate", "incumbent", *BASELINES)
        }
        improved = paired["candidate"] < paired["incumbent"]
        lead = by_horizon[-1]
        decisions[output] = {
            "metrics": paired,
            "plus_24": lead,
            "status": "eligible_for_review"
            if improved and lead["candidate"] <= lead["incumbent"]
            else "retain_incumbent",
        }
    return {"paired_by_horizon": scores, "decisions": decisions}


def decision(plan, samples, adapter=None):
    if plan is None:
        return {"status": "skipped", "reasons": ["operational_plan_unavailable"]}
    evidence = cohort(plan, samples)
    base = {"plan": digest(plan), "family": plan["family"], "coverage": evidence.counts}
    if evidence.reasons:
        return {**base, "status": "skipped", "reasons": list(evidence.reasons)}
    if adapter is None:
        return {
            **base,
            "status": "skipped",
            "reasons": ["operational_candidate_adapter_unapproved"],
        }
    fit_data = {
        name: [row for partition, row in evidence.keys.values() if partition == name]
        for name in PARTITIONS[:-1]
    }
    model = adapter.fit(fit_data)
    features = {
        key: row["features"]
        for key, (partition, row) in evidence.keys.items()
        if partition == "comparison"
    }
    version, predictions, incumbent = adapter.predict(model, features)
    if not version:
        raise ValueError("candidate must have a verifiable generation identity")
    report = evaluate(evidence, predictions, incumbent)
    return {
        **base,
        "status": "candidate_evaluated",
        "version": version,
        "evaluation": report,
        "registry": "not_registered",
        "promotion": "pending_explicit_review",
    }


def drift_request(request, previous, as_of, cooldown_hours):
    if (
        request is None
        or request.get("status") != "pending_review"
        or not request.get("request_id")
        or request.get("evidence_status") != "breach"
        or not request.get("reference")
    ):
        return "drift_evidence_missing"
    if previous and any(row["request_id"] == request["request_id"] for row in previous):
        return "duplicate_drift_request"
    if any(
        row["reference"] == request["reference"]
        and timestamp(row["as_of"]) > as_of - cooldown_hours * HOUR
        for row in previous or []
    ):
        return "drift_cooldown"
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--samples", type=Path)
    parser.add_argument("--drift", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--trigger", choices=("daily", "drift"), default="daily")
    parser.add_argument("--as-of", type=timestamp, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    plan = json.loads(args.plan.read_bytes()) if args.plan else None
    samples = json.loads(args.samples.read_bytes()) if args.samples else []
    if plan and timestamp(plan["cutoff"]) > args.as_of:
        parser.error("operational plan cutoff lies after this workflow decision")
    request = json.loads(args.drift.read_bytes()) if args.drift else None
    previous = json.loads(args.previous.read_bytes()) if args.previous else []
    reason = drift_request(request, previous, args.as_of, 24) if args.trigger == "drift" else None
    result = {"status": "skipped", "reasons": [reason]} if reason else decision(plan, samples)
    result.update(trigger=args.trigger, as_of=args.as_of.isoformat())
    if request:
        result.update(request_id=request.get("request_id"), reference=request.get("reference"))
    write_snapshot(args.output, result)
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
