"""Reproduce the frozen Lahore scientific comparison and provisional decisions."""

import argparse
import json
import sys
from contextlib import ExitStack
from hashlib import sha256
from itertools import groupby
from pathlib import Path
from statistics import mean

from atmosiq.benchmarks import KEYS, LSTM_WEIGHTS, MODEL_FILES, MODELS, resolve, stage_at
from atmosiq.domain import CALM_WIND_LIMIT, RAIN_EVENT_MM
from atmosiq.evaluation import DIRECTION, RAIN, ForecastKey, evaluate_group, scientific_summary
from atmosiq.ingestion.storage import write_snapshot
from atmosiq.protocol import PROTOCOL, VERSION
from atmosiq.solar import deep_night, solar_elevation
from atmosiq.targets import OUTPUTS
from atmosiq.time import HOUR, timestamp

PINS = {
    "baselines": "33e955f7ead7acd3f3ab9bcfab925cc295f9b67176cb64b5bb322c0bb691ce27",
    "sarimax": "2af2c3053171e9c077d046dd009f860b93455c4fe0d594a34cd6747ac042bac3",
    "random_forest": "72085b332c92ac587525b85102d495c07354724d7330b6b5d657e4112abe4be2",
    "lstm": "dc9c12a365dd95f07d70b73aac284a915d707ca853f22e095569755e8939a52d",
}
ARCHIVE_SHA256 = "6eaeda665a54e30ada9d068639ad8561be5248dce1427f0c1d6eec15b422969b"
ACQUISITION_SHA256 = "744a2f49b647fc9dcfc4468ffa3c6ebb8b61a313165d2dcdda4fa0086dd71787"
COHORT_SHA256 = "a0e9814e16ae6c4045dd0fe5f1b97f6560ad5b6da61f66d9c60b9edaf22ceaf5"
ROOT = Path("artifacts/scientific-v2")
MODELS_ORDER = ("climatology", "persistence", "sarimax", "random_forest", "lstm")
PRECIP = "precipitation"
UV = "uv_index"
SPEED = "wind_speed_10m"
POLICY = "lahore-retrospective-selection-v1"
INCUMBENT = "persistence"
INPUTS = {
    "climatology": "Frozen fitting-period month and hour statistics.",
    "persistence": "Eligible observations 24 hours before each forecast valid time.",
    "sarimax": "Causal rolling filter state and daily Fourier terms. Fit per channel.",
    "random_forest": "Point-in-time lag and rolling features and known target-hour solar features.",
    "lstm": "48 causal hourly inputs and known target-hour calendar and solar features.",
}
PENDING = {
    "us_aqi": "Validate composite AQI against appropriate independent observations.",
    RAIN: "Verify probability reliability against prospective liquid-rain outcomes.",
    PRECIP: "Verify wet-hour coverage and error on prospective events.",
    DIRECTION: "Verify calm handling and operational direction coverage.",
}


def load_generations(root):
    """Verify explicit pins, their ancestry, and the archive and partition identities."""
    generations = {}
    previous = None
    for family, identity in PINS.items():
        bundle = resolve(root / family.replace("_", "-"), family, expected_id=identity)
        if bundle.manifest["comparison"] != previous:
            raise ValueError(f"{family} generation does not reference the pinned parent")
        archive = bundle.manifest["archive"]
        if (
            archive["dataset_sha256"] != ARCHIVE_SHA256
            or archive["legacy_manifest_sha256"] != ACQUISITION_SHA256
        ):
            raise ValueError(
                "benchmark archive or acquisition manifest differs from pinned evidence"
            )
        bundle.check(archive, PROTOCOL.config()["splits"], VERSION)
        if generations and archive != generations["baselines"].manifest["archive"]:
            raise ValueError("benchmark archive provenance differs across models")
        generations[family] = bundle
        previous = bundle.reference
    return generations


def number(row, column):
    return float(row[column]) if row[column] else None


def aligned_rows(generations):
    """Check inherited values against their original generation before yielding comparison rows."""
    with ExitStack() as stack:
        streams = [stack.enter_context(bundle.rows()) for bundle in generations.values()]
        for *parents, row in zip(*streams, strict=True):
            for family, parent in zip(generations, parents):
                columns = ("proxy_target", *MODELS[family])
                if any(parent[key] != row[key] for key in KEYS) or any(
                    number(parent, name) != number(row, name) for name in columns
                ):
                    raise ValueError(
                        f"{family} forecasts or keys differ at {tuple(row[k] for k in KEYS)}"
                    )
            yield row


def group_key(row):
    return row["output"], int(row["horizon_hours"])


def calibration_error(bins):
    count = sum(row["count"] for row in bins)
    return (
        sum(
            row["count"] * abs(row["mean_probability"] - row["event_rate"])
            for row in bins
            if row["count"]
        )
        / count
        if count
        else None
    )


def compare(rows):
    """Score one output and horizon at a time on the common eligible forecast keys."""
    sections = {output: {} for output in OUTPUTS}
    physical = {output: dict.fromkeys(MODELS_ORDER, 0) for output in OUTPUTS}
    speeds = {}
    solar = {}
    digest = sha256()
    deep_night_keys = 0
    for (output, horizon), group in groupby(rows, group_key):
        references = {}
        predictions = {model: {} for model in MODELS_ORDER}
        for row in group:
            key = ForecastKey(timestamp(row["issue_hour_utc"]), output, horizon)
            if key in references:
                raise ValueError("duplicate evaluation key")
            references[key] = number(row, "proxy_target")
            for name, values in predictions.items():
                values[key] = number(row, name)
            if references[key] is not None and all(
                v[key] is not None for v in predictions.values()
            ):
                digest.update(("\t".join(row[name] for name in KEYS) + "\n").encode("utf-8"))
            origin = (key.issue_hour, horizon)
            for name, values in predictions.items():
                value = values[key]
                if value is not None and (
                    (output in (SPEED, UV, PRECIP, "us_aqi") and value < 0)
                    or (output == "relative_humidity_2m" and not 0 <= value <= 100)
                ):
                    physical[output][name] += 1
            if output == SPEED:
                speeds[origin] = {name: values[key] for name, values in predictions.items()}
            if output == DIRECTION:
                for name, values in predictions.items():
                    speed = speeds[origin][name]
                    if values[key] is not None and (speed is None or speed < CALM_WIND_LIMIT):
                        physical[output][name] += 1
            if output == UV:
                valid = key.valid_time
                if valid not in solar:
                    solar[valid] = deep_night(solar_elevation(valid), solar_elevation(valid - HOUR))
                if solar[valid]:
                    deep_night_keys += 1
                    for name, values in predictions.items():
                        physical[output][name] += int(values[key] is not None and values[key] > 0)
        if horizon in sections[output]:
            raise ValueError("benchmark rows are not grouped by output and horizon")
        metrics = evaluate_group(output, horizon, references, predictions, scientific=True)
        if output == RAIN:
            metrics["paired_calibration_error"] = {
                name: calibration_error(bins)
                for name, bins in metrics["paired_reliability"].items()
            }
        sections[output][horizon] = metrics
    outputs = {}
    for output, horizons in sections.items():
        aggregate = scientific_summary(horizons)
        if output == RAIN:
            aggregate["paired_calibration_error"] = {
                name: mean(
                    row["paired_calibration_error"][name]
                    for row in horizons.values()
                    if row["paired_calibration_error"][name] is not None
                )
                if any(
                    row["paired_calibration_error"][name] is not None for row in horizons.values()
                )
                else None
                for name in MODELS_ORDER
            }
        outputs[output] = {"horizons": horizons, "aggregate": aggregate}
    return outputs, {"violations": physical, "deep_night_keys": deep_night_keys}, digest.hexdigest()


def primary(output, rows, name):
    if output == PRECIP:
        strata = [row["paired_precipitation"][name] for row in rows]
        if not all(pair["wet"]["count"] and pair["dry"]["count"] for pair in strata):
            return None, None
        wet = [pair["wet"]["scores"]["rmse"] for pair in strata]
        dry = [pair["dry"]["scores"]["rmse"] for pair in strata]
        return mean((a**2 + b**2) / 2 for a, b in zip(wet, dry, strict=True)), mean(wet)
    metric = "brier" if output == RAIN else "rmse"
    scores = [row["paired"][name]["scores"][metric] for row in rows]
    return (mean(scores) if None not in scores else None), None


def decide(output, section, physical):
    """Apply the existing persistence-incumbent safeguards on the sealed v2 comparison."""
    rows = list(section["horizons"].values())
    candidates = {}
    for name in MODELS_ORDER:
        aggregate, wet = primary(output, rows, name)
        plus24, wet24 = primary(output, [section["horizons"][24]], name)
        candidates[name] = {
            "aggregate_primary": aggregate,
            "plus24_primary": plus24,
            "wet_rmse": wet,
            "plus24_wet_rmse": wet24,
            "eligible": sum(row["eligible_targets"] for row in rows),
            "scored": sum(row["models"][name]["count"] for row in rows),
            "paired": sum(row["paired"][name]["count"] for row in rows),
            "coverage_shortfall_horizons": [
                h
                for h, row in section["horizons"].items()
                if row["models"][name]["count"] < row["models"][INCUMBENT]["count"]
                or (output != DIRECTION and row["models"][name]["count"] < row["eligible_targets"])
            ],
            "physical_violations": physical[name],
            "operational_feasibility": "unverified",
            "required_inputs": INPUTS[name],
            "status": "incumbent" if name == INCUMBENT else "eligible",
            "reasons": [],
        }
        if output == RAIN:
            candidates[name]["paired_calibration_error"] = section["aggregate"][
                "paired_calibration_error"
            ][name]
    baseline = candidates[INCUMBENT]
    for name, candidate in candidates.items():
        if name == INCUMBENT:
            continue
        reasons = candidate["reasons"]
        if candidate["coverage_shortfall_horizons"] or (
            output == DIRECTION and candidate["scored"] < candidate["eligible"]
        ):
            reasons.append("incomplete eligible coverage under the conservative challenger rule")
        if candidate["physical_violations"]:
            reasons.append("physical policy violation")
        for field, label, require_gain in (
            ("aggregate_primary", "aggregate primary score", True),
            ("plus24_primary", "+24 primary score", False),
        ):
            score, incumbent = candidate[field], baseline[field]
            if score is None or incumbent is None:
                reasons.append(f"undefined {label}")
            elif score > incumbent or (require_gain and score == incumbent):
                reasons.append(f"{label} does not satisfy the incumbent safeguard")
        if output == PRECIP:
            for key in ("wet_rmse", "plus24_wet_rmse"):
                value, incumbent = candidate[key], baseline[key]
                if value is None or incumbent is None or value > incumbent:
                    reasons.append(f"{key} is unavailable or regresses against persistence")
        if output == RAIN and candidate["paired_calibration_error"] is None:
            reasons.append("rain reliability evidence is unavailable")
        if reasons:
            candidate["status"] = "rejected"
    options = [name for name in MODELS_ORDER if candidates[name]["status"] == "eligible"]
    winner = min(options, key=lambda name: candidates[name]["aggregate_primary"], default=INCUMBENT)
    for name in options:
        candidates[name]["status"] = "recommended" if name == winner else "eligible_not_selected"
        if name != winner:
            candidates[name]["reasons"].append("ranked behind the recommendation")
    return {
        "incumbent": INCUMBENT,
        "recommendation": winner,
        "status": "provisional_retrospective",
        "primary_metric": {
            PRECIP: "balanced_wet_dry_mse",
            RAIN: "brier",
            DIRECTION: "wrapped_rmse",
        }.get(output, "rmse"),
        "candidates": candidates,
        "outstanding": [
            "Verify prospective input availability, inference readiness, and forecast accuracy.",
            *([PENDING[output]] if output in PENDING else []),
        ],
    }


def document_hash(data):
    # Normalize JSON object keys before hashing the persisted representation.
    serialized = json.loads(json.dumps(data, allow_nan=False))
    content = json.dumps(serialized, sort_keys=True, separators=(",", ":"))
    return sha256(content.encode("utf-8")).hexdigest()


def verify_comparison(path):
    manifest = json.loads((path / "manifest.json").read_bytes())
    identity = manifest.pop("id")
    report = json.loads((path / "comparison.json").read_bytes())
    if (
        manifest["version"] != 1
        or manifest["evaluation_protocol"] != VERSION
        or manifest["cohort"]["keys_sha256"] != COHORT_SHA256
        or report.pop("manifest_id") != identity
        or document_hash(manifest) != identity
        or document_hash(report) != manifest["comparison_sha256"]
    ):
        raise ValueError("comparison manifest or report does not match its recorded identity")
    return {"id": identity, **manifest}


def interpretation(bundle):
    model = json.loads((bundle.path / "model.json").read_bytes())
    scores = json.loads((bundle.path / "validation.json").read_bytes())
    return {
        "climatology": "Fitting-only Lahore month/hour, then hour, then fitting-wide groups.",
        "persistence": "Same output 24 hours before valid time, subject to origin eligibility.",
        "sarimax": {
            "fourier": model["config"]["fourier"],
            "channels": {
                name: {key: channel[key] for key in ("order", "seasonal_order", "parameters")}
                for name, channel in model["models"].items()
            },
            "residual_diagnostics": scores["diagnostics"],
        },
    }


def comparison_manifest(generations, outputs, cohort, payload):
    totals = {
        output: {
            "expected": sum(row["expected_keys"] for row in section["horizons"].values()),
            "eligible": sum(row["eligible_targets"] for row in section["horizons"].values()),
            "paired": section["aggregate"]["paired"][INCUMBENT]["count"],
        }
        for output, section in outputs.items()
    }
    if (
        sum(row["expected"] for row in totals.values()) != 357024
        or sum(row["paired"] for row in totals.values()) != 356184
    ):
        raise ValueError("comparison cohort differs from the verified scientific v2 cohort")
    data = {
        "version": 1,
        "track": "retrospective",
        "evaluation_protocol": VERSION,
        "selection_policy": POLICY,
        "comparison_sha256": document_hash(payload),
        "final_test": "sealed",
        "archive": generations["baselines"].manifest["archive"],
        "partitions": PROTOCOL.config()["splits"],
        "models": MODELS_ORDER,
        "generations": {
            family: {
                **bundle.reference,
                "parent": bundle.manifest["comparison"],
                "files": bundle.manifest["files"],
                "manifest_sha256": sha256((bundle.path / "manifest.json").read_bytes()).hexdigest(),
            }
            for family, bundle in generations.items()
        },
        "cohort": {
            "keys_sha256": cohort,
            "key_order": list(KEYS),
            "encoding": "tab-separated UTF-8 records with LF in benchmark order",
            "counts": totals,
        },
        "metrics": {
            "aggregate": "equal weight for each defined horizon in each output",
            "scalar": ["rmse", "mae", "r2"],
            "direction": ["wrapped_rmse", "wrapped_mae", "circular_r2"],
            "precipitation": "equal wet/dry weight for squared errors per horizon; wet > 0 mm",
            "rain": "Brier; ten fixed reliability bins; count-weighted absolute calibration error",
        },
        "physical_policy": {
            "sun": "Lahore valid time and preceding endpoint at or below -6 degrees",
            "deep_night_uv": 0,
            "nonnegative": [UV, PRECIP, SPEED],
            "humidity_range": [0, 100],
            "rain_event_liquid_mm": RAIN_EVENT_MM,
            "rain_probability_range": [0, 1],
            "undefined_direction_speed_below_kmh": CALM_WIND_LIMIT,
        },
    }
    return {"id": document_hash(data), **data}


def markdown(manifest, outputs, decisions, physical):
    lines = [
        "# Lahore scientific v2 cross-family comparison",
        "",
        f"Manifest {manifest['id']}. Retrospective proxies. Final forecast test is sealed.",
        "",
        f"Deep-night UV was checked on {physical['deep_night_keys']:,} keys.",
        "",
        "| Output | Provisional recommendation | Incumbent | Primary metric | Aggregate | +24 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for output, decision in decisions.items():
        winner = decision["candidates"][decision["recommendation"]]
        metric = decision["primary_metric"]
        if output == PRECIP:
            metric = "balanced wet/dry MSE (mm²)"
        aggregate, plus24 = (winner[key] for key in ("aggregate_primary", "plus24_primary"))
        scores = ["—" if score is None else f"{score:.6g}" for score in (aggregate, plus24)]
        lines.append(
            f"| {output} | {decision['recommendation']} | {INCUMBENT} | "
            f"{metric} | {scores[0]} | {scores[1]} |"
        )
    lines += [
        "",
        "| Output | Scope | Model | RMSE | MAE | R² | Brier | "
        "Expected | Eligible | Scored | Paired |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for output, section in outputs.items():
        horizons = section["horizons"]
        for scope, row in [("equal-horizon", section["aggregate"]), *horizons.items()]:
            contributing = list(horizons.values()) if scope == "equal-horizon" else [row]
            expected = sum(entry["expected_keys"] for entry in contributing)
            eligible = sum(entry["eligible_targets"] for entry in contributing)
            for name in MODELS_ORDER:
                paired = row["paired"][name]
                scores = paired["scores"]
                values = [
                    scores.get(key)
                    for key in (
                        "rmse",
                        "mae",
                        "circular_r2" if output == DIRECTION else "r2",
                        "brier",
                    )
                ]
                values = [value["mean"] if isinstance(value, dict) else value for value in values]
                cells = ["—" if value is None else f"{value:.6g}" for value in values]
                cells.extend(
                    map(str, (expected, eligible, row["models"][name]["count"], paired["count"]))
                )
                heading = "aggregate" if scope == "equal-horizon" else f"+{scope}h"
                lines.append(f"| {output} | {heading} | {name} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Wind direction uses wrapped errors and circular R². Undefined scores are marked —.",
        "See comparison.json for reliability, wet/dry results, physical checks and decisions.",
    ]
    lines += [
        "",
        "## Output-specific diagnostics",
        "",
        "| Model | Wet keys | Wet RMSE | Dry keys | Dry RMSE | Rain calibration error |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name in MODELS_ORDER:
        strata = [row["paired_precipitation"][name] for row in outputs[PRECIP]["horizons"].values()]
        cells = []
        for label in ("wet", "dry"):
            cells.append(str(sum(pair[label]["count"] for pair in strata)))
            errors = [pair[label]["scores"]["rmse"] for pair in strata if pair[label]["count"]]
            cells.append(f"{mean(errors):.6g}" if errors else "undefined")
        ece = outputs[RAIN]["aggregate"]["paired_calibration_error"][name]
        cells.append(f"{ece:.6g}" if ece is not None else "undefined")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "## Physical policy checks", ""]
    for output, counts in physical["violations"].items():
        lines.append(
            f"- {output} violations by model: "
            + ", ".join(f"{name} {count}" for name, count in counts.items())
        )
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        output = args.output_dir.resolve()
        evidence = [args.benchmarks.resolve() / name.replace("_", "-") for name in PINS]
        if output.exists() or any(output.is_relative_to(path) for path in evidence):
            raise ValueError("use a new comparison output directory outside benchmark generations")
        generations = load_generations(args.benchmarks)
        outputs, physical, cohort = compare(aligned_rows(generations))
        decisions = {
            name: decide(name, section, physical["violations"][name])
            for name, section in outputs.items()
        }
        cost = {
            family: {
                "serialized_bytes": sum(
                    (bundle.path / filename).stat().st_size
                    for filename in (
                        (MODEL_FILES[family], LSTM_WEIGHTS)
                        if family == "lstm"
                        else (MODEL_FILES[family],)
                    )
                ),
                "dependencies": bundle.manifest["config"].get("dependencies", {}),
            }
            for family, bundle in generations.items()
        }
        payload = {
            "outputs": outputs,
            "physical": physical,
            "decisions": decisions,
            "local_model_artifacts": cost,
            "interpretation": interpretation(generations["sarimax"]),
        }
        manifest = comparison_manifest(generations, outputs, cohort, payload)
        payload["manifest_id"] = manifest["id"]
        with stage_at(output.parent) as stage:
            write_snapshot(stage / "manifest.json", manifest)
            write_snapshot(stage / "comparison.json", payload)
            (stage / "comparison.md").write_text(
                markdown(manifest, outputs, decisions, physical), encoding="utf-8"
            )
            verify_comparison(stage)
            stage.rename(output)
        print(f"Verified comparison {manifest['id']} in {output}")
    except (KeyError, ValueError, OSError) as error:
        print(f"AtmosIQ comparison failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
