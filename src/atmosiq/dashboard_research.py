"""Export the verified historical and evaluation evidence for dashboard use."""

import argparse
import json
from collections import defaultdict
from hashlib import file_digest
from math import atan2, cos, degrees, radians, sin
from pathlib import Path
from statistics import mean

from atmosiq.publication import UNITS, canonical, digest, finite
from atmosiq.time import LOCAL_TIME, timestamp

LIMIT = 10_000_000
ARCHIVE = "6eaeda665a54e30ada9d068639ad8561be5248dce1427f0c1d6eec15b422969b"
FINAL = "b939822641f6d945cc8d856976392ab2ca2ff8a2c1e19874f4bb271ecc23712f"


def read_json(path):
    with path.open("rb") as file:
        return json.load(file)


def file_sha(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def average(field, values):
    if not values:
        return None
    if field == "wind_direction_10m":
        east, north = sum(sin(radians(x)) for x in values), sum(cos(radians(x)) for x in values)
        return degrees(atan2(east, north)) % 360 if abs(east) + abs(north) > 1e-10 else None
    return mean(values)


def historical(dataset):
    fields = tuple(UNITS)
    month, hour, season = (defaultdict(lambda: defaultdict(list)) for _ in range(3))
    counts = defaultdict(int)
    all_values = defaultdict(list)
    extremes = defaultdict(list)
    pairs = []
    for index, row in enumerate(dataset["records"]):
        when = timestamp(row["timestamp_utc"]).astimezone(LOCAL_TIME)
        key = when.strftime("%Y-%m")
        quarter = ("Winter", "Spring", "Summer", "Autumn")[(when.month % 12) // 3]
        counts[key] += 1
        for field in fields:
            value = row.get("rain_event" if field == "rain_probability" else field)
            if field == "wind_direction_10m" and (row.get("wind_speed_10m") or 0) < 1:
                value = None
            if finite(value):
                month[field][key].append(value)
                hour[field][when.hour].append(value)
                season[field][quarter].append(value)
                all_values[field].append(value)
                if field != "wind_direction_10m":
                    extremes[field].append((value, when.isoformat()))
        if index % 13 == 0 and finite(row.get("temperature_2m")) and finite(row.get("us_aqi")):
            pairs.append((row["temperature_2m"], row["us_aqi"], when.isoformat()))
    return {
        "counts": dict(counts),
        "window": dataset["window_utc"],
        "sources": dataset["field_sources"],
        "monthly": {
            f: [
                {"period": p, "value": average(f, month[f][p]), "missing": size - len(month[f][p])}
                for p, size in sorted(counts.items())
            ]
            for f in fields
        },
        "hourly": {f: {str(h): average(f, hour[f][h]) for h in range(24)} for f in fields},
        "seasonal": {f: {p: average(f, vals) for p, vals in season[f].items()} for f in fields},
        "values": {f: vals[:: max(1, len(vals) // 1000)] for f, vals in all_values.items()},
        "extremes": {f: sorted(items, reverse=True)[:10] for f, items in extremes.items()},
        "weather_aqi_pairs": pairs,
    }


def export(root):
    archive = root / "lahore-full/dataset.json"
    comparison_root = root / "model-selection/review"
    final_root = root / "final-retrospective/generation"
    explain_root = root / "model-selection/explanation-runs/run-drgjc59o/result"
    if file_sha(archive) != ARCHIVE:
        raise ValueError("historical archive checksum differs")
    manifest = read_json(comparison_root / "manifest.json")
    comparison = read_json(comparison_root / "comparison.json")
    identity = manifest["id"]
    if (
        digest({k: v for k, v in manifest.items() if k != "id"}) != identity
        or comparison.pop("manifest_id") != identity
        or digest(comparison) != manifest["comparison_sha256"]
    ):
        raise ValueError("comparison manifest did not verify")
    final_manifest = read_json(final_root / "manifest.json")
    if (
        final_manifest["id"] != FINAL
        or final_manifest["comparison_id"] != identity
        or file_sha(final_root / "evaluation.json") != final_manifest["files"]["evaluation.json"]
    ):
        raise ValueError("retrospective evaluation does not match the frozen portfolio")
    explain_manifest = read_json(explain_root / "manifest.json")
    explain_path = explain_root / "explanations.json"
    if file_sha(explain_path) != explain_manifest["explanations_sha256"]:
        raise ValueError("explanation artifact checksum differs")
    explanations = read_json(explain_path)
    if explanations["comparison_id"] != identity or explanations["archive_sha256"] != ARCHIVE:
        raise ValueError("explanation artifact does not belong to the comparison")
    shap = {}
    for output, components in explanations["random_forest"].items():
        if len(components) != 1 or components[0]["method"] != "TreeSHAP":
            raise ValueError("unverified TreeSHAP component")
        component = components[0]
        origins = explanations["origins_utc"]
        horizons = explanations["horizons_hours"]
        columns = component["feature_order"]
        rows = list(zip(component["prediction"], component["contribution"], strict=True))
        if len(rows) != len(origins) * len(horizons):
            raise ValueError("TreeSHAP keys do not match the design")
        samples = []
        for index, (prediction, contributions) in enumerate(rows):
            paired = dict(zip(columns, contributions, strict=True))
            if abs(component["baseline"] + sum(paired.values()) - prediction) > 1e-6:
                raise ValueError("TreeSHAP additivity check failed")
            samples.append(
                {
                    "origin": origins[index // len(horizons)],
                    "horizon": horizons[index % len(horizons)],
                    "prediction": prediction,
                    "contribution": paired,
                }
            )
        shap[output] = {
            "scale": component["target"],
            "base": component["baseline"],
            "samples": samples,
            "global": dict(zip(columns, component["mean_absolute_contribution"], strict=True)),
        }
    result = {
        "history": historical(read_json(archive)),
        "comparison": comparison["outputs"],
        "heldout": read_json(final_root / "evaluation.json")["outputs"],
        "decisions": comparison["decisions"],
        "shap": shap,
        "comparison_id": identity,
        "forest_generation": manifest["generations"]["random_forest"]["id"],
        "archive_sha256": ARCHIVE,
        "final_generation": FINAL,
        "explanation_track": explanations["track"],
        "lstm_explanations": "withheld",
    }
    return {"schema_version": 1, "sha256": digest(result), "content": result}


def load_research(data):
    if len(data) > LIMIT:
        raise ValueError("research export exceeds size limit")
    value = json.loads(data)
    result = value["content"]
    if (
        value["schema_version"] != 1
        or digest(result) != value["sha256"]
        or result["archive_sha256"] != ARCHIVE
        or result["final_generation"] != FINAL
    ):
        raise ValueError("research content does not match its declared identity")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = export(args.evidence)
    data = canonical(result)
    load_research(data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as file:
        file.write(data)


if __name__ == "__main__":
    main()
