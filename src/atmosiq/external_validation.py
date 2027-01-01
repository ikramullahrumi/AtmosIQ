"""Compare published future forecasts with independently dated reference observations."""

from dataclasses import dataclass
from math import asin, cos, fsum, isfinite, radians, sin, sqrt

from atmosiq.evaluation import ForecastKey, angular_error, evaluate_group, scientific_summary
from atmosiq.features import circular_mean
from atmosiq.operational_inference import is_digest
from atmosiq.publication import UNITS, load
from atmosiq.targets import HORIZONS, OUTPUTS, label_value
from atmosiq.time import timestamp


@dataclass(frozen=True)
class ExternalBinding:
    source: str
    unit: str
    reference_point: tuple[float, float]
    maximum_distance_km: float
    status: str = "measured"


def distance_km(first, second):
    lat1, lon1 = map(radians, first)
    lat2, lon2 = map(radians, second)
    arc = sin((lat2 - lat1) / 2) ** 2 + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2
    return 12_742 * asin(sqrt(min(1, arc)))


def compare_live_forecasts(snapshot, observations, bindings, grids, *, observed_by):
    """Score a single preserved issue by valid hour and explicit site/product bindings."""
    content = load(snapshot)
    if content["mode"] != "live" or content["issue"] is None:
        raise ValueError("comparison requires a recorded Live forecast issue")
    issue = timestamp(content["issue"]["issue_time"])
    if observed_by.utcoffset() is None or observed_by < issue:
        raise ValueError("comparison cutoff must follow the issue and include an offset")
    if not bindings.keys() <= OUTPUTS.keys():
        raise ValueError("unknown external comparison output")
    for output, binding in bindings.items():
        if (
            binding.unit != UNITS[output]
            or not isfinite(binding.maximum_distance_km)
            or binding.maximum_distance_km <= 0
            or binding.status not in ("measured", "validated_proxy", "reference_only")
        ):
            raise ValueError("external comparison requires a compatible reference definition")
    published = {(row["output"], row["horizon"]): row for row in content["forecasts"]}
    result = {}
    for output in OUTPUTS:
        binding = bindings.get(output)
        cells, pairs = {}, []
        for horizon in HORIZONS:
            key = ForecastKey(issue, output, horizon)
            row = published.get((output, horizon))
            observed = observations.get((output, key.valid_time))
            target, forecast = None, None
            if row and row["value"] is not None and binding and observed:
                label, sha = observed
                point = grids.get(row["model"])
                if (
                    label.status == binding.status
                    and label.source == binding.source
                    and label.available_at is not None
                    and label.available_at.utcoffset() is not None
                    and key.valid_time <= label.available_at <= observed_by
                    and is_digest(sha)
                    and point is not None
                    and distance_km(point, binding.reference_point) <= binding.maximum_distance_km
                ):
                    target = label_value(output, label)
                    if target is not None:
                        forecast = row["value"]
                        pairs.append(
                            {
                                "horizon": horizon,
                                "valid_time": row["valid_time"],
                                "forecast": forecast,
                                "reference": target,
                                "model": row["model"],
                                "method": row["method"],
                                "reference_source": label.source,
                                "reference_status": label.status,
                                "reference_sha256": sha,
                                "reference_available_at": label.available_at.isoformat(),
                                "distance_km": distance_km(point, binding.reference_point),
                            }
                        )
            cells[horizon] = evaluate_group(
                output,
                horizon,
                {key: target},
                {"published": {key: forecast}},
                scientific=True,
            )
        errors = [
            angular_error(pair["forecast"], pair["reference"])
            if output == "wind_direction_10m"
            else pair["forecast"] - pair["reference"]
            for pair in pairs
        ]
        if output == "wind_direction_10m":
            bias = circular_mean(errors) if errors else None
            mean_error = angular_error(bias, 0) if bias is not None else None
        else:
            mean_error = fsum(errors) / len(errors) if errors else None
        result[output] = {
            "pairs": pairs,
            "missing_pairs": len(HORIZONS) - len(pairs),
            "mean_signed_error": mean_error,
            "summary": scientific_summary(cells),
        }
    return result
