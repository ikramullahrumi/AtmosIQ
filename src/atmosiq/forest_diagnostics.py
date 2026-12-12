"""Record selection-key coverage without changing the Random Forest scoring cohort."""

from collections import Counter
from datetime import datetime

import numpy as np

from atmosiq.domain import CALM_WIND_LIMIT
from atmosiq.random_forest import MIN_DIRECTION_NORM, Keys
from atmosiq.time import HOUR, utc_key


def undefined_direction(vectors: np.ndarray, speed: np.ndarray | None = None) -> dict:
    norm = np.hypot(*vectors.T)
    usable = np.isfinite(norm)
    if speed is not None:
        usable &= np.isfinite(speed)
    reasons = {"near_zero_vector": usable & (norm <= MIN_DIRECTION_NORM)}
    if speed is not None:
        reasons["calm_wind"] = usable & (speed < CALM_WIND_LIMIT) & ~reasons["near_zero_vector"]
    return reasons


def selection_coverage(
    start: datetime,
    expected: Keys,
    eligible_targets: np.ndarray,
    forecast_keys: Keys,
    predictions: np.ndarray,
    *,
    undefined: dict | None = None,
) -> dict:
    """Audit the positional prediction batch against the expected selection keys."""
    planned = list(zip(expected.origin.tolist(), expected.horizon.tolist(), strict=True))
    observed = list(zip(forecast_keys.origin.tolist(), forecast_keys.horizon.tolist(), strict=True))
    planned_counts, observed_counts = Counter(planned), Counter(observed)
    positions = {key: i for i, key in enumerate(observed) if observed_counts[key] == 1}
    reasons = undefined or {}
    if predictions.shape != (len(observed),):
        raise ValueError(
            f"prediction shape {predictions.shape} does not match {len(observed)} keys"
        )
    counts = (
        "expected",
        "eligible",
        "undefined_target",
        "available",
        "finite",
        "scored",
        "missing",
        "nonfinite",
        "physically_undefined",
        "duplicate",
        "unexpected",
    )
    by_horizon = {}
    affected = []

    def horizon_counts(horizon):
        return by_horizon.setdefault(horizon, dict.fromkeys(counts, 0))

    def note(key, reason, eligible=None):
        origin, horizon = key
        affected.append(
            {
                "issue_hour_utc": utc_key(start + origin * HOUR),
                "valid_time_utc": utc_key(start + (origin + horizon) * HOUR),
                "horizon_hours": horizon,
                "reason": reason,
                "target_eligible": eligible,
            }
        )

    for key in sorted(observed_counts.keys() | planned_counts.keys()):
        copies = max(planned_counts[key], observed_counts[key])
        if copies > 1:
            horizon_counts(key[1])["duplicate"] += copies - 1
            note(key, "duplicate_key")
        if key not in planned_counts:
            horizon_counts(key[1])["unexpected"] += 1
            note(key, "unexpected_key")

    for key, target_eligible in zip(planned, eligible_targets, strict=True):
        row = horizon_counts(key[1])
        eligible = bool(target_eligible)
        row["expected"] += 1
        row["eligible" if eligible else "undefined_target"] += 1
        if not eligible:
            note(key, "undefined_target", False)
        if key not in observed_counts:
            row["missing"] += 1
            note(key, "missing_forecast_key", eligible)
            continue
        row["available"] += 1
        index = positions.get(key)
        if index is None:
            continue
        if np.isfinite(predictions[index]):
            row["finite"] += 1
            row["scored"] += int(eligible)
            continue
        reason = next((name for name, mask in reasons.items() if mask[index]), None)
        row["physically_undefined" if reason else "nonfinite"] += 1
        note(key, reason or "nonfinite_prediction", eligible)

    total = {name: sum(row[name] for row in by_horizon.values()) for name in counts}
    if total["duplicate"] or total["unexpected"] or total["missing"] or planned != observed:
        rejection = "selection_key_mismatch"
    elif not total["eligible"]:
        rejection = "no_eligible_targets"
    elif total["eligible"] != total["scored"]:
        rejection = "incomplete_finite_selection_coverage"
    else:
        rejection = None
    return {
        **total,
        "order_matches": planned == observed,
        "by_horizon": dict(sorted(by_horizon.items())),
        "affected_keys": affected,
        "rejection_reason": rejection,
    }
