from datetime import UTC, datetime
from hashlib import sha256
from unittest.mock import Mock

import pytest

from atmosiq.publication import canonical
from atmosiq.shadow_training import (
    OUTPUTS,
    admitted_drift,
    fit_output,
    load_registry_shadow,
    predict,
)

PIN = "a" * 64
NOW = datetime(2027, 1, 1, 12, tzinfo=UTC)


def test_scalar_fit_serializes_one_output_axis():
    rows = [
        {"provider": float(origin), "target": origin + 2, "horizon": lead, "valid": NOW.isoformat()}
        for origin in range(24)
        for lead in range(1, 25)
    ]
    model = fit_output("temperature_2m", rows)

    assert len(model["coef"]) == 1
    assert predict("temperature_2m", model, rows[0]) == pytest.approx(2)


@pytest.mark.parametrize(
    "changes",
    [
        {},
        {"type": "performance"},
        {"status": "within_threshold"},
        {"sample_count": 1},
        {"detected_at": "2027-01-01T08:00:00Z"},
    ],
)
def test_fresh_feature_drift_can_trigger_a_fit_without_a_champion(changes):
    event = {
        "type": "data",
        "metric": "temperature_2m",
        "source": "noaa-gfs-forecast:0.2.7",
        "status": "breach",
        "reference": PIN,
        "method": "ks_distance",
        "threshold": 0.35,
        "score": 0.5,
        "sample_count": 24,
        "reference_count": 24,
        "evidence": "b" * 64,
        "detected_at": "2027-01-01T11:30:00Z",
    } | changes
    raw = canonical(event)
    checksum = sha256(raw).hexdigest()
    if changes:
        with pytest.raises(ValueError, match="fresh, compatible data-drift"):
            admitted_drift(raw, checksum, PIN, NOW)
    else:
        accepted = admitted_drift(raw, checksum, PIN, NOW)
        assert accepted["event_sha256"] == checksum and accepted["score"] == 0.5


@pytest.mark.parametrize("champion", [False, True])
def test_registry_shadow_requires_exact_artifact_and_refuses_champion_status(champion):
    models = {}
    for output in OUTPUTS:
        direction = output == "wind_direction_10m"
        columns, components = (5, 2) if direction else (4, 1)
        models[output] = {
            "center": [0] * columns,
            "scale": [1] * columns,
            "coef": [[0] * columns] * components,
            "intercept": [0] * components,
        }
    raw = canonical(
        {
            "schema_version": 1,
            "mode": "shadow_only",
            "current_champion": champion,
            "gfs_version": "0.2.7",
            "grid": [31.5, 74.5],
            "models": models,
        }
    )
    registry = Mock()
    registry.get_model.return_value.name = "atmosiq_gfs_shadow"
    registry.get_model.return_value.version = 1
    download = Mock(return_value=raw)
    digest = sha256(raw).hexdigest()
    args = registry, download, "atmosiq_gfs_shadow", 1, "model.json", len(raw), digest
    if champion:
        with pytest.raises(ValueError, match="shadow-only package"):
            load_registry_shadow(*args)
    else:
        assert load_registry_shadow(*args)["current_champion"] is False
    download.assert_called_once_with("model.json", len(raw), digest)
