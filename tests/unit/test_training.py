from datetime import UTC, datetime, timedelta

import pytest

from atmosiq.training import PARTITIONS, cohort, decision, drift_request

START = datetime(2026, 12, 1, tzinfo=UTC)


def inputs(family="random_forest"):
    windows = {}
    records = []
    for index, partition in enumerate(PARTITIONS):
        start = START + timedelta(days=3 * index)
        windows[partition] = [start.isoformat(), (start + timedelta(days=2)).isoformat()]
        for offset in (1, 2):
            origin = start + timedelta(hours=offset)
            for horizon in range(1, 25):
                valid = origin + timedelta(hours=horizon)
                records.append(
                    {
                        "output": "temperature_2m",
                        "horizon": horizon,
                        "origin": origin.isoformat(),
                        "valid_time": valid.isoformat(),
                        "origin_cutoff": origin.isoformat(),
                        "input_acquired_at": origin.isoformat(),
                        "history_start": (origin - timedelta(hours=24)).isoformat(),
                        "target_acquired_at": valid.isoformat(),
                        "available": True,
                        "feature_schema": "weather-v1",
                        "input_product": "test-capture",
                        "target_source": "station",
                        "target_definition": "hourly",
                        "unit": "°C",
                        "availability": "verified",
                        "features": [1.0, 2.0],
                        "origin_evidence": "capture",
                        "target_evidence": "measurement",
                        "target": 20.0,
                        "persistence": 18.0,
                        "climatology": 16.0,
                        "provider": 17.0,
                    }
                )
    return {
        "schema_version": 1,
        "family": family,
        "track": "verified_operational",
        "feature_schema": "weather-v1",
        "input_product": "test-capture",
        "history_hours": 24,
        "cutoff": (START + timedelta(days=12)).isoformat(),
        "windows": windows,
        "minimums": dict.fromkeys(PARTITIONS, 2),
        "outputs": {"temperature_2m": {"source": "station", "definition": "hourly"}},
    }, records


@pytest.mark.parametrize("family", ["sarimax", "random_forest", "lstm"])
def test_training_protocol_masks_comparison_targets(family):
    class Adapter:
        def fit(self, partitions):
            assert set(partitions) == {"fit", "calibration", "selection"}
            assert sum(map(len, partitions.values())) == 144
            return "fixture"

        def predict(self, model, features):
            assert model == "fixture" and len(features) == 48
            assert all(isinstance(value, list) for value in features.values())
            return "verified-fixture", dict.fromkeys(features, 20.0), dict.fromkeys(features, 19.0)

    plan, samples = inputs(family)
    assert cohort(plan, samples).status == "eligible"
    assert decision(plan, samples)["reasons"] == ["operational_candidate_adapter_unapproved"]
    result = decision(plan, samples, Adapter())
    assert result["status"] == "candidate_evaluated"
    assert result["evaluation"]["decisions"]["temperature_2m"]["status"] == "eligible_for_review"
    assert result["promotion"] == "pending_explicit_review"


def test_acquisition_gap_and_immature_targets_skip_training():
    plan, samples = inputs()
    samples[0]["target_acquired_at"] = (START + timedelta(days=200)).isoformat()
    samples[1]["input_product"] = "different"
    samples[2]["input_acquired_at"] = (START + timedelta(days=90)).isoformat()
    result = decision(plan, samples)
    assert result["status"] == "skipped"
    assert result["coverage"]["excluded"]["ineligible_source_or_cutoff"] == 3
    assert len(result["coverage"]["missing_cells"]) == 3
    assert decision(None, [])["reasons"] == ["operational_plan_unavailable"]


def test_drift_requests_deduplicate_and_cool_down():
    request = {
        "request_id": "one",
        "status": "pending_review",
        "evidence_status": "breach",
        "reference": "reference-v1",
    }
    previous = [{**request, "as_of": START.isoformat()}]
    assert (
        drift_request(request, previous, START + timedelta(hours=1), 24)
        == "duplicate_drift_request"
    )
    assert (
        drift_request({**request, "request_id": "two"}, previous, START + timedelta(hours=1), 24)
        == "drift_cooldown"
    )
    assert (
        drift_request({**request, "request_id": "two"}, previous, START + timedelta(hours=25), 24)
        is None
    )
