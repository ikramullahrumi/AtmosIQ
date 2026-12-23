import json
from datetime import UTC, datetime, timedelta, timezone
from unittest.mock import Mock

import pytest

from atmosiq.forecast import ISSUE_KEYS, PROVIDER_MODELS, Forecast, Issue, time_key
from atmosiq.mlops import key, publication_result
from atmosiq.publication import UNITS, canonical, digest, envelope, project_forecasts
from atmosiq.time import timestamp, utc_key
from atmosiq.training import PARTITIONS, cohort, decision, drift_request, evaluate
from atmosiq.training_job import run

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


@pytest.fixture
def sparse_cohort():
    plan, samples = inputs()
    return plan, [row for row in samples if timestamp(row["origin"]).hour == 1]


def offset_time(value):
    return timestamp(value).astimezone(timezone(timedelta(hours=5))).isoformat()


@pytest.mark.parametrize(
    "alias",
    [
        pytest.param(lambda value: utc_key(timestamp(value)), id="z"),
        pytest.param(offset_time, id="nonzero-offset"),
        pytest.param(
            lambda value: timestamp(value).isoformat(timespec="microseconds"), id="fraction"
        ),
    ],
)
def test_aliases_cannot_turn_96_keys_into_192(sparse_cohort, alias):
    plan, samples = sparse_cohort
    evidence = cohort(plan, samples)
    assert evidence.status == "ineligible"
    assert (
        evidence.counts["eligible"] == len(evidence.counts["missing_cells"]) == len(samples) == 96
    )
    doubled = [*samples, *(dict(row, origin=alias(row["origin"])) for row in samples)]
    assert len(doubled) == 192
    for rows in (doubled, reversed(doubled)):
        with pytest.raises(ValueError, match="duplicate operational sample"):
            cohort(plan, rows)


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({}, id="identical"),
        pytest.param({"target": 21.0}, id="target"),
        pytest.param({"features": [3.0, 4.0]}, id="features"),
        pytest.param({"target_evidence": "other-station"}, id="evidence"),
        pytest.param({"availability": "unverified"}, id="otherwise-excluded"),
    ],
)
def test_duplicate_keys_are_rejected_even_before_eligibility_filtering(changes):
    plan, samples = inputs()
    duplicate = dict(samples[0], **changes)
    if changes:
        duplicate["origin"] = offset_time(duplicate["origin"])
    for rows in ([*samples, duplicate], [duplicate, *samples]):
        with pytest.raises(ValueError, match="duplicate operational sample"):
            cohort(plan, rows)


@pytest.mark.parametrize("field", ["origin", "valid_time", "target_acquired_at"])
@pytest.mark.parametrize("value", ["2026-12-01T01:00:00", "not-a-timestamp"])
def test_malformed_or_naive_timestamps_are_rejected(field, value):
    plan, samples = inputs()
    samples[0][field] = value
    with pytest.raises(ValueError, match="timestamp must include a timezone|Invalid isoformat"):
        cohort(plan, samples)


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"horizon": 2}, "forecast times"),
        ({"horizon": 25}, "forecast horizon"),
        ({"valid_time": "2026-12-01T02:30:00Z"}, "forecast times"),
        (
            {"origin": "2026-12-01T01:00:00.000001Z", "valid_time": "2026-12-01T02:00:00.000001Z"},
            "forecast times",
        ),
    ],
)
def test_inconsistent_forecast_identity_is_rejected(changes, reason):
    plan, samples = inputs()
    samples[0].update(changes)
    with pytest.raises(ValueError, match=reason):
        cohort(plan, samples)


def test_canonical_keys_preserve_boundaries_and_comparison_support():
    plan, samples = inputs()
    plan["outputs"]["uv_index"] = plan["outputs"]["temperature_2m"]
    samples.extend([dict(row, output="uv_index", unit=UNITS["uv_index"]) for row in samples])
    start, end = plan["windows"]["fit"]

    def sample_at(origin):
        valid = origin + timedelta(hours=1)
        return dict(
            samples[0],
            origin=offset_time(origin.isoformat()),
            valid_time=offset_time(valid.isoformat()),
            origin_cutoff=origin.isoformat(),
            input_acquired_at=origin.isoformat(),
            history_start=(origin - timedelta(hours=24)).isoformat(),
            target_acquired_at=valid.isoformat(),
        )

    first = sample_at(timestamp(start))
    crosses_end = sample_at(timestamp(end) - timedelta(hours=1))
    evidence = cohort(plan, [*samples, first, crosses_end])
    assert evidence.status == "eligible"
    assert evidence.counts == {
        "eligible": 385,
        "missing_cells": [],
        "excluded": {"outside_purged_windows": 1},
    }
    assert evidence.keys[(utc_key(timestamp(start)), "temperature_2m", 1)][0] == "fit"
    assert (
        evidence.keys[("2026-12-01T01:00:00Z", "temperature_2m", 2)][1]["valid_time"]
        == (evidence.keys[("2026-12-01T02:00:00Z", "temperature_2m", 1)][1]["valid_time"])
    )
    comparison = {key for key, (partition, _) in evidence.keys.items() if partition == "comparison"}
    assert len(comparison) == 96
    candidate = dict.fromkeys(comparison, 20.0)
    incumbent = dict.fromkeys(comparison, 19.0)
    assert set(evaluate(evidence, candidate, incumbent)["decisions"]) == set(plan["outputs"])
    del incumbent[next(iter(comparison))]
    with pytest.raises(ValueError, match="same comparison keys"):
        evaluate(evidence, candidate, incumbent)


def drift_objects(slot, *, degraded=False):
    stamp = time_key(slot)
    pin = "a" * 64
    issue = Issue("lahore", slot, slot, pin)
    metadata = {
        "location": "lahore",
        "state": "completed",
        "health": "degraded" if degraded else "healthy",
    }
    rows = []
    for output, horizon in sorted(ISSUE_KEYS):
        model = PROVIDER_MODELS[output == "us_aqi"] if degraded else "persistence"
        rows.append(
            Forecast(
                output,
                horizon,
                0.0,
                model,
                pin,
                "fallback" if degraded else "ok",
                (f"{model}:{stamp}:{pin}",) if degraded else ("fixture:model",),
                "fixture" if degraded else None,
                "fixture" if degraded else None,
            ).row(issue)
        )
    event = {"run_id": "fixture", "issue": stamp, "location": "lahore", "recorded_at": stamp}
    activity = [
        {
            **event,
            "kind": "drift",
            "event_id": "drift-1",
            "record": {
                "status": "breach",
                "reference": "fixture",
                "type": "features",
                "metric": "temperature_2m",
            },
        },
        {
            **event,
            "kind": "retraining",
            "event_id": "request-1",
            "record": {"status": "pending_review", "drift_ref": "drift-1"},
        },
    ]
    handoff = {
        "schema_version": 2,
        "feature_key": pin,
        "metadata": {
            **metadata,
            "issue": stamp,
            "cutoff": stamp,
            "portfolio": pin,
            "schema_version": 1,
        },
        "result": {
            "slot": stamp,
            "cutoff": stamp,
            "acquisition": "verified",
            "status": "completed",
            "health": metadata["health"],
            "run_id": "fixture",
            "keys": len(rows),
        },
        "forecasts": rows,
        "activity": activity,
        "public": envelope(
            {
                "issue": {
                    **metadata,
                    "issue_time": stamp,
                    "cutoff": stamp,
                    "portfolio_version": pin,
                },
                "mode": "live",
                "generated_at": stamp,
                "forecasts": project_forecasts(rows, 2),
                "current": [],
                "activity": activity,
            }
        ),
    }
    handoff["publication_id"] = digest(handoff)
    return {
        key(slot, "handoff.json"): canonical(handoff),
        key(slot, "public.json"): canonical(handoff["public"]),
        key(slot, "complete.json"): canonical(publication_result(handoff)),
    }


@pytest.mark.parametrize("trigger", ["daily", "drift"])
def test_invalid_cohort_cannot_invoke_adapter_or_publish_decision(sparse_cohort, trigger):
    plan, samples = sparse_cohort
    content = {
        "plan": plan,
        "samples": [*samples, *(dict(row, origin=offset_time(row["origin"])) for row in samples)],
    }
    slot = timestamp(plan["cutoff"])
    objects = drift_objects(slot)
    objects["plan.json"] = canonical(
        {"schema_version": 1, "content": content, "sha256": digest(content)}
    )
    store = Mock(spec=["get", "put"])
    store.get.side_effect = objects.get
    adapter = Mock(spec=["fit", "predict", "register", "promote", "publish"])
    with pytest.raises(ValueError, match="duplicate operational sample"):
        run(store, slot, slot, trigger, "plan.json", adapter)
    assert adapter.mock_calls == []
    store.put.assert_not_called()


@pytest.mark.parametrize(
    ("defect", "reason"),
    [
        ("stale", "drift_issue_stale"),
        ("missing_marker", "drift_publication_unverified"),
        ("changed_public", "drift_publication_unverified"),
        ("different_issue", "drift_publication_unverified"),
        ("degraded", "drift_forecast_ineligible"),
    ],
)
def test_ineligible_drift_does_not_reach_training(defect, reason):
    slot = START
    as_of = slot + timedelta(hours=3) if defect == "stale" else slot
    objects = drift_objects(slot, degraded=defect == "degraded")
    if defect == "missing_marker":
        del objects[key(slot, "complete.json")]
    elif defect == "changed_public":
        objects[key(slot, "public.json")] += b" "
    elif defect == "different_issue":
        identity = key(slot, "handoff.json")
        handoff = json.loads(objects[identity])
        handoff["activity"][0]["issue"] = time_key(slot - timedelta(hours=1))
        del handoff["publication_id"]
        handoff["publication_id"] = digest(handoff)
        objects[identity] = canonical(handoff)
    store = Mock(spec=["get", "put"])
    store.get.side_effect = objects.get
    adapter = Mock(spec=["fit", "predict"])
    result = run(store, slot, as_of, "drift", "plan.json", adapter)
    assert result["status"] == "skipped" and result["reasons"] == [reason]
    assert adapter.mock_calls == []
    assert all(call.args != ("plan.json",) for call in store.get.call_args_list)
    store.put.assert_called_once_with(key(slot, "drift.json"), canonical(result))


def test_verified_current_issue_retains_drift_eligibility_and_request_identity():
    plan, samples = inputs()
    slot = timestamp(plan["cutoff"])
    objects = drift_objects(slot)
    content = {"plan": plan, "samples": samples}
    objects["plan.json"] = canonical(
        {"schema_version": 1, "content": content, "sha256": digest(content)}
    )
    store = Mock(spec=["get", "put"])
    store.get.side_effect = objects.get
    result = run(store, slot, slot, "drift", "plan.json")
    assert result["status"] == "skipped"
    assert result["reasons"] == ["operational_candidate_adapter_unapproved"]
    assert result["request_id"] == "request-1" and result["reference"] == "fixture"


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
            assert all(origin.endswith("Z") for origin, _, _ in features)
            return "verified-fixture", dict.fromkeys(features, 20.0), dict.fromkeys(features, 19.0)

    plan, samples = inputs(family)
    assert cohort(plan, samples).status == "eligible"
    assert decision(plan, samples)["reasons"] == ["operational_candidate_adapter_unapproved"]
    result = decision(plan, samples, Adapter())
    assert result["status"] == "candidate_evaluated"
    assert result["evaluation"]["decisions"]["temperature_2m"]["status"] == "eligible_for_review"
    assert result["promotion"] == "pending_explicit_review"
    aliased = [
        dict(row, origin=offset_time(row["origin"]), valid_time=offset_time(row["valid_time"]))
        for row in reversed(samples)
    ]
    assert decision(plan, aliased, Adapter()) == result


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
