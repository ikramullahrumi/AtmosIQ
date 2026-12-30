from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from atmosiq import capture_pilot as pilot
from atmosiq import prospective
from atmosiq.feature_store import StoreFailure
from atmosiq.time import utc_key

START = datetime(2026, 12, 30, tzinfo=UTC)
SHA = "b" * 40


@pytest.fixture
def config():
    return {
        "ATMOSIQ_CAPTURE_PILOT_ENABLED": "true",
        "ATMOSIQ_CAPTURE_PILOT_BEGIN": utc_key(START),
        "ATMOSIQ_CAPTURE_PILOT_END": utc_key(START + timedelta(days=7)),
        "ATMOSIQ_CAPTURE_PILOT_RELEASE": "a" * 40,
        "GITHUB_ACTIONS": "true",
        "GITHUB_EVENT_NAME": "schedule",
        "GITHUB_REF": "refs/heads/main",
        "GITHUB_REPOSITORY": pilot.REPOSITORY,
        "GITHUB_RUN_ID": "9",
        "GITHUB_RUN_ATTEMPT": "1",
        "GITHUB_SHA": SHA,
        "GITHUB_WORKFLOW_REF": (
            f"{pilot.REPOSITORY}/.github/workflows/{pilot.WORKFLOW}@refs/heads/main"
        ),
        "CAPTURE_PILOT_CRON": pilot.CRON,
    }


def current(slot=START):
    return {
        "id": 9,
        "event": "schedule",
        "head_branch": "main",
        "head_sha": SHA,
        "run_attempt": 1,
        "workflow_id": 7,
        "created_at": utc_key(slot + timedelta(minutes=11)),
    }


def previous(slot, *, id_=8, elapsed=103, conclusion="success"):
    record = current(slot)
    started = slot + timedelta(minutes=11)
    return {
        **record,
        "id": id_,
        "status": "completed",
        "conclusion": conclusion,
        "run_started_at": utc_key(started),
        "updated_at": utc_key(started + timedelta(seconds=elapsed)),
    }


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("ATMOSIQ_CAPTURE_PILOT_ENABLED", "false", "pilot_disabled"),
        ("ATMOSIQ_CAPTURE_PILOT_RELEASE", "main", "invalid_release"),
        ("ATMOSIQ_CAPTURE_PILOT_END", "2027-01-07T00:00:00Z", "invalid_pilot_window"),
        ("GITHUB_EVENT_NAME", "workflow_dispatch", "invalid_runner_context"),
        ("GITHUB_REF", "refs/heads/other", "invalid_runner_context"),
        ("GITHUB_RUN_ATTEMPT", "2", "invalid_runner_context"),
        ("CAPTURE_PILOT_CRON", "17 * * * *", "invalid_runner_context"),
    ],
)
def test_pilot_rejects_unapproved_context(config, field, value, reason):
    config[field] = value
    with pytest.raises(pilot.PilotStop, match=reason):
        pilot.admit(config, START + timedelta(minutes=15), current(), [])


def test_delayed_trigger_cannot_write_another_hour(config):
    with pytest.raises(pilot.PilotStop, match="capture_window_missed"):
        pilot.admit(config, START + timedelta(hours=1, minutes=15), current(), [])


def test_late_same_hour_trigger_can_use_remaining_window(config):
    run = {**current(), "created_at": "2026-12-30T00:36:10Z"}
    assert pilot.admit(config, START + timedelta(minutes=36, seconds=21), run, []) == START


@pytest.mark.parametrize(("created", "now"), [(10, 12), (36, 45), (45, 46), (36, 35)])
def test_admission_reserves_full_capture_window(config, created, now):
    run = {**current(), "created_at": utc_key(START + timedelta(minutes=created))}
    with pytest.raises(pilot.PilotStop, match="capture_window_missed"):
        pilot.admit(config, START + timedelta(minutes=now), run, [])


def test_phase_guard_still_expires_at_minute_55(config):
    pilot.check_slot(config, START, START + timedelta(minutes=54, seconds=59))
    with pytest.raises(pilot.PilotStop, match="capture_window_missed"):
        pilot.check_slot(config, START, START + timedelta(minutes=55))


def test_pilot_stops_at_exclusive_end(config):
    end = START + timedelta(days=7)
    with pytest.raises(pilot.PilotStop, match="outside_pilot_window"):
        pilot.admit(config, end + timedelta(minutes=12), current(end), [])


def test_48_hour_review_is_bound_to_the_current_pilot(config):
    slot = START + timedelta(hours=48)
    now = slot + timedelta(minutes=12)
    config["ATMOSIQ_CAPTURE_REVIEWED_START"] = utc_key(START - timedelta(days=7))
    with pytest.raises(pilot.PilotStop, match="review_due"):
        pilot.admit(config, now, current(slot), [])
    config["ATMOSIQ_CAPTURE_REVIEWED_START"] = utc_key(START)
    assert pilot.admit(config, now, current(slot), []) == slot


@pytest.mark.parametrize("outcome", ["failure", "timed_out", "cancelled", "startup_failure"])
def test_failed_previous_run_stops_later_acquisition(config, outcome):
    slot = START + timedelta(hours=1)
    failed = previous(START, conclusion=outcome)
    with pytest.raises(pilot.PilotStop, match="previous_run_failed"):
        pilot.admit(config, slot + timedelta(minutes=12), current(slot), [failed])


def test_prior_run_in_same_hour_is_not_repeated(config):
    with pytest.raises(pilot.PilotStop, match="duplicate_slot"):
        pilot.admit(config, START + timedelta(minutes=14), current(), [previous(START)])


def test_runner_budget_reserves_full_upcoming_timeout(config):
    slot = START + timedelta(hours=42)
    history = [previous(START + i * pilot.HOUR, id_=20 + i, elapsed=600) for i in range(42)]
    now = slot + timedelta(minutes=12)
    assert pilot.admit(config, now, current(slot), history[:-1]) == slot
    with pytest.raises(pilot.PilotStop, match="pilot_budget_exhausted"):
        pilot.admit(config, now, current(slot), history)


@pytest.mark.parametrize("original_outcome", ["success", "failure"])
def test_history_uses_original_attempt_instead_of_skipped_rerun(
    config, monkeypatch, original_outcome
):
    next_slot = START + pilot.HOUR
    active = current(next_slot)
    original = previous(START, conclusion=original_outcome)
    rerun = {**original, "run_attempt": 2, "conclusion": "skipped"}
    endpoint = f"repos/{pilot.REPOSITORY}/actions"
    calls = {
        f"{endpoint}/runs/9": active,
        f"{endpoint}/workflows/{pilot.WORKFLOW}/runs": {
            "total_count": 2,
            "workflow_runs": [active, rerun],
        },
        f"{endpoint}/runs/8/attempts/1": original,
    }
    monkeypatch.setenv("GITHUB_RUN_ID", "9")
    monkeypatch.setattr(pilot, "_gh", lambda path, *_: calls[path])
    recorded, history = pilot._history(START)
    assert recorded == active and history == [active, original]
    # One second less than the conservative reservation plus original time.
    monkeypatch.setattr(pilot, "TOTAL_SECONDS", pilot.RUN_SECONDS + 102)
    reason = "previous_run_failed" if original_outcome == "failure" else "pilot_budget_exhausted"
    with pytest.raises(pilot.PilotStop, match=reason):
        pilot.admit(config, next_slot + timedelta(minutes=12), recorded, history)
    calls[f"{endpoint}/runs/8/attempts/1"] = {**original, "workflow_id": 99}
    with pytest.raises(pilot.PilotStop, match="invalid_run_history"):
        pilot._history(START)


def test_pilot_store_refuses_oversize_capture_before_hosted_connection(monkeypatch, tmp_path):
    frame = tmp_path / "capture.json"
    frame.write_bytes(b"x" * (pilot.BUNDLE_LIMIT + 1))
    monkeypatch.setattr(prospective, "_receipt", lambda *_args, **_kw: {"sha256": "b" * 64})
    monkeypatch.setattr(prospective, "_connect", lambda: pytest.fail("hosted connection"))
    with pytest.raises(StoreFailure, match="stage=capture_integrity"):
        prospective._store(
            tmp_path,
            "Resources/atmosiq-pilot/slot/capture.json",
            START,
            {},
            limit=pilot.BUNDLE_LIMIT,
            check_write=lambda: None,
        )


def test_scheduled_capture_rechecks_expiry_before_access(config, monkeypatch, tmp_path):
    for name, value in config.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("HOPSWORKS_HOST", prospective.PILOT_HOST)
    monkeypatch.setenv("HOPSWORKS_PROJECT", prospective.PILOT_PROJECT)
    monkeypatch.setenv("CAPTURE_PILOT_EXECUTION_SHA", config["ATMOSIQ_CAPTURE_PILOT_RELEASE"])
    monkeypatch.setattr(prospective, "_connect", lambda: pytest.fail("hosted connection"))
    args = SimpleNamespace(
        phase="inspect",
        slot=START,
        first_slot=START,
        dataset=prospective.PILOT_DATASET,
        work=tmp_path,
        scheduled_pilot=True,
        expected_sha256=None,
    )
    with pytest.raises(StoreFailure, match="stage=capture_scope"):
        prospective.capture(args, clock=lambda: START + timedelta(hours=1))


def test_collection_workflow_has_no_manual_entry_or_groq_registry_secrets():
    workflow = Path(".github/workflows/capture-pilot.yml").read_text(encoding="utf-8")
    parsed = yaml.load(workflow, Loader=yaml.BaseLoader)
    assert parsed["on"] == {"schedule": [{"cron": pilot.CRON}]}
    assert parsed["concurrency"]["group"] == "atmosiq-hosted-lahore"
    capture = parsed["jobs"]["capture"]
    assert capture["environment"] == "atmosiq-capture-pilot"
    assert int(parsed["jobs"]["admit"]["timeout-minutes"]) + int(capture["timeout-minutes"]) == 10
    assert workflow.count("secrets.") == workflow.count("secrets.HOPSWORKS_CAPTURE_API_KEY") == 2
    assert workflow.count("--scheduled-pilot") == 3
