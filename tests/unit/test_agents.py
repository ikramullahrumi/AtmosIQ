import json
import subprocess
import sys
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import pytest

from atmosiq import agents, wording
from atmosiq.agents import Agents, captured, event_id
from atmosiq.alerts import AUDIENCES, RULES, assess
from atmosiq.features import Record
from atmosiq.forecast import Forecast, Issue, forecast, time_key
from atmosiq.ingestion.operational import LIVE_SOURCES
from atmosiq.ledger import Ledger
from atmosiq.monitoring import Monitor
from atmosiq.qualification_wording import qualify_openrouter_agents
from atmosiq.registry import routing
from atmosiq.targets import HORIZONS, OUTPUTS
from atmosiq.time import HOUR
from atmosiq.wording import Wording, groq_wording

ORIGIN = datetime(2026, 12, 13, 6, tzinfo=UTC)
SAFE_VALUES = {
    "us_aqi": 60.0,
    "temperature_2m": 22.0,
    "precipitation": 0.0,
    "rain_probability": 0.1,
    "relative_humidity_2m": 50.0,
    "uv_index": 1.0,
    "wind_speed_10m": 10.0,
    "wind_direction_10m": 210.0,
}


def issue_at(hour=ORIGIN):
    return Issue("lahore", hour, hour + timedelta(minutes=4), routing().version)


def forecast_rows(values=None):
    manifest = routing()
    values = {**SAFE_VALUES, **(values or {})}
    return tuple(
        Forecast(
            output,
            horizon,
            values[output],
            model,
            manifest.versions[model],
            "ok",
            ("fixture",),
        )
        for output, model in manifest.routes.items()
        for horizon in HORIZONS
    )


@pytest.mark.parametrize(
    ("cost", "function", "arguments", "valid"),
    [
        (0, wording.HEADLINE_TOOL, '{"choice": 1}', True),
        (0.01, wording.HEADLINE_TOOL, '{"choice": 1}', False),
        (0, "other_function", '{"choice": 1}', False),
        (0, wording.HEADLINE_TOOL, '{"choice": 9}', False),
    ],
)
def test_openrouter_agents_preserve_facts_and_require_free_reply(
    tmp_path, monkeypatch, cost, function, arguments, valid
):
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-only")
    monkeypatch.setenv("OPENROUTER_MODEL", wording.OPENROUTER_FREE_MODEL)
    request = Mock(
        return_value=(
            {
                "model": wording.OPENROUTER_FREE_MODEL.removesuffix(":free"),
                "usage": {"cost": cost},
                "choices": [{"message": {"tool_calls": [
                    {"type": "function", "function": {"name": function, "arguments": arguments}}
                ]}}],
            },
            200,
            {},
        )
    )
    monkeypatch.setattr(wording, "request_openrouter", request)
    issue = issue_at()
    forecasts = forecast_rows({"us_aqi": 151})
    client = wording.openrouter_wording(owner_confirmed=True, attempts=1)

    if not valid:
        with pytest.raises(ValueError, match="did not both qualify"):
            qualify_openrouter_agents(issue, forecasts, tmp_path, client)
        ledger = Ledger(tmp_path / "openrouter.sqlite")
        assert ledger.activities("alert")[0]["record"]["wording"] == "deterministic_fallback"
    else:
        receipt, calls = qualify_openrouter_agents(issue, forecasts, tmp_path, client)
        assert receipt["report_forecast_keys"] == 192
        assert receipt["deterministic_facts_verified"] is True
        assert receipt["zero_cost_verified"] is True
        assert [call["agent"] for call in calls] == ["alert", "report"]
        assert all(call["status"] == "ok" for call in calls)
    assert request.call_count == 2
    alert, report = (json.loads(call.args[0])["subject"] for call in request.call_args_list)
    assert alert["rule"] == "us_aqi"
    assert alert["severity"] == 2
    assert report["highlights"]
    assert all(
        call.kwargs == {"headline_count": len(json.loads(call.args[0])["headlines"])}
        for call in request.call_args_list
    )


def captures(issue, aqi=60.0):
    values = {**SAFE_VALUES, "us_aqi": aqi, "precipitation_probability": 10.0, "rain_event": 0.0}
    return [
        Record(
            field,
            values.get(field, 0.0),
            issue.issue + horizon * HOUR,
            source.name,
            source.record_type,
            acquired_at=issue.cutoff,
            available_at=issue.cutoff,
            evidence="acquisition",
            evidence_ref=f"{source.name}-fixture",
            published_issue_at=issue.cutoff,
        )
        for source in LIVE_SOURCES
        for field in source.fields
        for horizon in (0, *HORIZONS)
    ]


def run(ledger, issue=None, values=None, **kwargs):
    issue = issue or issue_at()
    return Agents(ledger, **kwargs).run(
        issue,
        ingested=True,
        predict=lambda: forecast_rows(values),
        as_of=issue.cutoff,
    )


def outcome(ledger, state, node):
    return ledger.activity_event(event_id("node", state.run_id, node))["record"]


def test_healthy_forecast_daily_report_and_same_issue_restart(tmp_path):
    issue = issue_at()
    ledger = Ledger(tmp_path / "ledger.sqlite")
    state = Agents(ledger).run(
        issue, ingested=True, predict=forecast_rows, as_of=issue.cutoff, daily=True
    )
    assert state.checkpoints == ("forecast", "alert", "drift", "report", "done")
    assert state.status == "completed"
    assert outcome(ledger, state, "forecast")["sources"] == {
        "persistence": 72,
        "trained_model": 120,
    }
    assert outcome(ledger, state, "drift")["status"] == "insufficient_evidence"
    assert ledger.latest_healthy("lahore")[0]["issue"] == time_key(issue.issue)
    (report,) = ledger.activities("report")
    assert report["record"]["trigger"] == "daily"
    assert report["record"]["forecast_ref"] == state.forecast_ref
    assert report["record"]["values"] == 192
    assert "Peak valid time" in report["record"]["text"]
    assert run(ledger) == state
    assert len(ledger.activities("report")) == 1


def test_provider_capture_degraded_and_alert_provenance(tmp_path):
    ledger = Ledger(tmp_path / "ledger.sqlite")
    initial = issue_at()
    run(ledger, initial)
    issue = issue_at(ORIGIN + HOUR)
    records = captures(issue, aqi=151.0)
    assert captured(issue, records) and not captured(issue, records[1:])
    rows = forecast(issue, routing(), records, {}, provider_fallback=OUTPUTS)
    state = Agents(ledger).run(issue, ingested=True, predict=lambda: rows, as_of=issue.cutoff)
    summary = outcome(ledger, state, "forecast")
    assert summary["health"] == "degraded" and summary["actual_keys"] == 192
    assert summary["sources"] == {"persistence": 3, "provider_fallback": 189}
    assert ledger.latest_healthy("lahore")[0]["issue"] == time_key(initial.issue)
    (record,) = ledger.activities("alert")
    alert = record["record"]
    assert alert["rule"] == "us_aqi" and alert["severity"] == 2
    assert set(alert["guidance"]) == set(AUDIENCES)
    assert alert["triggers"][0]["model"] == "cams_live"
    assert "provider_forecast" in alert["limitations"]
    (report,) = ledger.activities("report")
    assert report["record"]["trigger_ref"] == record["event_id"]
    assert report["record"]["health"] == "degraded"


def test_cli_runs_a_new_issue_after_verified_ingestion(tmp_path, monkeypatch):
    issue = issue_at()
    path = tmp_path / "ledger.sqlite"
    monkeypatch.setattr(agents, "load_inputs", lambda args, requested: captures(requested))
    command = [
        "--issue",
        time_key(issue.issue),
        "--cutoff",
        time_key(issue.cutoff),
        "--as-of",
        time_key(issue.cutoff),
        "--portfolio-version",
        issue.portfolio_version,
        "--ledger",
        str(path),
        "--captures",
        str(tmp_path),
        "--daily",
    ]
    for output in OUTPUTS:
        command.extend(["--provider-fallback", output])
    assert agents.main(command) == 0
    ledger = Ledger(path)
    assert ledger.read(issue)[0]["health"] == "degraded"
    assert len(ledger.activities("report")) == 1


@pytest.mark.parametrize("rule", RULES)
def test_threshold_boundaries(rule):
    issue = issue_at()
    crossing = rule.levels[0]
    below = crossing + 0.01 if rule.lower else crossing - 0.01
    assert (
        assess([row.row(issue) for row in forecast_rows({rule.output: crossing})], rule)["status"]
        == "triggered"
    )
    assert (
        assess([row.row(issue) for row in forecast_rows({rule.output: below})], rule)["status"]
        == "clear"
    )


def test_episode_escalation_resolution_and_insufficient_evidence(tmp_path):
    ledger = Ledger(tmp_path / "ledger.sqlite")
    for offset, value in enumerate((101.0, 101.0, 151.0, None, 60.0)):
        issue = issue_at(ORIGIN + offset * HOUR)
        graph = Agents(ledger)
        rows = forecast_rows({"us_aqi": value or 60.0})
        if value is None:
            rows = tuple(
                replace(row, status="unavailable", value=None, reason="missing")
                if row.output == "us_aqi"
                else row
                for row in rows
            )
        state = graph.run(issue, ingested=True, predict=lambda: rows, as_of=issue.cutoff)
        if value is None:
            assert state.status == "incomplete"
            assessments = outcome(ledger, state, "alert")["assessments"]
            assert assessments[0]["status"] == "insufficient_evidence"
    alerts = [event["record"] for event in ledger.activities("alert")]
    assert [event["transition"] for event in alerts] == ["opened", "escalated", "resolved"]
    assert len({event["alert_id"] for event in alerts}) == 1
    assert len(ledger.activities("report")) == 3


def test_stale_issue_and_ingestion_retry(tmp_path):
    ledger = Ledger(tmp_path / "ledger.sqlite")
    issue = issue_at()
    graph = Agents(ledger)
    wait = graph.run(
        issue, ingested=False, predict=lambda: pytest.fail("Forecast ran"), as_of=issue.cutoff
    )
    assert wait.status == "failed" and wait.forecast_ref is None
    state = graph.run(
        issue,
        ingested=True,
        predict=lambda: forecast_rows({"us_aqi": 300}),
        as_of=issue.cutoff + 3 * HOUR,
        daily=True,
    )
    assert not state.alert_refs
    assert outcome(ledger, state, "forecast")["freshness"] == "stale"
    assert all(
        item["status"] == "insufficient_evidence"
        for item in outcome(ledger, state, "alert")["assessments"]
    )
    assert "stale" in ledger.activities("report")[0]["record"]["text"]


@pytest.mark.parametrize("failure", ["timeout", "malformed", "success"])
def test_llm_wording_is_bounded_and_grounded(tmp_path, failure):
    ledger = Ledger(tmp_path / "ledger.sqlite")

    def transport(model, prompt, timeout):
        assert model == "fixture-model" and timeout == 3
        assert set(prompt) == {"instruction", "subject", "headlines"}
        if failure == "timeout":
            raise TimeoutError("secret-provider-text")
        if failure == "malformed":
            return '{"choice": 1, "extra": "secret-provider-text"}'
        return '{"choice": 1}'

    wording = Wording("fixture-model", transport, timeout=3, attempts=2)
    run(ledger, values={"us_aqi": 151}, wording=wording)
    calls = ledger.activities("llm_call")
    assert len(calls) == (4 if failure == "timeout" else 2)
    assert "secret-provider-text" not in json.dumps(calls)
    expected = {"timeout": "timeout", "malformed": "invalid_response", "success": None}
    assert {call["record"]["failure"] for call in calls} == {expected[failure]}
    (report,) = ledger.activities("report")
    assert report["record"]["wording"] == (
        "llm_selected" if failure == "success" else "deterministic_fallback"
    )
    assert ledger.activities("alert")[0]["record"]["severity"] == 2
    with pytest.raises(PermissionError):
        groq_wording(owner_confirmed=False)


def sample(metric, kind, valid, value, *, source="operational", definition="schema-v1"):
    return {
        "metric": metric,
        "kind": kind,
        "source": source,
        "definition": definition,
        "unit": "C",
        "valid_time": time_key(valid),
        "acquired_at": time_key(valid),
        "value": value,
    }


def test_drift_breach_controls_and_idempotent_requests(tmp_path):
    ledger = Ledger(tmp_path / "ledger.sqlite")
    issue = issue_at()
    names = ("shifted", "stable", "unmatched")
    monitors = [
        Monitor(
            name,
            "data",
            name,
            "operational",
            "schema-v1",
            "C",
            f"training-{name}",
            (0.0,) * 24,
            0.35,
        )
        for name in names
    ]
    samples = [
        sample(
            name,
            "data",
            issue.issue - offset * HOUR,
            1.0 if name != "stable" else 0.0,
            source="other-provider" if name == "unmatched" else "operational",
        )
        for name in names
        for offset in range(24)
    ]
    state = run(ledger, issue, monitors=monitors, samples=samples)
    results = [ledger.activity_event(ref)["record"] for ref in state.drift_refs]
    assert [(item["status"], item["score"]) for item in results] == [
        ("breach", 1.0),
        ("within_threshold", 0.0),
        ("insufficient_evidence", None),
    ]
    run(ledger, issue_at(ORIGIN + HOUR), monitors=monitors, samples=samples)
    assert len(ledger.activities("drift")) == 3
    assert len(ledger.activities("notification")) == len(ledger.activities("retraining")) == 1


def test_performance_pairs_published_versions_horizons_and_targets(tmp_path):
    ledger = Ledger(tmp_path / "ledger.sqlite")
    issue = issue_at()
    model_version = routing().versions["persistence"]
    metric = "temperature_2m"
    monitor = Monitor(
        "temp-error",
        "performance",
        metric,
        "operational",
        "schema-v1",
        "C",
        "paired-validation",
        (1.0,) * 24,
        2.0,
        model_version=model_version,
        horizon=1,
    )
    samples = []
    for offset in range(24):
        older = issue_at(ORIGIN - (offset + 1) * HOUR)
        ledger.publish(older, forecast_rows())
        samples.append(sample(metric, "performance", older.issue + HOUR, 26.0))
        samples.append(sample(metric, "performance", older.issue + HOUR, 900.0, source="other"))
    samples.append(sample(metric, "performance", issue.issue + HOUR, 40.0))
    state = run(
        ledger,
        issue,
        monitors=[monitor, replace(monitor, name="wrong-model", model_version="wrong")],
        samples=samples,
    )
    result, unknown = [ledger.activity_event(ref)["record"] for ref in state.drift_refs]
    assert (result["sample_count"], result["score"], result["status"]) == (24, 3.0, "breach")
    assert unknown["status"] == "insufficient_evidence"


def test_fresh_process_resumes_after_publication(tmp_path, monkeypatch):
    issue = issue_at()
    path = tmp_path / "ledger.sqlite"
    ledger = Ledger(path)
    workflow = Agents(ledger)

    def interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(workflow, "report", interrupt)
    with pytest.raises(KeyboardInterrupt):
        workflow.run(issue, ingested=True, predict=forecast_rows, as_of=issue.cutoff, daily=True)
    run_id = event_id("agents", issue.key)
    assert ledger.load_state(run_id).checkpoints == ("forecast", "alert", "drift")
    recovered = subprocess.check_output(
        [
            sys.executable,
            "-m",
            "atmosiq.agents",
            "--issue",
            time_key(issue.issue),
            "--cutoff",
            time_key(issue.cutoff),
            "--as-of",
            time_key(issue.cutoff),
            "--portfolio-version",
            issue.portfolio_version,
            "--ledger",
            str(path),
            "--input-file",
            str(tmp_path / "unavailable.json"),
        ]
    )
    snapshot = json.loads(recovered)
    assert snapshot["status"] == "completed" and snapshot["checkpoints"][-2:] == ["report", "done"]
    assert len(ledger.activities("report")) == 1
    assert len(ledger.read(issue)[1]) == 192


def test_agent_failure_isolation_and_partial_forecast(tmp_path, monkeypatch):
    issue = issue_at()
    ledger = Ledger(tmp_path / "ledger.sqlite")
    workflow = Agents(ledger)

    def failure(*args):
        raise RuntimeError("fixture")

    monkeypatch.setattr(workflow, "alert", failure)
    state = workflow.run(
        issue, ingested=True, predict=lambda: forecast_rows()[:4], as_of=issue.cutoff, daily=True
    )
    assert state.status == "incomplete" and state.error_codes == ("alert_failed",)
    assert outcome(ledger, state, "drift")["status"] == "insufficient_evidence"
    assert ledger.activities("report")[0]["record"]["values"] == 4
    assert ledger.latest_healthy("lahore") is None
