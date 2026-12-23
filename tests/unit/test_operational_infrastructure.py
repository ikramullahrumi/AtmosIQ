import json
import subprocess
import sys
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from shutil import copytree
from traceback import format_exception
from types import SimpleNamespace

import pandas as pd
import pytest

from atmosiq import feature_store as store
from atmosiq import operations, registry
from atmosiq.features import Record
from atmosiq.forecast import (
    COMPLETE_STATUSES,
    ISSUE_KEYS,
    Forecast,
    Issue,
    Routing,
    forecast,
    time_key,
)
from atmosiq.ingestion.archive import checksum
from atmosiq.ingestion.operational import LIVE_AQI, LIVE_WEATHER
from atmosiq.ingestion.storage import write_snapshot
from atmosiq.ledger import AgentState, Ledger
from atmosiq.model_selection import PINS, document_hash
from atmosiq.targets import HORIZONS, OUTPUTS
from atmosiq.time import HOUR

ORIGIN = datetime(2026, 12, 13, 6, tzinfo=UTC)


def issue_at(origin=ORIGIN):
    return Issue("lahore", origin, origin + timedelta(minutes=3), registry.routing().version)


def record(issue, field, value, valid, *, source=LIVE_WEATHER, offset=2, published=None):
    stamp = issue.issue + timedelta(minutes=offset)
    return Record(
        field,
        value,
        valid,
        source.name,
        source.record_type,
        acquired_at=stamp,
        available_at=stamp,
        evidence="acquisition",
        evidence_ref="capture-001",
        published_issue_at=published or stamp,
    )


def forecast_fixture(issue):
    values = {
        "temperature_2m": 22.0,
        "relative_humidity_2m": 54.0,
        "wind_direction_10m": 135.0,
        "wind_speed_10m": 8.0,
        "precipitation": 1.25,
        "uv_index": 3.0,
        "precipitation_probability": 10.0,
    }
    records = [
        record(issue, field, value, issue.issue + horizon * HOUR)
        for horizon in HORIZONS
        for field, value in values.items()
    ]
    records += [
        record(issue, "us_aqi", 78.0, issue.issue + horizon * HOUR, source=LIVE_AQI)
        for horizon in HORIZONS
    ]
    return records


def test_operational_forecast_has_192_unique_causal_keys():
    issue = issue_at()
    route = registry.routing()
    records = forecast_fixture(issue)
    existing = next(item for item in records if item.field == "temperature_2m")
    future_capture = replace(
        existing,
        value=80.0,
        acquired_at=issue.cutoff + HOUR,
        available_at=issue.cutoff + HOUR,
    )
    results = forecast(issue, route, records + [future_capture], {}, provider_fallback=OUTPUTS)
    assert {(item.output, item.horizon) for item in results} == ISSUE_KEYS
    assert len(results) == 192 and all(item.status == "fallback" for item in results)
    assert all(item.fallback_reason for item in results)
    assert results == forecast(issue, route, list(reversed(records)), {}, provider_fallback=OUTPUTS)
    indexed = {(item.output, item.horizon): item for item in results}
    assert indexed["temperature_2m", 1].value == 22.0
    assert indexed["rain_probability", 1].value == 0.1
    temperature = indexed["temperature_2m", 1].row(issue)
    assert temperature["valid_time"] == time_key(issue.issue + HOUR)
    assert temperature["acquisition_cutoff"] == time_key(issue.cutoff)
    assert temperature["model"] == LIVE_WEATHER.name
    assert temperature["model_version"] == LIVE_WEATHER.model
    assert temperature["provenance"][0].startswith(f"{LIVE_WEATHER.name}:")
    assert temperature["reason"] == "provider_forecast"
    assert temperature["fallback_reason"] == "persistence_input_missing"
    assert "capture-001" not in json.dumps(indexed["temperature_2m", 1].row(issue))
    assert all(item.status == "unavailable" for item in forecast(issue, route, records, {}))


def test_missing_stale_calm_and_approved_persistence():
    issue = issue_at()
    valid = issue.issue + HOUR
    wind = record(issue, "wind_speed_10m", 0.0, valid)
    bearing = record(issue, "wind_direction_10m", 89.0, valid)
    stale = record(issue, "uv_index", 4.0, valid, offset=-50, published=issue.issue - HOUR)
    missing = record(issue, "temperature_2m", 10.0, valid - 24 * HOUR, offset=-40)
    results = forecast(
        issue,
        registry.routing(),
        [wind, bearing, stale, missing],
        {},
        provider_fallback=("wind_direction_10m", "uv_index"),
    )
    indexed = {(item.output, item.horizon): item for item in results}
    assert indexed["temperature_2m", 1].value == 10.0
    assert indexed["temperature_2m", 1].status == "ok"
    assert indexed["temperature_2m", 2].status == "unavailable"
    assert indexed["wind_direction_10m", 1].status == "undefined"
    assert indexed["wind_direction_10m", 1].reason == "calm"
    assert indexed["wind_direction_10m", 1].model == LIVE_WEATHER.name
    assert indexed["wind_direction_10m", 1].fallback_reason == "persistence_input_missing"
    assert indexed["uv_index", 1].status == "stale"


def test_routing_rejects_wrong_version_and_uses_exact_predictor():
    issue = issue_at()
    manifest = registry.routing()
    values = dict.fromkeys(HORIZONS, 45.0)

    def fn(output, inputs):
        return values, ("fixture:verified",)

    check = forecast(
        issue, manifest, [], {("random_forest", manifest.versions["random_forest"]): fn}
    )
    assert all(item.value == 45.0 for item in check if item.output == "us_aqi")
    wrong = replace(issue, portfolio_version="f" * 64)
    with pytest.raises(ValueError, match="version differs"):
        forecast(wrong, manifest, [], {})
    assert Routing.restore(manifest.snapshot()) == manifest


def test_ledger_recovers_an_interrupted_issue_and_preserves_healthy_pointer(tmp_path):
    path = tmp_path / "ledger.sqlite"
    initial, later = issue_at(), issue_at(ORIGIN + HOUR)
    route = registry.routing()
    first = [
        Forecast(output, horizon, 1.0, model, route.versions[model], "ok")
        for output, model in route.routes.items()
        for horizon in HORIZONS
    ]
    next_rows = forecast(later, route, forecast_fixture(later), {}, provider_fallback=OUTPUTS)
    ledger = Ledger(path)
    assert ledger.reserve(initial) == "pending"
    assert ledger.publish(initial, first) == ledger.publish(initial, first) == "completed"
    ledger.reserve(later)
    ledger.write(later, next_rows[:23])
    assert Ledger(path).read(later)[0]["state"] == "incomplete"
    assert Ledger(path).latest_healthy("lahore")[0]["issue"] == time_key(initial.issue)
    ledger.fail(later, "interrupted")
    assert Ledger(path).read(later)[0]["state"] == "failed"
    ledger = Ledger(path)
    assert ledger.publish(later, next_rows) == "completed"
    assert ledger.publish(later, next_rows) == "completed"
    assert ledger.read(later)[0]["health"] == "degraded"
    assert len(ledger.read(later)[1]) == 192
    assert ledger.latest_healthy("lahore")[0]["issue"] == time_key(initial.issue)
    assert len(ledger.read(initial)[1]) == 192
    with pytest.raises(ValueError, match="immutable"):
        ledger.write(initial, [replace(first[0], model_version="f" * 64)])
    with pytest.raises(ValueError, match="cutoff"):
        ledger.reserve(replace(later, cutoff=later.cutoff + timedelta(seconds=1)))


def test_shared_state_resume_from_fresh_process(tmp_path):
    path = tmp_path / "ledger.sqlite"
    state = AgentState("lahore-run", issue_at(), feature_refs=("features:v1",))
    assert Ledger(path).save_state(state) == state
    successor = replace(state, status="incomplete", checkpoints=("forecast:reserved",))
    stored = Ledger(path).save_state(successor)
    assert stored.revision == 1
    code = (
        "import json, sys; from pathlib import Path; from atmosiq.ledger import Ledger; "
        "print(json.dumps(Ledger(Path(sys.argv[1])).load_state('lahore-run').snapshot()))"
    )
    output = subprocess.check_output([sys.executable, "-c", code, str(path)])
    assert AgentState.restore(json.loads(output)) == stored
    with pytest.raises(ValueError, match="revision"):
        Ledger(path).save_state(successor)
    with pytest.raises(ValueError, match="opaque"):
        replace(state, report_refs=("https://example.test?key=secret",))


class Table:
    def __init__(self, group):
        self.group = group
        self.rows = {}
        self.upserts = 0

    def insert(self, frame, **kwargs):
        assert kwargs["operation"] == "upsert"
        self.upserts += 1
        for row in frame.to_dict(orient="records"):
            self.rows[tuple(row[key] for key in self.group.primary_key)] = row

    def read(self, **kwargs):
        # Return every stored revision to exercise the independent cutoff filter.
        return pd.DataFrame(self.rows.values(), columns=self.group.columns)


class FeatureStore:
    def __init__(self, tables=None):
        self.tables = {} if tables is None else tables

    def get_or_create_feature_group(self, name, version, primary_key, event_time, online_enabled):
        group = next(
            item
            for item in (store.CAPTURES, store.LEDGER_ROWS, store.LEDGER_ISSUES)
            if item.name == name
        )
        assert version == group.version and tuple(primary_key) == group.primary_key
        assert event_time == group.event_time and not online_enabled
        return self.tables.setdefault(name, Table(group))

    def get_feature_group(self, *, name, version):
        assert version == self.tables[name].group.version
        return self.tables[name]


def capture_row(issue, captured_at):
    return {
        "location_id": "lahore",
        "source": "gfs_live",
        "field": "temperature_2m",
        "valid_time": ORIGIN + HOUR,
        "acquired_at": captured_at,
        "available_at": captured_at,
        "provider_run": None,
        "issued_at": captured_at,
        "evidence": "acquisition",
        "model": LIVE_WEATHER.model,
        "record_type": LIVE_WEATHER.record_type,
        "unit": LIVE_WEATHER.fields["temperature_2m"][0],
        "grid_latitude": 31.52,
        "grid_longitude": 74.35,
        "value": 23.0,
        "issue_hour": issue.issue,
        "capture_id": "fixture-readback",
    }


def test_feature_schema_point_in_time_and_fresh_readback():
    backend = FeatureStore()
    issue = issue_at()
    before = capture_row(issue, issue.issue + timedelta(minutes=1))
    after = capture_row(issue, issue.issue + timedelta(minutes=4))
    evidence = store.publish_sample(
        backend,
        store.CAPTURES,
        [before, after],
        store.make_frame,
        fresh_store=lambda: FeatureStore(backend.tables),
    )
    assert evidence["sample_keys"] == 2
    assert backend.tables[store.CAPTURES.name].upserts == evidence["verified_upserts"] == 1
    point = store.read_at_cutoff(
        backend, store.CAPTURES, start=ORIGIN, end=ORIGIN + 2 * HOUR, cutoff=issue.cutoff
    )
    assert len(point) == 1 and point[0]["acquired_at"] == before["acquired_at"]
    assert store.capture_inputs(point)[0].eligibility(issue.cutoff, "verified") == "verified"
    with pytest.raises(ValueError, match="times"):
        store.checked_rows(store.CAPTURES, [{**before, "valid_time": ORIGIN - HOUR}])


def sdk_failure(module, function):
    namespace = {"__name__": module}
    exec(f"def {function}(*args, **kwargs):\n    raise OSError('private SDK text')", namespace)
    return namespace[function]


@pytest.mark.parametrize(
    ("operation", "stage", "cause"),
    [
        ("lookup", "feature_group_lookup", "OSError"),
        ("creation", "feature_group_creation", "OSError"),
        ("sdk_schema", "schema_validation", "OSError"),
        ("frame", "schema_validation", "OSError"),
        ("upsert", "upsert_execution", "OSError"),
        ("reconnect", "fresh_connection", "OSError"),
        ("relookup", "feature_group_lookup", "LookupError"),
        ("read", "readback_query", "OSError"),
        ("normalize", "response_normalization", "KeyError"),
    ],
)
def test_hosted_sample_failure_stages(monkeypatch, operation, stage, cause):
    issue = issue_at()
    row = capture_row(issue, issue.cutoff)
    backend = FeatureStore()
    table = Table(store.CAPTURES)
    backend.tables[store.CAPTURES.name] = table
    fail = sdk_failure("fixture", "fail")
    frame = store.make_frame

    def fresh():
        return backend

    if operation == "lookup":
        monkeypatch.setattr(backend, "get_or_create_feature_group", fail)
    elif operation == "creation":
        monkeypatch.setattr(
            table,
            "insert",
            sdk_failure("hsfs.core.feature_group_engine", "_save_feature_group_metadata"),
        )
    elif operation == "sdk_schema":
        monkeypatch.setattr(table, "insert", sdk_failure("hsfs.fixture", "_validate_schema"))
    elif operation == "frame":
        frame = fail
    elif operation == "upsert":
        monkeypatch.setattr(table, "insert", fail)
    elif operation == "reconnect":
        fresh = fail
    elif operation == "relookup":
        monkeypatch.setattr(backend, "get_feature_group", lambda **_: None)
    elif operation == "read":
        monkeypatch.setattr(table, "read", fail)
    elif operation == "normalize":
        monkeypatch.setattr(table, "read", lambda **_: pd.DataFrame())
    with pytest.raises(store.StoreFailure) as error:
        store.publish_sample(backend, store.CAPTURES, [row], frame, fresh_store=fresh)
    diagnostic = str(error.value)
    assert error.value.stage == stage
    assert f"exception={cause}" in diagnostic
    assert "group=lahore_operational_captures version=1" in diagnostic
    assert "private SDK text" not in "".join(format_exception(error.value))
    expected_writes = int(operation in {"reconnect", "relookup", "read", "normalize"})
    assert table.upserts == expected_writes


@pytest.mark.parametrize(
    ("change", "stage"),
    [
        ("missing", "durable_readback"),
        ("duplicate", "canonical_validation"),
        ("provenance", "canonical_validation"),
        ("timestamp", "canonical_validation"),
    ],
)
def test_durable_readback_rejects_changed_records(monkeypatch, change, stage):
    issue = issue_at()
    row = capture_row(issue, issue.cutoff)
    backend = FeatureStore()
    table = Table(store.CAPTURES)
    backend.tables[store.CAPTURES.name] = table

    def read(**kwargs):
        batch = list(table.rows.values())
        match change:
            case "missing":
                batch = []
            case "duplicate":
                batch *= 2
            case "provenance":
                batch[0] = {**batch[0], "capture_id": "different-source-record"}
            case "timestamp":
                batch[0] = {**batch[0], "available_at": issue.cutoff + timedelta(microseconds=1)}
        return pd.DataFrame(batch, columns=store.CAPTURES.columns)

    monkeypatch.setattr(table, "read", read)
    with pytest.raises(ValueError) as error:
        store.publish_sample(backend, store.CAPTURES, [row], store.make_frame)
    assert error.value.stage == stage
    assert "exception=ValueError" in str(error.value)


def test_hosted_ledger_fixture_publishes_marker_after_rows(tmp_path):
    ledger = Ledger(tmp_path / "ledger.sqlite")
    issue = issue_at()
    rows = forecast(
        issue, registry.routing(), forecast_fixture(issue), {}, provider_fallback=OUTPUTS
    )
    assert all(item.status in COMPLETE_STATUSES for item in rows)
    ledger.publish(issue, rows)
    backend = FeatureStore()
    meta, saved = ledger.read(issue)
    for group, batch in store.ledger_sample(meta, saved):
        store.publish_sample(
            backend,
            group,
            batch,
            store.make_frame,
            fresh_store=lambda: FeatureStore(backend.tables),
        )
    assert tuple(backend.tables) == (store.LEDGER_ROWS.name, store.LEDGER_ISSUES.name)
    assert len(backend.tables[store.LEDGER_ROWS.name].rows) == 192
    assert len(backend.tables[store.LEDGER_ISSUES.name].rows) == 1
    marker = next(iter(backend.tables[store.LEDGER_ISSUES.name].rows.values()))
    assert (marker["state"], marker["health"]) == ("completed", "degraded")
    with pytest.raises(ValueError, match="complete"):
        store.ledger_sample(meta, saved[:-1])


def registry_fixture(tmp_path):
    generations = {}
    paths = {}
    for family, generation in PINS.items():
        path = tmp_path / family
        path.mkdir()
        files = {}
        for name in registry.model_files(family):
            (path / name).write_bytes(f"{family}:{name}".encode())
            files[name] = checksum(path / name)
        record = {
            "schema_version": 1,
            "family": family,
            "generation": generation,
            "validation_comparison": registry.COMPARISON_ID,
            "retrospective_reference": registry.FINAL_EVALUATION,
            "routing": registry.routing().snapshot(),
            "files": files,
        }
        write_snapshot(path / "package.json", {"id": document_hash(record), **record})
        generations[family] = {"id": generation, "family": family, "files": files}
        paths[family] = path
    return {"generations": generations}, paths


def test_registry_roundtrip_idempotency_and_integrity(tmp_path, monkeypatch):
    metadata, paths = registry_fixture(tmp_path)
    monkeypatch.setattr(registry, "frozen_comparison", lambda _: metadata)
    registry_models = {}

    def connect():
        def create(name, *, version, description):
            def save(path):
                def download(local_path):
                    return str(copytree(path, Path(local_path) / name))

                registry_models[name] = SimpleNamespace(version=version, download=download)

            return SimpleNamespace(save=save)

        return SimpleNamespace(
            get_model=lambda name, version: registry_models.get(name),
            python=SimpleNamespace(create_model=create),
        )

    def probe(family, path, comparison):
        return [checksum(path / name) for name in registry.model_files(family)]

    first = registry.register_candidates(connect, paths, tmp_path, probe)
    second = registry.register_candidates(connect, paths, tmp_path, probe)
    assert len(registry_models) == 4 and all(item["prediction_parity"] for item in first.values())
    assert all(item["reused"] and item["version"] == 1 for item in second.values())
    (paths["lstm"] / "weights.pt").write_bytes(b"altered")
    with pytest.raises(ValueError, match="checksum"):
        registry.verify_package(paths["lstm"], metadata["generations"]["lstm"])


def test_promotion_requires_validation_and_explicit_rollback(tmp_path, monkeypatch):
    metadata, _ = registry_fixture(tmp_path)
    monkeypatch.setattr(registry, "frozen_comparison", lambda _: metadata)
    candidate = registry.routing()
    baseline = Routing(dict.fromkeys(OUTPUTS, "persistence"), {"persistence": PINS["baselines"]})
    positive = {
        "aggregate_primary": 1,
        "plus24_primary": 1,
        "wet_rmse": 1,
        "plus24_wet_rmse": 1,
        "paired_calibration_error": 0.1,
        "eligible": 50,
        "scored": 50,
        "coverage_shortfall_horizons": [],
        "physical_violations": 0,
    }
    prior = {**positive, "aggregate_primary": 2, "plus24_primary": 2, "wet_rmse": 2}
    decisions = {
        output: {"candidates": {model: positive, "persistence": prior}}
        for output, model in OUTPUTS_TO_MODELS.items()
    }
    write_snapshot(tmp_path / "comparison.json", {"decisions": decisions})
    control = registry.RoutingControl(tmp_path / "routes.sqlite", baseline)
    with pytest.raises(PermissionError):
        control.promote(candidate, tmp_path)
    assert control.active() == baseline
    accepted = control.promote(
        candidate, tmp_path, authorization=candidate.version, operationally_verified=True
    )
    assert accepted["temperature_2m"] == "retain" and accepted["us_aqi"] == "eligible"
    assert control.active() == candidate
    with pytest.raises(PermissionError):
        control.rollback(baseline.version)
    assert control.rollback(baseline.version, authorization=baseline.version) == baseline
    decisions["uv_index"]["candidates"]["lstm"] = {**positive, "plus24_primary": 9}
    write_snapshot(tmp_path / "comparison.json", {"decisions": decisions})
    with pytest.raises(ValueError, match="retain incumbent"):
        control.promote(
            candidate, tmp_path, authorization=candidate.version, operationally_verified=True
        )
    assert control.active() == baseline


OUTPUTS_TO_MODELS = registry.routing().routes


def test_hosted_owner_gate_and_secret_safe_failure(monkeypatch, capsys):
    monkeypatch.setenv("HOPSWORKS_API_KEY", "fixture-do-not-echo")
    monkeypatch.setenv("HOPSWORKS_PROJECT", "fixture-project")

    def fail(**kwargs):
        assert kwargs["hostname_verification"] is True
        raise Exception(kwargs["api_key_value"])

    monkeypatch.setitem(sys.modules, "hopsworks", SimpleNamespace(login=fail))
    with pytest.raises(RuntimeError, match="stage=authentication exception=Exception") as error:
        store.hosted_project()
    assert "fixture-do-not-echo" not in "".join(format_exception(error.value))
    assert error.value.__cause__ is None
    assert isinstance(error.value.__context__, Exception)
    assert operations.main(["feature-smoke", "--capture", "missing"]) == 1
    assert "confirmed project" in capsys.readouterr().err


def test_completed_cli_workflow_replays_from_ledger_without_capture_access(tmp_path, monkeypatch):
    issue = issue_at()
    manifest = registry.routing()
    path = tmp_path / "ledger.sqlite"
    capture_path = tmp_path / "unavailable-capture-directory"
    monkeypatch.setattr(operations, "local_captures", lambda _: forecast_fixture(issue))
    command = [
        "forecast",
        "--issue",
        time_key(issue.issue),
        "--cutoff",
        time_key(issue.cutoff),
        "--portfolio-version",
        manifest.version,
        "--ledger",
        str(path),
        "--captures",
        str(capture_path),
        "--run-id",
        "cli-fixture",
    ]
    approved = [arg for field in OUTPUTS for arg in ("--provider-fallback", field)]
    assert operations.main(command + approved) == 0
    ledger = Ledger(path)
    assert ledger.load_state("cli-fixture").status == "completed"
    assert len(ledger.read(issue)[1]) == 192
    recovered = subprocess.check_output([sys.executable, "-m", "atmosiq.operations", *command])
    result = json.loads(recovered)
    assert result["resumed"] is True
    assert result["issue_health"] == "degraded"
    assert ledger.latest_healthy("lahore") is None
    assert len(Ledger(path).read(issue)[1]) == 192
