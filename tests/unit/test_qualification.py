import json
from contextlib import nullcontext
from hmac import digest as hmac_digest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.error import HTTPError
from urllib.parse import quote

import pytest

from atmosiq import qualification as checks
from atmosiq import qualification_wording as wording
from atmosiq import wording as provider_wording
from atmosiq.feature_store import StoreFailure
from atmosiq.qualification_wording import evaluate


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("GITHUB_REF", "refs/heads/develop"),
        ("GITHUB_REPOSITORY", "another/AtmosIQ"),
        ("GITHUB_EVENT_NAME", "schedule"),
        ("GITHUB_RUN_ATTEMPT", "2"),
        ("HOPSWORKS_PROJECT", "different_project"),
    ],
)
def test_admission_refuses_other_operations(monkeypatch, variable, value):
    approved = {
        "GITHUB_ACTIONS": "true",
        "GITHUB_REPOSITORY": "ikramullahrumi/AtmosIQ",
        "GITHUB_REF": "refs/heads/main",
        "GITHUB_EVENT_NAME": "workflow_dispatch",
        "GITHUB_RUN_ATTEMPT": "1",
        "HOPSWORKS_HOST": checks.PILOT_HOST,
        "HOPSWORKS_PROJECT": checks.PILOT_PROJECT,
    }
    for key, setting in approved.items():
        monkeypatch.setenv(key, setting)
    checks.admit()
    monkeypatch.setenv(variable, value)
    with pytest.raises(PermissionError):
        checks.admit()


def test_exact_artifact_size_is_checked_before_download(monkeypatch):
    monkeypatch.setattr(checks, "_dataset_metadata", lambda *_: {"attributes": {"size": 999}})
    transfer = Mock()
    monkeypatch.setattr(checks, "_download", transfer)
    with pytest.raises(StoreFailure, match="stage=artifact_metadata"):
        checks.pinned_download(object(), "Resources/pinned", 10, "fixture")
    transfer.assert_not_called()


def test_digest_rejected_before_checkpoint_restore(monkeypatch, tmp_path):
    restore = Mock()
    monkeypatch.setattr(checks, "restore_ledger", restore)
    with pytest.raises(ValueError, match="identity mismatch"):
        checks.recover_checkpoint(b"x" * checks.CHECKPOINT_SIZE, tmp_path)
    restore.assert_not_called()


def test_registry_readback_does_not_create_an_absent_version(monkeypatch, tmp_path):
    from contextlib import nullcontext
    from sys import modules

    registry = Mock()
    registry.get_model.return_value = None
    monkeypatch.setitem(
        modules,
        "hopsworks",
        SimpleNamespace(
            get_current_project=lambda: SimpleNamespace(get_model_registry=lambda: registry)
        ),
    )
    monkeypatch.setattr(checks, "quiet_sdk_output", lambda **_: nullcontext())
    monkeypatch.setattr(checks, "_connect", lambda: (object(), object()))
    monkeypatch.setattr(checks, "registry_settings", lambda _: {})
    monkeypatch.setattr(checks, "probe_with_python", lambda *_, **__: {})
    with pytest.raises(StoreFailure, match="stage=registry_version_lookup"):
        checks.registry_action(
            tmp_path,
            tmp_path,
            tmp_path,
            {},
            {},
            Path("python"),
            register=False,
        )
    registry.get_model.assert_called_once_with(checks.NAME, version=1)
    registry.python.create_model.assert_not_called()


@pytest.mark.parametrize(
    ("attribute", "unexpected", "stage"),
    [
        ("project_name", "sentinel-private-project", "registry_model_identity"),
        ("description", "sentinel-private-description", "registry_description"),
        ("training_metrics", {"sentinel-private-metric": 1.0}, "registry_validation_metrics"),
        ("model_files_path", "sentinel-private-path", "registry_files_path"),
    ],
)
def test_registry_readback_distinguishes_metadata_rejections(attribute, unexpected, stage):
    settings = {"description": "Approved research description", "metrics": {"wind_rmse": 3.25}}
    model = SimpleNamespace(
        name=checks.NAME,
        version=1,
        project_name=checks.PILOT_PROJECT,
        description=settings["description"],
        training_metrics=settings["metrics"],
        model_files_path=f"/Projects/{checks.PILOT_PROJECT}/{checks.MODEL_PATH}",
    )
    checks.verify_registry_metadata(model, settings)
    setattr(model, attribute, unexpected)
    with pytest.raises(StoreFailure, match=f"stage={stage} exception=ValueError") as failure:
        checks.verify_registry_metadata(model, settings)
    assert "sentinel-private" not in str(failure.value)


def test_registry_metadata_accepts_sdk_decoded_metric_names_with_exact_scores():
    humps = pytest.importorskip("humps")
    metrics = {
        "wind_speed_10m_aggregate_primary": 3.242363958528604,
        "wind_speed_10m_plus24_primary": 3.4806767604238313,
    }
    settings = {"description": "Approved research description", "metrics": metrics}
    model = SimpleNamespace(
        name=checks.NAME,
        version=1,
        project_name=checks.PILOT_PROJECT,
        description=settings["description"],
        training_metrics=humps.decamelize(metrics),
        model_files_path=f"/Projects/{checks.PILOT_PROJECT}/{checks.MODEL_PATH}",
    )
    assert model.training_metrics != metrics
    verified = checks.sdk_registry_settings(settings)
    checks.verify_registry_metadata(model, verified)
    key = next(iter(model.training_metrics))
    model.training_metrics[key] += 0.01
    with pytest.raises(StoreFailure, match="stage=registry_validation_metrics"):
        checks.verify_registry_metadata(model, verified)


def test_artifact_checksum_mismatch_has_its_own_stage(monkeypatch):
    monkeypatch.setattr(checks, "_dataset_metadata", lambda *_: {"attributes": {"size": 4}})
    monkeypatch.setattr(checks, "_download", lambda *_: b"data")
    with pytest.raises(StoreFailure, match="stage=registry_artifact_checksum exception=ValueError"):
        checks.pinned_download(object(), "Models/pinned", 4, "0" * 64, stage="registry_artifact")


def test_wording_failure_leaves_hazard_intact_and_does_not_retry():
    fixture = {
        "proposed_protected_prompts": {
            "alert": {"headlines": ["Advisory"], "subject": {"severity_already_assessed": 3}},
            "report": {"headlines": ["Report"], "facts": ["Forecast fact"]},
        },
    }
    service = Mock(side_effect=TimeoutError("private transport detail"))
    [receipt] = evaluate(fixture, service)
    service.assert_called_once()
    assert receipt["status"] == "request_failed"
    assert receipt["headline"] == "Advisory"
    assert receipt["assessment"] == {"severity_already_assessed": 3}
    assert receipt["accepted_response"] is None
    assert "private transport detail" not in repr(receipt)


@pytest.mark.parametrize(
    ("content_type", "body", "expected"),
    [
        (
            "application/json; charset=utf-8",
            {"error": {"code": "model_permission_blocked_project", "message": "private detail"}},
            ("json", "model_permission_blocked_project"),
        ),
        (
            "application/json",
            {"error": {"code": "model_terms_required", "message": "private detail"}},
            ("json", "model_terms_required"),
        ),
        ("application/json", {"error": {"code": "private detail"}}, ("json", None)),
        ("text/html", {"error": {"code": "private detail"}}, ("html", None)),
    ],
)
def test_groq_http_error_exposes_only_allowlisted_diagnostics(content_type, body, expected):
    with HTTPError(
        wording.MODEL_METADATA_ENDPOINT,
        403,
        "private detail",
        {"Content-Type": content_type, "x-request-id": "req_01htzpsmfmew5b4rbmbjy2kv74"},
        BytesIO(json.dumps(body).encode()),
    ) as failure:
        result = wording.safe_api_error(failure)
    assert result == {
        "http_status": 403,
        "body_kind": expected[0],
        "service_code": expected[1],
        "request_id": "req_01htzpsmfmew5b4rbmbjy2kv74",
    }
    assert "private detail" not in repr(result)


def test_groq_access_uses_one_read_only_request_to_the_pinned_model(monkeypatch):
    response = BytesIO(json.dumps({"id": wording.MODEL, "extra": "unreported"}).encode())
    response.status = 200
    response.headers = {"x-request-id": "gsk_fixture_credential"}
    requests = Mock(return_value=response)
    monkeypatch.setattr(wording, "request_deadline", nullcontext)
    monkeypatch.setattr(wording, "build_opener", lambda _: SimpleNamespace(open=requests))
    assert wording.verify_groq_model_access("fixture-credential") == {
        "model": wording.MODEL,
        "status": "model_access_verified",
        "http_status": 200,
        "request_id": None,
    }
    requests.assert_called_once()
    (request,) = requests.call_args.args
    assert request.get_method() == "GET"
    assert request.full_url == wording.MODEL_METADATA_ENDPOINT + quote(wording.MODEL, safe="")
    assert request.data is None
    assert requests.call_args.kwargs["timeout"] == 5


@pytest.mark.parametrize(
    ("content", "status"),
    [("CONNECTION SUCCESSFUL", "completion_verified"), ("private reply", "unexpected_completion")],
)
def test_minimal_completion_posts_once_without_structured_options(monkeypatch, content, status):
    response = BytesIO(json.dumps({"choices": [{"message": {"content": content}}]}).encode())
    response.status = 200
    response.headers = {"x-request-id": "gsk_fixture_credential"}
    requests = Mock(return_value=response)
    monkeypatch.setattr(wording, "request_deadline", nullcontext)
    monkeypatch.setattr(wording, "build_opener", lambda _: SimpleNamespace(open=requests))
    result = wording.verify_groq_completion("fixture-credential")

    assert result["status"] == status
    assert result["http_status"] == 200
    assert result["request_id"] is None
    assert "private reply" not in repr(result)
    requests.assert_called_once()
    (request,) = requests.call_args.args
    assert request.get_method() == "POST"
    assert request.full_url == wording.ENDPOINT
    assert json.loads(request.data) == {
        "model": wording.MODEL,
        "messages": [{"role": "user", "content": "Reply with exactly CONNECTION SUCCESSFUL."}],
        "max_completion_tokens": 128,
    }


@pytest.mark.parametrize(
    ("model", "cost", "expected"),
    [
        (wording.OPENROUTER_FREE_MODEL, 0, "completion_verified"),
        (wording.OPENROUTER_FREE_MODEL.removesuffix(":free"), 0, "completion_verified"),
        (wording.OPENROUTER_FREE_MODEL, 0.01, "free_route_unverified"),
        (wording.OPENROUTER_FREE_MODEL, None, "free_route_unverified"),
        ("another-model", 0, "free_route_unverified"),
    ],
)
def test_openrouter_probe_requires_exact_free_route(monkeypatch, model, cost, expected):
    response = BytesIO(
        json.dumps(
            {
                "model": model,
                "choices": [{"message": {"content": "CONNECTION SUCCESSFUL"}}],
                "usage": {"cost": cost},
            }
        ).encode()
    )
    response.status, response.headers = 200, {}
    requests = Mock(return_value=response)
    monkeypatch.setattr(wording, "request_deadline", nullcontext)
    monkeypatch.setattr(provider_wording, "build_opener", lambda _: SimpleNamespace(open=requests))
    receipt = wording.verify_openrouter_completion("fixture-only")

    assert receipt["status"] == expected
    assert receipt["zero_cost_verified"] == (expected == "completion_verified")
    assert "fixture-only" not in repr(receipt)
    requests.assert_called_once()
    (request,) = requests.call_args.args
    assert request.full_url == "https://openrouter.ai/api/v1/chat/completions"
    assert request.get_method() == "POST"
    assert requests.call_args.kwargs == {"timeout": wording.TIMEOUT}
    payload = json.loads(request.data)
    assert payload["model"] == wording.OPENROUTER_FREE_MODEL and "models" not in payload
    assert payload["provider"] == {
        "allow_fallbacks": False,
        "max_price": {"prompt": 0, "completion": 0, "request": 0},
    }
    assert "tools" not in payload


def test_openrouter_headline_request_uses_supported_function_call(monkeypatch):
    response = BytesIO(b"{}")
    response.status, response.headers = 200, {}
    requests = Mock(return_value=response)
    monkeypatch.setattr(provider_wording, "build_opener", lambda _: SimpleNamespace(open=requests))

    provider_wording.request_openrouter("choose", "fixture-only", 5, headline_count=2)

    payload = json.loads(requests.call_args.args[0].data)
    (tool,) = payload["tools"]
    assert tool["function"]["parameters"]["properties"]["choice"]["enum"] == [0, 1]
    assert payload["tool_choice"] == {
        "type": "function",
        "function": {"name": provider_wording.HEADLINE_TOOL},
    }
    assert payload["reasoning"] == {"enabled": False}
    assert "response_format" not in payload


def test_protected_openrouter_probe_refuses_a_paid_model_before_network(monkeypatch, capsys):
    probe = Mock()
    monkeypatch.setattr("sys.argv", ["wording", "openrouter"])
    monkeypatch.setattr(wording, "admit", Mock())
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-only")
    monkeypatch.setenv("OPENROUTER_MODEL", wording.OPENROUTER_FREE_MODEL.removesuffix(":free"))
    monkeypatch.setattr(wording, "verify_openrouter_completion", probe)

    assert wording.main() == 1
    probe.assert_not_called()
    assert capsys.readouterr().out == "stage=wording_openrouter exception=ValueError\n"


@pytest.fixture
def protected_probe(monkeypatch):
    key = "fixture-credential"
    release = "a" * 40
    tag = hmac_digest(
        key.encode(), f"AtmosIQ/Groq/v1\nikramullahrumi/AtmosIQ\n{release}\n1234".encode(), "sha256"
    ).hex()
    monkeypatch.setattr("sys.argv", ["wording", "completion"])
    monkeypatch.setattr(wording, "admit", Mock())
    monkeypatch.setenv("GROQ_API_KEY", key)
    monkeypatch.setenv("GROQ_MODEL", wording.MODEL)
    monkeypatch.setenv("GITHUB_SHA", release)
    monkeypatch.setenv("GITHUB_RUN_ID", "1234")
    monkeypatch.setenv("GROQ_EQUIVALENCE_TAG", tag)
    return tag


@pytest.mark.parametrize(
    ("variable", "value", "expected"),
    [
        ("GROQ_API_KEY", "other-fixture-credential", "mismatch"),
        ("GITHUB_RUN_ID", "1235", "mismatch"),
        ("GITHUB_SHA", "b" * 40, "mismatch"),
        ("GROQ_EQUIVALENCE_TAG", "", None),
        ("GROQ_EQUIVALENCE_TAG", "invalid-fixture-tag", None),
    ],
)
def test_probe_requires_same_key_release_and_run(
    monkeypatch, capsys, protected_probe, variable, value, expected
):
    probe = Mock()
    monkeypatch.setattr(wording, "verify_groq_completion", probe)
    monkeypatch.setenv(variable, value)
    assert wording.main() == 1
    probe.assert_not_called()
    output = capsys.readouterr().out.strip()
    if expected is None:
        assert output == "stage=wording_completion exception=ValueError"
    else:
        assert json.loads(output) == {"credential_equivalence": expected}


def test_probe_stops_on_rejection_and_reports_only_safe_fields(
    monkeypatch, capsys, protected_probe
):
    failure = HTTPError(
        wording.ENDPOINT,
        403,
        "private HTTP detail",
        {
            "Content-Type": "text/html",
            "Server": "cloudflare",
            "CF-Ray": "86eb7bc135a4b6e0-SIN",
            "Via": "1.1 private.example",
            "Set-Cookie": "private cookie",
            "x-request-id": "private request id",
        },
        BytesIO(b"private error body"),
    )
    requests = Mock(side_effect=failure)
    monkeypatch.setattr(wording, "request_deadline", nullcontext)
    monkeypatch.setattr(wording, "build_opener", lambda _: SimpleNamespace(open=requests))
    monkeypatch.setattr(wording, "getproxies", lambda: {"https": "http://private.example"})
    monkeypatch.setattr(wording, "proxy_bypass", lambda _: False)

    assert wording.main() == 1
    requests.assert_called_once()
    output = capsys.readouterr().out
    assert "private" not in output and "fixture-credential" not in output
    assert protected_probe not in output
    verdict, receipt = map(json.loads, output.splitlines())
    assert verdict == {"credential_equivalence": "match"}
    assert (receipt["http_status"], receipt["body_kind"]) == (403, "html")
    assert receipt["request_id"] is None
    assert receipt["https_proxy_selected"] is True
    assert receipt["response_headers"] == {
        "server": "cloudflare",
        "cf_ray": "86eb7bc135a4b6e0-SIN",
        "via_present": True,
    }


@pytest.mark.parametrize("openrouter", [False, True])
def test_wording_logs_use_only_the_existing_activity_group_and_read_back(monkeypatch, openrouter):
    store, reader = Mock(), Mock()
    remote, saved = store.get_feature_group.return_value, reader.get_feature_group.return_value
    connect = Mock(side_effect=[store, reader])
    def insert(frame, **_):
        saved.read.return_value = frame

    remote.insert.side_effect = insert
    monkeypatch.setattr(wording, "hosted_feature_store", connect)
    monkeypatch.setattr(wording, "quiet_sdk_output", lambda **_: nullcontext())
    records = [
        {
            "phase": "alert",
            "prompt": {"subject": {"severity_already_assessed": 3}},
            "accepted_response": {"choice": 0},
            "latency_ms": 100,
            "status": "accepted",
        },
        {
            "phase": "report",
            "prompt": {"facts": ["Forecast fact"]},
            "accepted_response": {"choice": 0, "fact_order": [0]},
            "latency_ms": 120,
            "status": "accepted",
        },
    ]
    model = wording.OPENROUTER_FREE_MODEL if openrouter else wording.MODEL
    provider = "openrouter" if openrouter else "groq"
    if openrouter:
        records = [dict(record, model=model, zero_cost_verified=True) for record in records]
    receipt = wording.log_wording_calls(records, "123", openrouter=openrouter)

    assert receipt == {
        "group": wording.ACTIVITY.name,
        "version": 1,
        "sample_keys": 2,
        "verified_upserts": 1,
    }
    remote.insert.assert_called_once()
    saved.read.assert_called_once()
    store.get_or_create_feature_group.assert_not_called()
    store.create_feature_group.assert_not_called()
    for handle in (store, reader):
        handle.get_feature_group.assert_called_once_with(name=wording.ACTIVITY.name, version=1)
    frame = remote.insert.call_args.args[0]
    assert list(frame["event_id"]) == [
        f"{provider}-qualification:123:alert",
        f"{provider}-qualification:123:report",
    ]
    assert list(frame["kind"]) == ["llm_call", "llm_call"]
    assert [json.loads(payload) for payload in frame["payload"]] == [
        {"model": model, "capture_sha256": wording.CAPTURE_SHA256, **row}
        for row in records
    ]


def test_openrouter_log_requires_two_verified_free_calls(monkeypatch):
    connect = Mock()
    monkeypatch.setattr(wording, "hosted_feature_store", connect)
    records = [
        {"phase": phase, "model": wording.OPENROUTER_FREE_MODEL, "zero_cost_verified": False}
        for phase in ("alert", "report")
    ]

    with pytest.raises(ValueError, match="exact zero-cost"):
        wording.log_wording_calls(records, "123", openrouter=True)

    connect.assert_not_called()


def test_wording_logs_refuse_to_create_missing_group(monkeypatch):
    store = Mock()
    store.get_feature_group.return_value = None
    monkeypatch.setattr(wording, "hosted_feature_store", lambda **_: store)
    monkeypatch.setattr(wording, "quiet_sdk_output", lambda **_: nullcontext())

    with pytest.raises(StoreFailure, match="stage=feature_group_lookup"):
        wording.log_wording_calls([{"phase": "alert"}], "123")
    store.get_or_create_feature_group.assert_not_called()
    store.create_feature_group.assert_not_called()


def test_wording_fetch_still_reads_only_the_pinned_capture(monkeypatch, tmp_path):
    destination = tmp_path / "capture.json"
    store = object()
    download = Mock(return_value=b"verified capture bytes")
    monkeypatch.setattr("sys.argv", ["wording", "fetch", str(destination)])
    monkeypatch.setattr(wording, "admit", Mock())
    monkeypatch.setattr(wording, "_connect", lambda: (object(), store))
    monkeypatch.setattr(wording, "pinned_download", download)
    monkeypatch.setattr(wording, "quiet_sdk_output", lambda **_: nullcontext())
    assert wording.main() == 0
    download.assert_called_once_with(
        store,
        f"{wording.READBACK_DATASET}/20261223T03Z/capture.json",
        wording.CAPTURE_SIZE,
        wording.CAPTURE_SHA256,
    )
    assert destination.read_bytes() == b"verified capture bytes"


def test_wording_completion_records_sanitized_terms_error_and_uses_fallback(monkeypatch):
    body = {"error": {"code": "model_terms_required", "message": "private detail"}}
    failure = HTTPError(
        wording.ENDPOINT,
        403,
        "private detail",
        {"Content-Type": "application/json"},
        BytesIO(json.dumps(body).encode()),
    )
    requests = Mock(side_effect=failure)
    monkeypatch.setattr(wording, "request_deadline", nullcontext)
    monkeypatch.setattr(wording, "build_opener", lambda _: SimpleNamespace(open=requests))
    fixture = {"proposed_protected_prompts": {"alert": {"headlines": ["Advisory"]}}}

    [receipt] = evaluate(fixture, lambda prompt: wording.transport(prompt, "fixture-credential"))

    requests.assert_called_once()
    assert receipt["http_status"] == 403
    assert receipt["service_code"] == "model_terms_required"
    assert receipt["body_kind"] == "json"
    assert receipt["status"] == "provider_http_failure"
    assert receipt["headline"] == "Advisory"
    assert receipt["accepted_response"] is None
    assert "private detail" not in repr(receipt)
