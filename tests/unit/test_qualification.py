from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from atmosiq import qualification as checks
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
    with pytest.raises(ValueError, match="different size"):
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
    monkeypatch.setattr(checks, "probe_with_python", lambda *_: {})
    with pytest.raises(ValueError, match="is absent"):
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
