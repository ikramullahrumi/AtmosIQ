import logging
import sys
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from atmosiq import feature_store, pipeline_store
from atmosiq.pipeline_store import Dataset


class FakeDataset:
    def __init__(self):
        self.data = {}
        self.folders = set()

    def exists(self, path):
        return path in self.data or path in self.folders

    def upload(self, source, folder, overwrite, simultaneous_chunks):
        key = f"{folder}/{Path(source).name}"
        assert key not in self.data and not overwrite
        self.data[key] = Path(source).read_bytes()

    def mkdir(self, folder):
        self.folders.add(folder)

    def download(self, key, *, local_path, overwrite):
        path = Path(local_path)
        path.write_bytes(self.data[key])
        return path


def test_exact_durable_readback_and_idempotent_put(tmp_path):
    backend = FakeDataset()
    dataset = Dataset("Resources/fixture", lambda: backend)
    path = tmp_path / "local"
    identity = "20261214T05Z/capture.json"
    value = b'{"fixture": true}'
    expected = sha256(value).hexdigest()
    assert dataset.get(identity, path) is False
    path.write_bytes(value)
    dataset.put(identity, path, expected)
    dataset.put(identity, path, expected)
    assert len(backend.data) == 1
    fetched = tmp_path / "readback"
    assert dataset.get(identity, fetched) and fetched.read_bytes() == value
    backend.data[dataset.remote(identity)] = b"not the captured bytes"
    with pytest.raises(ValueError, match="readback"):
        dataset.put(identity, path, expected)
    with pytest.raises(ValueError, match="checkpoint key"):
        dataset.get("../credential", path)


def test_cli_reports_nested_safe_diagnostics_and_quiets_sdk(monkeypatch, capsys, caplog):
    private = "Authorization: fixture-key; https://example.invalid/?signature=fixture-signature"
    error_type = type(
        "RestAPIError", (Exception,), {"__module__": "hopsworks_common.client.exceptions"}
    )
    service_error = error_type(private)
    service_error.response = SimpleNamespace(status_code=503, text=private)
    service_error.error_code = "270227"

    def probe(args):
        print(private)
        print(private, file=sys.stderr)
        logging.getLogger("hsfs.fixture").error(private)
        with feature_store._store_stage("readback_query", feature_store.CAPTURES):
            raise TimeoutError(private) from service_error

    monkeypatch.setattr(pipeline_store, "_run_command", probe)
    log_level = logging.root.manager.disable
    with pytest.raises(SystemExit) as error:
        pipeline_store.main(
            [
                "--dataset",
                "Resources/fixture",
                "--owner-confirmed",
                "check",
                "2026-12-23T03:00:00Z",
            ]
        )
    assert error.value.code == 1
    output = capsys.readouterr()
    assert not output.out and not caplog.records
    assert output.err == (
        "Hosted pipeline check failed slot=2026-12-23T03:00:00+00:00 "
        "stage=readback_query group=lahore_operational_captures version=1 "
        "exception=TimeoutError causes=RestAPIError http_status=503 service_code=270227\n"
    )
    assert logging.root.manager.disable == log_level


def test_exception_context_ignores_unstructured_codes_and_cycles():
    error = ValueError("HTTP 503 and 270227 plus private response text")
    error.response = SimpleNamespace(status_code=503)
    error.__cause__ = OSError("private SDK failure")
    error.__cause__.__cause__ = error
    assert feature_store.exception_context(error) == "exception=ValueError causes=OSError"


def test_fresh_connection_reports_nested_authentication_stage():
    with pytest.raises(feature_store.StoreFailure) as failure:
        with feature_store._store_stage("fresh_connection", feature_store.CAPTURES):
            with feature_store._store_stage("authentication"):
                raise PermissionError("private credential")
    assert str(failure.value) == (
        "stage=fresh_connection group=lahore_operational_captures version=1 "
        "cause_stage=authentication exception=PermissionError"
    )


def test_worker_read_success_and_absence_keep_exit_codes(tmp_path, monkeypatch, capsys):
    backend = FakeDataset()
    monkeypatch.setattr(
        pipeline_store, "hosted_project", lambda: SimpleNamespace(get_dataset_api=lambda: backend)
    )
    destination = tmp_path / "capture.json"
    identity = "20261214T05Z/capture.json"
    args = ["--dataset", "Resources/fixture", "get", identity, str(destination)]
    assert pipeline_store.main(args) == 3
    backend.data[f"Resources/fixture/{identity}"] = b"fixture"
    assert pipeline_store.main(args) == 0
    assert destination.read_bytes() == b"fixture"
    assert not capsys.readouterr().err
