import base64
import json
import logging
import sys
from datetime import timedelta
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml
from test_operational import clock_after, fixture_fetch

from atmosiq import feature_store, pipeline_store
from atmosiq.ingestion import operational
from atmosiq.mlops import capture_bundle, key
from atmosiq.pipeline_store import Dataset
from atmosiq.publication import canonical
from atmosiq.time import HOUR, timestamp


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


@pytest.fixture
def approved_capture(tmp_path, monkeypatch):
    slot = timestamp(pipeline_store.READBACK_SLOT)
    monkeypatch.setattr(operational, "fetch_hourly", fixture_fetch)
    operational.collect_hour(tmp_path, scheduled=slot, clock=clock_after(slot))
    marker = tmp_path / slot.strftime("%Y%m%dT%HZ") / "issue.json"
    data = canonical(capture_bundle(marker))
    group = feature_store.CAPTURES
    rows = feature_store.checked_rows(
        group, feature_store.raw_at_issue(marker, include_horizons=True)
    )
    assert len(rows) == 225
    frame = feature_store.make_frame(rows, group.columns)
    for name, kind in group.columns.items():
        if kind == "timestamp":
            frame[name] = frame[name].dt.tz_localize(None).astype("datetime64[us]")
    monkeypatch.setenv("HOPSWORKS_HOST", pipeline_store.READBACK_HOST)
    monkeypatch.setenv("HOPSWORKS_PROJECT", pipeline_store.READBACK_PROJECT)
    monkeypatch.setenv("HOPSWORKS_API_KEY", "fixture-key")
    monkeypatch.setattr(pipeline_store, "CAPTURE_SIZE", len(data))
    monkeypatch.setattr(pipeline_store, "CAPTURE_SHA256", sha256(data).hexdigest())
    monkeypatch.setattr(
        pipeline_store, "CAPTURE_ROWS_SHA256", pipeline_store._capture_rows_digest(rows)
    )
    return slot, data, frame


class IssueHour:
    def __eq__(self, slot):
        return ("issue_hour", slot)


@pytest.mark.parametrize(
    ("failure", "stage", "message", "queries"),
    [
        (None, None, None, 2),
        ("missing", "durable_readback", "missing expected samples", 1),
        ("duplicate", "canonical_validation", "duplicate or altered sample", 1),
        ("timestamp", "canonical_validation", "duplicate or altered sample", 1),
        ("provenance", "canonical_validation", "duplicate or altered sample", 1),
        ("extra", "canonical_validation", "unexpected sample", 2),
        ("schema", "schema_validation", "capture group metadata mismatch", 0),
        ("integrity", "capture_integrity", "capture SHA-256 mismatch", 0),
        ("query_error", "readback_query", "exception=TimeoutError", 1),
    ],
)
def test_verify_capture_is_read_only(
    approved_capture, monkeypatch, capsys, failure, stage, message, queries
):
    slot, blob, frame = approved_capture
    group = feature_store.CAPTURES
    remote_path = f"{pipeline_store.READBACK_DATASET}/{key(slot, 'capture.json')}"
    calls = []
    windows = []
    private = "fixture-key https://example.invalid/?signature=private"

    def get(path):
        assert path == remote_path
        calls.append("metadata")
        return {"attributes": {"size": str(len(blob))}}

    def download(path, *, local_path, overwrite):
        assert path == remote_path and not overwrite
        calls.append("download")
        saved = Path(local_path)
        saved.write_bytes(b"?" + blob[1:] if failure == "integrity" else blob)
        return saved

    def read(*, read_options, **window):
        windows.append(window)
        assert read_options == {"arrow_flight_config": {"timeout": 35}}
        if failure == "query_error":
            print(private)
            raise TimeoutError(private)
        if failure == "missing":
            return frame.iloc[:-1]
        if failure == "duplicate":
            return pd.concat([frame, frame.iloc[:1]], ignore_index=True)
        modified = frame.copy()
        if failure == "timestamp":
            modified.loc[0, "available_at"] += timedelta(microseconds=1)
        elif failure == "provenance":
            modified.loc[0, "capture_id"] = "fixture-other-source"
        elif failure == "extra" and not window:
            extra = frame.iloc[:1].copy()
            extra["valid_time"] += 25 * HOUR
            modified = pd.concat([frame, extra], ignore_index=True)
        return modified

    def limit(count):
        assert count == 226
        return SimpleNamespace(read=read)

    def filter_rows(predicate):
        assert predicate == ("issue_hour", slot)
        return SimpleNamespace(limit=limit)

    def feature(name):
        assert name == "issue_hour"
        return IssueHour()

    remote = SimpleNamespace(
        name=group.name,
        version=group.version,
        features=[
            SimpleNamespace(name=name, type="double" if kind == "float" else kind)
            for name, kind in group.columns.items()
        ],
        primary_key=group.primary_key,
        event_time=group.event_time,
        time_travel_format="HUDI" if failure == "schema" else "DELTA",
        online_enabled=False,
        stream=False,
        partition_key=[],
        get_feature=feature,
        filter=filter_rows,
    )

    def get_group(*, name, version):
        assert (name, version) == (group.name, 1)
        calls.append("feature_group")
        return remote

    def login(**options):
        assert options == {
            "project": pipeline_store.READBACK_PROJECT,
            "api_key_value": "fixture-key",
            "hostname_verification": True,
            "engine": "python",
            "host": pipeline_store.READBACK_HOST,
        }
        if not calls:
            calls.append("capture_connection")
            return SimpleNamespace(
                name=pipeline_store.READBACK_PROJECT,
                get_dataset_api=lambda: SimpleNamespace(get=get, download=download),
            )
        assert calls == ["capture_connection", "metadata", "download"]
        calls.append("fresh_connection")
        return SimpleNamespace(
            get_feature_store=lambda: SimpleNamespace(get_feature_group=get_group)
        )

    def reject_write(*args, **kwargs):
        pytest.fail("Read-only verification entered a write path")

    monkeypatch.setitem(sys.modules, "hopsworks", SimpleNamespace(login=login))
    monkeypatch.setattr(Dataset, "put", reject_write)
    monkeypatch.setattr(pipeline_store, "publish_issue", reject_write)
    monkeypatch.setattr(pipeline_store, "publish_markers", reject_write)
    monkeypatch.setattr(feature_store, "publish_sample", reject_write)
    args = [
        "--dataset",
        pipeline_store.READBACK_DATASET,
        "--owner-confirmed",
        "verify-capture",
        pipeline_store.READBACK_SLOT,
    ]
    if failure:
        with pytest.raises(SystemExit) as stop:
            pipeline_store.main(args)
        assert stop.value.code == 1
        output = capsys.readouterr()
        assert not output.out and private not in output.err
        assert f"stage={stage}" in output.err and message in output.err
    else:
        assert pipeline_store.main(args) == 0
        report = json.loads(capsys.readouterr().out)
        assert report["verified_rows"] == report["expected_rows"] == 225
        assert report["canonical_sha256"] == pipeline_store.CAPTURE_ROWS_SHA256
        assert report["timestamps_verified"] and report["provenance_verified"]
        assert all(
            report[name] == 0
            for name in ("hosted_writes", "duplicate_rows", "missing_rows", "unexpected_rows")
        )
    assert len(windows) == queries
    assert calls == ["capture_connection", "metadata", "download"] + (
        [] if failure == "integrity" else ["fresh_connection", "feature_group"]
    )
    if queries:
        assert windows[0] == {
            "start_time": slot - timedelta(seconds=1),
            "end_time": slot + 24 * HOUR + timedelta(seconds=1),
        }
    if queries == 2:
        assert windows[1] == {}


@pytest.mark.parametrize(
    ("target", "slot", "confirmed"),
    [
        (pipeline_store.READBACK_DATASET, "2026-12-23T03:00:00+00:00", True),
        (pipeline_store.READBACK_DATASET, "2026-12-23T04:00:00Z", True),
        (pipeline_store.READBACK_DATASET, pipeline_store.READBACK_SLOT, False),
        ("Resources/another-project", pipeline_store.READBACK_SLOT, True),
    ],
)
@pytest.mark.parametrize("command", ["verify-capture", "verify-hourly-feature"])
def test_qualification_rejects_unapproved_scope(monkeypatch, target, slot, confirmed, command):
    def reject_connection():
        pytest.fail("Unapproved verification tried to connect")

    monkeypatch.setattr(pipeline_store, "hosted_project", reject_connection)
    args = ["--dataset", target, command, slot]
    if confirmed:
        args.insert(2, "--owner-confirmed")
    with pytest.raises(SystemExit) as stop:
        pipeline_store.main(args)
    assert stop.value.code != 0


@pytest.mark.parametrize("command", ["verify-capture", "verify-hourly-feature"])
def test_qualification_workflow_guards_and_dispatch_command(command):
    path = Path(__file__).resolve().parents[2] / ".github/workflows" / f"{command}.yml"
    workflow = yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    assert set(workflow["on"]) == {"workflow_dispatch"}
    assert workflow["on"]["workflow_dispatch"]["inputs"]["confirmed"]["default"] == "false"
    assert workflow["permissions"] == {"contents": "read"}
    assert workflow["concurrency"] == {
        "group": "atmosiq-hosted-lahore",
        "cancel-in-progress": "false",
    }
    assert set(workflow["jobs"]) == {"verify"}
    job = workflow["jobs"]["verify"]
    assert {clause.strip() for clause in job["if"].split("&&")} == {
        "github.event_name == 'workflow_dispatch'",
        "github.ref == 'refs/heads/main'",
        "inputs.confirmed",
        f"inputs.slot == '{pipeline_store.READBACK_SLOT}'",
    }
    assert job["runs-on"] == "ubuntu-latest" and job["environment"] == "atmosiq-operations"
    assert job["timeout-minutes"] == "25"
    checkout, python, install, verify = job["steps"]
    assert checkout["with"]["persist-credentials"] == "false"
    assert python["with"]["python-version"] == "3.13"
    assert "--require-hashes -r requirements/store-linux.txt" in install["run"]
    env = {"HOPSWORKS_API_KEY": "${{ secrets.HOPSWORKS_SMOKE_API_KEY }}"}
    if command == "verify-hourly-feature":
        create = workflow["on"]["workflow_dispatch"]["inputs"]["allow_create"]
        assert create["type"] == "boolean" and create["default"] == "false"
        env["ALLOW_CREATE"] = "${{ inputs.allow_create }}"
        assert "[[ \"$ALLOW_CREATE\" == 'true' ]]" in verify["run"]
        assert "args+=(--allow-create)" in verify["run"]
    assert verify["env"] == env
    assert 'atmosiq.pipeline_store --dataset "$PIPELINE_DATASET"' in verify["run"]
    assert f'--owner-confirmed {command} "$REQUESTED_SLOT"' in verify["run"]


@pytest.mark.parametrize(
    ("case", "stage", "expected_writes", "expected_reads"),
    [
        ("existing", None, 2, [0, 1, 2]),
        ("empty", None, 2, [0, 1, 2]),
        ("create", None, 2, [1, 2]),
        ("absent", "feature_group_lookup", 0, []),
        ("lookup_failure", "feature_group_lookup", 0, []),
        ("schema", "schema_validation", 0, []),
        ("conflict", "canonical_validation", 0, [0]),
        ("extra", "canonical_validation", 0, [0]),
        ("incomplete", "response_normalization", 0, [0]),
        ("feature_integrity", "capture_provenance", 0, []),
        ("first_missing", "durable_readback", 1, [0, 1]),
        ("first_query_error", "readback_query", 1, [0, 1]),
        ("repeat_duplicate", "canonical_validation", 2, [0, 1, 2]),
    ],
)
def test_hourly_feature_qualification(
    approved_capture, monkeypatch, capsys, case, stage, expected_writes, expected_reads
):
    slot, capture, _ = approved_capture
    group = feature_store.FEATURES
    feature = base64.b64decode(json.loads(capture)["files"]["features.json"], validate=True)
    monkeypatch.setattr(
        pipeline_store,
        "FEATURE_SHA256",
        "0" * 64 if case == "feature_integrity" else sha256(feature).hexdigest(),
    )
    source = json.loads(feature)
    row = feature_store.feature_record(source)
    frame = feature_store.make_frame(feature_store.checked_rows(group, [row]), group.columns)
    empty = frame.iloc[:0]
    persisted = empty if case in {"empty", "create", "absent"} else frame
    path = f"{pipeline_store.READBACK_DATASET}/{key(slot, 'capture.json')}"
    operations = []
    reads = []
    connections = 0
    writes = 0
    created = False
    private = "fixture-key https://example.invalid/?signature=private"

    def get(remote):
        assert remote == path
        operations.append("capture_metadata")
        return {"attributes": {"size": len(capture)}}

    def download(remote, *, local_path, overwrite):
        assert remote == path and not overwrite
        operations.append("capture_download")
        saved = Path(local_path)
        saved.write_bytes(capture)
        return saved

    def feature_store_connection(*, expected_project):
        nonlocal connections
        assert expected_project == pipeline_store.READBACK_PROJECT
        assert operations[:2] == ["capture_metadata", "capture_download"]
        connection = connections
        connections += 1

        def read(*, read_options):
            assert connection == writes
            assert read_options == {"arrow_flight_config": {"timeout": 35}}
            reads.append(connection)
            operations.append(f"read_{connection}")
            if case == "first_query_error" and writes == 1:
                print(private)
                raise TimeoutError(private)
            if case == "first_missing" and writes == 1:
                return empty
            if case == "repeat_duplicate" and writes == 2:
                return pd.concat([persisted, persisted], ignore_index=True)
            if case == "incomplete":
                return persisted.drop(columns=["track"])
            changed = persisted.copy()
            if case == "conflict":
                changed.loc[0, "hour"] += 1
            if case == "extra":
                changed = pd.concat([changed, changed], ignore_index=True)
                changed.loc[1, "issued_at"] += timedelta(milliseconds=1)
            return changed

        def lookup(*, name, version):
            assert (name, version) == (group.name, 1)
            if case == "lookup_failure":
                raise ConnectionError(private)
            if case in {"create", "absent"} and not created:
                return None
            return remote_group

        def create(**fields):
            nonlocal created
            assert case == "create" and not created
            assert fields == {
                "name": group.name,
                "version": 1,
                "primary_key": list(group.primary_key),
                "event_time": "issued_at",
                "time_travel_format": "DELTA",
                "online_enabled": False,
                "stream": False,
                "statistics_config": False,
            }
            operations.append("create_feature_group")
            created = True
            return remote_group

        def insert(data, *, operation, write_options):
            nonlocal persisted, writes
            assert connection == writes and writes < 2
            assert operation == "upsert" and write_options == {"wait_for_job": True}
            pd.testing.assert_frame_equal(data, frame)
            writes += 1
            operations.append(f"upsert_{writes}")
            persisted = data.copy()

        def feature_column(name):
            assert name == "issue_hour"
            return IssueHour()

        def filter_rows(predicate):
            assert predicate == ("issue_hour", slot)

            def limit(count):
                assert count == 2
                return SimpleNamespace(read=read)

            return SimpleNamespace(limit=limit)

        types = {"integer": "bigint", "float": "double"}
        remote_group = SimpleNamespace(
            name=group.name,
            version=1,
            features=[
                SimpleNamespace(name=name, type=types.get(kind, kind))
                for name, kind in group.columns.items()
            ],
            primary_key=group.primary_key,
            event_time=group.event_time,
            time_travel_format="HUDI" if case == "schema" else "DELTA",
            online_enabled=False,
            stream=False,
            partition_key=[],
            get_feature=feature_column,
            filter=filter_rows,
            insert=insert,
        )
        return SimpleNamespace(get_feature_group=lookup, create_feature_group=create)

    def forbidden(*args, **kwargs):
        pytest.fail("Hourly feature qualification entered a general publication path")

    monkeypatch.setattr(
        pipeline_store,
        "hosted_project",
        lambda: SimpleNamespace(
            name=pipeline_store.READBACK_PROJECT,
            get_dataset_api=lambda: SimpleNamespace(get=get, download=download),
        ),
    )
    monkeypatch.setattr(pipeline_store, "hosted_feature_store", feature_store_connection)
    monkeypatch.setattr(Dataset, "put", forbidden)
    monkeypatch.setattr(pipeline_store, "publish_issue", forbidden)
    monkeypatch.setattr(pipeline_store, "publish_markers", forbidden)
    monkeypatch.setattr(feature_store, "publish_sample", forbidden)
    args = [
        "--dataset",
        pipeline_store.READBACK_DATASET,
        "--owner-confirmed",
        "verify-hourly-feature",
        pipeline_store.READBACK_SLOT,
    ]
    if case in {"create", "lookup_failure", "schema", "conflict"}:
        args.append("--allow-create")
    if stage:
        with pytest.raises(SystemExit) as stop:
            pipeline_store.main(args)
        assert stop.value.code == 1
        captured = capsys.readouterr()
        assert not captured.out and private not in captured.err
        assert f"stage={stage}" in captured.err
    else:
        assert pipeline_store.main(args) == 0
        receipt = json.loads(capsys.readouterr().out)
        assert receipt["group"] == group.name and receipt["version"] == 1
        assert receipt["group_created"] is created
        assert receipt["expected_rows"] == receipt["verified_rows"] == 1
        assert receipt["verified_upserts"] == 2 and receipt["capture_group_writes"] == 0
        assert receipt["capture_sha256"] == sha256(capture).hexdigest()
        assert receipt["feature_sha256"] == sha256(feature).hexdigest()
        assert timestamp(receipt["issued_at_utc"]) >= timestamp(source["issued_at_utc"])
        assert operations[-4:] == ["upsert_1", "read_1", "upsert_2", "read_2"]
        pd.testing.assert_frame_equal(persisted, frame)
    assert not created or case == "create"
    assert (writes, reads) == (expected_writes, expected_reads)
