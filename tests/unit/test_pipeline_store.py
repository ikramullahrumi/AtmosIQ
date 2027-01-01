import base64
import gzip
import json
import logging
import lzma
import sqlite3
import sys
from contextlib import closing, nullcontext
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml
from test_operational import clock_after, fixture_fetch, payload

from atmosiq import (
    capture_access,
    feature_store,
    pipeline_store,
    prospective,
    qualified_publication,
)
from atmosiq.ingestion import operational
from atmosiq.ingestion.providers import open_meteo
from atmosiq.mlops import capture_bundle, key
from atmosiq.pipeline_store import Dataset
from atmosiq.publication import canonical, digest
from atmosiq.time import HOUR, timestamp


@pytest.mark.parametrize("reason", ["history", "same_slot", "inventory_incomplete"])
def test_qualified_publication_stops_before_writes_on_conflict(monkeypatch, reason):
    writer = qualified_publication
    monkeypatch.setattr(writer, "now", lambda: timestamp("2026-12-30T19:00:00Z"))
    prior = f"{prospective.PILOT_DATASET}/20261229T19Z"
    listings = {
        prospective.PILOT_DATASET: [prior, writer.FOLDER],
        prior: [f"{prior}/ledger.sqlite.gz" if reason == "history" else f"{prior}/capture.json"],
    }
    if reason == "inventory_incomplete":
        listings[prospective.PILOT_DATASET] = [writer.FOLDER] * (writer.HISTORY_LIMIT + 1)
    monkeypatch.setattr(
        writer,
        "_dataset_metadata",
        lambda _client, name: {}
        if reason == "same_slot" and name.endswith("/handoff.json")
        else None,
    )
    api = SimpleNamespace(list=lambda name, *, limit: listings[name][:limit])
    with pytest.raises(feature_store.StoreFailure, match="retention_preflight"):
        writer.first_publication(api, object())


def test_qualified_publication_never_connects_after_start_cutoff(monkeypatch, tmp_path):
    writer = qualified_publication
    monkeypatch.setattr(writer, "now", lambda: writer.LATEST_START)
    monkeypatch.setattr(writer, "_connect", lambda: pytest.fail("unexpected network operation"))
    with pytest.raises(feature_store.StoreFailure, match="reviewed_publication_identity"):
        writer.publish("unused", tmp_path)


def test_qualified_publication_cross_slot_preflight_rejects_before_lookup(monkeypatch):
    writer = qualified_publication
    monkeypatch.setattr(writer, "now", lambda: timestamp("2026-12-30T19:00:00Z"))
    monkeypatch.setattr(writer, "_lookup_group", lambda *_args, **_kwargs: pytest.fail("lookup"))
    group = pipeline_store.ATTEMPTS
    rows = [
        {
            "run_id": "other-slot",
            "issue_time": writer.SLOT - HOUR,
            "status": "completed",
            "health": "degraded",
            "payload": "{}",
        }
    ]
    with pytest.raises(ValueError, match="cross-slot"):
        writer.prepare_batches(object(), [(group, rows)])


def test_qualified_publication_marker_stays_last_and_readback_failure_stops(monkeypatch, tmp_path):
    writer = qualified_publication
    monkeypatch.setattr(writer, "now", lambda: timestamp("2026-12-30T19:00:00Z"))
    monkeypatch.setattr(
        writer, "reviewed_objects", lambda *_: ({}, dict.fromkeys(writer.OBJECT_SHA))
    )
    monkeypatch.setattr(writer, "_connect", lambda: (None, None))
    monkeypatch.setattr(writer, "first_publication", lambda *_: None)
    monkeypatch.setattr(writer, "pinned_capture", lambda *_: [])
    monkeypatch.setattr(writer, "store_connection", lambda: None)
    monkeypatch.setattr(writer, "publication_batches", lambda _: ["records"])
    monkeypatch.setattr(writer, "marker_batches", lambda _: ["markers"])
    monkeypatch.setattr(writer, "prepare_batches", lambda _store, batches, _scope: batches)
    writes = []
    monkeypatch.setattr(
        writer, "persist_rows", lambda _, batches, _scope: writes.extend(batches) or {}
    )

    def put(_scratch, name, _blob, _scope):
        writes.append(name)
        if name == "public.json":
            raise ValueError("readback mismatch")

    monkeypatch.setattr(writer, "put_object", put)
    with pytest.raises(ValueError, match="readback mismatch"):
        writer.publish("packet", tmp_path)
    assert writes == ["records", "ledger.sqlite.gz", "handoff.json", "public.json"]


def fresh_scope_manifest():
    return {
        "slot": "2026-12-31T04:00:00Z",
        "cutoff": "2026-12-31T04:20:00.412345Z",
        "deadline": "2026-12-31T06:20:00Z",
        "capture_size": 62507,
        "capture_sha256": "a" * 64,
        "publication_id": "b" * 64,
        "objects": dict.fromkeys(qualified_publication.OBJECT_NAMES, "c" * 64),
        "methods": {"provider_fallback": 180, "persistence": 12},
    }


def test_fresh_publication_scope_binds_slot_and_exact_pins(monkeypatch):
    writer = qualified_publication
    manifest = fresh_scope_manifest()
    scope = writer.read_scope(manifest, manifest["slot"], "a" * 64, "b" * 64, digest(manifest))
    assert scope.folder == "Resources/atmosiq-pilot/20261231T04Z"
    assert scope.latest_start == timestamp("2026-12-31T05:55:00Z")
    monkeypatch.setattr(writer, "now", lambda: timestamp("2026-12-31T05:55:00Z"))
    with pytest.raises(ValueError, match="window is closed"):
        writer.check_clock(scope, starting=True)
    writer.check_clock(scope)
    with pytest.raises(ValueError, match="confirmation|approval contract"):
        writer.read_scope(manifest, manifest["slot"], "d" * 64, "b" * 64, digest(manifest))
    with pytest.raises(ValueError, match="confirmed manifest"):
        writer.read_scope(manifest, manifest["slot"], "a" * 64, "b" * 64, "d" * 64)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("deadline", "2026-12-31T06:20:01Z"),
        ("cutoff", "2026-12-31T03:59:59Z"),
        ("capture_size", 131073),
        ("methods", {"trained_model": 192}),
        ("methods", {"provider_fallback": 191}),
        ("objects", {"capture.json": "a" * 64}),
    ],
)
def test_fresh_publication_scope_rejects_expanded_approval(field, value):
    writer = qualified_publication
    manifest = {**fresh_scope_manifest(), field: value}
    with pytest.raises(ValueError, match="approval contract"):
        writer.read_scope(manifest, manifest["slot"], "a" * 64, "b" * 64, digest(manifest))


def private_packet_fixture(*, preceding=True, different_scope=False, expanded_size=340_000):
    manifest = fresh_scope_manifest()
    if preceding:
        manifest["preceding"] = {
            "slot": "2026-12-31T03:00:00Z",
            "checkpoint_sha256": "d" * 64,
            "checkpoint_bytes": 10_000,
            "publication_id": "e" * 64,
        }
    packet = {
        "scope": manifest if not different_scope else {**manifest, "capture_size": 1},
        "handoff": {"fixture_payload": "x" * expanded_size},
    }
    raw = gzip.compress(canonical(packet), mtime=0)
    sha = sha256(raw).hexdigest()
    reference = {
        "scope": manifest,
        "packet_sha256": sha,
        "packet_bytes": len(raw),
        "checkpoint_bytes": 10_000,
    }
    args = (
        manifest["slot"],
        manifest["capture_sha256"],
        manifest["publication_id"],
        digest(manifest),
    )
    return raw, packet, reference, args


def test_private_continuation_requires_an_exact_dispatch_binding():
    writer = qualified_publication
    _, _, ref, args = private_packet_fixture()
    with pytest.raises(ValueError, match="approved payload"):
        writer.read_packet_reference(canonical(ref), "f" * 64, *args)
    with pytest.raises(ValueError, match="approved payload"):
        writer.read_packet_reference(
            canonical({**ref, "packet_bytes": 512 * 1024 + 1}), ref["packet_sha256"], *args
        )
    _, _, first, args = private_packet_fixture(preceding=False)
    with pytest.raises(ValueError, match="preceding publication"):
        writer.read_packet_reference(canonical(first), first["packet_sha256"], *args)


@pytest.mark.parametrize("failure", [None, "absent", "size", "checksum", "scope", "expanded"])
def test_private_continuation_download_is_bounded_and_pinned(monkeypatch, failure):
    writer = qualified_publication
    raw, packet, ref, args = private_packet_fixture(
        different_scope=failure == "scope",
        expanded_size=2 * 1024 * 1024 if failure == "expanded" else 340_000,
    )
    scope, bound = writer.read_packet_reference(canonical(ref), ref["packet_sha256"], *args)
    monkeypatch.setattr(writer, "now", lambda: timestamp("2026-12-31T05:00:00Z"))
    calls = []

    def metadata(_client, name):
        assert name == f"{scope.folder}/reviewed-{ref['packet_sha256']}.json.gz"
        return (
            None
            if failure == "absent"
            else {"attributes": {"size": len(raw) + (failure == "size")}}
        )

    def read(_client, name, _metadata, *, limit):
        assert limit == len(raw)
        calls.append(name)
        return b"x" * len(raw) if failure == "checksum" else raw

    monkeypatch.setattr(writer, "_dataset_metadata", metadata)
    monkeypatch.setattr(writer, "_download", read)
    if failure is None:
        assert writer.download_reviewed_packet(object(), scope, bound) == packet
    else:
        with pytest.raises(ValueError, match="size|checksum|scope|expanded"):
            writer.download_reviewed_packet(object(), scope, bound)
    assert len(calls) == int(failure not in {"absent", "size"})


def test_private_continuation_rejects_invalid_payload_before_publication(monkeypatch, tmp_path):
    writer = qualified_publication
    _, _, ref, args = private_packet_fixture()
    scope, bound = writer.read_packet_reference(canonical(ref), ref["packet_sha256"], *args)
    monkeypatch.setattr(writer, "now", lambda: scope.latest_start)
    monkeypatch.setattr(
        writer, "_connect", lambda: pytest.fail("expired request attempted network")
    )
    with pytest.raises(ValueError, match="window"):
        writer.publish_private_packet(tmp_path, scope, bound)
    monkeypatch.setattr(writer, "now", lambda: scope.cutoff)
    monkeypatch.setattr(writer, "_connect", lambda: (None, None))
    monkeypatch.setattr(writer, "_dataset_metadata", lambda *_: {"attributes": {"size": 1}})
    monkeypatch.setattr(
        writer, "publish_verified_objects", lambda *_: pytest.fail("unexpected publication")
    )
    with pytest.raises(feature_store.StoreFailure, match="reviewed_private_payload_readback"):
        writer.publish_private_packet(tmp_path, scope, bound)


def test_split_private_checkpoint_bad_digest_stops_before_feature_or_durable_writes(
    monkeypatch,
    tmp_path,
):
    writer = qualified_publication
    _, packet, ref, args = private_packet_fixture()
    scope, bound = writer.read_packet_reference(canonical(ref), ref["packet_sha256"], *args)
    monkeypatch.setattr(writer, "now", lambda: scope.cutoff)
    monkeypatch.setattr(writer, "_connect", lambda: (None, None))
    monkeypatch.setattr(writer, "download_reviewed_packet", lambda *_: packet)
    monkeypatch.setattr(writer, "_dataset_metadata", lambda *_: {"attributes": {"size": 10_000}})
    seen = []

    def read(_client, name, _metadata, *, limit):
        seen.append((name, limit))
        return b"bad!" * 2500

    monkeypatch.setattr(writer, "_download", read)
    monkeypatch.setattr(
        writer, "publish_verified_objects", lambda *_: pytest.fail("unexpected writes")
    )
    with pytest.raises(feature_store.StoreFailure, match="reviewed_private_payload_readback"):
        writer.publish_private_packet(tmp_path, scope, bound)
    assert seen == [(writer.private_checkpoint_path(scope), 10_000)]


@pytest.mark.parametrize("tampered", [False, True])
def test_private_xz_checkpoint_binds_transport_and_canonical_bytes(monkeypatch, tmp_path, tampered):
    writer = qualified_publication
    database = tmp_path / "fixture.sqlite"
    with closing(sqlite3.connect(database)) as db:
        db.execute("CREATE TABLE fixture (key INTEGER PRIMARY KEY)")
    sqlite_bytes = database.read_bytes()
    canonical_checkpoint = gzip.compress(sqlite_bytes, mtime=0)
    transport = lzma.compress(sqlite_bytes)
    _, _, initial, _ = private_packet_fixture()
    manifest = initial["scope"]
    manifest["objects"]["ledger.sqlite.gz"] = sha256(canonical_checkpoint).hexdigest()
    manifest["checkpoint_xz"] = {"bytes": len(transport), "sha256": sha256(transport).hexdigest()}
    binding = (
        manifest["slot"],
        manifest["capture_sha256"],
        manifest["publication_id"],
        digest(manifest),
    )
    with pytest.raises(ValueError, match="confirmed manifest"):
        writer.read_scope(manifest, *binding)
    packet, reference = writer.private_packet_bytes(manifest, {}, transport)
    scope, reference = writer.read_packet_reference(
        canonical(reference), reference["packet_sha256"], *binding
    )
    verified = []
    writes = []
    monkeypatch.setattr(writer, "now", lambda: scope.cutoff)
    monkeypatch.setattr(writer, "_connect", lambda: (None, object()))
    monkeypatch.setattr(
        writer, "_dataset_metadata", lambda *_: {"attributes": {"size": len(transport)}}
    )

    def download(_client, name, _meta, *, limit):
        assert name == writer.private_checkpoint_path(scope) and name.endswith(".sqlite.xz")
        assert limit == len(transport)
        return b"!" + transport[1:] if tampered else transport

    def validate(_packet, _scratch, _scope, *, checkpoint):
        assert _packet == json.loads(gzip.decompress(packet))
        assert checkpoint == canonical_checkpoint
        verified.append(checkpoint)
        return {}, {}

    monkeypatch.setattr(
        writer, "download_reviewed_packet", lambda *_: json.loads(gzip.decompress(packet))
    )
    monkeypatch.setattr(writer, "_download", download)
    monkeypatch.setattr(writer, "validate_reviewed_objects", validate)
    monkeypatch.setattr(writer, "publish_verified_objects", lambda *_: writes.append("publish"))
    if tampered:
        with pytest.raises(feature_store.StoreFailure, match="reviewed_private_payload_readback"):
            writer.publish_private_packet(tmp_path, scope, reference)
        assert not verified and not writes
    else:
        writer.publish_private_packet(tmp_path, scope, reference)
        assert verified == [canonical_checkpoint] and writes == ["publish"]


@pytest.mark.parametrize("damage", [None, "previous_partial", "latest_changed", "newer_slot"])
def test_continuation_inventory_requires_exact_preceding_publication(monkeypatch, damage):
    writer = qualified_publication
    manifest = fresh_scope_manifest()
    manifest["preceding"] = {
        "slot": "2026-12-31T02:00:00Z",
        "checkpoint_sha256": "d" * 64,
        "checkpoint_bytes": 10_000,
        "publication_id": "e" * 64,
    }
    scope = writer.read_scope(manifest, manifest["slot"], "a" * 64, "b" * 64, digest(manifest))
    monkeypatch.setattr(writer, "now", lambda: timestamp("2026-12-31T05:00:00Z"))
    previous = scope.preceding.folder
    root = prospective.PILOT_DATASET
    listings = {
        root: [scope.folder, previous],
        previous: [f"{previous}/{name}" for name in writer.OBJECT_NAMES],
    }
    if damage == "previous_partial":
        listings[previous].remove(f"{previous}/complete.json")
    if damage in {"latest_changed", "newer_slot"}:
        slot = "20261231T03Z" if damage == "latest_changed" else "20261231T05Z"
        new = f"{root}/{slot}"
        listings[root].append(new)
        listings[new] = [f"{new}/{name}" for name in writer.OBJECT_NAMES]
    monkeypatch.setattr(writer, "_dataset_metadata", lambda *_: None)
    api = SimpleNamespace(
        list=lambda name, *, limit, offset=0: listings[name][offset : offset + limit]
    )
    if damage is None:
        writer.first_publication(api, object(), scope)
    else:
        with pytest.raises(feature_store.StoreFailure, match="retention_preflight"):
            writer.first_publication(api, object(), scope)


def test_continuation_paginates_a_week_without_skipping_inventory(monkeypatch):
    writer = qualified_publication
    _, _, ref, args = private_packet_fixture()
    scope, _ = writer.read_packet_reference(canonical(ref), ref["packet_sha256"], *args)
    monkeypatch.setattr(writer, "now", lambda: scope.cutoff)
    names = [f"{prospective.PILOT_DATASET}/slot-{index}" for index in range(168)]
    pages = []

    def listing(path, *, offset, limit):
        assert path == prospective.PILOT_DATASET
        pages.append(offset)
        return names[offset : offset + limit]

    assert writer.continuation_inventory(SimpleNamespace(list=listing), scope) == names
    assert pages == [0, 64, 128]
    duplicate = SimpleNamespace(list=lambda *_, **__: names[:64])
    with pytest.raises(ValueError, match="changed during pagination"):
        writer.continuation_inventory(duplicate, scope)


def test_fresh_publication_has_its_own_protected_entrypoint(monkeypatch, capsys):
    writer = qualified_publication
    manifest = fresh_scope_manifest()
    context = {
        "GITHUB_EVENT_NAME": "workflow_dispatch",
        "GITHUB_REF": "refs/heads/main",
        "GITHUB_RUN_ATTEMPT": "1",
        "GITHUB_WORKFLOW_REF": (
            "ikramullahrumi/AtmosIQ/.github/workflows/publish-fresh-issue.yml@refs/heads/main"
        ),
        "HOPSWORKS_HOST": writer.PILOT_HOST,
        "HOPSWORKS_PROJECT": writer.PILOT_PROJECT,
        "PIPELINE_DATASET": writer.PILOT_DATASET,
        "PUBLISH_SLOT": manifest["slot"],
        "PUBLISH_CONFIRMATION": manifest["publication_id"],
        "PUBLISH_CAPTURE_SHA256": manifest["capture_sha256"],
        "PUBLISH_SCOPE_SHA256": digest(manifest),
        "ATMOSIQ_REVIEWED_PUBLICATION": "synthetic-package",
    }
    for name, value in context.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(writer, "decoded_packet", lambda _value: {"scope": manifest})
    monkeypatch.setattr(writer, "quiet_sdk_output", lambda **_kwargs: nullcontext())
    dispatched = []

    def publish(packet, _scratch, scope):
        assert packet == "synthetic-package"
        dispatched.append(scope)
        return {"status": "simulated"}

    monkeypatch.setattr(writer, "publish", publish)
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    with pytest.raises(SystemExit):
        writer.main(["--fresh-scope"])
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    monkeypatch.setenv(
        "GITHUB_WORKFLOW_REF", context["GITHUB_WORKFLOW_REF"].replace("fresh", "qualified")
    )
    with pytest.raises(SystemExit):
        writer.main(["--fresh-scope"])
    monkeypatch.setenv("GITHUB_WORKFLOW_REF", context["GITHUB_WORKFLOW_REF"])
    monkeypatch.setenv("ATMOSIQ_REVIEWED_PUBLICATION", "synthetic-package")
    writer.main(["--fresh-scope"])
    assert json.loads(capsys.readouterr().out) == {"status": "simulated"}
    assert [scope.slot for scope in dispatched] == [timestamp(manifest["slot"])]

    workflow = yaml.load(
        Path(".github/workflows/publish-fresh-issue.yml").read_text(encoding="utf-8"),
        Loader=yaml.BaseLoader,
    )
    assert set(workflow["on"]) == {"workflow_dispatch"}
    assert workflow["permissions"] == {"contents": "read"}
    assert workflow["concurrency"]["group"] == "atmosiq-hosted-lahore"
    job = workflow["jobs"]["publish"]
    assert job["environment"] == "atmosiq-operations" and job["timeout-minutes"] == "25"
    assert "refs/heads/main" in job["if"] and "github.run_attempt == 1" in job["if"]


@pytest.mark.parametrize(
    ("status", "body", "diagnostic"),
    [
        (200, {"projectName": "atmosiq_pilot"}, None),
        (200, {"projectName": "unexpected-project"}, "exception=ValueError"),
        (302, {}, "http_status=302"),
        (401, {"usrMsg": "private-response"}, "http_status=401"),
        (
            403,
            {
                "errorCode": 320004,
                "usrMsg": "No valid scope found for this invocation. "
                "Valid scope for this invocation is: [PROJECT, KAFKA]",
            },
            "http_status=403 service_code=320004 accepted_scopes=PROJECT,KAFKA",
        ),
        (
            403,
            {"errorCode": 320004, "usrMsg": "private-response"},
            "http_status=403 service_code=320004",
        ),
        (429, {}, "http_status=429"),
    ],
)
def test_capture_access_sends_one_authenticated_get(monkeypatch, capsys, status, body, diagnostic):
    client = pytest.importorskip("hopsworks_common.client.external")
    from requests import Response
    from requests.adapters import HTTPAdapter

    monkeypatch.delenv(client.Client.REST_ENDPOINT, raising=False)
    monkeypatch.setenv("HOPSWORKS_HOST", capture_access.HOST)
    monkeypatch.setenv("HOPSWORKS_PROJECT", capture_access.PROJECT)
    monkeypatch.setenv("HOPSWORKS_API_KEY", "fixture-key")
    requests = []

    def respond(adapter, request, **kwargs):
        requests.append((request.method, request.url))
        assert request.headers["Authorization"] == "ApiKey fixture-key"
        assert kwargs["verify"] is True and kwargs["timeout"] == (5, 20)
        reply = Response()
        reply.status_code = status
        reply.url = request.url
        reply.request = request
        reply._content = json.dumps(body).encode()
        reply._content_consumed = True
        if status == 302:
            reply.headers["Location"] = "https://example.invalid/private-response"
        return reply

    monkeypatch.setattr(HTTPAdapter, "send", respond)
    if diagnostic is None:
        assert capture_access.main(["--owner-confirmed"]) == 0
        receipt = json.loads(capsys.readouterr().out)
        assert receipt["http_status"] == 200
        assert receipt["hosted_writes"] == receipt["provider_requests"] == 0
    else:
        with pytest.raises(SystemExit, match="1"):
            capture_access.main(["--owner-confirmed"])
        output = capsys.readouterr().err
        assert diagnostic in output
        assert "stage=project_lookup" in output
        assert "fixture-key" not in output and "private-response" not in output
    assert requests == [
        (
            "GET",
            "https://eu-west.cloud.hopsworks.ai/hopsworks-api/api/project/getProjectInfo/atmosiq_pilot",
        )
    ]


@pytest.mark.parametrize("args,host", [([], capture_access.HOST), (["--owner-confirmed"], "other")])
def test_capture_access_rejects_unapproved_target(monkeypatch, args, host):
    monkeypatch.setenv("HOPSWORKS_HOST", host)
    monkeypatch.setenv("HOPSWORKS_PROJECT", capture_access.PROJECT)
    monkeypatch.setenv("HOPSWORKS_API_KEY", "fixture-key")
    monkeypatch.setattr(
        capture_access, "project_lookup", lambda key: pytest.fail("unexpected lookup")
    )
    with pytest.raises(SystemExit):
        capture_access.main(args)


def test_capture_access_workflow_is_manual_and_protected():
    workflow = Path(".github/workflows/verify-capture-access.yml")
    config = yaml.load(workflow.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    assert set(config["on"]) == {"workflow_dispatch"}
    assert config["permissions"] == {"contents": "read"}
    job = config["jobs"]["verify"]
    assert job["environment"] == "atmosiq-operations"
    assert job["runs-on"] == "ubuntu-latest" and job["timeout-minutes"] == "10"
    assert job["if"] == (
        "github.event_name == 'workflow_dispatch' && github.ref == 'refs/heads/main' "
        "&& inputs.confirmed && github.run_attempt == 1"
    )
    assert "requirements/store-linux.txt" in job["steps"][-2]["run"]
    assert "env" not in job
    credential = job["steps"][-1]["env"]["HOPSWORKS_API_KEY"]
    assert credential == "${{ secrets.HOPSWORKS_CAPTURE_API_KEY }}"
    assert "atmosiq.capture_access --owner-confirmed" in job["steps"][-1]["run"]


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


def test_sdk_handler_does_not_keep_the_cli_sink(monkeypatch, capsys):
    sdk_logger = logging.getLogger("hsfs.fixture.cleanup")
    handler = None

    def quiet_command(args):
        nonlocal handler
        handler = logging.StreamHandler(sys.stderr)
        sdk_logger.addHandler(handler)
        raise ValueError("SDK output is private")

    monkeypatch.setattr(pipeline_store, "_run_command", quiet_command)
    with pytest.raises(SystemExit):
        pipeline_store.main(["--dataset", "Resources/fixture", "get", "capture", "file"])
    assert handler is not None and handler not in sdk_logger.handlers
    assert handler.stream.closed
    output = capsys.readouterr()
    assert "exception=ValueError" in output.err
    assert "SDK output is private" not in output.err


@pytest.mark.parametrize("field", ["features", "primary_key"])
def test_schema_reports_missing_sdk_sequences(field):
    remote = SimpleNamespace(features=[], primary_key=[])
    setattr(remote, field, None)
    with pytest.raises(feature_store.StoreValidationFailure) as failure:
        feature_store._validate_group_metadata(remote, feature_store.FEATURES, phase="admission")
    assert failure.value.stage == "hourly_metadata_validation"
    assert str(failure.value).endswith(
        f"hourly feature group admission metadata has no {field} sequence"
    )


@pytest.mark.parametrize("primary_failure", [True, False])
def test_hourly_cli_closes_sdk_without_disclosing_cleanup_errors(
    monkeypatch, capsys, primary_failure
):
    events = []

    def operation(args):
        events.append(args.command)
        if primary_failure:
            raise ValueError("private primary failure")
        return {"hosted_writes": 0}

    def logout():
        events.append("logout")
        assert not sys.stderr.closed
        raise OSError("private cleanup failure")

    monkeypatch.setattr(pipeline_store, "_run_command", operation)
    monkeypatch.setitem(sys.modules, "hopsworks", SimpleNamespace(logout=logout))
    with pytest.raises(SystemExit):
        pipeline_store.main(
            [
                "--dataset",
                pipeline_store.READBACK_DATASET,
                "--owner-confirmed",
                "inspect-hourly-feature",
                pipeline_store.READBACK_SLOT,
            ]
        )
    assert events == ["inspect-hourly-feature", "logout"]
    output = capsys.readouterr()
    assert "private" not in output.err and not output.out
    if primary_failure:
        assert "exception=ValueError" in output.err
        assert "stage=connection_cleanup" not in output.err
    else:
        assert "stage=connection_cleanup exception=OSError" in output.err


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


def test_nullable_hourly_strings_keep_schema_and_pass_pinned_sdk_validation(approved_capture):
    schema = pytest.importorskip("hsfs.core.schema_validation")
    from types import SimpleNamespace

    from hsfs.engine.python import Engine

    slot, bundle, _ = approved_capture
    item = json.loads(bundle)["files"]["features.json"]
    row = feature_store.feature_record(json.loads(base64.b64decode(item, validate=True)))
    group = feature_store.FEATURES
    checked, frame = feature_store._hourly_frame(slot, row)
    assert any(frame[name].isna().all() for name, kind in group.columns.items() if kind == "string")
    derived = Engine._parse_schema_feature_group(None, frame, "DELTA")
    types = {"integer": "bigint", "float": "double"}
    assert {column.name: column.type for column in derived} == {
        name: types.get(kind, kind) for name, kind in group.columns.items()
    }
    validator = schema.PandasValidator()
    remote = SimpleNamespace(columns=[], primary_key=group.primary_key, id=None)
    validator._validate_schema(remote, frame, derived)
    for column in derived:
        if column.type == "string":
            column.online_type = "varchar(100)"
    remote.columns, remote.id = derived, 1
    validator._validate_schema(remote, frame, derived)
    assert feature_store._normalized_rows(frame, group) == checked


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
@pytest.mark.parametrize(
    "command", ["verify-capture", "verify-hourly-feature", "inspect-hourly-feature"]
)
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


def test_hourly_inspection_workflow_is_manual_and_read_only():
    path = Path(".github/workflows/inspect-hourly-feature.yml")
    workflow = yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    assert set(workflow["on"]) == {"workflow_dispatch"}
    assert workflow["permissions"] == {"contents": "read"}
    assert workflow["concurrency"] == {
        "group": "atmosiq-hosted-lahore",
        "cancel-in-progress": "false",
    }
    job = workflow["jobs"]["inspect"]
    assert job["runs-on"] == "ubuntu-latest" and job["timeout-minutes"] == "10"
    assert job["environment"] == "atmosiq-operations" and "env" not in job
    assert job["if"] == (
        "github.event_name == 'workflow_dispatch' && github.ref == 'refs/heads/main' "
        "&& inputs.confirmed && github.run_attempt == 1"
    )
    assert "--require-hashes -r requirements/store-linux.txt" in job["steps"][-2]["run"]
    step = job["steps"][-1]
    assert step["env"]["HOPSWORKS_API_KEY"] == "${{ secrets.HOPSWORKS_SMOKE_API_KEY }}"
    assert "inspect-hourly-feature '2026-12-23T03:00:00Z'" in step["run"]
    assert "verify-hourly-feature" not in step["run"] and "--allow-create" not in step["run"]


@pytest.mark.parametrize(
    ("case", "stage", "expected_writes", "expected_reads"),
    [
        ("existing", None, 2, [0, 1, 2]),
        ("inspect_existing", None, 0, [0]),
        ("inspect_absent", None, 0, []),
        ("empty", None, 2, [0, 1, 2]),
        ("create", None, 2, [1, 2]),
        ("absent", "feature_group_lookup", 0, []),
        ("lookup_failure", "feature_group_lookup", 0, []),
        ("row_encoding", "hourly_row_validation", 0, []),
        ("schema", "hourly_metadata_validation", 0, []),
        ("conflict", "canonical_validation", 0, [0]),
        ("extra", "canonical_validation", 0, [0]),
        ("incomplete", "response_normalization", 0, [0]),
        ("feature_integrity", "capture_provenance", 0, []),
        ("first_missing", "durable_readback", 1, [0, 1]),
        ("readback_schema", "hourly_metadata_validation", 1, [0]),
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

    def unsupported_frame(*args):
        raise TypeError(private)

    if case == "row_encoding":
        monkeypatch.setattr(feature_store, "make_frame", unsupported_frame)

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
            if case in {"create", "absent", "inspect_absent"} and not created:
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
            time_travel_format=(
                "HUDI" if case == "schema" or (case == "readback_schema" and writes) else "DELTA"
            ),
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
        "inspect-hourly-feature" if case.startswith("inspect_") else "verify-hourly-feature",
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
        if case in {"schema", "readback_schema"}:
            phase = "admission" if case == "schema" else "readback"
            assert f"metadata mismatch ({phase})" in captured.err
        if case == "row_encoding":
            assert connections == 0 and "exception=TypeError" in captured.err
    elif case.startswith("inspect_"):
        assert pipeline_store.main(args) == 0
        receipt = json.loads(capsys.readouterr().out)
        assert receipt["group_exists"] is (case == "inspect_existing")
        assert receipt["verified_rows"] == int(case == "inspect_existing")
        assert receipt["feature_columns"] == 230 and receipt["hosted_writes"] == 0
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


class DatasetError(Exception):
    def __init__(self, status_code, error_code):
        super().__init__("private credential and signed URL")
        self.response = SimpleNamespace(status_code=status_code)
        self.error_code = error_code


@pytest.fixture
def pilot(tmp_path, monkeypatch):
    first = datetime(2026, 12, 24, 10, tzinfo=UTC)
    states = SimpleNamespace(
        files={},
        folders={prospective.PILOT_DATASET},
        requests=[],
        writes=[],
        reads=[],
        logins=0,
        lookup_error=None,
        interrupt=False,
        bad_stream=None,
    )
    monkeypatch.setenv("HOPSWORKS_HOST", prospective.PILOT_HOST)
    monkeypatch.setenv("HOPSWORKS_PROJECT", prospective.PILOT_PROJECT)
    monkeypatch.setitem(
        sys.modules,
        "hopsworks_common.client.exceptions",
        SimpleNamespace(RestAPIError=DatasetError),
    )

    def connect():
        states.logins += 1
        connection = states.logins

        def request(method, route, *, timeout, stream=False, query_params=None):
            assert method == "GET" and route[:3] == ["project", 123, "dataset"] and timeout == 15
            path = route[-1]
            if states.lookup_error is not None:
                raise states.lookup_error
            if stream:
                assert route[3:-1] == ["download", "with_auth"] and query_params == {
                    "type": "DATASET"
                }
                states.reads.append(connection)
                data = states.files[path] if states.bad_stream is None else states.bad_stream
                return Response(data)
            if path in states.folders:
                return {"attributes": {"size": 0}}
            if path not in states.files:
                raise DatasetError(400, 110018)
            return {"attributes": {"size": len(states.files[path])}}

        def upload(path, parent, *, overwrite, simultaneous_chunks, max_chunk_retries):
            assert not overwrite and simultaneous_chunks == 1 and max_chunk_retries == 0
            target = f"{parent}/{Path(path).name}"
            assert target not in states.files and parent in states.folders
            states.writes.append(target)
            states.files[target] = Path(path).read_bytes()
            if states.interrupt:
                raise ConnectionError("private credential and signed URL")

        api = SimpleNamespace(mkdir=states.folders.add, upload=upload)
        return api, SimpleNamespace(_project_id=123, _send_request=request)

    class Response:
        def __init__(self, value):
            self.value = value

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def iter_content(self, *, chunk_size):
            assert chunk_size <= 64 * 1024
            yield self.value

        def read(self, size):
            assert size == open_meteo.CAPTURE_RESPONSE_LIMIT + 1
            return self.value[:size]

    def fetch(url, *, timeout):
        assert timeout == 15
        source = next(item for item in operational.LIVE_SOURCES if url.startswith(item.endpoint))
        data = json.dumps(payload(source, operational._window(first)), indent=2, ensure_ascii=False)
        wire = (data + "\n").encode()
        states.requests.append((source.name, wire))
        return Response(wire)

    monkeypatch.setattr(prospective, "_connect", connect)
    monkeypatch.setattr(open_meteo, "urlopen", fetch)

    def phase(name, *, slot=first, now=None, work=tmp_path, expected=None):
        args = SimpleNamespace(
            dataset=prospective.PILOT_DATASET,
            slot=slot,
            first_slot=first,
            phase=name,
            work=work,
            expected_sha256=expected,
        )
        clock = clock_after(slot if now is None else now)
        return prospective.capture(args, clock=clock)

    return first, states, phase


def test_prospective_slots_preserve_bytes_timing_and_replay(tmp_path, pilot):
    first, stores, phase = pilot
    for slot in (first, first + HOUR):
        work = tmp_path / f"hour-{slot.hour}"
        reads_before = len(stores.reads)
        assert phase("inspect", slot=slot, work=work)["storage"] == "absent"
        collect = phase("collect", slot=slot, work=work)
        assert len(stores.reads) == reads_before
        result = phase("store", slot=slot, work=work)
        assert result["storage"] == "verified_upload" and result["sha256"] == collect["sha256"]
        assert stores.reads[-1] == stores.logins
        assert len(stores.reads) == reads_before + 1
        encoded = stores.files[stores.writes[-1]]
        bundle = json.loads(encoded)
        assert sha256(encoded).hexdigest() == result["sha256"]
        for source, wire in stores.requests[-2:]:
            record = json.loads(base64.b64decode(bundle["files"][f"{source}.json"]))
            assert base64.b64decode(record["response_body_base64"]) == wire
            assert record["response_sha256"] == sha256(wire).hexdigest()
            assert (
                record["acquired_at_utc"] == record["available_at_utc"] == record["received_at_utc"]
            )
            assert record["provider_run_utc"] is None
            assert (
                slot
                <= timestamp(record["request_started_at_utc"])
                < timestamp(record["received_at_utc"])
            )
            assert timestamp(record["received_at_utc"]) <= timestamp(collect["issued_at_utc"])
            assert (
                timestamp(collect["issued_at_utc"])
                <= timestamp(collect["prepared_at_utc"])
                < slot + HOUR
            )
    prior = sha256(stores.files[stores.writes[0]]).hexdigest()
    reuse = phase("inspect", now=first + 2 * HOUR, work=tmp_path / "replay", expected=prior)
    assert reuse["storage"] == "verified_reuse" and reuse["sha256"] == prior
    assert not reuse["upload_attempted"] and len(stores.writes) == 2 and len(stores.requests) == 4


@pytest.mark.parametrize(
    "fault", ["conflict", "interrupt", "short_read", "excess_read", "altered_read"]
)
def test_prospective_storage_stops_without_overwriting(tmp_path, pilot, fault):
    first, stores, phase = pilot
    phase("inspect")
    digest = phase("collect")["sha256"]
    path = f"{prospective.PILOT_DATASET}/{key(first, 'capture.json')}"
    if fault == "conflict":
        stores.files[path] = b"conflicting evidence"
    elif fault == "interrupt":
        stores.interrupt = True
    elif fault == "short_read":
        stores.bad_stream = b"short readback"
    elif fault == "excess_read":
        stores.bad_stream = (tmp_path / "capture.json").read_bytes() + b"extra"
    else:
        stores.bad_stream = (tmp_path / "capture.json").read_bytes()[:-1] + b"?"
    with pytest.raises(feature_store.StoreFailure):
        phase("store")
    report = json.loads((tmp_path / "store.json").read_bytes())
    assert report["storage"] == "unverified" and "private credential" not in report["failure"]
    if fault == "conflict":
        assert stores.files[path] == b"conflicting evidence" and stores.writes == []
    else:
        assert sha256(stores.files[path]).hexdigest() == digest and stores.writes == [path]
    if fault == "interrupt":
        replay = phase("inspect", now=first + HOUR, work=tmp_path / "replay", expected=digest)
        assert replay["storage"] == "verified_reuse" and stores.writes == [path]


@pytest.mark.parametrize(("status", "code"), [(401, 110018), (404, 999999), (429, None)])
def test_prospective_lookup_errors_are_not_absence(pilot, status, code):
    _, stores, phase = pilot
    stores.lookup_error = DatasetError(status, code)
    with pytest.raises(feature_store.StoreFailure, match="stage=capture_lookup"):
        phase("inspect")
    assert stores.writes == stores.requests == []


def test_prospective_admission_rejects_early_expired_and_unapproved_slots(tmp_path, pilot):
    first, stores, phase = pilot
    with pytest.raises(feature_store.StoreFailure, match="stage=capture_scope"):
        phase("inspect", now=first - HOUR)
    with pytest.raises(feature_store.StoreFailure, match="stage=capture_scope"):
        phase("inspect", slot=first + 2 * HOUR)
    with pytest.raises(feature_store.StoreFailure, match="stage=capture_window"):
        phase("inspect", now=first + HOUR)
    with pytest.raises(feature_store.StoreFailure, match="stage=capture_admission"):
        phase("collect", work=tmp_path / "not-admitted")
    assert stores.logins == 1 and stores.requests == stores.writes == []


def test_prospective_slot_expiring_after_preflight_never_calls_providers(pilot):
    first, stores, phase = pilot
    phase("inspect")
    with pytest.raises(feature_store.StoreFailure, match="stage=capture_collection"):
        phase("collect", now=first + HOUR)
    assert stores.requests == stores.writes == []


def test_prospective_workflow_is_manual_protected_and_credential_separated():
    path = Path(__file__).resolve().parents[2] / ".github/workflows/capture-hourly.yml"
    workflow = yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    assert set(workflow["on"]) == {"workflow_dispatch"}
    assert workflow["on"]["workflow_dispatch"]["inputs"]["confirmed"]["default"] == "false"
    job = workflow["jobs"]["capture"]
    assert set(map(str.strip, job["if"].split("&&"))) == {
        "github.event_name == 'workflow_dispatch'",
        "github.ref == 'refs/heads/main'",
        "inputs.confirmed",
    }
    assert job["environment"] == "atmosiq-operations" and job["timeout-minutes"] == "25"
    assert workflow["permissions"] == {"contents": "read"}
    assert workflow["concurrency"]["group"] == "atmosiq-hosted-lahore"
    _, _, install, inspect, collect, store, _ = job["steps"]
    for step in (inspect, store):
        assert step["env"]["HOPSWORKS_API_KEY"] == "${{ secrets.HOPSWORKS_CAPTURE_API_KEY }}"
    for step in (collect, store):
        assert step["if"] == "steps.inspect.outputs.storage == 'absent'"
    assert "env" not in collect
    assert "--require-hashes -r requirements/store-linux.txt" in install["run"]
    assert "--require-hashes -r requirements/forecast-linux.txt" in collect["run"]
