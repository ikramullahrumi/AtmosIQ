import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep

import pytest

from atmosiq import snapshot_transport
from atmosiq.dashboard_data import SnapshotReader, cache_lifetime, demo_snapshot, live_snapshot
from atmosiq.publication import LIMIT, canonical, digest, envelope, load
from atmosiq.time import LOCAL_TIME, timestamp


def live_fixture():
    value = demo_snapshot()
    value["mode"] = "live"
    value["issue"]["portfolio_version"] = "b" * 64
    issue = value["issue"]["issue_time"]
    for row in value["forecasts"]:
        if row["status"] == "fallback":
            row["model"] = "cams_live" if row["output"] == "us_aqi" else "gfs_live"
            row["model_version"] = "fixture-provider-v1"
            row["method"] = "provider_fallback"
            available = timestamp(issue).strftime("%Y-%m-%dT%H:%M:%SZ")
            row["provenance"] = [f"{row['model']}:{available}:{'a' * 64}"]
        else:
            row.update(
                model="random_forest",
                model_version="a" * 64,
                method="trained_model",
                provenance=["model:training"],
            )
    for row in value["current"]:
        row["source"] = "cams_live" if row["output"] == "us_aqi" else "gfs_live"
    return value


def test_demo_is_explicit_and_has_all_192_keys(tmp_path, monkeypatch):
    value = demo_snapshot()
    assert value["mode"] == "demo"
    assert value["issue"]["health"] == "degraded"
    assert len({(row["output"], row["horizon"]) for row in value["forecasts"]}) == 192
    path = tmp_path / "snapshot.json"
    path.write_bytes(canonical(envelope(value)))
    monkeypatch.setenv("ATMOSIQ_SNAPSHOT", str(path))
    with pytest.raises(ValueError, match="demonstration"):
        live_snapshot()


def test_live_gaps_and_local_timezone_are_preserved(tmp_path, monkeypatch):
    value = live_fixture()
    value["issue"].update(health="unavailable", state="incomplete")
    row = value["forecasts"][0]
    row.update(
        status="unavailable",
        value=None,
        model="random_forest",
        model_version="a" * 64,
        method="trained_model",
        provenance=[],
        fallback_reason=None,
    )
    path = tmp_path / "snapshot.json"
    path.write_bytes(canonical(envelope(value)))
    monkeypatch.setenv("ATMOSIQ_SNAPSHOT", str(path))
    loaded = live_snapshot()
    assert loaded["forecasts"][0]["value"] is None
    origin = timestamp(loaded["issue"]["issue_time"])
    first = timestamp(loaded["forecasts"][0]["valid_time"]).astimezone(LOCAL_TIME)
    assert first - origin == timedelta(hours=1)
    assert first.utcoffset() == timedelta(hours=5)
    monkeypatch.setenv("ATMOSIQ_SNAPSHOT", str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError):
        live_snapshot()


def test_mismatched_digest_duplicate_key_and_false_health_fail():
    value = demo_snapshot()
    wrapped = envelope(value)
    wrapped["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="checksum"):
        load(canonical(wrapped))
    value["forecasts"].append(value["forecasts"][0])
    with pytest.raises(ValueError, match="row"):
        envelope(value)
    value["forecasts"].pop()
    value["issue"]["health"] = "healthy"
    with pytest.raises(ValueError, match="fallback"):
        envelope(value)


def test_overview_empty_state_and_demo_render(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.delenv("ATMOSIQ_SNAPSHOT", raising=False)
    app = AppTest.from_file(
        Path(__file__).resolve().parents[2] / "dashboard.py", default_timeout=45
    )
    app.run()
    assert not app.exception
    assert "No live publication endpoint is configured." in app.warning[0].value
    assert app.sidebar.button[0].disabled
    assert len(app.metric) == 0
    app.sidebar.radio(key="mode").set_value("Demonstration").run()
    assert not app.exception
    assert "synthetic" in app.info[0].value
    assert len(app.metric) == 4


def test_stale_live_snapshot_is_visible_and_never_replaced(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    content = live_fixture()
    for section, keys in (
        ([content], ("generated_at",)),
        ([content["issue"]], ("issue_time", "cutoff")),
        (content["current"], ("valid_time", "acquired_at", "available_at")),
        (content["forecasts"], ("valid_time", "issue_time")),
        (content["activity"], ("recorded_at", "issue")),
    ):
        for row in section:
            for key in keys:
                row[key] = (timestamp(row[key]) - timedelta(hours=3)).isoformat()
    available = timestamp(content["issue"]["cutoff"]).strftime("%Y-%m-%dT%H:%M:%SZ")
    for row in content["forecasts"]:
        if row["status"] == "fallback":
            row["provenance"] = [f"{row['model']}:{available}:{'a' * 64}"]
    path = tmp_path / "stale.json"
    path.write_bytes(canonical(envelope(content)))
    monkeypatch.setenv("ATMOSIQ_SNAPSHOT", str(path))
    app = AppTest.from_file(
        Path(__file__).resolve().parents[2] / "dashboard.py",
        default_timeout=45,
    ).run()
    assert not app.exception
    assert any("publication is stale" in item.value for item in app.warning)
    assert not any("Demonstration mode" in item.value for item in app.info)
    assert app.metric[0].value == "19.4 °C"


def test_live_refresh_reads_replaced_or_unavailable_publication(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    path = tmp_path / "publication.json"
    monkeypatch.setenv("ATMOSIQ_SNAPSHOT", str(path))
    content = live_fixture()
    path.write_bytes(canonical(envelope(content)))
    app = AppTest.from_file(
        Path(__file__).resolve().parents[2] / "dashboard.py", default_timeout=45
    ).run()
    assert app.metric[0].value == "19.4 °C"

    next(row for row in content["current"] if row["output"] == "temperature_2m")["value"] = 26
    content["issue"].update(health="unavailable", state="incomplete")
    content["forecasts"] = content["forecasts"][:3]
    path.write_bytes(canonical(envelope(content)))
    app.sidebar.button[0].click().run()
    assert not app.exception
    assert app.metric[0].value == "19.4 °C"
    assert "cached publication" in app.info[0].value
    assert "3 of 192 forecast values" in app.warning[0].value

    path.unlink()
    app.sidebar.button[0].click().run()
    assert not app.exception
    assert app.metric[0].value == "19.4 °C"
    assert "could not be loaded" in app.warning[0].value


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("forecasts", "provenance", 17),
        ("forecasts", "provenance", []),
        ("forecasts", "model", "gfs_live"),
        ("forecasts", "method", "trained_model"),
        ("forecasts", "model_version", ""),
        ("forecasts", "fallback_reason", None),
        ("forecasts", "unit", "invalid"),
        ("forecasts", "valid_time", "2001-01-01T01:00:00Z"),
        ("forecasts", "issue_time", "2001-01-01T00:00:00Z"),
        ("current", "record_type", "observation"),
        ("current", "valid_time", "2001-01-01T00:00:00Z"),
        ("current", "available_at", "2099-01-01T00:00:00Z"),
        ("activity", "issue", "2099-01-01T00:00:00Z"),
        ("activity", "recorded_at", "2099-01-01T00:00:00Z"),
    ],
)
def test_contradictory_bound_envelope_is_rejected(section, field, value):
    content = live_fixture()
    content[section][0][field] = value
    with pytest.raises(ValueError):
        load(canonical({"schema_version": 2, "sha256": digest(content), "content": content}))


def test_valid_historical_activity_and_legacy_readback():
    content = live_fixture()
    event = content["activity"][0]
    event["run_id"] = "past-run"
    for key in ("issue", "recorded_at"):
        event[key] = (timestamp(event[key]) - timedelta(hours=2)).isoformat()
    assert load(canonical(envelope(content))) == content
    for row in content["forecasts"]:
        del row["issue_time"], row["method"]
    for row in content["current"]:
        del row["available_at"]
    assert load(canonical({"schema_version": 1, "sha256": digest(content), "content": content}))


@pytest.mark.parametrize(
    ("output", "value"),
    [
        ("rain_probability", 1.5),
        ("precipitation", -0.1),
        ("relative_humidity_2m", 101),
        ("wind_speed_10m", -1),
        ("uv_index", -1),
        ("us_aqi", -1),
        ("wind_direction_10m", 360),
    ],
)
@pytest.mark.parametrize("section", ["current", "forecasts"])
def test_domain_bounds_apply_to_producer_and_reader(output, value, section):
    content = live_fixture()
    row = next(row for row in content[section] if row["output"] == output)
    row["value"] = value
    with pytest.raises(ValueError):
        envelope(content)
    with pytest.raises(ValueError):
        load(canonical({"schema_version": 2, "content": content, "sha256": digest(content)}))


def test_historical_alert_remains_readable_and_unknown_category_fails():
    content = live_fixture()
    alert = next(event for event in content["activity"] if event["kind"] == "alert")
    alert["run_id"] = "historical-advisory"
    for field in ("issue", "recorded_at"):
        alert[field] = (timestamp(alert[field]) - timedelta(hours=3)).isoformat()
    alert["record"]["triggers"] = [dict(trigger) for trigger in alert["record"]["triggers"]]
    for trigger in alert["record"]["triggers"]:
        trigger["valid_time"] = (timestamp(trigger["valid_time"]) - timedelta(hours=3)).isoformat()
    assert load(canonical(envelope(content))) == content
    alert["record"]["category"] = "unrecognized"
    with pytest.raises(ValueError, match="advisory"):
        envelope(content)


def test_version_two_requires_a_pinned_model_generation():
    content = live_fixture()
    row = next(row for row in content["forecasts"] if row["method"] == "trained_model")
    row["model_version"] = "latest"
    with pytest.raises(ValueError, match="model version"):
        envelope(content)


def test_future_legacy_recording_is_rejected_at_read_time(tmp_path):
    content = live_fixture()
    content["activity"][0]["recorded_at"] = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
    path = tmp_path / "future.json"
    path.write_bytes(
        canonical({"schema_version": 1, "sha256": digest(content), "content": content})
    )
    with pytest.raises(ValueError, match="future"):
        live_snapshot(str(path))


def test_hosted_refresh_cooldown_expiry_partial_failure_and_recovery():
    starts = []
    now = 1.0
    first, partial, recovered = live_fixture(), live_fixture(), live_fixture()
    partial["issue"].update(state="incomplete", health="unavailable")
    partial["forecasts"] = partial["forecasts"][:5]
    results = iter([first, partial, ValueError("bad checksum"), recovered])

    def retrieve(source):
        starts.append((source, now))
        value = next(results)
        if isinstance(value, Exception):
            raise value
        return value

    reader = SnapshotReader("https://fixture.invalid", 30, loader=retrieve, clock=lambda: now)
    baseline = reader.read()
    assert reader.read().cached
    assert reader.read(refresh=True).cached
    now = 3.0
    pending = reader.read(refresh=True)
    assert pending.cached and pending.content is first and pending.incomplete_count == 5
    assert pending.retrieved_at == baseline.retrieved_at
    now = 32.0
    assert reader.read().incomplete_count == 5
    now = 33.0
    failure = reader.read()
    assert failure.error == "invalid" and failure.content is first and failure.cached
    assert reader.read().error == "invalid"
    now = 35.0
    assert reader.read(refresh=True).content is recovered
    assert [when for _, when in starts] == [1.0, 3.0, 33.0, 35.0]


def test_refresh_failure_without_cache_and_cold_partial():
    partial = live_fixture()
    partial["issue"].update(state="incomplete", health="unavailable")
    partial["forecasts"] = partial["forecasts"][:5]
    calls = []

    def receive(source):
        calls.append(source)
        if len(calls) == 2:
            return partial
        raise TimeoutError()

    reader = SnapshotReader("local", 30, loader=receive)
    result = reader.read(refresh=True)
    assert result.content is None and result.error == "deadline"
    assert reader.read().content is partial
    assert reader.read().content is None


def test_concurrent_hosted_retrieval_is_shared():
    calls = []
    started, release = Event(), Event()
    content = live_fixture()

    def retrieve(source):
        calls.append(source)
        started.set()
        assert release.wait(3)
        return content

    reader = SnapshotReader("https://fixture.invalid", 30, loader=retrieve, clock=lambda: 0)
    with ThreadPoolExecutor(max_workers=6) as workers:
        first = workers.submit(reader.read)
        assert started.wait(3)
        others = [workers.submit(reader.read, refresh=True) for _ in range(5)]
        release.set()
        assert first.result().content is content
        assert all(item.result().cached for item in others)
    assert len(calls) == 1


def test_invalid_json_and_size_limit(tmp_path):
    path = tmp_path / "invalid.json"
    path.write_bytes(b'{"content":')
    with pytest.raises(ValueError):
        live_snapshot(str(path))
    path.write_bytes(b"x" * (LIMIT + 1))
    with pytest.raises(ValueError, match="limit"):
        live_snapshot(str(path))


def test_https_reader_bounds_oversized_response(monkeypatch):
    class Response:
        length = None

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self, size):
            assert size == LIMIT + 1
            return b"x" * size

    class Opener:
        def open(self, request, *, timeout):
            assert request.get_header("Cache-control") == "no-cache" and timeout == 3
            return Response()

    from io import BytesIO

    monkeypatch.setattr(
        sys, "stdin", type("Input", (), {"buffer": BytesIO(b"https://example.org")})()
    )
    monkeypatch.setattr(snapshot_transport, "build_opener", lambda _: Opener())
    assert snapshot_transport.main() == 2


def test_deadline_for_continuously_streaming_response():
    requests = []

    class TricklingResponse(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            self.send_response(200)
            self.end_headers()
            try:
                for _ in range(160):
                    self.wfile.write(b"x")
                    self.wfile.flush()
                    sleep(0.05)
            except OSError:
                pass

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), TricklingResponse) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/snapshot"
            script = (
                "import sys; from urllib.request import urlopen; "
                "sys.stdout.buffer.write(urlopen(sys.argv[1], timeout=2).read(500))"
            )
            began = monotonic()
            with pytest.raises(TimeoutError, match="deadline"):
                snapshot_transport.run_reader([sys.executable, "-c", script, url], b"", seconds=4)
            elapsed = monotonic() - began
            assert 3.8 <= elapsed < 6
            assert requests == ["/snapshot"]
            print(f"Streaming request stopped after {elapsed:.3f} seconds")
        finally:
            server.shutdown()
            thread.join(timeout=3)


def test_cache_lifetime_is_bounded(monkeypatch):
    monkeypatch.delenv("ATMOSIQ_SNAPSHOT_CACHE_SECONDS", raising=False)
    assert cache_lifetime() == 30
    monkeypatch.setenv("ATMOSIQ_SNAPSHOT_CACHE_SECONDS", "999999")
    assert cache_lifetime() == 300
    monkeypatch.setenv("ATMOSIQ_SNAPSHOT_CACHE_SECONDS", "bad")
    assert cache_lifetime() == 30
