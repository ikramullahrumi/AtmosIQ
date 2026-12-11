import json
from datetime import UTC, date, datetime, timedelta
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

import pytest

from atmosiq.cli import main
from atmosiq.history import manifest
from atmosiq.ingestion import backfill
from atmosiq.ingestion.archive import manifest_path
from atmosiq.ingestion.hourly import UtcWindow
from atmosiq.ingestion.providers import open_meteo
from atmosiq.ingestion.providers.historical_sources import AQI, UV, WEATHER
from atmosiq.ingestion.storage import write_snapshot
from atmosiq.targets import historical_labels, load_archive

FIXTURES = Path(__file__).parents[1] / "fixtures"
DAY = date(2025, 1, 15)
WINDOW = UtcWindow(DAY, DAY)


def fixture(name):
    return json.loads((FIXTURES / f"open_meteo_lahore_{name}.json").read_text(encoding="utf-8"))


def sparse_payload(source, window):
    return {
        "latitude": 31.5,
        "longitude": 74.25,
        "utc_offset_seconds": 0,
        "hourly_units": {
            "time": "iso8601", **{key: spec[0] for key, spec in source.fields.items()}
        },
        "hourly": {
            "time": [f"{window.start_date}T00:00"],
            **{key: [0] for key in source.fields},
        },
    }


def test_alignment_distinguishes_missing_null_and_zero(tmp_path, monkeypatch):
    weather = fixture("era5")
    weather["hourly"]["rain"] = [0, None, 0.1, 0.05, *([0] * 20)]
    weather["hourly_units"]["rain"] = "mm"
    payloads = {WEATHER.name: weather, UV.name: fixture("uv"), AQI.name: fixture("aqi")}
    monkeypatch.setattr(backfill, "fetch_hourly", lambda source, *a, **kw: payloads[source.name])

    result = backfill.collect_history(WINDOW, tmp_path, timeout=1)
    rows = result["records"]
    assert len({record["timestamp_utc"] for record in rows}) == len(rows) == 24
    assert rows[0]["timestamp_utc"] == "2025-01-15T00:00:00Z"
    assert (rows[0]["uv_index"], rows[0]["us_aqi"], rows[0]["rain_event"]) == (0, 150, 0)
    assert (rows[1]["uv_index"], rows[1]["us_aqi"], rows[1]["rain_event"]) == (None, None, None)
    assert (rows[2]["uv_index"], rows[2]["us_aqi"], rows[2]["rain_event"]) == (None, 167, 1)
    assert rows[3]["rain_event"] == 0
    assert result["units"]["uv_index"] == "dimensionless"
    assert result["units"]["us_aqi"] == "USAQI"
    assert result["field_sources"]["rain_event"] == WEATHER.name
    provenance = result["source_provenance"]
    assert provenance[UV.name][0]["record_type"] == "archived_forecast"
    assert provenance[UV.name][0]["grid_longitude"] == 74.41406
    assert provenance[AQI.name][0]["record_type"] == "modeled_aqi"
    assert provenance[AQI.name][0]["availability_time_utc"] is None
    assert provenance[AQI.name][0]["issue_time_utc"] is None

    report = result["coverage"]
    assert report["sources"][AQI.name]["duplicate_rows"] == 1
    assert report["sources"][AQI.name]["received_rows"] == 4
    assert report["sources"][AQI.name]["missing_hours_utc"][0] == "2025-01-15T01:00:00Z"
    assert report["variables"]["uv_index"] == {
        "expected_hours": 24,
        "retrieved_hours": 3,
        "non_null_hours": 2,
        "null_values_in_retrieved_hours": 1,
        "coverage_percent": 8.33,
        "earliest_non_null_utc": "2025-01-15T00:00:00Z",
        "latest_non_null_utc": "2025-01-15T03:00:00Z",
    }
    assert report["alignment"]["hours_with_all_variables"] == 2
    assert report["alignment"]["hours_by_source_count"] == {"0": 0, "1": 20, "2": 2, "3": 2}


@pytest.mark.parametrize(("source", "field"), [(UV, "uv_index"), (AQI, "us_aqi")])
def test_uv_and_aqi_contract_reject_wrong_units(source, field):
    payload = sparse_payload(source, WINDOW)
    payload["hourly_units"][field] = "wrong"
    with pytest.raises(ValueError, match="must declare unit"):
        open_meteo.normalize_hourly(payload, WINDOW, source, input_mode="fixture")


def test_resume_reuses_good_chunks_and_preserves_output_on_failure(tmp_path, monkeypatch, capsys):
    checkpoints = tmp_path / "chunks"
    output = tmp_path / "history.json"
    write_snapshot(output, {"prior": True})
    previous = output.read_bytes()
    failed = (UV.name, DAY + timedelta(days=7))
    calls = []
    should_fail = True

    def fetch(source, window, timeout, *, retries):
        key = source.name, window.start_date
        calls.append(key)
        assert timeout > 0 and retries == 2
        if should_fail and key == failed:
            raise ValueError("temporary provider failure")
        return sparse_payload(source, window)

    monkeypatch.setattr(backfill, "fetch_hourly", fetch)
    args = [
        "backfill", "--start", str(DAY), "--end", str(DAY + timedelta(days=7)),
        "--checkpoint-dir", str(checkpoints), "--output", str(output),
    ]
    assert main(args) == 1
    assert "temporary provider failure" in capsys.readouterr().err
    assert output.read_bytes() == previous
    assert len(list(checkpoints.rglob("*.json"))) == 3
    earlier_calls = calls[:-1]

    should_fail = False
    calls.clear()
    output = tmp_path / "resumed.json"
    assert main([*args, "--output", str(output)]) == 0
    assert len(calls) == 3 and calls[0] == failed
    assert not set(earlier_calls).intersection(calls)
    snapshot = output.read_bytes()
    result = json.loads(snapshot)
    assert len(result["records"]) == 192
    assert result["coverage"]["alignment"]["hours_with_all_variables"] == 2
    calls.clear()
    assert main([*args, "--output", str(output), "--cache-only"]) == 0
    assert calls == []
    assert output.read_bytes() == snapshot


def _read(path):
    return json.loads(path.read_bytes())


def _archive_args(tmp_path, *, output="archive.json", days=1):
    return [
        "backfill", "--start", str(DAY), "--end", str(DAY + timedelta(days=days - 1)),
        "--checkpoint-dir", str(tmp_path / "checkpoints"),
        "--output", str(tmp_path / output), "--request-log", str(tmp_path / "requests.tsv"),
    ]


def _complete_payload(source, window):
    raw = sparse_payload(source, window)
    hours = list(window.hours())
    raw["hourly"]["time"] = [hour.isoformat() for hour in hours]
    for field in source.fields:
        raw["hourly"][field] = [0] * len(hours)
    return raw


def test_archive_identity_survives_zero_request_replays_and_reconstruction(tmp_path, monkeypatch):
    acquired = datetime(2026, 12, 9, tzinfo=UTC)
    current = acquired

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return current

    requests = []

    def fetch(source, window, *args, **options):
        requests.append(source.name)
        return _complete_payload(source, window)

    monkeypatch.setattr(backfill, "datetime", Clock)
    monkeypatch.setattr(backfill, "fetch_hourly", fetch)
    args = _archive_args(tmp_path)
    assert main(args) == 0
    history = tmp_path / "archive.json"
    sidecar = manifest_path(history)
    saved = sidecar.read_bytes()
    dataset, digest, cutoff = load_archive(history, sidecar)
    acquisition = _read(sidecar)["acquisition"]
    assert len(dataset["records"]) == 24
    assert cutoff == acquired
    assert acquisition["status"] == "complete"
    assert acquisition["completed_at_utc"] == acquired.isoformat()
    assert digest == acquisition["dataset_sha256"]
    assert len(acquisition["checkpoints"]) == 3
    checkpoints = tmp_path / "checkpoints"
    for item in acquisition["checkpoints"]:
        assert item["sha256"] == sha256((checkpoints / item["path"]).read_bytes()).hexdigest()
        assert item["source"]["model"]

    current += timedelta(days=2)
    replay = tmp_path / "replay.json"
    assert main([*args, "--cache-only"]) == 0
    assert main([*args, "--cache-only"]) == 0
    assert main(args) == 0
    assert main([*_archive_args(tmp_path, output=replay.name), "--cache-only"]) == 0
    assert requests == [WEATHER.name, UV.name, AQI.name]
    assert sidecar.read_bytes() == manifest_path(replay).read_bytes() == saved
    assert history.read_bytes() == replay.read_bytes()

    rollup = manifest(history, dataset, checkpoints, tmp_path / "requests.tsv")
    assert rollup["acquisition"] == acquisition
    assert [run["evidence"]["mode"] for run in rollup["acquisition_runs"]] == [
        "acquired", "verified", "verified", "replayed", "reconstructed"
    ]
    report_path = tmp_path / "report-manifest.json"
    write_snapshot(report_path, rollup)
    assert load_archive(history, report_path) == load_archive(replay, manifest_path(replay))
    labels = historical_labels(dataset, known_by=cutoff)
    assert all(
        label.status == "candidate_proxy" and not label.usable(current)
        for outputs in labels.values()
        for label in outputs.values()
    )


def test_archive_resume_binds_reused_receipts_with_actual_new_downloads(tmp_path, monkeypatch):
    first = datetime(2026, 12, 9, tzinfo=UTC)
    current = first

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return current

    def fetch(source, window, *args, **options):
        if current == first and source is UV:
            raise OSError("temporary provider failure")
        return _complete_payload(source, window)

    monkeypatch.setattr(backfill, "datetime", Clock)
    monkeypatch.setattr(backfill, "fetch_hourly", fetch)
    args = _archive_args(tmp_path)
    history = tmp_path / "archive.json"
    sidecar = manifest_path(history)
    assert main(args) == 1
    assert not history.exists() and not sidecar.exists()
    retained = next((tmp_path / "checkpoints" / WEATHER.name).glob("*.json"))
    previous = retained.read_bytes()
    current += timedelta(hours=1)
    assert main(args) == 0
    assert retained.read_bytes() == previous
    dataset, _, cutoff = load_archive(history, sidecar)
    assert cutoff == current
    acquisition = _read(sidecar)["acquisition"]
    assert {item["retrieved_at_utc"] for item in acquisition["checkpoints"]} == {
        first.isoformat(), current.isoformat()
    }
    rollup = manifest(history, dataset, tmp_path / "checkpoints", tmp_path / "requests.tsv")
    first_run, resumed = rollup["acquisition_runs"]
    assert first_run["status"] == "interrupted"
    assert first_run["evidence"] == {"downloaded": 1, "reused": 0}
    assert resumed["evidence"] == {
        "mode": "resumed", "downloaded": 2, "reused": 1, "acquisition_id": acquisition["id"],
    }


def test_changed_checkpoint_generations_preserve_existing_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(backfill, "fetch_hourly", _complete_fixture)
    args = _archive_args(tmp_path)
    assert main(args) == 0
    history = tmp_path / "archive.json"
    sidecar = manifest_path(history)
    data, original = history.read_bytes(), sidecar.read_bytes()
    checkpoints = tmp_path / "checkpoints"
    changed = next((checkpoints / AQI.name).glob("*.json"))
    changed.write_bytes(changed.read_bytes() + b"\n")
    assert main([*args, "--cache-only"]) == 1
    assert (history.read_bytes(), sidecar.read_bytes()) == (data, original)
    with pytest.raises(ValueError, match="checkpoint differs"):
        manifest(history, _read(history), checkpoints, tmp_path / "requests.tsv")
    reconstruction = tmp_path / "reconstruction.json"
    assert main([*_archive_args(tmp_path, output=reconstruction.name), "--cache-only"]) == 0
    generation = _read(manifest_path(reconstruction))["acquisition"]
    assert generation["id"] != json.loads(original)["acquisition"]["id"]
    assert reconstruction.read_bytes() == data

    changed_payload = _read(changed)
    changed_payload["payload"]["hourly"]["us_aqi"][0] = 150
    write_snapshot(changed, changed_payload)
    assert main([*args, "--cache-only"]) == 1
    revised = tmp_path / "revised.json"
    assert main([*_archive_args(tmp_path, output=revised.name), "--cache-only"]) == 0
    revised_acquisition = _read(manifest_path(revised))["acquisition"]
    assert revised_acquisition["id"] != generation["id"]
    assert revised_acquisition["dataset_sha256"] != generation["dataset_sha256"]
    assert (history.read_bytes(), sidecar.read_bytes()) == (data, original)


def _complete_fixture(source, window, *args, **kwargs):
    return _complete_payload(source, window)


def test_legacy_checkpoint_without_receipt_time_remains_unknown(tmp_path, monkeypatch):
    monkeypatch.setattr(backfill, "fetch_hourly", _complete_fixture)
    assert main(_archive_args(tmp_path)) == 0
    path = next((tmp_path / "checkpoints" / AQI.name).glob("*.json"))
    cached = _read(path)
    del cached["retrieved_at_utc"]
    write_snapshot(path, cached)
    restored = tmp_path / "restored.json"
    assert main([*_archive_args(tmp_path, output=restored.name), "--cache-only"]) == 0
    sidecar = manifest_path(restored)
    assert load_archive(restored, sidecar)[2] is None
    assert _read(sidecar)["acquisition"]["timing_evidence"] == "unknown_checkpoint_receipts"


def test_consumer_rejects_invalid_archive_bindings(tmp_path, monkeypatch):
    monkeypatch.setattr(backfill, "fetch_hourly", _complete_fixture)
    assert main(_archive_args(tmp_path)) == 0
    history = tmp_path / "archive.json"
    metadata = _read(manifest_path(history))
    sidecar = tmp_path / "altered.json"
    original = metadata["acquisition"]
    first, *rest = original["checkpoints"]
    for changes in (
        {"completed_at_utc": "2026-12-10T01:00:00Z"},
        {"id": "wrong"},
        {"checkpoints": []},
        {"checkpoints": [{**first, "sha256": "?"}, *rest]},
        {"version": -1},
    ):
        write_snapshot(sidecar, {**metadata, "acquisition": {**original, **changes}})
        with pytest.raises(ValueError, match="archive"):
            load_archive(history, sidecar)
    write_snapshot(sidecar, {})
    with pytest.raises(ValueError, match="differs from"):
        load_archive(history, sidecar)


def test_failed_download_preserves_published_archive_and_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(backfill, "fetch_hourly", _complete_fixture)
    args = _archive_args(tmp_path)
    assert main(args) == 0
    history = tmp_path / "archive.json"
    sidecar = manifest_path(history)
    published = history.read_bytes(), sidecar.read_bytes()
    path = next((tmp_path / "checkpoints" / AQI.name).glob("*.json"))
    path.rename(path.with_suffix(".saved"))

    def fail(*args, **kwargs):
        raise OSError("injected provider outage")

    monkeypatch.setattr(backfill, "fetch_hourly", fail)
    assert main(args) == 1
    assert (history.read_bytes(), sidecar.read_bytes()) == published
    assert len(load_archive(history, sidecar)[0]["records"]) == 24


def test_cache_only_refuses_to_download_missing_chunk(tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("cache-only requested the network")

    monkeypatch.setattr(backfill, "fetch_hourly", unexpected)
    with pytest.raises(ValueError, match="missing checkpoint"):
        backfill.collect_history(WINDOW, tmp_path, timeout=1, cache_only=True)


def test_provider_retries_timeout_and_sends_model_parameters(monkeypatch):
    calls = []
    delays = []

    def fetch(url, timeout):
        calls.append(url)
        assert timeout == 3
        if len(calls) == 1:
            raise TimeoutError("temporary timeout")
        return BytesIO((FIXTURES / "open_meteo_lahore_uv.json").read_bytes())

    monkeypatch.setattr(open_meteo, "urlopen", fetch)
    monkeypatch.setattr(open_meteo, "sleep", delays.append)
    assert open_meteo.fetch_hourly(UV, WINDOW, 3, retries=2) == fixture("uv")
    assert len(calls) == 2 and delays == [1]
    assert parse_qs(urlsplit(calls[0]).query)["models"] == ["gfs_seamless"]
    aqi_url = urlsplit(open_meteo.request_url(AQI, WINDOW))
    assert parse_qs(aqi_url.query)["domains"] == ["cams_global"]


def test_permanent_http_error_does_not_retry(monkeypatch):
    def fetch(url, timeout):
        raise HTTPError(url, 400, "Bad request", None, None)

    monkeypatch.setattr(open_meteo, "urlopen", fetch)
    monkeypatch.setattr(open_meteo, "sleep", lambda delay: pytest.fail("HTTP 400 was retried"))
    with pytest.raises(ValueError, match="HTTP 400"):
        open_meteo.fetch_hourly(AQI, WINDOW, 1, retries=2)
