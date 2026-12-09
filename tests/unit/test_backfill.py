import json
from datetime import date, timedelta
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

import pytest

from atmosiq.cli import main
from atmosiq.ingestion import backfill
from atmosiq.ingestion.hourly import UtcWindow
from atmosiq.ingestion.providers import open_meteo
from atmosiq.ingestion.providers.historical_sources import AQI, UV, WEATHER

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
    output.write_text('{"prior":true}\n', encoding="utf-8")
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
    assert main(args) == 0
    assert len(calls) == 3 and calls[0] == failed
    assert not set(earlier_calls).intersection(calls)
    snapshot = output.read_bytes()
    result = json.loads(snapshot)
    assert len(result["records"]) == 192
    assert result["coverage"]["alignment"]["hours_with_all_variables"] == 2
    calls.clear()
    assert main([*args, "--cache-only"]) == 0
    assert calls == []
    assert output.read_bytes() == snapshot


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
