import json
from datetime import date
from io import BytesIO
from pathlib import Path
from urllib.error import URLError
from urllib.parse import parse_qs, urlsplit

import pytest

from atmosiq.cli import main
from atmosiq.ingestion.hourly import UtcWindow
from atmosiq.ingestion.providers import open_meteo

FIXTURE = Path(__file__).parents[1] / "fixtures" / "open_meteo_lahore_era5.json"
DAY = date(2025, 1, 15)
WINDOW = UtcWindow(DAY, DAY)


@pytest.fixture
def payload():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_normalization_and_provenance(payload):
    data = open_meteo.normalize_archive(payload, WINDOW, input_mode="fixture")
    assert len(data["records"]) == 24
    assert data["records"][0] == {
        "timestamp_utc": "2025-01-15T00:00:00Z",
        "temperature_2m": 8.7,
        "relative_humidity_2m": 82,
        "precipitation": 0,
        "wind_speed_10m": 4.3,
        "wind_direction_10m": 312,
    }
    assert data["records"][-1]["timestamp_utc"] == "2025-01-15T23:00:00Z"
    assert data["location"]["display_timezone"] == "Asia/Karachi"
    assert data["location"]["longitude"] == 74.3587
    assert data["provenance"]["grid_longitude"] == 74.25
    assert data["provenance"]["provider"] == "Open-Meteo"
    assert data["provenance"]["model"] == "era5"
    assert data["provenance"]["record_type"] == "reanalysis"
    assert data["provenance"]["input_mode"] == "fixture"
    assert data["provenance"]["availability_time_utc"] is None
    assert data["units"]["wind_speed_10m"] == "km/h"


def test_identical_duplicate_and_out_of_order_timestamps(payload):
    for key, series in payload["hourly"].items():
        series.insert(0, f"{series[-1]}+00:00" if key == "time" else series[-1])
    data = open_meteo.normalize_archive(payload, WINDOW, input_mode="fixture")
    assert data["quality"]["received_rows"] == 25
    assert data["quality"]["duplicate_rows"] == 1
    assert len({row["timestamp_utc"] for row in data["records"]}) == 24
    assert data["records"][0]["timestamp_utc"] == "2025-01-15T00:00:00Z"


def test_gaps_and_nulls_are_distinct(payload):
    hourly = payload["hourly"]
    hourly["temperature_2m"][1] = None
    for series in hourly.values():
        del series[-1], series[5], series[0]
    data = open_meteo.normalize_archive(payload, WINDOW, input_mode="fixture")
    assert len(data["records"]) == 21
    assert data["quality"]["missing_hours_utc"] == [
        "2025-01-15T00:00:00Z", "2025-01-15T05:00:00Z", "2025-01-15T23:00:00Z"
    ]
    assert data["quality"]["incomplete_records"] == [
        {"timestamp_utc": "2025-01-15T01:00:00Z", "fields": ["temperature_2m"]}
    ]
    assert data["records"][0]["temperature_2m"] is None


@pytest.mark.parametrize(
    ("section", "key", "value", "message"),
    [
        ("hourly_units", "wind_speed_10m", "mph", "must declare unit"),
        ("hourly", "temperature_2m", [], "one value per timestamp"),
        ("hourly", "precipitation", None, "one value per timestamp"),
        (None, "utc_offset_seconds", 18000, "utc_offset_seconds=0"),
        (None, "latitude", True, "grid latitude must be numeric"),
        (None, "error", True, "successful Open-Meteo response"),
        (None, "hourly", [], "contain hourly and hourly_units objects"),
    ],
)
def test_invalid_provider_schema(payload, section, key, value, message):
    block = payload if section is None else payload[section]
    block[key] = value
    with pytest.raises(ValueError, match=message):
        open_meteo.normalize_archive(payload, WINDOW, input_mode="fixture")


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("time", "2025-01-15T00:00+05:00", "is not UTC"),
        ("time", "2025-01-15T00:30", "not on an hour boundary"),
        ("time", "2025-01-14T00:00Z", "outside the requested UTC window"),
        ("time", "not-a-timestamp", "invalid hourly timestamp"),
        ("wind_speed_10m", -0.1, "outside its accepted range"),
        ("relative_humidity_2m", 101, "outside its accepted range"),
        ("wind_direction_10m", 361, "outside its accepted range"),
        ("precipitation", "0", "must be numeric"),
        ("temperature_2m", float("nan"), "must be finite"),
    ],
)
def test_invalid_observation(payload, field, value, message):
    payload["hourly"][field][0] = value
    with pytest.raises(ValueError, match=message):
        open_meteo.normalize_archive(payload, WINDOW, input_mode="fixture")


def test_conflicting_duplicate_rejected(payload):
    payload["hourly"]["time"][1] = payload["hourly"]["time"][0]
    with pytest.raises(ValueError, match="conflicting duplicate timestamp"):
        open_meteo.normalize_archive(payload, WINDOW, input_mode="fixture")


def test_cli_replay_and_invalid_input_preserve_snapshot(tmp_path, monkeypatch, capsys):
    output = tmp_path / "artifacts" / "weather.json"
    monkeypatch.setenv("ATMOSIQ_OUTPUT", str(output))
    args = ["ingest", "--start", DAY.isoformat(), "--end", DAY.isoformat()]
    assert main([*args, "--fixture", str(FIXTURE)]) == 0
    first = output.read_bytes()
    assert main([*args, "--fixture", str(FIXTURE)]) == 0
    assert output.read_bytes() == first
    assert "24/24 hourly records" in capsys.readouterr().out
    invalid = tmp_path / "invalid.json"
    invalid.write_text("{", encoding="utf-8")
    assert main([*args, "--fixture", str(invalid)]) == 1
    assert output.read_bytes() == first
    assert "ingestion failed" in capsys.readouterr().err


def test_live_request_and_timeout_use_archive_contract(monkeypatch, tmp_path):
    def mock_urlopen(url, timeout):
        parsed = urlsplit(url)
        assert f"{parsed.scheme}://{parsed.netloc}{parsed.path}" == open_meteo.ARCHIVE_URL
        params = parse_qs(parsed.query)
        assert params["models"] == ["era5"]
        assert params["timezone"] == ["GMT"]
        assert params["precipitation_unit"] == ["mm"]
        assert params["start_date"] == params["end_date"] == [DAY.isoformat()]
        assert params["latitude"] == ["31.5204"]
        assert params["hourly"] == [",".join(open_meteo.FIELDS)]
        assert timeout == 4
        return BytesIO(FIXTURE.read_bytes())

    monkeypatch.setenv("ATMOSIQ_HTTP_TIMEOUT_SECONDS", "4")
    monkeypatch.setattr(open_meteo, "urlopen", mock_urlopen)
    output = tmp_path / "live.json"
    assert main([
        "ingest", "--live", "--start", DAY.isoformat(), "--end", DAY.isoformat(),
        "--output", str(output),
    ]) == 0
    assert json.loads(output.read_text(encoding="utf-8"))["provenance"]["input_mode"] == "live"


def test_provider_connection_error_is_actionable(monkeypatch):
    def unavailable(*args, **kwargs):
        raise URLError("connection failed")

    monkeypatch.setattr(open_meteo, "urlopen", unavailable)
    with pytest.raises(ValueError, match="could not reach Open-Meteo archive"):
        open_meteo.fetch_archive(WINDOW, timeout=1)
