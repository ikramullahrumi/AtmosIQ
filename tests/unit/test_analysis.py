import gzip
from datetime import UTC, date, datetime, timedelta

import pytest

from atmosiq.analysis import (
    FIELDS,
    available_at_issue,
    circular_summary,
    compare_pm25,
    lag_correlation,
    profile,
    rain_events,
    timestamp,
)
from atmosiq.ingestion.hourly import UtcWindow, utc_key

DAY = date(2025, 1, 15)
START = datetime(2025, 1, 15, tzinfo=UTC)


@pytest.fixture
def snapshot():
    return {
        "window_utc": {"start_date": str(DAY), "end_date_inclusive": str(DAY)},
        "records": [],
        "units": {name: spec[0] for name, spec in FIELDS.items()},
        "source_provenance": {},
        "coverage": {},
    }


def test_aligns_utc_offsets_and_distinguishes_gaps_nulls_and_zero(snapshot):
    snapshot["records"] = [
        {"timestamp_utc": "2025-01-15T05:00+05:00", "rain": 0, "relative_humidity_2m": 101},
        {"timestamp_utc": "2025-01-15T01:00Z", "rain": None},
    ]
    audit = profile(snapshot)
    assert len(audit["missing_hours"]) == 22
    assert audit["fields"]["rain"]["zeros"] == 1
    assert audit["fields"]["rain"]["missing"] == 23
    assert audit["fields"]["relative_humidity_2m"]["invalid"] == [utc_key(START)]


def test_rejects_duplicate_hours_and_unit_mismatches(snapshot):
    snapshot["records"] = [{"timestamp_utc": utc_key(START)}] * 2
    with pytest.raises(ValueError, match="duplicate integrated hour"):
        profile(snapshot)
    snapshot["records"].pop()
    snapshot["units"]["rain"] = "in"
    with pytest.raises(ValueError, match="rain must use mm"):
        profile(snapshot)


def test_rain_thresholds_ignore_missing_hours():
    report = rain_events([0, 0.05, 0.1, 0.2, 1.0])
    assert report["hours"] == 5
    assert [item["events"] for item in report["thresholds_mm"].values()] == [4, 3, 2, 1]
    assert all(item["percent"] is None for item in rain_events([])["thresholds_mm"].values())


def test_circular_wind_wraps_north_and_excludes_calm_hours(snapshot):
    assert circular_summary([359, 1])["mean_degrees"] == 0
    assert circular_summary([90, 270])["mean_degrees"] is None
    snapshot["records"] = [
        {
            "timestamp_utc": utc_key(START + timedelta(hours=hour)),
            "wind_direction_10m": bearing,
            "wind_speed_10m": speed,
        }
        for hour, (bearing, speed) in enumerate([(359, 2), (1, 1), (180, 0.5)])
    ]
    wind = profile(snapshot)["wind"]
    assert wind["mean_degrees"] == 0
    assert wind["calm_hours"] == 1
    assert sum(wind["sectors"]) == 2


def test_issue_time_requires_publication_and_forecast_initialization():
    earlier = START - timedelta(hours=1)
    later = START + timedelta(hours=1)
    assert available_at_issue(START, START)
    assert available_at_issue(START, START, run=earlier, forecast=True)
    assert not available_at_issue(START, later, run=earlier, forecast=True)
    assert not available_at_issue(START, earlier, run=START, forecast=True)
    assert not available_at_issue(START, None)
    assert not available_at_issue(START, earlier, forecast=True)
    with pytest.raises(ValueError, match="timezone"):
        timestamp("2025-01-15T00:00")


def test_autocorrelation_does_not_bridge_gaps():
    series = {START + timedelta(hours=i): i for i in (0, 1, 3, 4, 5)}
    result = lag_correlation(series, 1)
    assert result["pairs"] == 3
    assert result["pearson_r"] == pytest.approx(1)
    assert lag_correlation(series, 24) == {"pairs": 0, "pearson_r": None}


def test_station_comparison_aligns_utc_and_matches_concentration_units(tmp_path):
    path = tmp_path / "location-test.csv.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write("location_id,sensors_id,datetime,parameter,units,value,lat,lon\n")
        handle.write("1,2,2025-01-15T05:00+05:00,pm25,µg/m³,40,31.5,74.3\n")
        handle.write("1,2,2025-01-15T07:00+05:00,pm25,µg/m³,50,31.5,74.3\n")
    cams = {
        "latitude": 31.5,
        "longitude": 74.4,
        "utc_offset_seconds": 0,
        "hourly_units": {"time": "iso8601", "pm2_5": "μg/m³"},
        "hourly": {"time": ["2025-01-15T00:00", "2025-01-15T01:00"], "pm2_5": [30, 20]},
    }
    result = compare_pm25(UtcWindow(DAY, DAY), [path], cams)
    assert result["station_hours"] == result["modeled_hours"] == 2
    assert result["pairs"] == 1
    assert result["first_pair_utc"] == utc_key(START)
    assert result["mean_bias"] == -10
    assert result["mae"] == 10
