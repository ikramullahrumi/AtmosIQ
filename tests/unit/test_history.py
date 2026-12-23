from datetime import date
from hashlib import sha256

from atmosiq.analysis import FIELDS
from atmosiq.history import AQI_COMPONENTS, assess_period, check_aqi_components, manifest
from atmosiq.ingestion.hourly import UtcWindow
from atmosiq.ingestion.providers.historical_sources import HISTORICAL_SOURCES
from atmosiq.ingestion.providers.open_meteo import request_url
from atmosiq.ingestion.storage import write_snapshot


def test_local_month_boundaries_and_aqi_episodes_preserve_utc_hours():
    dataset = {
        "window_utc": {"start_date": "2025-12-31", "end_date_inclusive": "2026-01-01"},
        "units": {field: spec[0] for field, spec in FIELDS.items()},
        "records": [
            {"timestamp_utc": "2025-12-31T18:00:00Z", "us_aqi": 501, "rain": 0},
            {"timestamp_utc": "2025-12-31T19:00:00Z", "us_aqi": 542, "rain": 0.1},
            {"timestamp_utc": "2025-12-31T21:00:00Z", "us_aqi": 511, "rain": None},
        ],
        "coverage": {
            "sources": {
                "cams_aqi": {
                    "missing_hours_utc": [
                        "2025-12-31T20:00:00Z",
                        "2025-12-31T22:00:00Z",
                        "2025-12-31T23:00:00Z",
                    ]
                }
            }
        },
    }
    result = assess_period(dataset)
    december, january = result["months"].values()
    assert (december["expected_hours"], january["expected_hours"]) == (19, 29)
    assert december["fields"]["rain"]["zeros"] == 1
    assert january["fields"]["rain"]["usable"] == 1
    assert not january["complete_calendar_month"]
    assert result["seasons"]["2026 winter"]["expected_hours"] == 48
    assert result["longest_source_gaps"]["cams_aqi"]["hours"] == 2
    events = result["aqi_above_500"]
    assert events["hours"] == 3
    assert [event["hours"] for event in events["episodes"]] == [2, 1]
    assert events["episodes"][0]["peak"] == 542


def test_manifest_counts_retries_and_retains_unknown_checkpoint_timing(tmp_path):
    day = date(2025, 1, 15)
    window = UtcWindow(day, day)
    checkpoints = tmp_path / "checkpoints"
    dataset = {
        "schema_version": 1,
        "window_utc": {"start_date": str(day), "end_date_inclusive": str(day)},
        "location": {"name": "Lahore"},
        "units": {field: spec[0] for field, spec in FIELDS.items()},
        "field_sources": {},
        "rain_event_definition": {},
        "coverage": {"expected_hours": 24},
        "records": [],
        "intended_use": "Retrospective analysis",
        "source_provenance": {
            source.name: [{"grid_latitude": 31.5, "grid_longitude": 74.5}]
            for source in HISTORICAL_SOURCES
        },
    }
    for source in HISTORICAL_SOURCES:
        cache = {"request_url": request_url(source, window), "payload": {}}
        if source.name != "gfs_uv":
            cache["retrieved_at_utc"] = "2026-12-09T01:00:00Z"
        write_snapshot(checkpoints / source.name / f"{day}_{day}.json", cache)
    path = tmp_path / "dataset.json"
    write_snapshot(path, dataset)
    log = tmp_path / "requests.tsv"
    log.write_text(
        f"10\tstart\t{day}\t{day}\n11\trequest\thttps://provider\n12\tinterrupted\n"
        f"20\tstart\t{day}\t{day}\n21\trequest\thttps://provider\n"
        "22\trequest\thttps://provider\n23\tcomplete\n",
        encoding="utf-8",
    )
    result = manifest(path, dataset, checkpoints, log)
    assert result["dataset_sha256"] == sha256(path.read_bytes()).hexdigest()
    assert result["request_attempts"] == 3
    assert result["elapsed_seconds"] == 5
    assert [run["status"] for run in result["acquisition_runs"]] == ["interrupted", "complete"]
    assert result["sources"]["gfs_uv"]["earliest_retrieval_utc"] is None
    assert result["sources"]["gfs_uv"]["checkpoints_without_retrieval_time"] == 1


def test_aqi_verification_requires_matching_grid_and_the_complete_component_maximum():
    hour = "2025-05-22T23:00"
    dataset = {
        "records": [{"timestamp_utc": f"{hour}:00Z", "us_aqi": 542}],
        "source_provenance": {
            "cams_aqi": [
                {
                    "start_date": "2025-05-22",
                    "end_date_inclusive": "2025-05-22",
                    "grid_latitude": 31.5,
                    "grid_longitude": 74.4,
                }
            ]
        },
    }
    response = {
        "latitude": 31.5,
        "longitude": 74.4,
        "utc_offset_seconds": 0,
        "hourly_units": {"time": "iso8601", **dict.fromkeys((*AQI_COMPONENTS, "us_aqi"), "USAQI")},
        "hourly": {"time": [hour], "us_aqi": [542], **{field: [100] for field in AQI_COMPONENTS}},
    }
    response["hourly"]["us_aqi_pm10"] = [542]
    result = check_aqi_components(dataset, response)[0]
    assert result["highest_components"] == ["us_aqi_pm10"]
    assert result["verified_component_maximum"]
    response["hourly"]["us_aqi_ozone"] = [None]
    assert not check_aqi_components(dataset, response)[0]["verified_component_maximum"]
    response["hourly"]["us_aqi_ozone"] = [100]
    response["longitude"] = 75
    assert not check_aqi_components(dataset, response)[0]["verified_component_maximum"]
    assert dataset["records"][0]["us_aqi"] == 542
