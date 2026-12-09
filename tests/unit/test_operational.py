import json
from datetime import UTC, datetime, timedelta

import pytest

from atmosiq.cli import main
from atmosiq.features import captured_records, feature_row
from atmosiq.ingestion import operational
from atmosiq.ingestion.operational import HOUR, collect_hour

HOUR_UTC = datetime(2026, 12, 9, 10, tzinfo=UTC)


def clock_after(start):
    instant = start

    def clock():
        nonlocal instant
        now = instant
        instant += timedelta(seconds=1)
        return now

    return clock


def payload(source, window):
    return {
        "latitude": 31.5,
        "longitude": 74.4,
        "utc_offset_seconds": 0,
        "hourly_units": {
            "time": "iso8601",
            **{field: spec[0] for field, spec in source.fields.items()},
        },
        "hourly": {
            "time": [f"{window.start_date}T10:00", f"{window.start_date}T11:00"],
            **{field: [0, 0] for field in source.fields},
        },
    }


def test_two_consecutive_hours_and_replay_preserve_acquisition_evidence(tmp_path, monkeypatch):
    requests = []

    def fetch(source, window, timeout, *, retries):
        requests.append(source.name)
        assert timeout > 0 and retries == 2
        return payload(source, window)

    monkeypatch.setattr(operational, "fetch_hourly", fetch)
    first = collect_hour(tmp_path, clock=clock_after(HOUR_UTC))
    second_hour = HOUR_UTC + HOUR
    second = collect_hour(tmp_path, clock=clock_after(second_hour))
    assert second["issue_hour_utc"] == "2026-12-09T11:00:00Z"
    assert second["missed_hours_utc"] == []
    assert collect_hour(tmp_path, scheduled=HOUR_UTC, clock=clock_after(second_hour)) == first
    assert requests == ["gfs_live", "cams_live"] * 2
    captures = captured_records(tmp_path)
    assert len(captures) == 32
    assert all(record.field != "precipitation_probability" for record in captures)
    assert all(record.available_at == record.acquired_at for record in captures)
    assert all(record.provider_run is None for record in captures)
    cutoff = datetime.fromisoformat(second["issued_at_utc"])
    values = feature_row(captures, second_hour, cutoff)["features"]
    assert values["precipitation"] == 0 and not values["precipitation_missing"]
    assert values["rain"] == 0
    assert values["us_aqi_availability"] == "verified"
    assert (
        main(
            ["collect", "--output-dir", str(tmp_path), "--scheduled-hour", first["issue_hour_utc"]]
        )
        == 0
    )
    replay = json.loads((tmp_path / "20261209T10Z" / "features.json").read_text(encoding="utf-8"))
    first_cutoff = datetime.fromisoformat(first["issued_at_utc"])
    assert replay == feature_row(captures, HOUR_UTC, first_cutoff)
    assert requests == ["gfs_live", "cams_live"] * 2


def test_partial_failure_recovers_without_refetching_and_does_not_backdate(tmp_path, monkeypatch):
    requests = []

    def fetch(source, window, timeout, *, retries):
        requests.append(source.name)
        if len(requests) == 2:
            raise ValueError("temporary CAMS failure")
        return payload(source, window)

    monkeypatch.setattr(operational, "fetch_hourly", fetch)
    with pytest.raises(ValueError, match="temporary CAMS failure"):
        collect_hour(tmp_path, clock=clock_after(HOUR_UTC))
    assert len(list(tmp_path.glob("*/gfs_live.json"))) == 1
    assert list(tmp_path.glob("*/issue.json")) == []
    resumed = collect_hour(tmp_path, scheduled=HOUR_UTC, clock=clock_after(HOUR_UTC + 2 * HOUR))
    assert requests == ["gfs_live", "cams_live", "cams_live"]
    assert resumed["scheduled_hour_utc"] == "2026-12-09T10:00:00Z"
    assert resumed["issue_hour_utc"] == "2026-12-09T12:00:00Z"
    assert resumed["missed_hours_utc"] == ["2026-12-09T10:00:00Z", "2026-12-09T11:00:00Z"]
    issue_file = next(tmp_path.glob("*/issue.json"))
    assert json.loads(issue_file.read_text(encoding="utf-8")) == resumed


def test_provider_future_run_is_excluded_before_checkpoint_write(tmp_path, monkeypatch):
    def fetch(source, window, timeout, *, retries):
        return {**payload(source, window), "forecast_reference_time": "2026-12-09T18:00:00Z"}

    monkeypatch.setattr(operational, "fetch_hourly", fetch)
    with pytest.raises(ValueError, match="initialized after acquisition"):
        collect_hour(tmp_path, clock=clock_after(HOUR_UTC))
    assert list(tmp_path.rglob("*.json")) == []
