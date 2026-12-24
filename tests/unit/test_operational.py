import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from io import BytesIO
from pathlib import Path
from shutil import copytree
from subprocess import CalledProcessError
from urllib.error import HTTPError

import pytest

from atmosiq import features
from atmosiq.cli import main
from atmosiq.feature_store import RAW, checked_rows, raw_at_issue
from atmosiq.features import Record, captured_records, feature_row
from atmosiq.ingestion import operational, restore
from atmosiq.ingestion.capture_index import INDEX, issue_index
from atmosiq.ingestion.operational import HOUR, IncompleteCapture, collect_hour
from atmosiq.ingestion.providers import open_meteo
from atmosiq.ingestion.storage import write_snapshot

HOUR_UTC = datetime(2026, 12, 9, 10, tzinfo=UTC)


def clock_after(start):
    instant = start

    def clock():
        nonlocal instant
        now = instant
        instant += timedelta(seconds=1)
        return now

    return clock


def payload(source, window, *, hours=None):
    hours = list(window.hours()) if hours is None else hours
    return {
        "latitude": 31.5,
        "longitude": 74.4,
        "utc_offset_seconds": 0,
        "hourly_units": {
            "time": "iso8601",
            **{field: spec[0] for field, spec in source.fields.items()},
        },
        "hourly": {
            "time": [hour.isoformat() for hour in hours],
            **{field: [0] * len(hours) for field in source.fields},
        },
    }


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def attempt_dir(root, issue):
    slot = datetime.fromisoformat(issue["scheduled_hour_utc"])
    return root / slot.strftime("%Y%m%dT%HZ") / "attempts" / issue["attempt"]


def fixture_fetch(source, window, *_args, **_kwargs):
    return payload(source, window)


def test_prospective_source_receipt_cannot_cross_requested_hour(tmp_path, monkeypatch):
    before_close = HOUR_UTC + timedelta(minutes=59, seconds=58)
    times = iter((before_close, before_close + timedelta(seconds=1), HOUR_UTC + HOUR))

    def fetch(url, *, timeout):
        assert timeout == 15 and url.startswith(operational.LIVE_WEATHER.endpoint)
        return BytesIO(b'{"original": "response"}')

    monkeypatch.setattr(open_meteo, "urlopen", fetch)
    with pytest.raises(IncompleteCapture, match="crossed the approved UTC hour"):
        collect_hour(tmp_path, scheduled=HOUR_UTC, prospective=True, clock=lambda: next(times))
    assert not list(tmp_path.rglob("issue.json"))
    assert read(next(tmp_path.rglob("attempt.json")))["failed_source"] == "gfs_live"


@pytest.mark.parametrize("failure", ["oversize", "quota"])
def test_prospective_transport_stops_on_oversize_or_quota(tmp_path, monkeypatch, failure):
    requests = []

    def fetch(url, *, timeout):
        requests.append(url)
        if failure == "quota":
            raise HTTPError(url, 429, "quota", None, BytesIO())
        return BytesIO(b"a" * (open_meteo.CAPTURE_RESPONSE_LIMIT + 1))

    monkeypatch.setattr(open_meteo, "urlopen", fetch)
    with pytest.raises(open_meteo.ProviderFailure):
        collect_hour(tmp_path, scheduled=HOUR_UTC, prospective=True, clock=clock_after(HOUR_UTC))
    report = read(next(tmp_path.rglob("attempt.json")))
    assert len(requests) == report["request_attempts"] == 1
    assert report["http_status"] == (429 if failure == "quota" else None)
    assert not list(tmp_path.rglob("issue.json"))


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
    assert len(captures) == 2 * 48 * 8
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
    replay = read(attempt_dir(tmp_path, first) / "features.json")
    first_cutoff = datetime.fromisoformat(first["issued_at_utc"])
    assert replay == feature_row(captures, HOUR_UTC, first_cutoff)
    assert requests == ["gfs_live", "cams_live"] * 2


def test_cross_hour_retry_refetches_both_sources_and_does_not_backdate(tmp_path, monkeypatch):
    anchor = HOUR_UTC.replace(hour=23)
    requests = []

    def fetch(source, window, timeout, *, retries):
        requests.append((source.name, window.start_date))
        if len(requests) == 2:
            raise ValueError("temporary CAMS failure")
        return payload(source, window)

    monkeypatch.setattr(operational, "fetch_hourly", fetch)
    with pytest.raises(ValueError, match="temporary CAMS failure"):
        collect_hour(tmp_path, clock=clock_after(anchor))
    old_path = next(tmp_path.rglob("gfs_live.json"))
    old = old_path.read_bytes()
    assert read(old_path.parent / "attempt.json")["status"] == "failed"
    assert list(tmp_path.glob("*/issue.json")) == []
    resumed = collect_hour(tmp_path, scheduled=anchor, clock=clock_after(anchor + 2 * HOUR))
    assert [name for name, _ in requests] == ["gfs_live", "cams_live"] * 2
    assert [day.day for _, day in requests] == [9, 9, 10, 10]
    assert resumed["scheduled_hour_utc"] == "2026-12-09T23:00:00Z"
    assert resumed["issue_hour_utc"] == "2026-12-10T01:00:00Z"
    assert resumed["missed_hours_utc"] == ["2026-12-09T23:00:00Z", "2026-12-10T00:00:00Z"]
    issue_file = next(tmp_path.glob("*/issue.json"))
    assert read(issue_file) == resumed
    assert old_path.read_bytes() == old
    assert {stamp["acquired_at_utc"][:13] for stamp in resumed["sources"].values()} == {
        "2026-12-10T01"
    }


def test_future_provider_run_is_retained_as_failed_evidence(tmp_path, monkeypatch):
    def fetch(source, window, timeout, *, retries):
        return {**payload(source, window), "forecast_reference_time": "2026-12-09T18:00:00Z"}

    monkeypatch.setattr(operational, "fetch_hourly", fetch)
    with pytest.raises(ValueError, match="initialized after acquisition"):
        collect_hour(tmp_path, clock=clock_after(HOUR_UTC))
    assert read(next(tmp_path.rglob("attempt.json")))["status"] == "failed"
    assert read(next(tmp_path.rglob("gfs_live.json")))["response"]["forecast_reference_time"]
    assert list(tmp_path.rglob("issue.json")) == []


@pytest.mark.parametrize(
    ("defect", "error"),
    (
        ("empty", "missing valid hour"),
        ("sparse", "missing valid hour"),
        ("last_hour", "missing valid hour"),
        ("missing", "missing field arrays"),
        ("null", "has null"),
    ),
)
def test_incomplete_data_remains_diagnostic_only(tmp_path, monkeypatch, defect, error):
    def fetch(source, window, *_args, **_kwargs):
        if source == operational.LIVE_WEATHER:
            return payload(source, window)
        hours = {
            "empty": [],
            "sparse": [HOUR_UTC],
            "last_hour": [hour for hour in window.hours() if hour != HOUR_UTC + 24 * HOUR],
        }
        result = payload(source, window, hours=hours.get(defect))
        if defect == "missing":
            del result["hourly"]["us_aqi"]
        if defect == "null":
            result["hourly"]["us_aqi"][10] = None
        return result

    monkeypatch.setattr(operational, "fetch_hourly", fetch)
    with pytest.raises(IncompleteCapture, match=error):
        collect_hour(tmp_path, clock=clock_after(HOUR_UTC))
    assert read(next(tmp_path.rglob("attempt.json")))["status"] == "degraded"
    assert read(next(tmp_path.rglob("cams_live.json")))["response"]["hourly"]
    assert list(tmp_path.rglob("issue.json")) == []
    assert captured_records(tmp_path) == []


def test_capture_crossing_utc_hour_is_degraded(tmp_path, monkeypatch):
    monkeypatch.setattr(operational, "fetch_hourly", fixture_fetch)
    with pytest.raises(IncompleteCapture, match="acquisition crossed"):
        collect_hour(tmp_path, clock=clock_after(HOUR_UTC + HOUR - timedelta(seconds=1)))
    assert read(next(tmp_path.rglob("attempt.json")))["status"] == "degraded"
    assert list(tmp_path.rglob("issue.json")) == []


@pytest.mark.parametrize("failure", ("features", "marker"))
def test_failed_publication_preserves_previous_issue(tmp_path, monkeypatch, failure):
    monkeypatch.setattr(operational, "fetch_hourly", fixture_fetch)
    previous = collect_hour(tmp_path, clock=clock_after(HOUR_UTC))
    old_marker = next(tmp_path.glob("*/issue.json"))
    old_features = attempt_dir(tmp_path, previous) / "features.json"
    before = old_marker.read_bytes(), old_features.read_bytes()
    later = HOUR_UTC + HOUR

    def fail(*_args, **_kwargs):
        raise OSError("injected failure")

    def fail_marker(path, value):
        if path.name == "issue.json":
            assert list(path.parent.glob("attempts/*/features.json"))
            fail()
        write_snapshot(path, value)

    with monkeypatch.context() as faults:
        if failure == "features":
            faults.setattr(features, "feature_row", fail)
        else:
            faults.setattr(operational, "write_snapshot", fail_marker)
        with pytest.raises(OSError, match="injected failure"):
            collect_hour(tmp_path, clock=clock_after(later))
    assert (old_marker.read_bytes(), old_features.read_bytes()) == before
    assert list(tmp_path.glob("*/issue.json")) == [old_marker]
    assert read(next((tmp_path / "20261209T11Z").rglob("attempt.json")))["status"] == "failed"
    recovered = collect_hour(tmp_path, clock=clock_after(later + timedelta(minutes=1)))
    recovered_dir = attempt_dir(tmp_path, recovered)
    assert len(list(recovered_dir.parent.iterdir())) == 2
    assert collect_hour(tmp_path, scheduled=later, clock=clock_after(later + HOUR)) == recovered


def test_cli_publication_recovers_after_an_interrupted_attempt(tmp_path, monkeypatch):
    from atmosiq import cli

    monkeypatch.setattr(operational, "fetch_hourly", fixture_fetch)
    monkeypatch.setattr(
        cli, "collect_hour",
        lambda path, **options: collect_hour(path, clock=clock_after(HOUR_UTC), **options),
    )
    command = ["collect", "--output-dir", str(tmp_path)]

    def interrupt(path, value):
        if path.name == "issue.json":
            raise KeyboardInterrupt
        write_snapshot(path, value)

    with monkeypatch.context() as faults:
        faults.setattr(operational, "write_snapshot", interrupt)
        with pytest.raises(KeyboardInterrupt):
            main(command)
    assert read(next(tmp_path.rglob("attempt.json")))["status"] == "started"
    assert next(tmp_path.rglob("features.json")).is_file()
    assert not list(tmp_path.glob("*/issue.json"))
    assert main(command) == 0
    marker = next(tmp_path.glob("*/issue.json"))
    assert read(marker)["status"] == "complete"
    assert len(list(marker.parent.glob("attempts/*"))) == 2


def test_raw_and_feature_readers_reject_invalid_capture_timing(tmp_path, monkeypatch):
    monkeypatch.setattr(operational, "fetch_hourly", fixture_fetch)
    issue = collect_hour(tmp_path, clock=clock_after(HOUR_UTC))
    marker = next(tmp_path.glob("*/issue.json"))
    assert any(row["field"] == "us_aqi" and row["value"] == 0 for row in raw_at_issue(marker))
    directory = attempt_dir(tmp_path, issue)
    slot = marker.parent
    for name in issue["sources"]:
        write_snapshot(slot / f"{name}.json", read(directory / f"{name}.json"))
    write_snapshot(marker, {**issue, "schema_version": 1})
    assert raw_at_issue(marker) == captured_records(tmp_path) == []
    assert raw_at_issue(marker, include_legacy=True)
    assert captured_records(tmp_path, include_legacy=True)
    path = slot / "cams_live.json"
    changed = read(path)
    changed["available_at_utc"] = HOUR_UTC.isoformat()
    write_snapshot(path, changed)
    with pytest.raises(ValueError, match="source timing"):
        raw_at_issue(marker, include_legacy=True)
    with pytest.raises(ValueError, match="source timing"):
        captured_records(tmp_path, include_legacy=True)


def test_published_manifest_rejects_a_swapped_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(operational, "fetch_hourly", fixture_fetch)
    issue = collect_hour(tmp_path, clock=clock_after(HOUR_UTC))
    marker = next(tmp_path.glob("*/issue.json"))
    path = attempt_dir(tmp_path, issue) / "cams_live.json"
    changed = read(path)
    changed["records"][10]["us_aqi"] = 100
    write_snapshot(path, changed)
    for read_published in (lambda: raw_at_issue(marker), lambda: captured_records(tmp_path)):
        with pytest.raises(ValueError, match="differs from its issue manifest"):
            read_published()


def test_operational_precedence_revisions_and_same_capture_wind():
    minute = timedelta(minutes=1)
    initial = Record(
        "wind_speed_10m", 5, HOUR_UTC, "gfs_live", "provider_forecast",
        HOUR_UTC + minute, HOUR_UTC + minute, evidence="acquisition", evidence_ref="capture-1",
    )
    bearing = replace(initial, field="wind_direction_10m", value=180)
    revised = replace(
        initial, value=12, acquired_at=HOUR_UTC + 2 * minute, available_at=HOUR_UTC + 2 * minute,
        evidence_ref="capture-2",
    )
    alternate = replace(revised, value=45, source="weather_fallback")
    cutoff = HOUR_UTC + 3 * minute
    rows = [bearing, revised, alternate, initial]
    mixed = feature_row(rows, HOUR_UTC, cutoff)["features"]
    assert (mixed["wind_speed_10m"], mixed["wind_direction_10m"]) == (12, None)
    latest_bearing = replace(revised, field="wind_direction_10m", value=270)
    paired = feature_row([latest_bearing, *reversed(rows)], HOUR_UTC, cutoff)["features"]
    assert (paired["wind_speed_10m"], paired["wind_direction_10m"]) == (12, 270)
    past = feature_row(rows, HOUR_UTC, HOUR_UTC + minute)["features"]
    assert (past["wind_speed_10m"], past["wind_direction_10m"]) == (5, 180)
    with pytest.raises(ValueError, match="conflicting revision"):
        feature_row([*rows, replace(revised, value=55)], HOUR_UTC, cutoff)
    older_conflict = replace(initial, value=99)
    assert feature_row([initial, older_conflict, *rows], HOUR_UTC, cutoff)["features"] == mixed


def test_capture_discovery_uses_actual_hour_and_bounds_source_reads(tmp_path, monkeypatch):
    monkeypatch.setattr(operational, "fetch_hourly", fixture_fetch)
    old_hour = HOUR_UTC - 100 * HOUR
    collect_hour(tmp_path, clock=clock_after(old_hour))
    delayed = HOUR_UTC - 80 * HOUR
    collect_hour(tmp_path, scheduled=delayed, clock=clock_after(HOUR_UTC))
    (tmp_path / INDEX).unlink()  # Exercise index rebuild from pre-index markers.
    opened = []
    reader = operational.read_issue

    def tracked(path, **kwargs):
        opened.append(path.parent.name)
        return reader(path, **kwargs)

    monkeypatch.setattr(operational, "read_issue", tracked)
    hour = HOUR_UTC + HOUR
    result = collect_hour(tmp_path, clock=clock_after(hour))
    assert opened == [delayed.strftime("%Y%m%dT%HZ")]
    assert read(attempt_dir(tmp_path, result) / "features.json") == feature_row(
        captured_records(tmp_path), hour, datetime.fromisoformat(result["issued_at_utc"])
    )


def test_pilot_restore_falls_back_and_preserves_local_diagnostics(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(operational, "fetch_hourly", fixture_fetch)
    source = tmp_path / "source"
    issue = collect_hour(source, clock=clock_after(HOUR_UTC))
    token = HOUR_UTC.strftime("%Y%m%dT%HZ")
    root = tmp_path / "restored"
    evidence = root / token / "attempts" / "local" / "attempt.json"
    write_snapshot(evidence, {"status": "degraded"})
    calls = []

    def gh(*args):
        if args[:2] == ("run", "list"):
            assert args[args.index("--limit") + 1] == str(restore.RECENT_RUNS)
            assert args[args.index("--branch") + 1] == "develop"
            return json.dumps([{"databaseId": number} for number in range(5, 0, -1)])
        if args[0] == "api":
            number = int(args[1].split("/")[-2])
            return json.dumps({"artifacts": [{
                "id": number, "name": f"lahore-slot-{token}-attempt-{number}",
                "expired": number == 5,
            }]})
        number = int(args[2])
        calls.append(number)
        if number == 4:
            raise CalledProcessError(1, "gh")
        stage = Path(args[-1])
        copytree(source / token, stage)
        if number == 3:
            (attempt_dir(stage.parent, issue) / "features.json").unlink()
        if number == 2:
            restored = read(stage / "issue.json")
            write_snapshot(stage / "issue.json", {**restored, "schema_version": 1})
        return ""

    assert restore.restore(root, "example/AtmosIQ", "develop", current_run="4", gh=gh) == 1
    assert calls == [4, 3, 2, 1]
    assert read(evidence) == {"status": "degraded"}
    assert read(root / token / "issue.json") == issue
    assert issue_index(root) == {issue["issue_hour_utc"]: token}
    assert "Skipped" in capsys.readouterr().err
    assert restore.restore(root, "example/AtmosIQ", "develop", current_run="4", gh=gh) == 0
    assert calls == [4, 3, 2, 1]


def test_raw_store_contract_validates_provider_units_and_times(tmp_path, monkeypatch):
    monkeypatch.setattr(operational, "fetch_hourly", fixture_fetch)
    collect_hour(tmp_path, clock=clock_after(HOUR_UTC))
    rows = raw_at_issue(next(tmp_path.glob("*/issue.json")))
    row = next(row for row in rows if row["field"] == "us_aqi")
    assert checked_rows(RAW, [row])[0]["value"] == 0
    assert checked_rows(RAW, [{**row, "value": None}])[0]["value"] is None
    for changes, match in (
        ({"unit": "ppm"}, "product or unit"),
        ({"value": -1}, "source bounds"),
        ({"available_at": row["issued_at"]}, "acquisition evidence"),
        ({"grid_latitude": 91}, "coordinate bounds"),
    ):
        with pytest.raises(ValueError, match=match):
            checked_rows(RAW, [{**row, **changes}])


def test_pilot_restore_recovers_after_marker_replacement_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(operational, "fetch_hourly", fixture_fetch)
    source = tmp_path / "source"
    root = tmp_path / "restored"
    issue = collect_hour(source, clock=clock_after(HOUR_UTC))
    token = HOUR_UTC.strftime("%Y%m%dT%HZ")
    (root / token).mkdir(parents=True)

    def gh(*args):
        if args[:2] == ("run", "list"):
            return '[{"databaseId": 1}]'
        if args[0] == "api":
            return json.dumps({"artifacts": [{
                "id": 1, "name": f"lahore-slot-{token}", "expired": False,
            }]})
        copytree(source / token, Path(args[-1]))
        return ""

    def fail(*args, **kwargs):
        raise OSError("injected restore marker failure")

    with monkeypatch.context() as faults:
        faults.setattr(restore, "write_snapshot", fail)
        assert restore.restore(root, "example/AtmosIQ", "develop", gh=gh) == 0
    assert attempt_dir(root, issue).is_dir()
    assert not (root / token / "issue.json").exists()
    assert restore.restore(root, "example/AtmosIQ", "develop", gh=gh) == 1
    assert read(root / token / "issue.json") == issue
