import json
from datetime import UTC, date, datetime, timedelta

import pytest

from atmosiq import audit, eda_report, feature_report, foundation
from atmosiq.domain import FIELDS
from atmosiq.ingestion.hourly import UtcWindow
from atmosiq.ingestion.storage import write_snapshot
from atmosiq.time import LOCAL_TIME, timestamp, utc_hour, utc_key


def test_text_only_eda_and_render_failure_preserve_previous_report(tmp_path, monkeypatch, capsys):
    sample = tmp_path / "sample.json"
    output = tmp_path / "report"
    write_snapshot(
        sample,
        {
            "window_utc": {"start_date": "2025-01-01", "end_date_inclusive": "2025-01-01"},
            "records": [{"timestamp_utc": "2025-01-01T00:00:00Z", "rain": 0}],
            "units": {field: spec[0] for field, spec in FIELDS.items()},
            "coverage": {"sources": {}},
            "source_provenance": {},
        },
    )
    args = ["--sample", f"winter={sample}", "--output", str(output)]
    monkeypatch.setattr(audit, "find_spec", lambda name: None)
    with pytest.raises(SystemExit, match="2"):
        audit.main(args)
    assert "analysis extra" in capsys.readouterr().err
    assert not output.exists()
    assert audit.main([*args, "--no-plots"]) == 0
    report = output / "report.json"
    text = output / "report.md"
    before = report.read_bytes(), text.read_bytes()
    assert sorted(path.name for path in output.iterdir()) == ["report.json", "report.md"]
    assert json.loads(before[0])["samples"]["winter"]["fields"]["rain"]["zeros"] == 1
    assert b"# Lahore seasonal audit" in before[1]

    def fail(*args):
        raise OSError("injected plot failure")

    monkeypatch.setattr(audit, "find_spec", lambda name: True)
    monkeypatch.setattr(eda_report, "_figures", fail)
    with pytest.raises(SystemExit, match="2"):
        audit.main(args)
    assert (report.read_bytes(), text.read_bytes()) == before


def test_temporal_helpers_keep_leap_day_and_boundary_semantics():
    start = timestamp("2024-02-29T19:00:00+05:00")
    assert start == datetime(2024, 2, 29, 14, tzinfo=UTC)
    assert utc_key(start.astimezone(LOCAL_TIME)) == "2024-02-29T14:00:00Z"
    assert utc_hour(start + timedelta(minutes=59)) == start
    assert timestamp("2024-02-29T19:00:00Z").astimezone(LOCAL_TIME).date() == date(2024, 3, 1)
    window = UtcWindow(date(2024, 2, 29), date(2024, 3, 1))
    hours = list(window.hours())
    assert len(hours) == 48
    assert hours[-1] == timestamp("2024-03-01T23:00:00Z")
    with pytest.raises(ValueError, match="timezone"):
        timestamp("2024-03-01T00:00:00")


def test_legacy_feature_report_command_alias():
    assert foundation.main is feature_report.main
