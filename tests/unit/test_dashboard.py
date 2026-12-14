from datetime import timedelta
from pathlib import Path

import pytest

from atmosiq.dashboard_data import demo_snapshot, live_snapshot
from atmosiq.publication import canonical, envelope, load
from atmosiq.time import LOCAL_TIME, timestamp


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
    value = demo_snapshot()
    value["mode"] = "live"
    value["issue"].update(health="unavailable", state="incomplete")
    row = value["forecasts"][0]
    row.update(status="unavailable", value=None)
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
        Path(__file__).resolve().parents[2] / "dashboard.py", default_timeout=15
    )
    app.run()
    assert not app.exception
    assert "could not be loaded" in app.warning[0].value
    app.sidebar.radio(key="mode").set_value("Demonstration").run()
    assert not app.exception
    assert "synthetic" in app.info[0].value
    assert len(app.metric) == 4


def test_stale_live_snapshot_is_visible_and_never_replaced(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    content = demo_snapshot()
    content["mode"] = "live"
    for section, keys in (
        ([content], ("generated_at",)),
        ([content["issue"]], ("issue_time", "cutoff")),
        (content["current"], ("valid_time", "acquired_at")),
        (content["forecasts"], ("valid_time",)),
        (content["activity"], ("recorded_at", "issue")),
    ):
        for row in section:
            for key in keys:
                row[key] = (timestamp(row[key]) - timedelta(hours=3)).isoformat()
    path = tmp_path / "stale.json"
    path.write_bytes(canonical(envelope(content)))
    monkeypatch.setenv("ATMOSIQ_SNAPSHOT", str(path))
    app = AppTest.from_file(
        Path(__file__).resolve().parents[2] / "dashboard.py",
        default_timeout=15,
    ).run()
    assert not app.exception
    assert any("publication is stale" in item.value for item in app.warning)
    assert not any("Demonstration mode" in item.value for item in app.info)
    assert app.metric[0].value == "19.4 °C"
