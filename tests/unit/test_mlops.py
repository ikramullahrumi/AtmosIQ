import json
from datetime import timedelta

import pytest
from test_operational import HOUR_UTC, clock_after, fixture_fetch

from atmosiq.ingestion import operational
from atmosiq.ledger import Ledger
from atmosiq.mlops import key, pipeline
from atmosiq.pipeline_store import recover
from atmosiq.publication import UNITS, canonical, load


class Store:
    def __init__(self):
        self.files = {}
        self.features_published = 0
        self.issues = []
        self.reject = False

    def pull(self, slot, root, ledger):
        recover(self, slot, root, ledger, 2)

    def get(self, identity, path=None):
        data = self.files.get(identity)
        if path is None:
            return data
        if data is None:
            return False
        path.write_bytes(data)
        return True

    def put(self, identity, data):
        assert identity not in self.files or self.files[identity] == data
        self.files[identity] = data

    def features(self, marker):
        assert marker.is_file()
        self.features_published += 1

    def issue(self, handoff):
        if self.reject:
            raise RuntimeError("fixture hosted publication failed")
        self.issues.append(handoff)


@pytest.fixture
def collector(monkeypatch):
    monkeypatch.setattr(operational, "fetch_hourly", fixture_fetch)

    def collect(root, scheduled):
        return operational.collect_hour(root, scheduled=scheduled, clock=clock_after(scheduled))

    return collect


def test_verified_hour_duplicate_recovery_and_public_readback(tmp_path, collector):
    store = Store()
    first = tmp_path / "first"
    slot = HOUR_UTC
    now = slot + timedelta(minutes=2)
    result = pipeline(store, first, slot, now=now, collect=collector, fallback=UNITS, daily=True)
    assert result["status"] == "completed"
    assert result["health"] == "degraded" and result["keys"] == 192
    assert len(store.issues) == store.features_published == 1
    published = load(store.files[key(slot, "public.json")])
    assert len(published["forecasts"]) == 192
    assert len(published["current"]) == 8
    assert {item["kind"] for item in published["activity"]} >= {"agent", "report"}
    assert all("prompt" not in event["record"] for event in published["activity"])
    assert pipeline(store, tmp_path / "duplicate", slot, now=now, collect=collector) == result
    assert len(store.issues) == 1
    next_slot = slot + timedelta(hours=1)
    fresh = tmp_path / "fresh"
    new = pipeline(
        store,
        fresh,
        next_slot,
        now=next_slot + timedelta(minutes=2),
        collect=collector,
        fallback=UNITS,
    )
    assert new["keys"] == 192
    assert Ledger(fresh / "ledger.sqlite").load_state(result["run_id"]) is not None
    assert store.features_published == 2


def test_gap_between_verified_captures_is_not_backdated(tmp_path, collector):
    store = Store()
    first = HOUR_UTC
    later = first + timedelta(hours=2)
    pipeline(store, tmp_path / "first", first, now=first, collect=collector, fallback=UNITS)
    pipeline(store, tmp_path / "later", later, now=later, collect=collector, fallback=UNITS)
    missed = first + timedelta(hours=1)
    assert key(missed, "missed.json") in store.files
    assert key(missed, "capture.json") not in store.files


def test_hosted_interruption_resumes_same_handoff(tmp_path, collector):
    store = Store()
    store.reject = True
    slot = HOUR_UTC
    now = slot + timedelta(minutes=2)
    with pytest.raises(RuntimeError, match="fixture hosted"):
        pipeline(store, tmp_path / "broken", slot, now=now, collect=collector, fallback=UNITS)
    assert key(slot, "handoff.json") in store.files
    assert key(slot, "complete.json") not in store.files
    store.reject = False
    result = pipeline(
        store,
        tmp_path / "fresh",
        slot,
        now=now + timedelta(hours=2),
        collect=lambda *a, **k: pytest.fail("unexpected acquisition"),
    )
    assert result["health"] == "degraded"
    assert len(store.issues) == store.features_published == 1


@pytest.mark.parametrize("remaining", [None, 0, 191])
def test_marker_without_complete_durable_forecasts_is_unavailable(tmp_path, collector, remaining):
    store, slot = Store(), HOUR_UTC
    pipeline(store, tmp_path / "first", slot, now=slot, collect=collector, fallback=UNITS)
    identity = key(slot, "handoff.json")
    if remaining is None:
        del store.files[identity]
    else:
        handoff = json.loads(store.files[identity])
        handoff["forecasts"] = handoff["forecasts"][:remaining]
        store.files[identity] = canonical(handoff)
    result = pipeline(store, tmp_path / "fresh", slot, now=slot + timedelta(days=9))
    assert (result["status"], result["health"], result["keys"]) == ("unavailable", "unavailable", 0)
    assert result["reason"] == "completion_without_verified_forecasts"
    assert len(store.issues) == 1


def test_missed_acquisition_and_provider_failure(tmp_path):
    store = Store()
    slot = HOUR_UTC
    late = pipeline(
        store,
        tmp_path / "late",
        slot,
        now=slot + timedelta(hours=1),
        collect=lambda *a, **k: pytest.fail("past acquisition attempted"),
    )
    assert late["status"] == "missed_acquisition"
    assert key(slot, "capture.json") not in store.files

    def fail(*args, **kwargs):
        raise OSError("fixture provider outage")

    with pytest.raises(OSError):
        pipeline(store, tmp_path / "outage", slot, now=slot, collect=fail)
    assert (tmp_path / "outage/failure.json").exists()
    assert not store.issues
