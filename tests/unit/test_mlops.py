import json
from datetime import timedelta
from hashlib import sha256

import pytest
from test_operational import HOUR_UTC, clock_after, fixture_fetch

from atmosiq import qualified_publication as writer
from atmosiq.dashboard_data import live_snapshot
from atmosiq.dashboard_feed import export_verified_store_snapshot, verified_snapshot
from atmosiq.feature_store import CAPTURES, checked_rows, raw_at_issue
from atmosiq.ingestion import operational
from atmosiq.ledger import Ledger
from atmosiq.ledger_checkpoint import restore_ledger
from atmosiq.mlops import key, pipeline, publish
from atmosiq.pipeline_store import publish_issue, publish_markers, recover
from atmosiq.publication import UNITS, canonical, digest, load
from atmosiq.time import timestamp


class Store:
    def __init__(self):
        self.files = {}
        self.features_published = 0
        self.issues = []
        self.markers = []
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

    def issue_marker(self, handoff):
        slot = timestamp(handoff["result"]["slot"])
        assert self.files[key(slot, "public.json")] == canonical(handoff["public"])
        self.markers.append(handoff.get("publication_id"))


def collect_fixture(root, scheduled):
    return operational.collect_hour(root, scheduled=scheduled, clock=clock_after(scheduled))


@pytest.fixture
def collector(monkeypatch):
    monkeypatch.setattr(operational, "fetch_hourly", fixture_fetch)
    return collect_fixture


def outcome(work):
    return json.loads((work / "outcome.json").read_bytes())


def test_reviewed_two_slot_continuation_preserves_durable_publication(
    tmp_path, collector, monkeypatch
):
    store = Store()
    first, second = HOUR_UTC, HOUR_UTC + timedelta(hours=1)
    old = pipeline(
        store,
        tmp_path / "old",
        first,
        now=first + timedelta(minutes=2),
        collect=collector,
        fallback=UNITS,
    )
    new = pipeline(
        store,
        tmp_path / "new",
        second,
        now=second + timedelta(minutes=2),
        collect=collector,
        fallback=UNITS,
    )
    assert old["publication"] == new["publication"] == "verified"
    previous = store.files[key(first, "ledger.sqlite.gz")]
    candidate = store.files[key(second, "ledger.sqlite.gz")]
    restore_ledger(tmp_path / "ledger.sqlite", candidate, slot=second)
    next_handoff = json.loads(store.files[key(second, "handoff.json")])
    scope = writer.PublicationScope(
        second,
        timestamp(new["cutoff"]),
        second + timedelta(hours=2),
        1,
        "a" * 64,
        new["publication_id"],
        {},
        {},
        writer.PrecedingPublication(
            first, sha256(previous).hexdigest(), len(previous), old["publication_id"]
        ),
    )
    monkeypatch.setattr(writer, "now", lambda: second + timedelta(minutes=3))
    remote = {f"{writer.PILOT_DATASET}/{name}": data for name, data in store.files.items()}
    monkeypatch.setattr(writer, "_dataset_metadata", lambda _, path: {"size": len(remote[path])})
    monkeypatch.setattr(writer, "_download", lambda _, path, _metadata, *, limit: remote[path])
    writer.verify_preceding_publication(object(), tmp_path, scope, next_handoff)
    assert remote[f"{scope.preceding.folder}/ledger.sqlite.gz"] == previous


def test_verified_hour_duplicate_recovery_and_public_readback(tmp_path, collector, monkeypatch):
    store = Store()
    first = tmp_path / "first"
    slot = HOUR_UTC
    now = slot + timedelta(minutes=2)
    result = pipeline(store, first, slot, now=now, collect=collector, fallback=UNITS, daily=True)
    assert result["status"] == "completed"
    assert result["health"] == "degraded" and result["keys"] == 192
    assert result["acquisition"] == result["publication"] == "verified"
    report = outcome(first)
    assert (report["execution"], report["acquisition"], report["forecast"]) == (
        "completed",
        "verified",
        "degraded",
    )
    assert report["publication"] == "verified" and report["forecast_keys"] == 192
    assert len(store.issues) == store.features_published == 1
    assert store.markers == [result["publication_id"]]
    published = load(store.files[key(slot, "public.json")])
    snapshot = tmp_path / "dashboard.json"
    snapshot.write_bytes(store.files[key(slot, "public.json")])
    monkeypatch.setenv("ATMOSIQ_SNAPSHOT", str(snapshot))
    assert live_snapshot() == published
    assert len(published["forecasts"]) == 192
    assert len(published["current"]) == 8
    assert {item["kind"] for item in published["activity"]} >= {"agent", "report"}
    assert all("prompt" not in event["record"] for event in published["activity"])
    assert any(
        event["record"].get("acquisition") == "verified"
        and event["record"].get("health") == "degraded"
        for event in published["activity"]
    )
    assert pipeline(store, tmp_path / "duplicate", slot, now=now, collect=collector) == result
    assert len(store.issues) == 1
    assert outcome(tmp_path / "duplicate")["replayed"]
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


def test_completed_issue_exports_exact_public_bytes_and_missing_marker_stops(tmp_path, collector):
    store = Store()
    slot = HOUR_UTC
    pipeline(
        store,
        tmp_path / "worker",
        slot,
        now=slot + timedelta(minutes=2),
        collect=collector,
        fallback=UNITS,
        daily=True,
    )
    exact = store.files[key(slot, "public.json")]
    output = tmp_path / "published.json"
    assert (
        export_verified_store_snapshot(
            store, slot, output, at=slot + timedelta(minutes=2), previous=exact
        )
        == sha256(exact).hexdigest()
    )
    assert output.read_bytes() == exact
    stale = tmp_path / "stale.json"
    with pytest.raises(ValueError, match="freshness window"):
        export_verified_store_snapshot(store, slot, stale, at=slot + timedelta(hours=3))
    assert not stale.exists()
    del store.files[key(slot, "complete.json")]
    unusable = tmp_path / "noncompleted.json"
    with pytest.raises(ValueError, match="missing or oversized"):
        export_verified_store_snapshot(store, slot, unusable, at=slot + timedelta(minutes=2))
    assert not unusable.exists()


def test_publication_preserves_the_capture_cutoff_below_store_precision(tmp_path, monkeypatch):
    store, slot = Store(), HOUR_UTC
    monkeypatch.setattr(operational, "fetch_hourly", fixture_fetch)

    def collect(root, scheduled):
        return operational.collect_hour(
            root, scheduled=scheduled, clock=clock_after(scheduled + timedelta(microseconds=637649))
        )

    result = pipeline(
        store, tmp_path, slot, now=slot + timedelta(minutes=2), collect=collect, fallback=UNITS
    )
    assert result["status"] == "completed" and result["keys"] == 192
    assert timestamp(result["cutoff"]).microsecond == 637649
    capture = tmp_path / "captures" / slot.strftime("%Y%m%dT%HZ") / "issue.json"
    hosted_rows = checked_rows(CAPTURES, raw_at_issue(capture, include_horizons=True))
    assert {row["issued_at"].microsecond for row in hosted_rows} == {638000}
    handoff, marker, public = (
        store.files[key(slot, name)] for name in ("handoff.json", "complete.json", "public.json")
    )
    assert verified_snapshot(slot, handoff, marker, public) == public
    assert load(public)["issue"]["cutoff"] == result["cutoff"]


def test_dashboard_cli_refuses_an_expired_verified_issue(tmp_path, collector, capsys):
    from atmosiq.dashboard_feed import main

    store, slot = Store(), HOUR_UTC
    pipeline(
        store, tmp_path, slot, now=slot + timedelta(minutes=2), collect=collector, fallback=UNITS
    )
    handoff, marker, public = (
        tmp_path / name for name in ("handoff.json", "complete.json", "public.json")
    )
    for path in (handoff, marker, public):
        path.write_bytes(store.files[key(slot, path.name)])
    exported = tmp_path / "current.json"

    with pytest.raises(SystemExit, match="1"):
        main(
            [
                "--slot",
                slot.isoformat(),
                "--handoff",
                str(handoff),
                "--completion",
                str(marker),
                "--public-readback",
                str(public),
                "--output",
                str(exported),
            ]
        )

    assert not exported.exists()
    assert "Verified dashboard export rejected" in capsys.readouterr().err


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
    assert store.markers == []
    failed = outcome(tmp_path / "broken")
    assert failed["execution"] == failed["publication"] == "failed"
    assert failed["acquisition"] == "verified" and failed["forecast"] == "degraded"
    store.reject = False
    result = pipeline(
        store,
        tmp_path / "fresh",
        slot,
        now=now + timedelta(hours=2),
        collect=lambda *a, **k: pytest.fail("unexpected acquisition"),
    )
    assert result["health"] == "degraded"
    assert outcome(tmp_path / "fresh")["publication"] == "verified"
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
    assert outcome(tmp_path / "fresh")["publication"] == "incomplete"
    assert len(store.issues) == 1


@pytest.fixture(scope="module")
def published_files(tmp_path_factory):
    store, slot = Store(), HOUR_UTC
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(operational, "fetch_hourly", fixture_fetch)
        pipeline(
            store,
            tmp_path_factory.mktemp("publication"),
            slot,
            now=slot,
            collect=collect_fixture,
            fallback=UNITS,
        )
    return store.files


@pytest.fixture
def published_issue(published_files):
    store, slot = Store(), HOUR_UTC
    store.files.update(published_files)
    handoff = json.loads(store.files[key(slot, "handoff.json")])
    store.issues.append(json.loads(canonical(handoff)))
    store.markers.append(handoff["publication_id"])
    return store, slot, handoff


def test_dashboard_export_reads_only_the_complete_public_projection(published_issue, tmp_path):
    from atmosiq.dashboard_data import live_snapshot
    from atmosiq.dashboard_feed import verified_snapshot

    store, slot, handoff = published_issue
    saved = store.files[key(slot, "public.json")]
    marker = store.files[key(slot, "complete.json")]
    first = verified_snapshot(slot, canonical(handoff), marker, saved)
    assert verified_snapshot(slot, canonical(handoff), marker, saved, previous=first) == saved
    path = tmp_path / "public.json"
    path.write_bytes(first)
    result = live_snapshot(str(path))
    assert result == handoff["public"]["content"]
    assert all(row["method"] != "trained_model" for row in result["forecasts"])
    assert "forecasts" in result and "feature_key" not in result


@pytest.mark.parametrize("broken", ["completion", "public", "previous"])
def test_dashboard_export_rejects_mismatched_or_rewritten_publication(published_issue, broken):
    from atmosiq.dashboard_feed import verified_snapshot

    store, slot, handoff = published_issue
    marker = store.files[key(slot, "complete.json")]
    saved = store.files[key(slot, "public.json")]
    previous = None
    if broken == "completion":
        marker = canonical({**json.loads(marker), "publication_id": "0" * 64})
    elif broken == "public":
        saved = saved + b"\n"
    else:
        previous = saved + b"\n"
    with pytest.raises(ValueError):
        verified_snapshot(slot, canonical(handoff), marker, saved, previous=previous)


def seal_handoff(handoff):
    handoff.pop("publication_id", None)
    handoff["public"]["sha256"] = digest(handoff["public"]["content"])
    handoff["publication_id"] = digest(handoff)


@pytest.mark.parametrize(
    "defect",
    [
        "mismatch",
        "probability",
        "precipitation",
        "duplicate",
        "cross_issue",
        "activity",
        "empty_alert",
        "incomplete_alert",
        "future_activity",
        "missing",
    ],
)
def test_invalid_publication_is_rejected_before_any_write(published_issue, monkeypatch, defect):
    prior, slot, handoff = published_issue
    public = handoff["public"]["content"]
    rain = next(row for row in public["forecasts"] if row["output"] == "rain_probability")
    if defect == "mismatch":
        private = next(row for row in handoff["forecasts"] if row["output"] == "rain_probability")
        rain["value"], private["value"] = 0.2, 0.8
    elif defect == "probability":
        rain["value"] = 1.5
    elif defect == "precipitation":
        next(row for row in public["forecasts"] if row["output"] == "precipitation")["value"] = -1
    elif defect == "duplicate":
        public["forecasts"].append(rain.copy())
    elif defect == "cross_issue":
        rain["issue_time"] = (slot + timedelta(hours=1)).isoformat()
    elif defect == "activity":
        public["activity"][0]["record"] = {}
    elif defect in ("empty_alert", "incomplete_alert"):
        event = public["activity"][0]
        event["kind"] = "alert"
        event["record"] = {} if defect == "empty_alert" else {"title": "Incomplete alert"}
    elif defect == "future_activity":
        public["activity"][0]["recorded_at"] = (slot + timedelta(days=100)).isoformat()
    else:
        public["forecasts"].pop()
    seal_handoff(handoff)
    untouched = dict(prior.files)
    attempt = Store()
    monkeypatch.setattr(
        "atmosiq.pipeline_store.hosted_samples",
        lambda *args, **kwargs: pytest.fail("invalid handoff reached the hosted writer"),
    )
    with pytest.raises(ValueError, match="handoff failed validation"):
        publish_issue(handoff)
    with pytest.raises(ValueError, match="handoff failed validation"):
        publish(attempt, slot, handoff)
    with pytest.raises(ValueError, match="handoff failed validation"):
        publish(prior, slot, handoff)
    assert attempt.files == {} and attempt.issues == attempt.markers == []
    assert prior.files == untouched and len(prior.issues) == 1


@pytest.mark.parametrize("artifact", ["public.json", "complete.json"])
def test_publication_recovers_after_interrupted_durable_write(
    published_issue, tmp_path, monkeypatch, artifact
):
    prior, slot, handoff = published_issue
    handoff_slot = slot
    attempt = Store()
    identity = key(slot, "handoff.json")
    attempt.put(identity, canonical(handoff))
    actual_put = attempt.put

    def interrupted(identity, data):
        if identity == key(handoff_slot, artifact):
            raise RuntimeError("fixture interrupted write")
        actual_put(identity, data)

    with monkeypatch.context() as patch:
        patch.setattr(attempt, "put", interrupted)
        with pytest.raises(RuntimeError, match="fixture interrupted"):
            pipeline(attempt, tmp_path / "interrupted", slot, now=slot)
    assert key(slot, "complete.json") not in attempt.files
    assert (key(slot, "public.json") in attempt.files) == (artifact == "complete.json")
    assert len(attempt.markers) == int(artifact == "complete.json")
    result = pipeline(attempt, tmp_path / "retry", slot, now=slot)
    assert result["keys"] == 192 and result["health"] == "degraded"
    assert result["publication_id"] == handoff["publication_id"]
    assert attempt.files == {
        key(slot, name): prior.files[key(slot, name)]
        for name in ("handoff.json", "public.json", "complete.json")
    }
    assert len(attempt.issues) == 2
    assert publish(attempt, slot, handoff) == result
    assert len(attempt.issues) == 2
    assert set(attempt.markers) == {result["publication_id"]}
    assert len(attempt.markers) == 1 + int(artifact == "complete.json")


def test_partial_publication_preserves_missing_keys_and_values(tmp_path, collector):
    store, slot = Store(), HOUR_UTC
    result = pipeline(store, tmp_path / "partial", slot, now=slot, collect=collector)
    content = load(store.files[key(slot, "public.json")])
    assert result["status"] == "incomplete" and result["health"] == "unavailable"
    assert outcome(tmp_path / "partial")["forecast"] == "unavailable"
    assert outcome(tmp_path / "partial")["publication"] == "verified"
    assert len(content["forecasts"]) == result["keys"]
    assert any(row["value"] is None for row in content["forecasts"])
    assert pipeline(store, tmp_path / "retry", slot, now=slot) == result


def test_publication_identity_rejects_changes_and_completion_checks_public_object(
    published_issue, tmp_path
):
    store, slot, handoff = published_issue
    handoff["feature_key"] = "0" * 64
    with pytest.raises(ValueError, match="handoff failed validation"):
        publish(store, slot, handoff)
    del store.files[key(slot, "public.json")]
    result = pipeline(store, tmp_path / "missing-public", slot, now=slot)
    assert result["status"] == "unavailable"
    assert len(store.issues) == 1


def test_hosted_issue_markers_require_verified_public_readback(published_issue, monkeypatch):
    _, slot, handoff = published_issue
    writes = []

    def hosted_samples(groups, *, verify_repeat=False):
        for group, _ in groups:
            writes.extend([group.name] * (2 if verify_repeat else 1))

    monkeypatch.setattr(
        "atmosiq.pipeline_store.hosted_samples",
        hosted_samples,
    )
    store = Store()
    publish_issue(handoff)
    routine = writes.copy()
    assert routine and len(set(routine)) == len(routine)
    assert "lahore_operational_issues" not in writes
    with pytest.raises(ValueError, match="public snapshot required"):
        publish_markers(store, handoff)
    assert writes == routine
    store.put(key(slot, "public.json"), canonical(handoff["public"]))
    publish_markers(store, handoff)
    assert writes == [*routine, "lahore_forecast_issues", "lahore_operational_issues"]
    writes.clear()
    publish_issue(handoff, verify_repeat=True)
    assert writes == [name for name in routine for _ in range(2)]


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
    missed = outcome(tmp_path / "late")
    assert (
        missed["execution"],
        missed["acquisition"],
        missed["forecast"],
        missed["publication"],
    ) == (
        "completed",
        "missed",
        "unavailable",
        "not_attempted",
    )
    assert key(slot, "capture.json") not in store.files

    def fail(*args, **kwargs):
        raise OSError("fixture provider outage")

    with pytest.raises(OSError):
        pipeline(store, tmp_path / "outage", slot, now=slot, collect=fail)
    assert (tmp_path / "outage/failure.json").exists()
    assert outcome(tmp_path / "outage")["acquisition"] == "incomplete"
    assert not store.issues


def test_incomplete_collection_has_no_publication_outcome(tmp_path):
    store, slot = Store(), HOUR_UTC
    with pytest.raises(RuntimeError, match="did not produce a complete issue"):
        pipeline(store, tmp_path, slot, now=slot, collect=lambda *a, **k: {"status": "incomplete"})
    report = outcome(tmp_path)
    assert report["execution"] == "failed" and report["acquisition"] == "incomplete"
    assert report["forecast"] == "unavailable" and report["publication"] == "not_attempted"
    assert key(slot, "complete.json") not in store.files
