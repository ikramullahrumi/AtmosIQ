import gzip
import sqlite3
import subprocess
import sys
from contextlib import closing
from datetime import UTC, datetime, timedelta
from hashlib import sha256

import pytest
from test_mlops import Store

from atmosiq import ledger_checkpoint as checkpoint
from atmosiq.forecast import ISSUE_KEYS, PROVIDER_MODELS, Forecast, Issue, time_key
from atmosiq.ledger import AgentState, Ledger
from atmosiq.mlops import key, pipeline, verified_archive
from atmosiq.pipeline_store import recover
from atmosiq.publication import canonical, digest, project_forecasts

SLOT = datetime(2026, 12, 10, tzinfo=UTC)


def issue_at(slot):
    return Issue("lahore", slot, slot + timedelta(minutes=2), "a" * 64)


def seed(ledger, slot, *, degraded=False):
    issue = issue_at(slot)
    rows = [
        Forecast(
            output,
            horizon,
            0.0,
            PROVIDER_MODELS[output == "us_aqi"] if degraded else "persistence",
            "fixture",
            "fallback" if degraded else "ok",
            (
                f"{PROVIDER_MODELS[output == 'us_aqi']}:{time_key(issue.cutoff)}:{'a' * 64}"
                if degraded
                else "fixture:source",
            ),
            "fixture" if degraded else None,
            "fixture" if degraded else None,
        )
        for output, horizon in sorted(ISSUE_KEYS)
    ]
    assert ledger.publish(issue, rows) == "completed"
    return issue


def archive(store, ledger, issue):
    metadata, rows = ledger.read(issue)
    result = {
        "slot": time_key(issue.issue),
        "status": metadata["state"],
        "health": metadata["health"],
        "keys": len(rows),
        "run_id": "fixture",
    }
    content = {
        "mode": "live",
        "generated_at": time_key(issue.cutoff),
        "issue": {
            "location": issue.location,
            "issue_time": time_key(issue.issue),
            "cutoff": time_key(issue.cutoff),
            "portfolio_version": issue.portfolio_version,
            "state": metadata["state"],
            "health": metadata["health"],
        },
        "forecasts": project_forecasts(rows, 1),
        "current": [],
        "activity": [],
    }
    public = {"schema_version": 1, "content": content, "sha256": digest(content)}
    payload = canonical(
        {
            "schema_version": 1,
            "metadata": metadata,
            "forecasts": rows,
            "result": result,
            "activity": [],
            "feature_key": "a" * 64,
            "public": public,
        }
    )
    store.put(key(issue.issue, "handoff.json"), payload)
    store.put(key(issue.issue, "public.json"), canonical(public))
    store.put(key(issue.issue, "complete.json"), canonical(result))
    return result


@pytest.mark.parametrize("damage", [None, "forecast", "activity", "archive", "extra_issue"])
def test_checkpoint_continuation_preserves_prior_rows(tmp_path, damage):
    source = Ledger(tmp_path / "source.sqlite")
    seed(source, SLOT - timedelta(days=9))
    old_issue = seed(source, SLOT)
    source.save_state(AgentState("preceding", old_issue))
    source.record_activity("preceding", "old-event", "agent", {"marker": "original"})
    previous_file = tmp_path / "preceding.sqlite"
    previous = checkpoint.private_ledger(
        source.path, previous_file, now=SLOT, find_archive=lambda *_: b"verified archive fixture"
    )
    candidate_file = tmp_path / "candidate.sqlite"
    checkpoint.restore_ledger(candidate_file, previous, slot=SLOT)
    candidate = Ledger(candidate_file)
    this_issue = seed(candidate, SLOT + timedelta(hours=1))
    candidate.save_state(AgentState("current", this_issue))
    candidate.record_activity("current", "new-event", "agent", {"marker": "current"})
    if damage == "extra_issue":
        seed(candidate, SLOT + timedelta(hours=2))
    elif damage is not None:
        statements = {
            "forecast": (
                "UPDATE forecasts SET record = record || ' ' WHERE issue = ?",
                (time_key(SLOT),),
            ),
            "activity": ("UPDATE activity SET record = '{}' WHERE event_id = 'old-event'", ()),
            "archive": ("UPDATE forecast_archive SET sha256 = ?", ("c" * 64,)),
        }
        sql, parameters = statements[damage]
        with candidate.connect(write=True) as db:
            db.execute(sql, parameters)

    if damage is None:
        checkpoint.verify_checkpoint_continuation(
            previous_file, candidate_file, forecast_count=192, activity_count=1
        )
        assert candidate.read(old_issue)[1] == source.read(old_issue)[1]
    else:
        with pytest.raises(ValueError, match="preserve preceding records"):
            checkpoint.verify_checkpoint_continuation(
                previous_file, candidate_file, forecast_count=192, activity_count=1
            )


@pytest.fixture
def recovery(tmp_path):
    live = Ledger(tmp_path / "live.sqlite")
    healthy = seed(live, SLOT - timedelta(hours=1))
    source = Ledger(tmp_path / "source.sqlite")
    current = seed(source, SLOT)
    blob = checkpoint.private_ledger(source.path, tmp_path / "copy.sqlite", now=SLOT)
    return live, healthy, current, blob


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        ("header", "invalid_sqlite"),
        ("truncated_gzip", "invalid_compression"),
        ("truncated_sqlite", "invalid_sqlite"),
        ("schema", "incompatible_schema"),
        ("slot", "slot_mismatch"),
        ("identity", "slot_mismatch"),
        ("forecast", "invalid_forecasts"),
        ("wal_destination", "active_journal"),
        ("replace", "replacement_failed"),
        ("interrupt", None),
    ],
)
def test_rejected_checkpoint_preserves_original(tmp_path, monkeypatch, recovery, damage, reason):
    live, healthy, _, blob = recovery
    before = sha256(live.path.read_bytes()).hexdigest()
    slot = SLOT
    if damage == "header":
        blob = gzip.compress(b"SQLite format 3\0" + b"\0" * 4096)
    elif damage == "truncated_gzip":
        blob = blob[:-8]
    elif damage == "truncated_sqlite":
        blob = gzip.compress(gzip.decompress(blob)[:-8])
    elif damage in ("schema", "identity", "forecast"):
        candidate = tmp_path / "invalid.sqlite"
        candidate.write_bytes(gzip.decompress(blob))
        with closing(sqlite3.connect(candidate)) as db, db:
            sql = {
                "schema": "DROP TABLE activity",
                "identity": "UPDATE checkpoint_identity SET slot = 'incorrect'",
                "forecast": "DELETE FROM forecasts WHERE horizon = 24",
            }
            db.execute(sql[damage])
        blob = gzip.compress(candidate.read_bytes())
    elif damage == "slot":
        slot += timedelta(hours=1)
    elif damage == "wal_destination":
        journal = live.path.with_name(live.path.name + "-wal")
        journal.write_bytes(b"fixture")
    elif damage in ("replace", "interrupt"):

        def reject(*args):
            if damage == "interrupt":
                raise KeyboardInterrupt
            raise PermissionError("private fixture path")

        monkeypatch.setattr(checkpoint.os, "replace", reject)

    if reason is None:
        with pytest.raises(KeyboardInterrupt):
            checkpoint.restore_ledger(live.path, blob, slot=slot)
    else:
        with pytest.raises(checkpoint.CheckpointError) as exc:
            checkpoint.restore_ledger(live.path, blob, slot=slot)
        assert exc.value.reason == reason
        assert str(tmp_path) not in str(exc.value)
    if damage == "wal_destination":
        assert journal.read_bytes() == b"fixture"
        journal.unlink()
    assert sha256(live.path.read_bytes()).hexdigest() == before
    metadata, rows = live.latest_healthy("lahore")
    assert metadata["issue"] == time_key(healthy.issue) and len(rows) == 192
    assert not list(tmp_path.glob(".live.sqlite-*.tmp"))
    print(f"{damage} preserved {before} and {len(rows)} healthy forecast keys")


def child(script, *args):
    return subprocess.check_output(
        [sys.executable, "-c", script, *map(str, args)],
        text=True,
        timeout=45,
    ).strip()


def test_valid_checkpoint_repeated_and_cross_process(tmp_path, recovery):
    live, _, current, blob = recovery
    source = tmp_path / "checkpoint.gz"
    source.write_bytes(blob)
    summary = child(
        """
import sys
from pathlib import Path
from atmosiq.ledger import Ledger
from atmosiq.ledger_checkpoint import restore_ledger
from atmosiq.time import timestamp
dest, source, slot = sys.argv[1:]
restore_ledger(Path(dest), Path(source).read_bytes(), slot=timestamp(slot))
metadata, rows = Ledger(Path(dest)).latest_healthy("lahore")
print(metadata["issue"], len(rows))
""",
        live.path,
        source,
        time_key(current.issue),
    )
    assert summary == f"{time_key(current.issue)} 192"
    first = live.path.read_bytes()
    checkpoint.restore_ledger(live.path, blob, slot=current.issue)
    assert live.path.read_bytes() == first


def test_recover_rejects_latest_bad_checkpoint_without_fallback(tmp_path, recovery):
    live, _, current, blob = recovery
    before = live.path.read_bytes()
    store = Store()
    older = current.issue - timedelta(hours=1)
    store.put(key(older, "ledger.sqlite.gz"), blob)
    store.put(key(current.issue, "ledger.sqlite.gz"), gzip.compress(b"broken"))
    with pytest.raises(checkpoint.CheckpointError, match="invalid_size_or_header"):
        recover(store, current.issue, tmp_path / "captures", live.path, 2)
    assert live.path.read_bytes() == before


def test_retention_archives_verified_issues_and_keeps_latest_healthy(tmp_path):
    ledger = Ledger(tmp_path / "source.sqlite")
    old_a = seed(ledger, SLOT - timedelta(days=11))
    old_b = seed(ledger, SLOT - timedelta(days=10), degraded=True)
    missing_archive = seed(ledger, SLOT - timedelta(days=10, hours=1))
    latest_healthy = seed(ledger, SLOT - timedelta(days=9))
    boundary = seed(ledger, SLOT - timedelta(days=8), degraded=True)
    latest = seed(ledger, SLOT, degraded=True)
    incomplete = issue_at(SLOT - timedelta(hours=1))
    ledger.publish(incomplete, [])
    store = Store()
    result = archive(store, ledger, old_a)
    archive(store, ledger, old_b)
    archive(store, ledger, latest_healthy)
    target = tmp_path / "copy.sqlite"
    baseline = checkpoint.private_ledger(ledger.path, tmp_path / "baseline.sqlite", now=SLOT)
    blob = checkpoint.private_ledger(
        ledger.path,
        target,
        now=SLOT,
        find_archive=lambda issue, rows: verified_archive(store, issue, rows),
    )
    retained = Ledger(tmp_path / "restored.sqlite")
    checkpoint.restore_ledger(retained.path, blob, slot=SLOT)
    for issue in (old_a, old_b):
        metadata, rows = retained.read(issue)
        assert rows == []
        assert metadata["availability"] == metadata["state"] == "archived"
        assert metadata["health"] == "unavailable"
        assert metadata["execution_state"] == "completed"
        assert metadata["execution_health"] == ("healthy" if issue == old_a else "degraded")
        reference = key(issue.issue, "handoff.json")
        assert metadata["archive"] == {
            "reference": reference,
            "sha256": sha256(store.get(reference)).hexdigest(),
        }
    for issue in (latest_healthy, missing_archive, boundary, latest):
        assert retained.read(issue)[0]["availability"] == "retained"
        assert len(retained.read(issue)[1]) == 192
    assert retained.read(incomplete)[0]["availability"] == "incomplete"
    assert retained.latest_healthy("lahore")[0]["issue"] == time_key(latest_healthy.issue)
    assert pipeline(store, tmp_path / "fresh", old_a.issue, now=SLOT) == result
    assert not store.issues
    summary = child(
        """
import sys
from pathlib import Path
from atmosiq.ledger import Ledger
ledger = Ledger(Path(sys.argv[1]))
print(ledger.latest_healthy("lahore")[0]["issue"])
""",
        retained.path,
    )
    assert summary == time_key(latest_healthy.issue)
    repeat = checkpoint.private_ledger(
        retained.path,
        tmp_path / "repeat.sqlite",
        now=SLOT,
        find_archive=lambda *_: None,
    )
    assert len(gzip.decompress(repeat)) == len(gzip.decompress(blob))
    with retained.connect() as db:
        assert db.execute("SELECT count(*) FROM forecast_archive").fetchone()[0] == 2
    print(
        f"checkpoint before: {len(gzip.decompress(baseline))} raw, {len(baseline)} compressed; "
        f"after: {len(gzip.decompress(blob))} raw, {len(blob)} compressed"
    )
    assert 0 < len(blob) <= checkpoint.MAX_CHECKPOINT


@pytest.mark.parametrize("lost_keys", [24, 192])
def test_completed_issue_with_missing_rows_is_unavailable(tmp_path, lost_keys):
    ledger = Ledger(tmp_path / "source.sqlite")
    previous = seed(ledger, SLOT - timedelta(hours=1))
    damaged = seed(ledger, SLOT)
    with ledger.connect(write=True) as db:
        db.execute(
            """DELETE FROM forecasts WHERE issue=? AND (output, horizon) IN (
               SELECT output, horizon FROM forecasts WHERE issue=? LIMIT ?)""",
            (time_key(SLOT), time_key(SLOT), lost_keys),
        )
    metadata, rows = ledger.read(damaged)
    assert metadata["execution_state"] == "completed"
    assert metadata["availability"] == metadata["health"] == "unavailable"
    assert len(rows) == 192 - lost_keys
    assert ledger.latest_healthy("lahore")[0]["issue"] == time_key(previous.issue)
    with pytest.raises(ValueError, match="require recovery"):
        ledger.finish(damaged)


def test_retention_failure_rolls_back_rows_and_archive_references(tmp_path, monkeypatch):
    ledger = Ledger(tmp_path / "source.sqlite")
    first = seed(ledger, SLOT - timedelta(days=10))
    second = seed(ledger, SLOT - timedelta(days=9))
    seed(ledger, SLOT)
    store = Store()
    archive(store, ledger, first)
    archive(store, ledger, second)
    target = tmp_path / "copy.sqlite"

    def interrupted(issue, rows):
        if issue == second:
            raise KeyboardInterrupt
        return verified_archive(store, issue, rows)

    with pytest.raises(KeyboardInterrupt):
        checkpoint.private_ledger(ledger.path, target, now=SLOT, find_archive=interrupted)
    failed_copy = Ledger(target)
    with failed_copy.connect() as db:
        assert not db.execute("SELECT * FROM forecast_archive").fetchall()
    assert failed_copy.read(first)[0]["availability"] == "retained"
    assert len(failed_copy.read(first)[1]) == len(ledger.read(first)[1]) == 192


def test_legacy_checkpoint_restores_old_pruned_issue_as_unavailable(tmp_path):
    ledger = Ledger(tmp_path / "legacy.sqlite")
    old = seed(ledger, SLOT - timedelta(days=9))
    current = seed(ledger, SLOT)
    with ledger.connect(write=True) as db:
        db.execute("DROP TABLE forecast_archive")
        db.execute("DELETE FROM forecasts WHERE issue=?", (time_key(old.issue),))
    target = tmp_path / "restored.sqlite"
    checkpoint.restore_ledger(target, gzip.compress(ledger.path.read_bytes()), slot=SLOT)
    restored = Ledger(target)
    assert len(restored.read(current)[1]) == 192
    metadata, rows = restored.read(old)
    assert not rows
    assert metadata["availability"] == "unavailable"
    assert metadata["execution_state"] == "completed"
    assert "execution_health" not in metadata and "archive" not in metadata
