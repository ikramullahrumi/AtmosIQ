"""Create and verify operational SQLite checkpoints at the recovery boundary."""

import gzip
import io
import os
import re
import sqlite3
import zlib
from contextlib import closing, suppress
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from atmosiq.domain import CITY
from atmosiq.forecast import time_key
from atmosiq.ingestion.capture_index import SLOT_FORMAT
from atmosiq.ledger import ISSUE_STATES, Ledger, issue_from_row, issue_health
from atmosiq.time import HOUR

MAX_CHECKPOINT = 16_000_000
MAX_LEDGER = 80_000_000
RETENTION = 8 * 24 * HOUR
IDENTITY = "checkpoint_identity"
ARCHIVE = "forecast_archive"
SCHEMA = {
    "issues": (
        "location issue portfolio cutoff state error_code schema_version",
        "location issue portfolio",
    ),
    "forecasts": (
        "location issue portfolio output horizon record",
        "location issue portfolio output horizon",
    ),
    "agent_state": ("run_id revision record", "run_id"),
    "activity": ("event_id run_id kind location issue recorded_at record", "event_id"),
    ARCHIVE: ("location issue portfolio health reference sha256", "location issue portfolio"),
    IDENTITY: ("version slot", "version"),
}
CHECKPOINT_REASONS = frozenset(
    {
        "invalid_compression",
        "invalid_size_or_header",
        "invalid_sqlite",
        "incompatible_schema",
        "slot_mismatch",
        "invalid_forecasts",
        "active_journal",
        "replacement_failed",
    }
)


class CheckpointError(ValueError):
    def __init__(self, reason):
        self.reason = reason
        super().__init__(f"Ledger checkpoint rejected ({reason})")


def archive_reference(slot):
    return f"{slot.strftime(SLOT_FORMAT)}/handoff.json"


def prune_forecasts(db, now, find_archive):
    protected = Ledger.healthy_issue(db, CITY)
    eligible = db.execute(
        """SELECT * FROM issues WHERE state='completed' AND issue < ?
           AND EXISTS (SELECT 1 FROM forecasts WHERE location=issues.location
                       AND issue=issues.issue AND portfolio=issues.portfolio)
           ORDER BY issue, portfolio""",
        (time_key(now - RETENTION),),
    ).fetchall()
    for row in eligible:
        issue = issue_from_row(row)
        if issue == protected:
            continue
        records = list(Ledger.rows(db, issue).values())
        health = issue_health(row["state"], records)
        if health == "unavailable" or (blob := find_archive(issue, records)) is None:
            continue
        db.execute(
            f"INSERT INTO {ARCHIVE} VALUES (?, ?, ?, ?, ?, ?)",
            (*issue.key, health, archive_reference(issue.issue), sha256(blob).hexdigest()),
        )
        db.execute("DELETE FROM forecasts WHERE location=? AND issue=? AND portfolio=?", issue.key)


def private_ledger(path, target, *, now, find_archive=None):
    with closing(sqlite3.connect(path)) as source, closing(sqlite3.connect(target)) as copy:
        source.backup(copy)
        copy.execute("PRAGMA journal_mode=DELETE")
    ledger = Ledger(target)
    with ledger.connect(write=True) as db:
        db.execute(
            f"CREATE TABLE IF NOT EXISTS {IDENTITY} "
            "(version INTEGER PRIMARY KEY, slot TEXT NOT NULL)"
        )
        db.execute(f"INSERT OR REPLACE INTO {IDENTITY} VALUES (1, ?)", (time_key(now),))
        if find_archive is not None:
            prune_forecasts(db, now, find_archive)
    verify_checkpoint(target, now)
    data = target.read_bytes()
    if len(data) > MAX_LEDGER:
        raise ValueError("ledger checkpoint exceeds the configured workspace budget")
    blob = gzip.compress(data, mtime=0)
    if len(blob) > MAX_CHECKPOINT:
        raise ValueError("ledger checkpoint exceeds the configured transport budget")
    return blob


def checkpoint_schema(db):
    objects = {
        row["name"]: row["type"] for row in db.execute("SELECT name, type FROM sqlite_schema")
    }
    for table, (columns, key) in SCHEMA.items():
        if table in (ARCHIVE, IDENTITY) and table not in objects:
            continue
        if objects.get(table) != "table":
            raise CheckpointError("incompatible_schema")
        fields = db.execute(f"PRAGMA table_info({table})").fetchall()
        primary = sorted((field["pk"], field["name"]) for field in fields if field["pk"])
        if [field["name"] for field in fields] != columns.split() or [
            name for _, name in primary
        ] != key.split():
            raise CheckpointError("incompatible_schema")
    if any(kind in ("trigger", "view") for kind in objects.values()):
        raise CheckpointError("incompatible_schema")
    if IDENTITY in objects and ARCHIVE not in objects:
        raise CheckpointError("incompatible_schema")
    relations = {
        "forecasts": ("issues", ("location", "issue", "portfolio")),
        "activity": ("agent_state", ("run_id",)),
        ARCHIVE: ("issues", ("location", "issue", "portfolio")),
    }
    for table, (parent, columns) in relations.items():
        if table in objects:
            keys = db.execute(f"PRAGMA foreign_key_list({table})").fetchall()
            if [(key["id"], key["table"], key["from"]) for key in keys] != [
                (0, parent, column) for column in columns
            ] or any(key["to"] is not None for key in keys):
                raise CheckpointError("incompatible_schema")
    return objects


def verify_contents(db, slot):
    objects = checkpoint_schema(db)
    issues = db.execute("SELECT * FROM issues ORDER BY issue DESC").fetchall()
    if not issues or (slot is not None and issues[0]["issue"] != time_key(slot)):
        raise CheckpointError("slot_mismatch")
    anchor = issue_from_row(issues[0]).issue
    if IDENTITY in objects:
        identity = db.execute(f"SELECT * FROM {IDENTITY}").fetchall()
        if [tuple(row) for row in identity] != [(1, time_key(anchor))]:
            raise CheckpointError("slot_mismatch")
    archives = {}
    if ARCHIVE in objects:
        archives = {
            (row["location"], row["issue"], row["portfolio"]): row
            for row in db.execute(f"SELECT * FROM {ARCHIVE}")
        }
    for row in issues:
        issue = issue_from_row(row)
        if row["schema_version"] != 1 or row["state"] not in ISSUE_STATES:
            raise CheckpointError("incompatible_schema")
        records = list(Ledger.rows(db, issue).values())
        old = issue.issue < anchor - RETENTION
        if archive := archives.pop(issue.key, None):
            if (
                not old
                or records
                or row["state"] != "completed"
                or archive["health"] not in ("healthy", "degraded")
                or archive["reference"] != archive_reference(issue.issue)
                or not re.fullmatch(r"[a-f0-9]{64}", archive["sha256"])
            ):
                raise CheckpointError("invalid_forecasts")
        elif row["state"] == "completed" and issue_health(row["state"], records) == "unavailable":
            # Old checkpoints could prune a whole issue without recording an archive reference.
            # Leave that historical completion intact. Ledger.read reports the rows unavailable.
            if records or not old:
                raise CheckpointError("invalid_forecasts")
    if archives:
        raise CheckpointError("invalid_forecasts")


def verify_checkpoint(path, slot):
    try:
        with closing(
            sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro&immutable=1", uri=True)
        ) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA trusted_schema=OFF")
            pages = db.execute("PRAGMA page_count").fetchone()[0]
            page_size = db.execute("PRAGMA page_size").fetchone()[0]
            if pages * page_size != path.stat().st_size:
                raise CheckpointError("invalid_sqlite")
            if [tuple(row) for row in db.execute("PRAGMA integrity_check")] != [("ok",)]:
                raise CheckpointError("invalid_sqlite")
            verify_contents(db, slot)
            if db.execute("PRAGMA foreign_key_check").fetchone() is not None:
                raise CheckpointError("invalid_forecasts")
    except sqlite3.Error:
        raise CheckpointError("invalid_sqlite") from None
    except CheckpointError:
        raise
    except (KeyError, ValueError, TypeError):
        raise CheckpointError("invalid_forecasts") from None


def verify_checkpoint_continuation(previous, candidate, *, forecast_count, activity_count):
    """Require the preceding ledger plus exactly the approved issue and its records."""
    additions = {
        "issues": 1,
        "forecasts": forecast_count,
        "agent_state": 1,
        "activity": activity_count,
        ARCHIVE: 0,
    }
    previous_uri = f"{previous.resolve().as_uri()}?mode=ro&immutable=1"
    candidate_uri = f"{candidate.resolve().as_uri()}?mode=ro&immutable=1"
    with closing(sqlite3.connect(candidate_uri, uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        db.execute("ATTACH DATABASE ? AS preceding", (previous_uri,))
        for table, added in additions.items():
            dropped = db.execute(
                f"SELECT * FROM preceding.{table} EXCEPT SELECT * FROM main.{table} LIMIT 1"
            ).fetchone()
            count = db.execute(
                f"SELECT (SELECT count(*) FROM main.{table}) "
                f"- (SELECT count(*) FROM preceding.{table})"
            ).fetchone()[0]
            if dropped is not None or count != added:
                raise ValueError("candidate checkpoint does not preserve preceding records")


def restore_ledger(path, blob, *, slot=None):
    if len(blob) > MAX_CHECKPOINT:
        raise CheckpointError("invalid_size_or_header")
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(blob)) as source:
            data = source.read(MAX_LEDGER + 1)
    except (OSError, EOFError, zlib.error):
        raise CheckpointError("invalid_compression") from None
    if len(data) > MAX_LEDGER or not data.startswith(b"SQLite format 3\0"):
        raise CheckpointError("invalid_size_or_header")
    if data[18:20] == b"\x02\x02":
        raise CheckpointError("active_journal")
    candidate = None
    try:
        with NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}-", suffix=".tmp", delete=False
        ) as file:
            candidate = Path(file.name)
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        verify_checkpoint(candidate, slot)
        # The workflow serializes ledger writers. Never replace a base file alongside a journal.
        if any(
            path.with_name(path.name + suffix).exists() for suffix in ("-wal", "-shm", "-journal")
        ):
            raise CheckpointError("active_journal")
        os.replace(candidate, path)
    except OSError:
        raise CheckpointError("replacement_failed") from None
    finally:
        if candidate is not None:
            with suppress(OSError):
                candidate.unlink(missing_ok=True)
