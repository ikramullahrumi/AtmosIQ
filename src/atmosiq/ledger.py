"""Durable issue publication and resumable workflow state."""

import json
import re
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Protocol

from atmosiq.forecast import (
    COMPLETE_STATUSES,
    ISSUE_KEYS,
    PROVIDER_MODELS,
    Forecast,
    Issue,
    time_key,
)
from atmosiq.time import timestamp

ISSUE_STATES = {"pending", "incomplete", "failed", "completed"}
RUN_STATES = {"pending", "running", "incomplete", "failed", "completed"}
REF = re.compile(r"[a-zA-Z0-9_.:-]{1,128}")


@dataclass(frozen=True)
class AgentState:
    run_id: str
    issue: Issue
    status: str = "pending"
    feature_refs: tuple[str, ...] = ()
    forecast_ref: str | None = None
    checkpoints: tuple[str, ...] = ()
    alert_refs: tuple[str, ...] = ()
    report_refs: tuple[str, ...] = ()
    drift_refs: tuple[str, ...] = ()
    error_codes: tuple[str, ...] = ()
    fallback_codes: tuple[str, ...] = ()
    revision: int = 0

    def __post_init__(self):
        groups = (
            self.feature_refs,
            self.checkpoints,
            self.alert_refs,
            self.report_refs,
            self.drift_refs,
            self.error_codes,
            self.fallback_codes,
            (self.forecast_ref,) if self.forecast_ref else (),
        )
        if (
            self.status not in RUN_STATES
            or type(self.revision) is not int
            or self.revision < 0
            or not REF.fullmatch(self.run_id)
            or any(not REF.fullmatch(ref) for group in groups for ref in group)
        ):
            raise ValueError("agent state requires a valid revision, status and opaque references")

    def snapshot(self):
        result = asdict(self)
        result.update(
            schema_version=1,
            issue={
                "location": self.issue.location,
                "issue": time_key(self.issue.issue),
                "cutoff": time_key(self.issue.cutoff),
                "portfolio_version": self.issue.portfolio_version,
            },
        )
        return result

    @classmethod
    def restore(cls, state):
        state = dict(state)
        if state.pop("schema_version") != 1:
            raise ValueError("unsupported agent state schema")
        issue = state.pop("issue")
        for name in (
            "feature_refs",
            "checkpoints",
            "alert_refs",
            "report_refs",
            "drift_refs",
            "error_codes",
            "fallback_codes",
        ):
            state[name] = tuple(state[name])
        return cls(
            issue=Issue(
                issue["location"],
                timestamp(issue["issue"]),
                timestamp(issue["cutoff"]),
                issue["portfolio_version"],
            ),
            **state,
        )


class ActivityStore(Protocol):
    """Persistence boundary for later workflow calls and activity records."""

    def record_activity(self, run_id: str, event_id: str, kind: str, payload: dict) -> None: ...


def payload(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def issue_health(state, records):
    if state != "completed":
        return "unavailable"
    return "degraded" if any(row["model"] in PROVIDER_MODELS for row in records) else "healthy"


class Ledger:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS issues (
                    location TEXT NOT NULL, issue TEXT NOT NULL, portfolio TEXT NOT NULL,
                    cutoff TEXT NOT NULL, state TEXT NOT NULL, error_code TEXT,
                    schema_version INTEGER NOT NULL DEFAULT 1,
                    PRIMARY KEY (location, issue, portfolio)
                );
                CREATE TABLE IF NOT EXISTS forecasts (
                    location TEXT NOT NULL, issue TEXT NOT NULL, portfolio TEXT NOT NULL,
                    output TEXT NOT NULL, horizon INTEGER NOT NULL, record TEXT NOT NULL,
                    PRIMARY KEY (location, issue, portfolio, output, horizon),
                    FOREIGN KEY (location, issue, portfolio) REFERENCES issues
                );
                CREATE TABLE IF NOT EXISTS agent_state (
                    run_id TEXT PRIMARY KEY NOT NULL, revision INTEGER NOT NULL,
                    record TEXT NOT NULL
                );
            """)

    @contextmanager
    def connect(self, *, write=False):
        db = sqlite3.connect(self.path, timeout=10)
        try:
            db.execute("PRAGMA foreign_keys=ON")
            db.row_factory = sqlite3.Row
            with db:
                if write:
                    db.execute("BEGIN IMMEDIATE")
                yield db
        finally:
            db.close()

    def reserve(self, issue):
        with self.connect(write=True) as db:
            return self._reserve(db, issue)["state"]

    def _reserve(self, db, issue):
        db.execute(
            "INSERT INTO issues(location, issue, portfolio, cutoff, state) "
            "VALUES (?, ?, ?, ?, 'pending') ON CONFLICT DO NOTHING",
            (*issue.key, time_key(issue.cutoff)),
        )
        return self.metadata(db, issue)

    def metadata(self, db, issue):
        row = db.execute(
            "SELECT * FROM issues WHERE location=? AND issue=? AND portfolio=?", issue.key
        ).fetchone()
        if row is None or row["cutoff"] != time_key(issue.cutoff):
            raise ValueError("issue is not reserved or its acquisition cutoff differs")
        return row

    def write(self, issue, forecasts):
        with self.connect(write=True) as db:
            self._write(db, issue, forecasts)

    def _write(self, db, issue, forecasts):
        incoming = {}
        for forecast in forecasts:
            row = payload(forecast.row(issue))
            key = forecast.output, forecast.horizon
            if key in incoming and incoming[key] != row:
                raise ValueError("conflicting duplicate forecast key within publication")
            incoming[key] = row
        meta = self.metadata(db, issue)
        for (output, horizon), row in incoming.items():
            if meta["state"] == "completed":
                old = db.execute(
                    "SELECT record FROM forecasts WHERE location=? AND issue=? AND portfolio=? "
                    "AND output=? AND horizon=?",
                    (*issue.key, output, horizon),
                ).fetchone()
                if old is None or old["record"] != row:
                    raise ValueError("completed forecast issues are immutable")
            else:
                db.execute(
                    "INSERT INTO forecasts VALUES (?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT DO UPDATE SET record=excluded.record",
                    (*issue.key, output, horizon, row),
                )
        if incoming and meta["state"] != "completed":
            db.execute(
                "UPDATE issues SET state='incomplete', error_code=NULL "
                "WHERE location=? AND issue=? AND portfolio=?",
                issue.key,
            )

    def rows(self, db, issue):
        selected = db.execute(
            "SELECT output, horizon, record FROM forecasts WHERE location=? AND issue=? "
            "AND portfolio=? ORDER BY output, horizon",
            issue.key,
        )
        rows = {}
        for entry in selected:
            record = json.loads(entry["record"])
            forecast = Forecast(
                record["output"],
                record["horizon"],
                record["value"],
                record["model"],
                record["model_version"],
                record["status"],
                tuple(record["provenance"]),
                record["reason"],
                record["fallback_reason"],
            )
            key = entry["output"], entry["horizon"]
            if (forecast.output, forecast.horizon) != key or forecast.row(issue) != record:
                raise ValueError("forecast readback does not match its issue metadata")
            rows[key] = record
        return rows

    def finish(self, issue):
        with self.connect(write=True) as db:
            return self._finish(db, issue)

    def _finish(self, db, issue):
        self.metadata(db, issue)
        rows = self.rows(db, issue)
        complete = rows.keys() == ISSUE_KEYS and all(
            row["status"] in COMPLETE_STATUSES for row in rows.values()
        )
        state = "completed" if complete else "incomplete"
        db.execute(
            "UPDATE issues SET state=?, error_code=NULL "
            "WHERE location=? AND issue=? AND portfolio=?",
            (state, *issue.key),
        )
        return state

    def fail(self, issue, code):
        if not REF.fullmatch(code):
            raise ValueError("use an opaque failure code")
        with self.connect(write=True) as db:
            if self.metadata(db, issue)["state"] == "completed":
                raise ValueError("completed forecast issues are immutable")
            db.execute(
                "UPDATE issues SET state='failed', error_code=? "
                "WHERE location=? AND issue=? AND portfolio=?",
                (code, *issue.key),
            )

    def publish(self, issue, forecasts):
        with self.connect(write=True) as db:
            self._reserve(db, issue)
            self._write(db, issue, forecasts)
            return self._finish(db, issue)

    def read(self, issue):
        with self.connect() as db:
            db.execute("BEGIN")
            metadata = dict(self.metadata(db, issue))
            records = list(self.rows(db, issue).values())
            metadata["health"] = issue_health(metadata["state"], records)
            return metadata, records

    def latest_healthy(self, location):
        with self.connect() as db:
            db.execute("BEGIN")
            row = db.execute(
                """SELECT * FROM issues WHERE location=? AND state='completed'
                   AND NOT EXISTS (
                       SELECT 1 FROM forecasts
                       WHERE location=issues.location AND issue=issues.issue
                       AND portfolio=issues.portfolio AND json_extract(record, '$.model') IN (?, ?)
                   ) ORDER BY issue DESC, cutoff DESC, portfolio LIMIT 1""",
                (location, *PROVIDER_MODELS),
            ).fetchone()
            if row is None:
                return None
            issue = Issue(
                location, timestamp(row["issue"]), timestamp(row["cutoff"]), row["portfolio"]
            )
            records = self.rows(db, issue)
            if records.keys() != ISSUE_KEYS or any(
                r["status"] not in COMPLETE_STATUSES for r in records.values()
            ):
                raise ValueError("latest completed issue failed readback verification")
            return {**dict(row), "health": "healthy"}, list(records.values())

    def load_state(self, run_id):
        with self.connect() as db:
            row = db.execute("SELECT record FROM agent_state WHERE run_id=?", (run_id,)).fetchone()
        return AgentState.restore(json.loads(row["record"])) if row is not None else None

    def save_state(self, state):
        with self.connect(write=True) as db:
            row = db.execute(
                "SELECT revision, record FROM agent_state WHERE run_id=?", (state.run_id,)
            ).fetchone()
            if row is None:
                if state.revision:
                    raise ValueError("new agent state must start at revision zero")
            else:
                prior = AgentState.restore(json.loads(row["record"]))
                if prior.issue != state.issue or prior.revision != state.revision:
                    raise ValueError("agent state issue or revision conflict")
                if prior.status == "completed" and prior != state:
                    raise ValueError("completed agent state is immutable")
                if prior == state:
                    return prior
                state = replace(state, revision=state.revision + 1)
            db.execute(
                "INSERT INTO agent_state VALUES (?, ?, ?) "
                "ON CONFLICT DO UPDATE SET revision=excluded.revision, record=excluded.record",
                (state.run_id, state.revision, payload(state.snapshot())),
            )
        return state
