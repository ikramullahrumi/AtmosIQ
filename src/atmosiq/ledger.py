"""Durable issue publication and resumable workflow state."""

import json
import re
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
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
from atmosiq.time import HOUR, timestamp

ISSUE_STATES = {"pending", "incomplete", "failed", "completed"}
RUN_STATES = {"pending", "running", "incomplete", "failed", "completed"}
REF = re.compile(r"[a-zA-Z0-9_.:-]{1,128}")
ACTIVITY_KINDS = {"agent", "alert", "report", "llm_call", "drift", "notification", "retraining"}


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
    if state != "completed" or not complete_forecasts(records):
        return "unavailable"
    return "degraded" if any(row["model"] in PROVIDER_MODELS for row in records) else "healthy"


def complete_forecasts(records):
    return (
        len(records) == len(ISSUE_KEYS)
        and {(row["output"], row["horizon"]) for row in records} == ISSUE_KEYS
        and all(row["status"] in COMPLETE_STATUSES for row in records)
    )


def forecast_record(record, issue):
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
    if forecast.row(issue) != record:
        raise ValueError("forecast readback does not match its issue metadata")
    return forecast.output, forecast.horizon


def issue_from_row(row):
    issue = Issue(
        row["location"], timestamp(row["issue"]), timestamp(row["cutoff"]), row["portfolio"]
    )
    if (
        issue.key != (row["location"], row["issue"], row["portfolio"])
        or time_key(issue.cutoff) != row["cutoff"]
    ):
        raise ValueError("ledger issue times must use canonical UTC keys")
    return issue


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
                CREATE TABLE IF NOT EXISTS activity (
                    event_id TEXT PRIMARY KEY NOT NULL, run_id TEXT NOT NULL,
                    kind TEXT NOT NULL, location TEXT NOT NULL, issue TEXT NOT NULL,
                    recorded_at TEXT NOT NULL, record TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES agent_state
                );
                CREATE INDEX IF NOT EXISTS activity_lookup ON activity(kind, location, issue);
                CREATE TABLE IF NOT EXISTS forecast_archive (
                    location TEXT NOT NULL, issue TEXT NOT NULL, portfolio TEXT NOT NULL,
                    health TEXT NOT NULL, reference TEXT NOT NULL, sha256 TEXT NOT NULL,
                    PRIMARY KEY (location, issue, portfolio),
                    FOREIGN KEY (location, issue, portfolio) REFERENCES issues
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

    @staticmethod
    def rows(db, issue):
        selected = db.execute(
            "SELECT output, horizon, record FROM forecasts WHERE location=? AND issue=? "
            "AND portfolio=? ORDER BY output, horizon",
            issue.key,
        )
        rows = {}
        for entry in selected:
            record = json.loads(entry["record"])
            key = entry["output"], entry["horizon"]
            if forecast_record(record, issue) != key:
                raise ValueError("forecast readback does not match its issue metadata")
            rows[key] = record
        return rows

    def finish(self, issue):
        with self.connect(write=True) as db:
            return self._finish(db, issue)

    def _finish(self, db, issue):
        metadata = self.metadata(db, issue)
        complete = complete_forecasts(list(self.rows(db, issue).values()))
        if metadata["state"] == "completed" and not complete:
            raise ValueError("completed forecast records require recovery")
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
            if metadata["state"] != "completed":
                metadata["availability"] = "incomplete"
            elif metadata["health"] != "unavailable":
                metadata["availability"] = "retained"
            else:
                archive = db.execute(
                    "SELECT health, reference, sha256 FROM forecast_archive "
                    "WHERE location=? AND issue=? AND portfolio=?",
                    issue.key,
                ).fetchone()
                metadata["execution_state"] = metadata["state"]
                metadata["state"] = metadata["availability"] = "unavailable"
                if archive is not None and not records:
                    metadata["state"] = metadata["availability"] = "archived"
                    metadata["execution_health"] = archive["health"]
                    metadata["archive"] = {
                        "reference": archive["reference"],
                        "sha256": archive["sha256"],
                    }
            return metadata, records

    @staticmethod
    def healthy_issue(db, location):
        row = db.execute(
            """SELECT * FROM issues WHERE location=? AND state='completed'
                   AND (SELECT count(*) FROM forecasts
                       WHERE location=issues.location AND issue=issues.issue
                       AND portfolio=issues.portfolio) = ?
                   AND NOT EXISTS (
                       SELECT 1 FROM forecasts
                       WHERE location=issues.location AND issue=issues.issue
                       AND portfolio=issues.portfolio AND (
                           json_extract(record, '$.model') IN (?, ?)
                           OR json_extract(record, '$.status')
                               NOT IN ('ok', 'fallback', 'undefined')
                       )
                   ) ORDER BY issue DESC, cutoff DESC, portfolio LIMIT 1""",
            (location, len(ISSUE_KEYS), *PROVIDER_MODELS),
        ).fetchone()
        return issue_from_row(row) if row is not None else None

    def latest_healthy(self, location):
        with self.connect() as db:
            db.execute("BEGIN")
            issue = self.healthy_issue(db, location)
            if issue is None:
                return None
            row = self.metadata(db, issue)
            records = list(self.rows(db, issue).values())
            if issue_health("completed", records) != "healthy":
                raise ValueError("latest completed issue failed readback verification")
            return {**dict(row), "health": "healthy"}, records

    def past_forecasts(self, location, output, horizon, start, end, model_version):
        with self.connect() as db:
            rows = db.execute(
                """SELECT record FROM forecasts JOIN issues USING (location, issue, portfolio)
                   WHERE location=? AND output=? AND horizon=? AND state='completed'
                     AND issue BETWEEN ? AND ? AND json_extract(record, '$.status')='ok'
                     AND (SELECT count(*) FROM forecasts AS all_rows
                          WHERE all_rows.location=issues.location AND all_rows.issue=issues.issue
                          AND all_rows.portfolio=issues.portfolio) = ?
                     AND json_extract(record, '$.model_version')=? ORDER BY issue, portfolio""",
                (
                    location,
                    output,
                    horizon,
                    time_key(start - horizon * HOUR),
                    time_key(end - horizon * HOUR),
                    len(ISSUE_KEYS),
                    model_version,
                ),
            )
            return [json.loads(row["record"]) for row in rows]

    def load_state(self, run_id):
        with self.connect() as db:
            row = db.execute("SELECT record FROM agent_state WHERE run_id=?", (run_id,)).fetchone()
        return AgentState.restore(json.loads(row["record"])) if row is not None else None

    def record_activity(self, run_id, event_id, kind, record):
        with self.connect(write=True) as db:
            return self._record_activity(db, run_id, event_id, kind, record)

    def _record_activity(self, db, run_id, event_id, kind, record):
        if kind not in ACTIVITY_KINDS or not REF.fullmatch(event_id):
            raise ValueError("invalid activity kind or identity")
        state = db.execute("SELECT record FROM agent_state WHERE run_id=?", (run_id,)).fetchone()
        if state is None:
            raise ValueError("activity requires a saved agent run")
        issue = AgentState.restore(json.loads(state["record"])).issue
        db.execute(
            "INSERT INTO activity VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
            (
                event_id,
                run_id,
                kind,
                issue.location,
                time_key(issue.issue),
                time_key(datetime.now(UTC)),
                payload(record),
            ),
        )
        row = db.execute("SELECT * FROM activity WHERE event_id=?", (event_id,)).fetchone()
        if row["kind"] != kind or row["location"] != issue.location:
            raise ValueError("activity identity belongs to a different kind or location")
        return self.activity_row(row)

    def latest_alert(self, location, rule, policy):
        with self.connect() as db:
            row = self._latest_alert(db, location, rule, policy)
            return self.activity_row(row) if row else None

    @staticmethod
    def _latest_alert(db, location, rule, policy):
        return db.execute(
            """SELECT * FROM activity WHERE kind='alert' AND location=?
               AND json_extract(record, '$.rule')=?
               AND json_extract(record, '$.threshold_version')=?
               ORDER BY issue DESC, recorded_at DESC, event_id DESC LIMIT 1""",
            (location, rule, policy),
        ).fetchone()

    def record_alert(self, state, event_id, record, expected):
        with self.connect(write=True) as db:
            prior = self._latest_alert(
                db,
                state.issue.location,
                record["rule"],
                record["threshold_version"],
            )
            if (prior["event_id"] if prior else None) != expected:
                return None
            if prior and prior["issue"] >= time_key(state.issue.issue):
                return None
            return self._record_activity(db, state.run_id, event_id, "alert", record)

    @staticmethod
    def activity_row(row):
        return {**dict(row), "schema_version": 1, "record": json.loads(row["record"])}

    def activity_event(self, event_id):
        with self.connect() as db:
            row = db.execute("SELECT * FROM activity WHERE event_id=?", (event_id,)).fetchone()
            return self.activity_row(row) if row is not None else None

    def activities(self, kind, *, run_id=None, location=None):
        with self.connect() as db:
            rows = db.execute(
                "SELECT * FROM activity WHERE kind=? AND (? IS NULL OR run_id=?) "
                "AND (? IS NULL OR location=?) ORDER BY issue, recorded_at, event_id",
                (kind, run_id, run_id, location, location),
            )
            return [self.activity_row(row) for row in rows]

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
