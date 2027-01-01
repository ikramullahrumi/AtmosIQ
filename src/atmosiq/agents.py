"""Run Lahore forecast, alert, drift and reporting agents from one persisted issue."""

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context

from atmosiq.alerts import RULES, Rule, assess, transition
from atmosiq.domain import CITY
from atmosiq.forecast import ISSUE_KEYS, PROVIDER_MODELS, Inputs, Issue, forecast, time_key
from atmosiq.ingestion.operational import LIVE_SOURCES
from atmosiq.ledger import AgentState, Ledger
from atmosiq.model_selection import document_hash
from atmosiq.monitoring import Monitor
from atmosiq.operations import COMPARISON, WORK, load_inputs, load_predictors
from atmosiq.registry import routing
from atmosiq.targets import HORIZONS, OUTPUTS
from atmosiq.time import HOUR, LOCAL_TIME, as_utc, timestamp
from atmosiq.wording import openrouter_wording


class GraphState(TypedDict):
    shared: AgentState


def event_id(kind, *key):
    return f"{kind}:{document_hash(key)}"


def forecast_sources(rows):
    return dict(
        Counter(
            "unavailable"
            if row["status"] in ("unavailable", "stale", "failed")
            else "provider_fallback"
            if row["model"] in PROVIDER_MODELS
            else "persistence"
            if row["model"] == "persistence"
            else "trained_model"
            for row in rows
        )
    )


def captured(issue, records):
    inputs = Inputs(records, issue)
    for source in LIVE_SOURCES:
        for field in source.fields:
            for horizon in (0, *HORIZONS):
                row = inputs.get(field, issue.issue + horizon * HOUR, (source.name,))
                if row is None or row.value is None or row.published_issue_at != issue.cutoff:
                    return False
    return True


def forecast_highlights(rows):
    highlights = []
    for output in OUTPUTS:
        values = [row for row in rows if row["output"] == output and row["value"] is not None]
        if not values or output == "wind_direction_10m":
            continue
        peak = max(values, key=lambda row: (row["value"], -row["horizon"]))
        low = min(row["value"] for row in values)
        highlights.append(
            {
                "output": output,
                "low": low,
                "peak": peak["value"],
                "unit": peak["unit"],
                "peak_time": peak["valid_time"],
            }
        )
        if output == "wind_speed_10m":
            bearing = next(
                (
                    row
                    for row in rows
                    if row["output"] == "wind_direction_10m"
                    and row["horizon"] == peak["horizon"]
                    and row["value"] is not None
                ),
                None,
            )
            if bearing:
                highlights[-1]["bearing_at_peak_degrees"] = bearing["value"]
    return highlights


class Agents:
    def __init__(self, ledger, *, rules=RULES, monitors=(), samples=(), wording=None):
        self.ledger = ledger
        self.rules = tuple(rules)
        self.monitors = tuple(monitors)
        self.samples = tuple(samples)
        self.wording = wording
        if len({rule.name for rule in self.rules}) != len(self.rules):
            raise ValueError("alert rule names must be unique")
        if len({monitor.name for monitor in self.monitors}) != len(self.monitors):
            raise ValueError("monitor names must be unique")
        self.policy = event_id("advisories-v1", [asdict(rule) for rule in self.rules])

    def run(self, issue, *, ingested, predict, as_of, daily=False):
        as_of = as_utc(as_of)
        if as_of < issue.cutoff:
            raise ValueError("workflow time precedes the acquisition cutoff")
        run_id = event_id("agents", issue.key)
        state = self.ledger.load_state(run_id)
        if state and state.issue != issue:
            raise ValueError("agent run is bound to a different acquisition cutoff")
        if state and state.forecast_ref:
            metadata, _ = self.ledger.read(issue)
            if metadata["availability"] in ("archived", "unavailable"):
                raise ValueError("forecast records require verified archive recovery")
        if state and "done" in state.checkpoints:
            return state
        if state is None:
            state = self.ledger.save_state(AgentState(run_id, issue, status="running"))
        elif state.status == "failed":
            state = self.ledger.save_state(
                replace(state, status="running", error_codes=(), checkpoints=())
            )
        revision = self.start_revision(state)
        started = self.ledger.record_activity(
            run_id,
            event_id("start", run_id, revision),
            "agent",
            {
                "agent": "workflow",
                "status": "started",
                "as_of": time_key(as_of),
                "daily": daily,
                "start_revision": revision,
            },
        )["record"]
        as_of = timestamp(started["as_of"])
        handlers = {
            "forecast": lambda shared: self.forecast(shared, ingested, predict, as_of),
            "alert": lambda shared: self.alert(shared, as_of),
            "drift": lambda shared: self.drift(shared, as_of),
            "report": lambda shared: self.report(shared, started["daily"]),
        }
        graph = StateGraph(GraphState)
        for name, handler in handlers.items():
            graph.add_node(name, self.node(name, handler))
        graph.add_edge(START, "forecast")
        graph.add_conditional_edges(
            "forecast",
            lambda data: "alert" if data["shared"].forecast_ref else END,
            ["alert", END],
        )
        graph.add_edge("alert", "drift")
        graph.add_conditional_edges(
            "drift",
            lambda data: "report" if started["daily"] or data["shared"].alert_refs else END,
            ["report", END],
        )
        graph.add_edge("report", END)
        with tracing_context(enabled=False):
            result = graph.compile().invoke({"shared": state})
        return self.finish(result)["shared"]

    def start_revision(self, state):
        if not state.checkpoints:
            return state.revision
        attempts = self.ledger.activities("agent", run_id=state.run_id)
        starts = [
            event["record"]["start_revision"]
            for event in attempts
            if event["record"].get("agent") == "workflow"
        ]
        return max(starts, default=0)

    def node(self, name, handler):
        def execute(data):
            state = data["shared"]
            if name in state.checkpoints:
                return data
            started = monotonic()
            try:
                next_state, outcome = handler(state)
            except (OSError, ValueError, RuntimeError, KeyError, TypeError):
                error = f"{name}_failed"
                next_state = replace(state, error_codes=(*state.error_codes, error))
                outcome = {"status": "failed", "reason": error}
            outcome["duration_ms"] = round((monotonic() - started) * 1000)
            identity = event_id("node", state.run_id, name)
            if outcome["status"] == "failed":
                identity = event_id("node_failure", state.run_id, name, state.revision)
            self.ledger.record_activity(state.run_id, identity, "agent", {"agent": name, **outcome})
            return {
                "shared": self.ledger.save_state(
                    replace(next_state, checkpoints=(*state.checkpoints, name))
                )
            }

        return execute

    def finish(self, data):
        state = data["shared"]
        if state.forecast_ref is None:
            return {"shared": self.ledger.save_state(replace(state, status="failed"))}
        meta, _ = self.ledger.read(state.issue)
        status = (
            "completed" if meta["state"] == "completed" and not state.error_codes else "incomplete"
        )
        state = self.ledger.save_state(
            replace(
                state,
                status=status,
                checkpoints=(*state.checkpoints, "done"),
            )
        )
        return {"shared": state}

    def forecast(self, state, ingested, predict, as_of):
        if not ingested:
            raise ValueError("verified ingestion is required")
        issue = state.issue
        self.ledger.reserve(issue)
        metadata, rows = self.ledger.read(issue)
        if metadata["availability"] in ("archived", "unavailable"):
            raise ValueError("forecast records require verified archive recovery")
        if metadata["state"] != "completed":
            try:
                self.ledger.publish(issue, predict())
            except (OSError, ValueError, RuntimeError):
                self.ledger.fail(issue, "forecast_agent_failed")
                raise
            metadata, rows = self.ledger.read(issue)
        stale = as_of - issue.cutoff > 2 * HOUR
        ref = event_id("issue", issue.key)
        summary = {
            "status": metadata["state"],
            "acquisition": "verified",
            "forecast_ref": ref,
            "health": metadata["health"],
            "freshness": "stale" if stale else "fresh",
            "acquisition_cutoff": time_key(issue.cutoff),
            "sources": forecast_sources(rows),
            "row_statuses": dict(Counter(row["status"] for row in rows)),
            "expected_keys": len(ISSUE_KEYS),
            "actual_keys": len(rows),
            "portfolio_version": issue.portfolio_version,
        }
        return replace(
            state,
            forecast_ref=ref,
            fallback_codes=("provider_forecast",)
            if summary["sources"].get("provider_fallback")
            else (),
        ), summary

    def alert(self, state, as_of):
        _, rows = self.ledger.read(state.issue)
        stale = as_of - state.issue.cutoff > 2 * HOUR
        recorded = {
            event["record"]["rule"]: event["event_id"]
            for event in self.ledger.activities("alert", run_id=state.run_id)
        }
        references, assessments = [], []
        for rule in self.rules:
            current = assess(rows, rule, stale=stale, as_of=as_of)
            assessments.append(
                {
                    key: current[key]
                    for key in ("rule", "status", "severity", "available", "limitations")
                }
            )
            reference = recorded.get(rule.name) or self.publish_alert(state, rule, current)
            if reference is not None:
                references.append(reference)
        return replace(state, alert_refs=tuple(references)), {
            "status": "completed",
            "assessments": assessments,
        }

    def publish_alert(self, state, rule, current):
        issue_time = time_key(state.issue.issue)
        location = state.issue.location
        for _ in range(3):
            prior = self.ledger.latest_alert(location, rule.name, self.policy)
            if prior and prior["issue"] >= issue_time:
                return prior["event_id"] if prior["run_id"] == state.run_id else None
            event = transition(
                current, prior and prior["record"], location, issue_time, self.policy
            )
            if event is None:
                return None
            identity = event_id("alert", event["alert_id"], event["transition"], event["severity"])
            headline = rule.category.replace("_", " ").capitalize()
            choices = (f"Lahore {headline.lower()} advisory", f"{headline} outlook for Lahore")
            if event["transition"] == "resolved":
                title, wording = f"{headline} advisory resolved", "deterministic"
            else:
                facts = {
                    field: event[field] for field in ("rule", "category", "transition", "severity")
                }
                title, wording = self.title(state, identity, "alert", facts, choices)
            stored = self.ledger.record_alert(
                state,
                identity,
                {
                    **event,
                    "forecast_ref": state.forecast_ref,
                    "title": title,
                    "wording": wording,
                },
                prior["event_id"] if prior else None,
            )
            if stored is not None:
                return identity
        raise RuntimeError("advisory episode changed during publication")

    def drift(self, state, as_of):
        references, results = [], []
        for monitor in self.monitors:
            record = monitor.compare(self.ledger, state.issue, self.samples, as_of)
            identity = event_id(
                "drift",
                state.issue.location,
                monitor.name,
                monitor.reference,
                record["threshold_version"],
                record["status"],
                record["evidence"],
            )
            self.ledger.record_activity(state.run_id, identity, "drift", record)
            references.append(identity)
            results.append(record["status"])
            if record["status"] == "breach":
                day = as_of.astimezone(LOCAL_TIME).date().isoformat()
                for kind in ("notification", "retraining"):
                    request = event_id(
                        kind, state.issue.location, monitor.name, monitor.reference, day
                    )
                    self.ledger.record_activity(
                        state.run_id,
                        request,
                        kind,
                        {
                            "drift_ref": identity,
                            "status": "pending_review",
                            "day": day,
                        },
                    )
        return replace(state, drift_refs=tuple(references)), {
            "status": "completed" if results else "insufficient_evidence",
            "results": results,
        }

    def title(self, state, identity, agent, subject, choices):
        if self.wording is None:
            return choices[0], "deterministic"
        return self.wording.choose(self.ledger, state.run_id, identity, agent, subject, choices)

    def report(self, state, daily):
        issue = state.issue
        day = issue.issue.astimezone(LOCAL_TIME).date().isoformat()
        triggers = [("daily", day)] if daily else []
        triggers.extend(("alert", alert) for alert in state.alert_refs)
        metadata, rows = self.ledger.read(issue)
        forecast_event = self.ledger.activity_event(event_id("node", state.run_id, "forecast"))[
            "record"
        ]
        counts = forecast_sources(rows)
        references = []
        for trigger, key in triggers:
            identity = event_id("report", issue.location, trigger, key)
            prior = self.ledger.activity_event(identity)
            if prior is None:
                alert = self.ledger.activity_event(key)["record"] if trigger == "alert" else None
                highlights = forecast_highlights(rows)
                title, wording = self.title(
                    state,
                    identity,
                    "report",
                    {
                        "issue_time": metadata["issue"],
                        "health": metadata["health"],
                        "source_counts": counts,
                        "highlights": highlights,
                    },
                    (
                        "Lahore forecast report",
                        "Lahore weather and air-quality outlook",
                    ),
                )
                available = sum(row["value"] is not None for row in rows)
                lines = [
                    f"Forecast issue {metadata['issue']} covers {available} of "
                    f"{len(ISSUE_KEYS)} forecast keys.",
                    f"Issue health: {metadata['health']}. "
                    f"Freshness: {forecast_event['freshness']}.",
                ]
                lines.extend(
                    f"{kind.replace('_', ' ').capitalize()}: {count}."
                    for kind, count in sorted(counts.items())
                )
                if alert:
                    lines.append(
                        f"{alert['title']}: {alert['transition']} (severity {alert['severity']})."
                    )
                drift_status = Counter(
                    self.ledger.activity_event(ref)["record"]["status"] for ref in state.drift_refs
                )
                if drift_status:
                    lines.extend(
                        f"Drift {kind.replace('_', ' ')}: {count}."
                        for kind, count in sorted(drift_status.items())
                    )
                else:
                    lines.append("No compatible drift result is available for this issue.")
                for item in highlights:
                    name = item["output"].replace("_", " ")
                    lines.append(
                        f"{name}: {item['low']:g} to {item['peak']:g} {item['unit']}. "
                        f"Peak valid time {item['peak_time']}."
                    )
                self.ledger.record_activity(
                    state.run_id,
                    identity,
                    "report",
                    {
                        "trigger": trigger,
                        "trigger_ref": key,
                        "forecast_ref": state.forecast_ref,
                        "alert_refs": list(state.alert_refs),
                        "drift_refs": list(state.drift_refs),
                        "issue_time": metadata["issue"],
                        "health": metadata["health"],
                        "freshness": forecast_event["freshness"],
                        "sources": counts,
                        "values": available,
                        "expected_keys": len(ISSUE_KEYS),
                        "title": title,
                        "wording": wording,
                        "text": "\n".join(lines),
                        "highlights": highlights,
                    },
                )
            references.append(identity)
        return replace(state, report_refs=tuple(references)), {
            "status": "completed",
            "reports": references,
        }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--issue", type=timestamp, required=True)
    parser.add_argument("--cutoff", type=timestamp, required=True)
    parser.add_argument("--portfolio-version", required=True)
    parser.add_argument("--as-of", type=timestamp)
    parser.add_argument("--daily", action="store_true")
    parser.add_argument("--ledger", type=Path, default=WORK / "ledger.sqlite")
    parser.add_argument("--comparison", type=Path, default=COMPARISON)
    parser.add_argument("--packages", type=Path)
    parser.add_argument("--monitoring", type=Path)
    parser.add_argument("--rules", type=Path)
    parser.add_argument("--provider-fallback", action="append", choices=tuple(OUTPUTS), default=[])
    parser.add_argument("--owner-confirmed-llm", action="store_true")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--captures", type=Path)
    source.add_argument("--input-file", type=Path)
    args = parser.parse_args(argv)
    try:
        issue = Issue(CITY, args.issue, args.cutoff, args.portfolio_version)
        manifest = routing()
        if issue.portfolio_version != manifest.version:
            raise ValueError("requested portfolio version differs from the configured candidate")
        ledger = Ledger(args.ledger)
        state = ledger.load_state(event_id("agents", issue.key))
        records = () if state and "forecast" in state.checkpoints else load_inputs(args, issue)
        evidence = json.loads(args.monitoring.read_bytes()) if args.monitoring else {}
        if args.monitoring and evidence.get("schema_version") != 1:
            raise ValueError("unsupported monitoring file schema")
        rules = RULES
        if args.rules:
            rule_config = json.loads(args.rules.read_bytes())
            if rule_config.get("schema_version") != 1:
                raise ValueError("unsupported alert rule file schema")
            rules = [
                Rule(**{**item, "levels": tuple(item["levels"])}) for item in rule_config["rules"]
            ]
        agents = Agents(
            ledger,
            rules=rules,
            monitors=[Monitor(**item) for item in evidence.get("references", [])],
            samples=evidence.get("samples", []),
            wording=openrouter_wording(owner_confirmed=True) if args.owner_confirmed_llm else None,
        )
        result = agents.run(
            issue,
            ingested=captured(issue, records),
            daily=args.daily,
            as_of=args.as_of or datetime.now(UTC),
            predict=lambda: forecast(
                issue,
                manifest,
                records,
                load_predictors(args, manifest),
                provider_fallback=args.provider_fallback,
            ),
        )
    except (OSError, KeyError, ValueError, RuntimeError, TypeError) as error:
        print(f"Agent workflow could not run ({type(error).__name__})", file=sys.stderr)
        return 1
    print(json.dumps(result.snapshot(), indent=2))
    return int(result.status == "failed")


if __name__ == "__main__":
    sys.exit(main())
