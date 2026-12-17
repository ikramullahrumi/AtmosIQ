"""Make and persist a daily or drift decision over authorized operational evidence."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from atmosiq.ingestion.storage import write_snapshot
from atmosiq.mlops import Worker, checked_handoff, completion_matches, key
from atmosiq.publication import canonical, digest
from atmosiq.time import HOUR, timestamp, utc_hour
from atmosiq.training import decision, drift_request


def load_plan(store, name):
    if not name:
        return None, []
    data = store.get(name)
    if not data:
        return None, []
    value = json.loads(data)
    content = value["content"]
    if value["schema_version"] != 1 or value["sha256"] != digest(content):
        raise ValueError("operational training evidence checksum differs")
    return content["plan"], content["samples"]


def request_from(handoff):
    records = handoff.get("activity", [])
    events = {event["event_id"]: event for event in records if event["kind"] == "drift"}
    for event in records:
        if event["kind"] != "retraining":
            continue
        request = event["record"]
        drift = events.get(request.get("drift_ref"))
        if drift is not None:
            return {
                "request_id": event["event_id"],
                "status": request.get("status"),
                "evidence_status": drift["record"].get("status"),
                "reference": drift["record"].get("reference"),
            }
    return None


def verified_drift_request(store, slot, as_of):
    data = store.get(key(slot, "handoff.json"))
    marker = store.get(key(slot, "complete.json"))
    if data is None or marker is None:
        return None, "drift_publication_unverified"
    try:
        handoff, issue = checked_handoff(data, slot)
        if handoff["schema_version"] != 2 or not completion_matches(store, slot, handoff, marker):
            return None, "drift_publication_unverified"
    except (TypeError, ValueError):
        return None, "drift_publication_unverified"
    if issue.cutoff > as_of or timestamp(handoff["public"]["content"]["generated_at"]) > as_of:
        return None, "drift_issue_in_future"
    if as_of - issue.cutoff > 2 * HOUR:
        return None, "drift_issue_stale"
    if handoff["result"]["health"] != "healthy":
        return None, "drift_forecast_ineligible"
    request = request_from(handoff)
    return request, "drift_evidence_missing" if request is None else None


def run(store, slot, as_of, trigger, plan_name, adapter=None):
    if slot != utc_hour(slot) or slot > utc_hour(as_of) or trigger not in ("daily", "drift"):
        raise ValueError("invalid workflow trigger or slot")
    identity = key(slot, f"{trigger}.json")
    if found := store.get(identity):
        return json.loads(found)
    request, reason = None, None
    if trigger == "drift":
        request, reason = verified_drift_request(store, slot, as_of)
    if trigger == "drift" and request is not None:
        previous = [
            json.loads(row)
            for n in range(1, 25)
            if (row := store.get(key(slot - n * HOUR, "drift.json")))
        ]
        previous = [
            row
            for row in previous
            if row.get("request_id")
            and "duplicate_drift_request" not in row.get("reasons", [])
            and "drift_cooldown" not in row.get("reasons", [])
        ]
        reason = drift_request(request, previous, as_of, 24)
    plan, samples = (None, []) if reason else load_plan(store, plan_name)
    if plan and timestamp(plan["cutoff"]) > as_of:
        raise ValueError("operational plan has future evidence")
    result = (
        {"status": "skipped", "reasons": [reason]} if reason else decision(plan, samples, adapter)
    )
    result.update(slot=slot.isoformat(), as_of=as_of.isoformat(), trigger=trigger)
    if request:
        result.update(request_id=request["request_id"], reference=request["reference"])
    store.put(identity, canonical(result))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slot", type=timestamp, required=True)
    parser.add_argument("--trigger", choices=("daily", "drift"), required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--plan-name", default="")
    parser.add_argument("--sdk-python", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--owner-confirmed", action="store_true")
    args = parser.parse_args()
    if not args.owner_confirmed:
        parser.error("recording hosted training decisions requires owner confirmation")
    args.work.mkdir(parents=True, exist_ok=True)
    worker = Worker(args.sdk_python, args.work, args.dataset)
    try:
        result = run(worker, args.slot, datetime.now(UTC), args.trigger, args.plan_name)
        write_snapshot(args.work / "training.json", result)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Training decision failed ({type(exc).__name__}).\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
