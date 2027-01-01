"""Recover, run and publish one operational forecast through durable checkpoints."""

import argparse
import base64
import json
import os
import subprocess
from dataclasses import asdict
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from atmosiq.domain import CITY
from atmosiq.feature_store import feature_record
from atmosiq.forecast import ISSUE_KEYS, Issue, forecast, time_key
from atmosiq.ingestion.capture_index import SLOT_FORMAT, rebuild_index
from atmosiq.ingestion.operational import LIVE_SOURCES, collect_hour, read_issue
from atmosiq.ingestion.storage import write_snapshot
from atmosiq.ledger import Ledger, forecast_record, issue_from_row, issue_health
from atmosiq.ledger_checkpoint import (
    CHECKPOINT_REASONS,
    MAX_CHECKPOINT,
    CheckpointError,
    archive_reference,
    private_ledger,
)
from atmosiq.publication import (
    CHECKSUM,
    KINDS,
    UNITS,
    VERSION,
    canonical,
    digest,
    envelope,
    load,
    project_forecasts,
    text,
    validate_activity_payload,
)
from atmosiq.time import HOUR, LOCAL_TIME, timestamp, utc_hour

CAPTURE_FILES = ("features.json", *(f"{source.name}.json" for source in LIVE_SOURCES))
HISTORY = 48
COMPARISON = Path("artifacts/model-selection/review")
PUBLIC_FIELDS = {
    "agent": (
        "agent",
        "status",
        "acquisition",
        "health",
        "freshness",
        "duration_ms",
        "sources",
        "expected_keys",
        "actual_keys",
        "reason",
        "results",
    ),
    "alert": (
        "alert_id",
        "title",
        "category",
        "severity",
        "status",
        "transition",
        "thresholds",
        "threshold_source",
        "threshold_version",
        "unit",
        "guidance",
        "triggers",
        "limitations",
    ),
    "report": (
        "title",
        "trigger",
        "forecast_ref",
        "alert_refs",
        "health",
        "freshness",
        "sources",
        "text",
        "wording",
    ),
    "llm_call": ("agent", "status", "latency_ms", "failure", "attempt"),
    "drift": (
        "metric",
        "type",
        "status",
        "score",
        "threshold",
        "sample_count",
        "reference",
        "reason",
        "threshold_version",
    ),
    "notification": ("drift_ref", "status"),
    "retraining": ("drift_ref", "status"),
}


def capture_bundle(marker):
    saved = read_issue(marker)
    if saved is None:
        raise ValueError("capture is not a validated version 2 issue")
    issue, _ = saved
    attempt = marker.parent / "attempts" / issue["attempt"]
    files = {
        name: base64.b64encode((attempt / name).read_bytes()).decode() for name in CAPTURE_FILES
    }
    return {"schema_version": 1, "issue": issue, "files": files}


def restore_capture(root, slot, bundle):
    issue = bundle["issue"]
    attempt = issue["attempt"]
    if (
        bundle["schema_version"] != 1
        or set(bundle["files"]) != set(CAPTURE_FILES)
        or len(attempt) != 32
        or any(c not in "0123456789abcdef" for c in attempt)
        or timestamp(issue["scheduled_hour_utc"]) != slot
        or timestamp(issue["issue_hour_utc"]) != slot
    ):
        raise ValueError("unrecognized checkpoint capture")
    marker = root / slot.strftime(SLOT_FORMAT) / "issue.json"
    if marker.exists():
        if capture_bundle(marker) != bundle:
            raise ValueError("durable capture identity differs")
        return marker
    directory = marker.parent / "attempts" / attempt
    directory.mkdir(parents=True, exist_ok=True)
    for name, content in bundle["files"].items():
        data = base64.b64decode(content, validate=True)
        if len(data) > MAX_CHECKPOINT:
            raise ValueError("capture exceeds configured size")
        (directory / name).write_bytes(data)
    write_snapshot(marker, issue)
    try:
        capture_bundle(marker)
    except (ValueError, OSError):
        marker.unlink()
        raise
    return marker


def public_snapshot(ledger, issue, records, generated, metadata, rows):
    current = []
    aliases = {"rain_probability": "precipitation_probability"}
    for output, unit in UNITS.items():
        for row in records:
            if (
                row.field != aliases.get(output, output)
                or row.valid_at != issue.issue
                or row.published_issue_at != issue.cutoff
                or row.value is None
            ):
                continue
            value = row.value / 100 if output == "rain_probability" else row.value
            current.append(
                {
                    "output": output,
                    "value": value,
                    "unit": unit,
                    "valid_time": time_key(row.valid_at),
                    "acquired_at": time_key(row.acquired_at),
                    "available_at": time_key(row.available_at),
                    "source": row.source,
                    "record_type": "modeled_estimate"
                    if output == "us_aqi"
                    else "provider_forecast",
                }
            )
    selected = []
    for kind, fields in PUBLIC_FIELDS.items():
        for event in ledger.activities(kind, location=issue.location)[-35:]:
            if event["issue"] > time_key(issue.issue):
                continue
            record = event["record"]
            selected.append(
                {**event, "record": {key: record[key] for key in fields if key in record}}
            )
    published = max([generated, *(timestamp(event["recorded_at"]) for event in selected)])
    value = {
        "mode": "live",
        "generated_at": time_key(published),
        "current": current,
        "forecasts": project_forecasts(rows, VERSION),
        "activity": selected,
        "issue": {
            "location": issue.location,
            "issue_time": time_key(issue.issue),
            "cutoff": time_key(issue.cutoff),
            "portfolio_version": issue.portfolio_version,
            "state": metadata["state"],
            "health": metadata["health"],
        },
    }
    return envelope(value)


def key(slot, name):
    return f"{slot.strftime(SLOT_FORMAT)}/{name}"


class Worker:
    """Run SDK work in its locked environment without sharing credentials with model child calls."""

    def __init__(self, python, work, dataset):
        self.python, self.work, self.dataset = python, work, dataset

    def call(self, command, *args, missing=False):
        cmd = [
            str(self.python),
            "-m",
            "atmosiq.pipeline_store",
            "--dataset",
            self.dataset,
            "--owner-confirmed",
            command,
            *map(str, args),
        ]
        single_attempt = command == "operational-registry"
        for _ in range(1 if single_attempt else 2):
            try:
                result = subprocess.run(cmd, capture_output=True, check=False, timeout=180)
            except subprocess.TimeoutExpired:
                continue
            if missing and result.returncode == 3:
                return False
            if result.returncode == 0:
                return True
            if command == "recover":
                for reason in CHECKPOINT_REASONS:
                    if result.stderr == f"ledger_checkpoint:{reason}\n".encode() or (
                        result.stderr == f"ledger_checkpoint:{reason}\r\n".encode()
                    ):
                        raise CheckpointError(reason)
        attempts = "one attempt" if single_attempt else "two attempts"
        raise RuntimeError(f"hosted {command} failed after {attempts}")

    def pull(self, slot, root, ledger):
        self.call("recover", time_key(slot), root, ledger, HISTORY)

    def get(self, identity):
        incoming = self.work / "download.bin"
        return incoming.read_bytes() if self.call("get", identity, incoming, missing=True) else None

    def put(self, identity, data):
        outgoing = self.work / "upload.bin"
        outgoing.write_bytes(data)
        self.call("put", identity, outgoing, sha256(data).hexdigest())

    def features(self, marker):
        self.call("features", marker)

    def operational_model(self, pin):
        from atmosiq.operational_inference import load_operational_artifact

        with TemporaryDirectory(dir=self.work) as temporary:
            pin_file = Path(temporary) / "registry-pin.json"
            package_file = Path(temporary) / "operational-model.json"
            pin_file.write_bytes(canonical(asdict(pin)))
            self.call("operational-registry", pin_file, package_file)
            with package_file.open("rb") as package:
                return load_operational_artifact(pin, package.read(pin.size + 1))

    def issue(self, record):
        outgoing = self.work / "issue-handoff.json"
        outgoing.write_bytes(canonical(record))
        self.call("issue", outgoing)

    def issue_marker(self, record):
        outgoing = self.work / "issue-marker.json"
        outgoing.write_bytes(canonical(record))
        self.call("issue-marker", outgoing)


def reconcile_gaps(store, root, slot):
    prior = [
        timestamp(bundle["issue"]["issue_hour_utc"])
        for marker in root.glob("*/issue.json")
        if (bundle := capture_bundle(marker))
        and timestamp(bundle["issue"]["issue_hour_utc"]) < slot
    ]
    if not prior:
        return
    start = max(max(prior), slot - HISTORY * HOUR)
    for step in range(1, (slot - start) // HOUR):
        missed = start + step * HOUR
        store.put(
            key(missed, "missed.json"),
            canonical(
                {
                    "status": "missed_acquisition",
                    "slot": time_key(missed),
                }
            ),
        )


def validate_handoff(handoff, slot=None):
    """Verify the complete private handoff and its public projection before publication."""
    try:
        version = handoff["schema_version"]
        if type(version) is not int or version not in (1, 2):
            raise ValueError("unsupported handoff schema")
        if version == 2 and handoff["publication_id"] != digest(
            {name: value for name, value in handoff.items() if name != "publication_id"}
        ):
            raise ValueError("handoff identity differs")
        metadata, result, rows = handoff["metadata"], handoff["result"], handoff["forecasts"]
        public_envelope = handoff["public"]
        public_version = public_envelope["schema_version"]
        if version == 2 and public_version != VERSION:
            raise ValueError("handoff requires the current public contract")
        public = load(canonical(public_envelope))
        issue = issue_from_row(metadata)
        state = metadata["state"]
        if not isinstance(rows, list):
            raise ValueError("invalid private forecast records")
        keys = {forecast_record(row, issue) for row in rows}
        health = issue_health(state, rows)
        issue_metadata = {
            "location": issue.location,
            "issue_time": time_key(issue.issue),
            "cutoff": time_key(issue.cutoff),
            "portfolio_version": issue.portfolio_version,
            "state": state,
            "health": health,
        }
        if (
            metadata["schema_version"] != 1
            or slot is not None
            and issue.issue != slot
            or result["slot"] != time_key(issue.issue)
            or state not in ("completed", "incomplete", "failed")
            or result["status"] != state
            or len(keys) != len(rows)
            or type(result["keys"]) is not int
            or result["keys"] != len(rows)
            or result["health"] != health
            or ("acquisition" in result and result["acquisition"] != "verified")
            or ("cutoff" in result and result["cutoff"] != time_key(issue.cutoff))
            or "publication" in result
            or metadata["health"] != health
            or (state == "completed" and health == "unavailable")
            or public["mode"] != "live"
            or public["issue"] != issue_metadata
            or not text(result["run_id"])
            or not CHECKSUM.fullmatch(handoff["feature_key"])
        ):
            raise ValueError("inconsistent handoff metadata")
        projection = sorted(public["forecasts"], key=lambda row: (row["output"], row["horizon"]))
        if canonical(projection) != canonical(project_forecasts(rows, public_version)):
            raise ValueError("private and public forecast projections differ")
        activity = handoff["activity"]
        if not isinstance(activity, list):
            raise ValueError("invalid private activity")
        events = set()
        for event in activity:
            recorded = timestamp(event["recorded_at"])
            if (
                not text(event["event_id"])
                or event["event_id"] in events
                or event["run_id"] != result["run_id"]
                or event["location"] != issue.location
                or timestamp(event["issue"]) != issue.issue
                or recorded < issue.issue
                or public_version == VERSION
                and recorded > timestamp(public["generated_at"])
                or event["kind"] not in KINDS
                or not isinstance(event["record"], dict)
            ):
                raise ValueError("invalid private activity")
            validate_activity_payload(event["kind"], event["record"], issue.issue)
            events.add(event["event_id"])
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("publication handoff failed validation") from exc
    return issue


def checked_handoff(blob, slot):
    handoff = json.loads(blob)
    return handoff, validate_handoff(handoff, slot)


def publication_result(handoff):
    result = dict(handoff["result"])
    if handoff["schema_version"] == 2:
        result["publication_id"] = handoff["publication_id"]
    if result.get("acquisition") == "verified":
        result["publication"] = "verified"
    return result


def verified_archive(store, issue, records):
    data = store.get(archive_reference(issue.issue))
    if data is not None:
        try:
            handoff, saved_issue = checked_handoff(data, issue.issue)
        except ValueError:
            return None
        if (
            saved_issue == issue
            and handoff["result"]["status"] == "completed"
            and canonical(records)
            == canonical(
                sorted(handoff["forecasts"], key=lambda row: (row["output"], row["horizon"]))
            )
        ):
            return data
    return None


def completion_matches(store, slot, handoff, marker):
    return publication_result(handoff) == json.loads(marker) and store.get(
        key(slot, "public.json")
    ) == canonical(handoff["public"])


def recover_completion(store, slot, marker, *, portfolio=None):
    data = store.get(archive_reference(slot))
    if data is not None:
        try:
            handoff, issue = checked_handoff(data, slot)
            if portfolio is not None and issue.portfolio_version != portfolio:
                return {
                    "status": "unavailable",
                    "health": "unavailable",
                    "slot": time_key(slot),
                    "keys": 0,
                    "reason": "completion_uses_different_operational_portfolio",
                }
            if completion_matches(store, slot, handoff, marker):
                return publication_result(handoff)
        except (TypeError, ValueError):
            pass
    return {
        "status": "unavailable",
        "health": "unavailable",
        "slot": time_key(slot),
        "keys": 0,
        "reason": "completion_without_verified_forecasts",
    }


def pipeline(
    store,
    work,
    slot,
    *,
    now,
    collect=collect_hour,
    packages=None,
    comparison=COMPARISON,
    fallback=(),
    daily=False,
    wording=None,
    monitors=(),
    samples=(),
    operational_pin=None,
    operational_inputs=None,
    operational_capture_sha=None,
):
    from atmosiq.agents import Agents, captured
    from atmosiq.operational_inference import read_operational_origin
    from atmosiq.operations import local_captures
    from atmosiq.registry import predictors, read_packages, routing

    if slot != utc_hour(slot) or slot > utc_hour(now):
        raise ValueError("pipeline requires an elapsed or current UTC slot")
    if (
        (operational_pin is None) != (operational_inputs is None)
        or (operational_pin is not None and packages is not None)
        or (operational_capture_sha is not None and operational_pin is None)
    ):
        raise ValueError("operational inference requires its Registry pin and source evidence")
    work.mkdir(parents=True, exist_ok=True)
    manifest = routing() if operational_pin is None else operational_pin.routing
    root, database = work / "captures", work / "ledger.sqlite"
    phase = "recovery"
    outcome = {
        "schema_version": 1,
        "slot": time_key(slot),
        "execution": "completed",
        "acquisition": "not_verified",
        "forecast": "unavailable",
        "freshness": "unknown",
        "publication": "not_attempted",
        "expected_keys": len(ISSUE_KEYS),
        "forecast_keys": 0,
        "replayed": False,
    }

    def finish(result, publication="not_attempted", *, replayed=False):
        outcome.update(
            phase=phase,
            status=result["status"],
            forecast=result.get("health", "unavailable"),
            forecast_keys=result.get("keys", 0),
            publication=publication,
            replayed=replayed,
        )
        if "publication_id" in result:
            outcome["publication_id"] = result["publication_id"]
        if "cutoff" in result:
            outcome["freshness"] = (
                "stale" if now - timestamp(result["cutoff"]) > 2 * HOUR else "fresh"
            )
        if "reason" in result:
            outcome["reason"] = result["reason"]
        if publication == "incomplete":
            outcome["execution"] = "failed"
        write_snapshot(work / "outcome.json", outcome)
        return result

    def verify_replay_capture():
        if operational_capture_sha is not None:
            raw = store.get(key(slot, "capture.json"))
            if not isinstance(raw, bytes) or sha256(raw).hexdigest() != operational_capture_sha:
                raise ValueError("stored capture differs from the reviewed operational digest")

    try:
        if (data := store.get(key(slot, "complete.json"))) is not None:
            verify_replay_capture()
            result = recover_completion(
                store,
                slot,
                data,
                portfolio=manifest.version if operational_pin is not None else None,
            )
            if result["status"] == "unavailable":
                return finish(result, "incomplete", replayed=True)
            outcome["acquisition"] = "verified"
            return finish(result, "verified", replayed=True)
        if (data := store.get(archive_reference(slot))) is not None:
            phase = "publication"
            verify_replay_capture()
            handoff, handoff_issue = checked_handoff(data, slot)
            if operational_pin is not None and handoff_issue.portfolio_version != manifest.version:
                raise ValueError("archived handoff uses a different operational portfolio")
            outcome.update(
                acquisition="verified",
                forecast=handoff["result"]["health"],
                forecast_keys=handoff["result"]["keys"],
                publication="incomplete",
            )
            return finish(publish(store, slot, handoff), "verified", replayed=True)
        store.pull(slot, root, database)
        ledger = Ledger(database)
        if operational_pin is None:
            reconcile_gaps(store, root, slot)
        marker = root / slot.strftime(SLOT_FORMAT) / "issue.json"
        phase = "acquisition"
        if not marker.exists():
            if operational_capture_sha is not None:
                raise ValueError("a verified immutable capture is required by the operational plan")
            if utc_hour(now) != slot:
                result = {"status": "missed_acquisition", "slot": time_key(slot)}
                outcome["acquisition"] = "missed"
                store.put(key(slot, "missed.json"), canonical(result))
                return finish(result)
            if collect(root, scheduled=slot)["status"] != "complete":
                raise RuntimeError("collector did not produce a complete issue")
        captured_issue = capture_bundle(marker)
        if timestamp(captured_issue["issue"]["issue_hour_utc"]) != slot:
            raise ValueError("capture hour does not belong to the workflow slot")
        if (
            operational_capture_sha is not None
            and digest(captured_issue) != operational_capture_sha
        ):
            raise ValueError("stored capture differs from the reviewed operational digest")
        outcome["acquisition"] = "verified"
        phase = "capture_persistence"
        store.put(key(slot, "capture.json"), canonical(captured_issue))
        rebuild_index(root)
        issue = Issue(
            CITY, slot, timestamp(captured_issue["issue"]["issued_at_utc"]), manifest.version
        )
        records = local_captures(root)
        if not captured(issue, records):
            outcome["acquisition"] = "incomplete"
            raise ValueError("capture does not carry verified origin and horizon coverage")
        approved = max(now, issue.cutoff)
        if operational_pin is not None:
            phase = "feature_verification"
            store.features(marker)
        phase = "model_loading"
        if operational_pin is None:
            model_packages = (
                read_packages(packages, comparison, allow_missing=True) if packages else {}
            )
            loaded = predictors(model_packages, manifest)
        else:
            model = store.operational_model(operational_pin)
            phase = "operational_source_matching"
            gfs, ensemble, observed = operational_inputs(issue)
            origin = read_operational_origin(
                issue, canonical(captured_issue), digest(captured_issue), gfs=gfs, ensemble=ensemble
            )
            loaded = model.predictors(issue, origin, observed)
        phase = "agent_execution"
        state = Agents(ledger, wording=wording, monitors=monitors, samples=samples).run(
            issue,
            ingested=True,
            daily=daily,
            as_of=approved,
            predict=lambda: forecast(issue, manifest, records, loaded, provider_fallback=fallback),
        )
        if state.forecast_ref is None:
            raise RuntimeError("forecast agent did not persist an issue")
        metadata, rows = ledger.read(issue)
        outcome.update(forecast=metadata["health"], forecast_keys=len(rows))
        result = {
            "status": metadata["state"],
            "health": metadata["health"],
            "slot": time_key(slot),
            "agent_status": state.status,
            "keys": len(rows),
            "run_id": state.run_id,
            "acquisition": "verified",
            "cutoff": time_key(issue.cutoff),
        }
        activity = [
            event
            for kind in PUBLIC_FIELDS
            for event in ledger.activities(kind, run_id=state.run_id)
        ]
        started = next(
            event["record"]["as_of"]
            for event in reversed(activity)
            if event["kind"] == "agent" and event["record"].get("agent") == "workflow"
        )
        phase = "publication_validation"
        outcome["publication"] = "incomplete"
        public = public_snapshot(ledger, issue, records, timestamp(started), metadata, rows)
        handoff = {
            "schema_version": 2,
            "result": result,
            "metadata": metadata,
            "forecasts": rows,
            "activity": activity,
            "public": public,
            "feature_key": digest(
                feature_record(
                    json.loads(
                        (
                            marker.parent
                            / "attempts"
                            / captured_issue["issue"]["attempt"]
                            / "features.json"
                        ).read_bytes()
                    )
                )
            ),
        }
        handoff["publication_id"] = digest(handoff)
        validate_handoff(handoff, slot)
        if operational_pin is None:
            phase = "feature_verification"
            store.features(marker)
        phase = "ledger_checkpoint"
        if store.get(key(slot, "ledger.sqlite.gz")) is None:
            store.put(
                key(slot, "ledger.sqlite.gz"),
                private_ledger(
                    database,
                    work / "copy.sqlite",
                    now=slot,
                    find_archive=lambda issue, records: verified_archive(store, issue, records),
                ),
            )
        store.put(key(slot, "handoff.json"), canonical(handoff))
        phase = "publication"
        return finish(publish(store, slot, handoff), "verified")
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        # This record is local diagnostics when the hosted service itself is unavailable.
        failure = {"slot": time_key(slot), "status": "processing_failed", "phase": phase}
        if isinstance(exc, CheckpointError):
            failure["reason"] = exc.reason
        if phase == "acquisition" and outcome["acquisition"] == "not_verified":
            outcome["acquisition"] = "incomplete"
        if outcome["publication"] == "incomplete" or (
            phase == "publication" and outcome["publication"] != "verified"
        ):
            outcome["publication"] = "failed"
        outcome.update(
            failure, execution="failed", reason=failure.get("reason", type(exc).__name__)
        )
        write_snapshot(
            work / "failure.json",
            failure,
        )
        write_snapshot(work / "outcome.json", outcome)
        raise


def publish(store, slot, handoff):
    validate_handoff(handoff, slot)
    result = publication_result(handoff)
    public = canonical(handoff["public"])
    existing = store.get(key(slot, "public.json"))
    marker = store.get(key(slot, "complete.json"))
    if existing is not None and existing != public:
        raise ValueError("published issue differs from the verified handoff")
    if marker is not None:
        if marker != canonical(result) or existing is None:
            raise ValueError("published issue differs from the verified handoff")
        return result
    store.issue(handoff)
    if existing is None:
        store.put(key(slot, "public.json"), public)
    store.issue_marker(handoff)
    store.put(key(slot, "complete.json"), canonical(result))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slot", type=timestamp, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--sdk-python", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--packages", type=Path)
    parser.add_argument("--operational-plan", type=Path)
    parser.add_argument("--verified-public-output", type=Path)
    parser.add_argument("--previous-public", type=Path)
    parser.add_argument("--monitoring-key")
    parser.add_argument("--live-llm", action="store_true")
    parser.add_argument("--comparison", type=Path, default=COMPARISON)
    parser.add_argument("--fallback", action="append", default=[], choices=tuple(UNITS))
    parser.add_argument("--owner-confirmed", action="store_true")
    args = parser.parse_args(argv)
    if not args.owner_confirmed or not all(
        os.getenv(key) for key in ("HOPSWORKS_PROJECT", "HOPSWORKS_API_KEY")
    ):
        parser.exit(2, "Hosted execution requires authorized project access and credentials.\n")
    if args.operational_plan and args.packages:
        parser.error("choose one reviewed operational plan or the research packages")
    if args.previous_public and not args.verified_public_output:
        parser.error("previous public evidence requires a verified export destination")
    args.work.mkdir(parents=True, exist_ok=True)
    store = Worker(args.sdk_python, args.work, args.dataset)
    try:
        from atmosiq.monitoring import Monitor
        from atmosiq.operational_inference import operational_plan
        from atmosiq.wording import openrouter_wording

        monitor_data = {}
        if args.monitoring_key:
            data = store.get(args.monitoring_key)
            if data is not None:
                monitor_data = json.loads(data)
                if monitor_data.get("schema_version") != 1:
                    raise ValueError("unsupported monitoring evidence schema")
        inference = {}
        if args.operational_plan:
            pin, capture_sha, sources = operational_plan(args.operational_plan)

            def require_existing_capture(*_args, **_kwargs):
                raise ValueError("a verified immutable capture is required by the operational plan")

            inference = {
                "operational_pin": pin,
                "operational_capture_sha": capture_sha,
                "operational_inputs": sources,
                "collect": require_existing_capture,
            }
        result = pipeline(
            store,
            args.work,
            args.slot,
            now=datetime.now(UTC),
            packages=args.packages,
            comparison=args.comparison,
            fallback=args.fallback,
            daily=args.slot.astimezone(LOCAL_TIME).hour == 7,
            monitors=[Monitor(**item) for item in monitor_data.get("references", [])],
            samples=monitor_data.get("samples", []),
            wording=openrouter_wording(owner_confirmed=True) if args.live_llm else None,
            **inference,
        )
        if args.verified_public_output:
            from atmosiq.dashboard_data import read_bounded
            from atmosiq.dashboard_feed import export_verified_store_snapshot
            from atmosiq.publication import LIMIT

            if result.get("publication") != "verified" or result["status"] != "completed":
                raise ValueError("verified public export requires an independently completed issue")
            previous = read_bounded(args.previous_public, LIMIT) if args.previous_public else None
            result = {
                **result,
                "public_export_sha256": export_verified_store_snapshot(
                    store,
                    args.slot,
                    args.verified_public_output,
                    at=datetime.now(UTC),
                    previous=previous,
                ),
            }
    except CheckpointError as exc:
        parser.exit(1, f"{exc}.\n")
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"Hourly processing failed ({type(exc).__name__}).\n")
    print(json.dumps(result))
    return int(result["status"] == "unavailable")


if __name__ == "__main__":
    raise SystemExit(main())
