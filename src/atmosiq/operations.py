"""Prepare registry packages and run one Lahore operational forecast issue."""

import argparse
import json
import sys
from dataclasses import replace
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from atmosiq.domain import CITY
from atmosiq.feature_store import (
    CAPTURES,
    FEATURES,
    capture_inputs,
    feature_record,
    hosted_feature_store,
    hosted_project,
    hosted_samples,
    ledger_sample,
    raw_at_issue,
    read_at_cutoff,
)
from atmosiq.forecast import Issue, forecast, time_key
from atmosiq.ingestion.operational import read_issue
from atmosiq.ingestion.storage import write_snapshot
from atmosiq.ledger import AgentState, Ledger
from atmosiq.model_selection import PINS, ROOT, document_hash
from atmosiq.registry import (
    frozen_comparison,
    package_candidates,
    predictors,
    probe_with_python,
    read_packages,
    register_candidates,
    routing,
    verify_package,
)
from atmosiq.targets import OUTPUTS
from atmosiq.time import HOUR, timestamp

WORK = Path("artifacts/operational-infrastructure")
COMPARISON = Path("artifacts/model-selection/review")


def local_captures(root):
    captures = []
    for path in sorted(root.glob("*/issue.json")):
        captures.extend(raw_at_issue(path, include_horizons=True))
    # Local capture evidence and the forecast cutoff share the original microsecond precision.
    return capture_inputs(captures, store_precision=False)


def load_inputs(args, issue):
    if args.input_file is None:
        return local_captures(args.captures)
    saved = json.loads(args.input_file.read_bytes())
    if saved["schema_version"] != 1 or saved["cutoff"] != time_key(issue.cutoff):
        raise ValueError("capture export uses a different acquisition cutoff")
    return capture_inputs(saved["rows"])


def load_predictors(args, manifest):
    if args.packages is None:
        return {}
    packages = read_packages(args.packages, args.comparison, allow_missing=True)
    return predictors(packages, manifest)


def probe_forecast_agent(family, path):
    """Use a synthetic input and scratch ledger to exercise the verified research package."""
    from atmosiq.agents import Agents
    from atmosiq.features import Record
    from atmosiq.forecast import SPEED
    from atmosiq.ingestion.providers.historical_sources import WEATHER

    if family != "sarimax":
        raise ValueError("the synthetic Forecast Agent fixture is defined for SARIMAX")
    model = json.loads((path / "model.json").read_bytes())
    origin = timestamp(model["config"]["state_replay_start_utc"])
    manifest = routing()
    issue = Issue(CITY, origin, origin, manifest.version)
    records = [
        Record(
            SPEED,
            4.0,
            origin,
            WEATHER.name,
            WEATHER.record_type,
            origin,
            origin,
            evidence="acquisition",
            evidence_ref="synthetic:registry-wind-speed",
        )
    ]
    models = predictors({family: path}, manifest)
    with TemporaryDirectory(prefix="atmosiq-registry-agent-") as scratch:
        ledger = Ledger(Path(scratch) / "ledger.sqlite")
        state = AgentState("registry:sarimax:fixture", issue)
        _, summary = Agents(ledger).forecast(
            state, True, lambda: forecast(issue, manifest, records, models), origin
        )
        _, rows = ledger.read(issue)
    wind = {
        row["horizon"]: row["value"]
        for row in rows
        if row["output"] == SPEED and row["model"] == family and row["status"] == "ok"
    }
    if sorted(wind) != list(range(1, 25)) or summary["sources"].get("trained_model") != 24:
        raise ValueError("Forecast Agent did not produce the 24 research fixture horizons")
    return {
        "mode": "research_fixture",
        "output": SPEED,
        "values": [wind[horizon] for horizon in range(1, 25)],
    }


def run_issue(args):
    manifest = routing()
    issue = Issue(CITY, args.issue, args.cutoff, args.portfolio_version)
    if issue.portfolio_version != manifest.version:
        raise ValueError("requested portfolio version differs from the candidate manifest")
    database = Ledger(args.ledger)
    state = None
    if args.run_id is not None:
        state = database.load_state(args.run_id)
        if state is not None and state.issue != issue:
            raise ValueError("run identity is already bound to a different issue")
        if state is not None and state.status == "completed":
            metadata, rows = database.read(issue)
            if metadata["state"] != "completed":
                raise ValueError("completed workflow requires verified forecast records")
            return {
                "portfolio_version": manifest.version,
                "forecast_keys": len(rows),
                "issue_state": "completed",
                "issue_health": metadata["health"],
                "resumed": True,
            }
        if state is None:
            state = database.save_state(
                AgentState(
                    args.run_id,
                    issue,
                    feature_refs=(
                        f"captures:{document_hash(str(args.input_file or args.captures))}",
                    ),
                )
            )
    records = load_inputs(args, issue)
    models = load_predictors(args, manifest)
    if database.reserve(issue) == "completed":
        metadata, _ = database.read(issue)
        if metadata["availability"] != "retained":
            raise ValueError("forecast records require verified archive recovery")
    if state is not None:
        state = database.save_state(
            replace(state, status="running", checkpoints=("forecast:reserved",))
        )
    try:
        rows = forecast(issue, manifest, records, models, provider_fallback=args.provider_fallback)
        outcome = database.publish(issue, rows)
    except (OSError, ValueError, RuntimeError):
        if database.read(issue)[0]["state"] != "completed":
            database.fail(issue, "forecast_run_failed")
        if state is not None:
            database.save_state(
                replace(state, status="failed", error_codes=("forecast_run_failed",))
            )
        raise
    if state is not None:
        database.save_state(
            replace(
                state,
                status=outcome,
                checkpoints=("forecast:written",),
                forecast_ref=f"issue:{document_hash(issue.key)}",
                error_codes=(),
                fallback_codes=("provider_forecast",)
                if any(row.fallback_reason for row in rows)
                else (),
            )
        )
    metadata, _ = database.read(issue)
    return {
        "portfolio_version": manifest.version,
        "forecast_keys": len(rows),
        "issue_state": outcome,
        "issue_health": metadata["health"],
    }


def hosted_features(path, *, verify_repeat=False):
    saved = read_issue(path)
    if saved is None:
        raise ValueError("expected a published, verified local capture")
    issue, _ = saved
    feature_path = path.parent / "attempts" / issue["attempt"] / "features.json"
    row = json.loads(feature_path.read_bytes())
    feature = feature_record(row)
    if feature["track"] != "verified":
        raise ValueError("hosted feature publication requires verified issue-time inputs")
    return hosted_samples(
        ((CAPTURES, raw_at_issue(path, include_horizons=True)), (FEATURES, [feature])),
        verify_repeat=verify_repeat,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, default=COMPARISON)
    commands = parser.add_subparsers(dest="command", required=True)
    package = commands.add_parser("package")
    package.add_argument("--benchmarks", type=Path, default=ROOT)
    package.add_argument("--output", type=Path, default=WORK / "models")
    predict = commands.add_parser("forecast")
    predict.add_argument("--issue", type=timestamp, required=True)
    predict.add_argument("--cutoff", type=timestamp, required=True)
    predict.add_argument("--portfolio-version", required=True)
    predict.add_argument("--ledger", type=Path, default=WORK / "ledger.sqlite")
    predict.add_argument("--packages", type=Path)
    predict.add_argument("--run-id")
    predict.add_argument("--provider-fallback", action="append", choices=tuple(OUTPUTS), default=[])
    source = predict.add_mutually_exclusive_group(required=True)
    source.add_argument("--captures", type=Path)
    source.add_argument("--input-file", type=Path)
    read = commands.add_parser("feature-read")
    read.add_argument("--issue", type=timestamp, required=True)
    read.add_argument("--cutoff", type=timestamp, required=True)
    read.add_argument("--output", type=Path, required=True)
    smoke = commands.add_parser("feature-smoke")
    smoke.add_argument("--capture", type=Path, required=True)
    register = commands.add_parser("registry-smoke")
    register.add_argument("--packages", type=Path, default=WORK / "models")
    register.add_argument("--forecast-python", type=Path, required=True)
    ledger = commands.add_parser("ledger-smoke")
    ledger.add_argument("--ledger", type=Path, default=WORK / "ledger.sqlite")
    ledger.add_argument("--issue", type=timestamp, required=True)
    ledger.add_argument("--cutoff", type=timestamp, required=True)
    ledger.add_argument("--portfolio-version", required=True)
    for command in (smoke, register, ledger):
        command.add_argument("--owner-confirmed", action="store_true")
    probe = commands.add_parser("probe", help=argparse.SUPPRESS)
    probe.add_argument("--family", choices=PINS, required=True)
    probe.add_argument("--path", type=Path, required=True)
    probe.add_argument("--agent-fixture", action="store_true")
    args = parser.parse_args(argv)
    try:
        if (
            args.command in ("feature-smoke", "registry-smoke", "ledger-smoke")
            and not args.owner_confirmed
        ):
            raise PermissionError("hosted smoke requires confirmed project, permissions and quota")
        if args.command == "package":
            packages = package_candidates(args.benchmarks, args.comparison, args.output)
            result = {name: str(path) for name, path in packages.items()}
            result["routing"] = routing().snapshot()
        elif args.command == "forecast":
            result = run_issue(args)
        elif args.command == "feature-read":
            issue = Issue(CITY, args.issue, args.cutoff, routing().version)
            rows = read_at_cutoff(
                hosted_feature_store(),
                CAPTURES,
                start=issue.issue - 48 * HOUR,
                end=issue.issue + 25 * HOUR,
                cutoff=issue.cutoff,
            )
            payload = [
                {
                    name: time_key(value)
                    if CAPTURES.columns[name] == "timestamp" and value is not None
                    else value
                    for name, value in row.items()
                }
                for row in rows
            ]
            write_snapshot(
                args.output,
                {
                    "schema_version": 1,
                    "cutoff": time_key(issue.cutoff),
                    "rows": payload,
                },
                overwrite=False,
            )
            result = {"verified_capture_rows": len(rows)}
        elif args.command == "feature-smoke":
            result = hosted_features(args.capture, verify_repeat=True)
        elif args.command == "ledger-smoke":
            issue = Issue(CITY, args.issue, args.cutoff, args.portfolio_version)
            result = hosted_samples(
                ledger_sample(*Ledger(args.ledger).read(issue)), verify_repeat=True
            )
        elif args.command == "registry-smoke":

            def connect():
                return hosted_project().get_model_registry()

            packages = read_packages(args.packages, args.comparison)
            result = register_candidates(
                connect,
                packages,
                args.comparison,
                partial(probe_with_python, args.forecast_python),
            )
        else:
            from atmosiq.forecast_models import fixture_predictions

            reference = frozen_comparison(args.comparison)["generations"][args.family]
            verify_package(args.path, reference)
            result = fixture_predictions(args.family, args.path)
            if args.agent_fixture:
                result = {
                    "qualified_fixture": result,
                    "forecast_agent": probe_forecast_agent(args.family, args.path),
                }
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(f"AtmosIQ operations failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
