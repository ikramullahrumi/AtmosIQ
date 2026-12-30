"""Admit one scheduled capture within an explicitly enabled and bounded pilot."""

import json
import os
import re
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

from atmosiq.time import HOUR, timestamp, utc_hour, utc_key

REPOSITORY = "ikramullahrumi/AtmosIQ"
WORKFLOW = "capture-pilot.yml"
CRON = "11 * * * *"
START_MINUTE = 11
CAPTURE_STOP_MINUTE = 55
SLOT_LIMIT = 168
BUNDLE_LIMIT = 128 * 1024
RUN_SECONDS = 600
TOTAL_SECONDS = 420 * 60


class PilotStop(ValueError):
    """An admission decision with a fixed public reason."""


def _hour(value):
    try:
        parsed = timestamp(value)
    except (TypeError, ValueError):
        raise PilotStop("invalid_pilot_window") from None
    if parsed != utc_hour(parsed) or utc_key(parsed) != value:
        raise PilotStop("invalid_pilot_window")
    return parsed


def window(config):
    if config.get("ATMOSIQ_CAPTURE_PILOT_ENABLED") != "true":
        raise PilotStop("pilot_disabled")
    if not re.fullmatch(r"[a-f0-9]{40}", config.get("ATMOSIQ_CAPTURE_PILOT_RELEASE", "")):
        raise PilotStop("invalid_release")
    start = _hour(config.get("ATMOSIQ_CAPTURE_PILOT_BEGIN"))
    end = _hour(config.get("ATMOSIQ_CAPTURE_PILOT_END"))
    if not HOUR <= end - start <= SLOT_LIMIT * HOUR:
        raise PilotStop("invalid_pilot_window")
    return start, end


def check_slot(config, slot, now):
    start, end = window(config)
    context = {
        "GITHUB_ACTIONS": "true",
        "GITHUB_REPOSITORY": REPOSITORY,
        "GITHUB_EVENT_NAME": "schedule",
        "GITHUB_REF": "refs/heads/main",
        "GITHUB_RUN_ATTEMPT": "1",
        "GITHUB_WORKFLOW_REF": f"{REPOSITORY}/.github/workflows/{WORKFLOW}@refs/heads/main",
        "CAPTURE_PILOT_CRON": CRON,
    }
    if any(config.get(name) != value for name, value in context.items()):
        raise PilotStop("invalid_runner_context")
    if not start <= slot < end:
        raise PilotStop("outside_pilot_window")
    if slot != utc_hour(now) or now.minute >= CAPTURE_STOP_MINUTE:
        raise PilotStop("capture_window_missed")
    if slot >= start + 48 * HOUR and config.get("ATMOSIQ_CAPTURE_REVIEWED_START") != utc_key(start):
        raise PilotStop("review_due")


def admit(config, now, current, previous):
    if (
        str(current["id"]) != config["GITHUB_RUN_ID"]
        or current["event"] != "schedule"
        or current["head_branch"] != "main"
        or current["head_sha"] != config["GITHUB_SHA"]
        or current["run_attempt"] != 1
    ):
        raise PilotStop("unexpected_trigger")
    created = timestamp(current["created_at"])
    slot = utc_hour(created)
    if created.minute < START_MINUTE or created > now:
        raise PilotStop("capture_window_missed")
    check_slot(config, slot, now)
    if now + timedelta(seconds=RUN_SECONDS) >= slot + timedelta(minutes=CAPTURE_STOP_MINUTE):
        raise PilotStop("capture_window_missed")
    start, _ = window(config)
    spent = 0
    completed = 0
    for run in previous:
        if run["id"] == current["id"]:
            continue
        previous_time = timestamp(run["created_at"])
        if not start <= previous_time <= now or run["workflow_id"] != current["workflow_id"]:
            raise PilotStop("invalid_run_history")
        if utc_hour(previous_time) == slot:
            raise PilotStop("duplicate_slot")
        if run["status"] != "completed" or run["conclusion"] not in ("success", "skipped"):
            raise PilotStop("previous_run_failed")
        if run["conclusion"] == "success":
            started = timestamp(run["run_started_at"])
            finished = timestamp(run["updated_at"])
            if not previous_time <= started <= finished <= now:
                raise PilotStop("invalid_run_history")
            spent += (finished - started).total_seconds()
            completed += 1
    if completed >= SLOT_LIMIT or spent + RUN_SECONDS > TOTAL_SECONDS:
        raise PilotStop("pilot_budget_exhausted")
    return slot


def _gh(*args):
    process = subprocess.run(["gh", "api", *args], capture_output=True, check=False, timeout=12)
    if process.returncode:
        raise PilotStop("actions_history_unavailable")
    return json.loads(process.stdout)


def _history(start):
    runs = _gh(f"repos/{REPOSITORY}/actions/runs/{os.environ['GITHUB_RUN_ID']}")
    endpoint = f"repos/{REPOSITORY}/actions/workflows/{WORKFLOW}/runs"
    params = (
        "--method",
        "GET",
        "-f",
        "event=schedule",
        "-f",
        "branch=main",
        "-f",
        f"created=>={utc_key(start)}",
        "-f",
        "per_page=100",
    )
    first = _gh(endpoint, *params)
    count = first["total_count"]
    if not 1 <= count <= SLOT_LIMIT + 1:
        raise PilotStop("invalid_run_history")
    history = first["workflow_runs"]
    if count > 100:
        history += _gh(endpoint, *params, "-f", "page=2")["workflow_runs"]
    if len({run["id"] for run in history}) != count or not any(
        run["id"] == runs["id"] for run in history
    ):
        raise PilotStop("invalid_run_history")
    # A skipped rerun can replace the rollup of an earlier failed or billed attempt.
    originals = []
    for run in history:
        if run["id"] != runs["id"] and run["run_attempt"] > 1:
            original = _gh(f"repos/{REPOSITORY}/actions/runs/{run['id']}/attempts/1")
            identity = ("id", "workflow_id", "created_at", "head_sha", "head_branch", "event")
            if original["run_attempt"] != 1 or any(original[key] != run[key] for key in identity):
                raise PilotStop("invalid_run_history")
            run = original
        originals.append(run)
    return runs, originals


def main():
    try:
        now = datetime.now(UTC)
        start, end = window(os.environ)
        if not start <= now < end:
            raise PilotStop("outside_pilot_window")
        current, history = _history(start)
        slot = admit(os.environ, datetime.now(UTC), current, history)
        with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as out:
            out.write(f"slot={utc_key(slot)}\n")
        print(f"capture_pilot admitted_slot={utc_key(slot)}")
        return 0
    except PilotStop as error:
        reason = str(error)
        print(f"capture_pilot stopped={reason}")
        return int(
            reason
            not in {
                "pilot_disabled",
                "outside_pilot_window",
                "review_due",
                "capture_window_missed",
                "duplicate_slot",
            }
        )
    except (OSError, KeyError, TypeError, ValueError, subprocess.SubprocessError):
        print("capture_pilot stopped=actions_history_unavailable")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
