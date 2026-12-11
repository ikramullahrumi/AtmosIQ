"""Restore validated hourly pilot artifacts from recent workflow runs."""

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

from atmosiq.features import FEATURE_LOOKBACK
from atmosiq.ingestion.capture_index import rebuild_index
from atmosiq.ingestion.operational import FORECAST_HOURS, read_issue
from atmosiq.ingestion.storage import write_snapshot
from atmosiq.time import timestamp

RECENT_RUNS = 2 * (FEATURE_LOOKBACK + FORECAST_HOURS + 24)
ARTIFACT = re.compile(r"lahore-slot-(\d{8}T\d{2}Z)(?:-attempt-\d+)?\Z")


def _gh(*args: str) -> str:
    return subprocess.run(
        ["gh", *args], check=True, capture_output=True, text=True, encoding="utf-8", timeout=45
    ).stdout


def _install(stage: Path, target: Path, issue: dict) -> None:
    if not target.exists():
        stage.rename(target)
        return
    attempts = target / "attempts"
    attempts.mkdir(exist_ok=True)
    attempt = issue["attempt"]
    source = stage / "attempts" / attempt
    destination = attempts / attempt
    if destination.exists():
        required = ["features.json", *(entry["file"] for entry in issue["sources"].values())]
        if any((source / name).read_bytes() != (destination / name).read_bytes()
               for name in required):
            raise ValueError("existing attempt bytes differ from the restored issue")
    else:
        source.rename(destination)
    write_snapshot(target / "issue.json", issue, overwrite=False)


def restore(
    root: Path, repo: str, branch: str, *, current_run: str | None = None,
    gh: Callable[..., str] = _gh,
) -> int:
    """Restore complete issues only, with fallbacks for unavailable or corrupt downloads."""
    runs = json.loads(gh(
        "run", "list", "--repo", repo, "--workflow", "collect.yml", "--branch", branch,
        "--status", "completed", "--limit", str(RECENT_RUNS), "--json", "databaseId",
    ))
    root.mkdir(parents=True, exist_ok=True)
    known = rebuild_index(root)
    count = 0
    recent = [str(run["databaseId"]) for run in runs[:RECENT_RUNS]]
    run_ids = dict.fromkeys([current_run, *recent] if current_run else recent)
    for run_id in run_ids:
        try:
            response = gh("api", f"repos/{repo}/actions/runs/{run_id}/artifacts?per_page=100")
            artifacts = sorted(json.loads(response)["artifacts"], key=lambda item: -item["id"])
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            print(f"Cannot list artifacts for run {run_id}: {error}", file=sys.stderr)
            continue
        for artifact in artifacts[:100]:
            match = ARTIFACT.fullmatch(artifact["name"])
            if match is None or artifact["expired"]:
                continue
            token = match[1]
            target = root / token
            if (target / "issue.json").exists():
                # Leave existing evidence in place, even when it needs manual investigation.
                continue
            try:
                with TemporaryDirectory(dir=root, prefix=".restore-") as directory:
                    stage = Path(directory) / token
                    gh(
                        "run", "download", run_id, "--repo", repo, "--name", artifact["name"],
                        "--dir", str(stage),
                    )
                    if any(path.is_symlink() for path in stage.rglob("*")):
                        raise ValueError("artifact contains a symbolic link")
                    saved = read_issue(stage / "issue.json")
                    if saved is None:
                        raise ValueError("legacy or incomplete issue")
                    issue, _ = saved
                    if timestamp(issue["scheduled_hour_utc"]).strftime("%Y%m%dT%HZ") != token:
                        raise ValueError("artifact name and scheduled slot disagree")
                    hour = issue["issue_hour_utc"]
                    if hour in known:
                        raise ValueError(f"actual issue hour {hour} already has a restored slot")
                    _install(stage, target, issue)
                    known[hour] = token
                    count += 1
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                print(f"Skipped {artifact['name']} from run {run_id}: {error}", file=sys.stderr)
    rebuild_index(root)
    return count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--branch", required=True)
    parser.add_argument("--run-id", help="check for artifacts from earlier attempts of this run")
    args = parser.parse_args(argv)
    try:
        count = restore(args.root, args.repo, args.branch, current_run=args.run_id)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"Pilot restoration failed: {error}", file=sys.stderr)
        return 1
    print(f"Restored {count} healthy pilot issues")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
