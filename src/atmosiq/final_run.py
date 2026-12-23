"""Supervise the one-time evaluation of the frozen portfolio after explicit approval."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from time import monotonic, sleep

import psutil

from atmosiq.final_evaluation import MEMORY_LIMIT, TIME_LIMIT, publish_result, run, verify_plan
from atmosiq.ingestion.storage import write_snapshot
from atmosiq.model_selection import ROOT, load_generations

OUTPUT = Path("artifacts/final-retrospective")
PROTECTED = ("src/atmosiq", "pyproject.toml", "tests", "docs/final-retrospective.md")


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def check_implementation(approved):
    if len(approved) != 40 or any(char not in "0123456789abcdef" for char in approved):
        raise ValueError("provide the exact approved implementation commit")
    head = git("rev-parse", "HEAD")
    if git("branch", "--show-current") != "develop" or head != git("rev-parse", "origin/develop"):
        raise ValueError("expected develop synchronized with origin/develop")
    if subprocess.run(["git", "merge-base", "--is-ancestor", approved, head]).returncode:
        raise ValueError("approved implementation commit is not integrated")
    changes = (
        (approved, head, "--", *PROTECTED),
        ("HEAD", "--", *PROTECTED, ":(exclude)src/atmosiq/audit.py"),
    )
    for args in changes:
        if subprocess.run(["git", "diff", "--quiet", "--no-ext-diff", *args]).returncode:
            raise ValueError("implementation differs from the approved commit")
    return head


def authorize(args):
    if not args.authorize_final_outcomes:
        raise ValueError("the final partition remains sealed; explicit unsealing is required")
    head = check_implementation(args.approved_commit)
    plan = verify_plan(args.plan, args.plan_id, args.comparison)
    return plan, {
        "approved_commit": args.approved_commit,
        "develop_commit": head,
        "plan_id": plan["id"],
    }


def reserve(root, binding):
    if (root / "generation").exists():
        raise FileExistsError("a final evaluation generation already exists")
    attempt = root / "attempt"
    attempt.mkdir(parents=True, exist_ok=False)
    write_snapshot(attempt / "binding.json", binding, overwrite=False)
    return attempt


def stop_worker(process):
    try:
        targets = [*reversed(process.children(recursive=True)), process]
    except psutil.NoSuchProcess:
        return
    for item in targets:
        try:
            item.kill()
        except psutil.NoSuchProcess:
            pass
    _, surviving = psutil.wait_procs(targets, timeout=5)
    if surviving:
        raise RuntimeError("could not stop every evaluation subprocess")


def monitor(command, attempt, started, *, seconds=TIME_LIMIT, memory_limit=MEMORY_LIMIT):
    peak, reason, code = 0, None, None
    deadline = started + seconds
    env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
    result = {}
    try:
        with (
            (attempt / "worker.log").open("xb") as output,
            subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT, env=env) as worker,
        ):
            process = psutil.Process(worker.pid)
            try:
                while worker.poll() is None:
                    try:
                        family = [process, *process.children(recursive=True)]
                    except psutil.NoSuchProcess:
                        break
                    for item in family:
                        try:
                            info = item.memory_info()
                        except psutil.NoSuchProcess:
                            continue
                        peak = max(peak, info.rss, getattr(info, "peak_wset", 0))
                    if peak >= memory_limit or monotonic() >= deadline:
                        reason = "memory ceiling" if peak >= memory_limit else "deadline"
                        break
                    sleep(min(0.2, max(0, deadline - monotonic())))
                if monotonic() >= deadline and reason is None:
                    reason = "deadline"
            except KeyboardInterrupt:
                reason = "interrupted"
            finally:
                if worker.poll() is None:
                    stop_worker(process)
                code = worker.wait()
    finally:
        result = {
            "status": "complete" if reason is None and code == 0 else "incomplete",
            "reason": reason or ("worker failed" if code else None),
            "worker_exit_code": code,
            "worker_elapsed_seconds": monotonic() - started,
            "peak_sampled_process_bytes": peak,
            "deadline_seconds": seconds,
            "memory_limit_bytes": memory_limit,
        }
        write_snapshot(attempt / "supervisor.json", result, overwrite=False)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorize-final-outcomes", action="store_true")
    parser.add_argument("--approved-commit", required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-id", required=True)
    parser.add_argument("--comparison", type=Path, default=Path("artifacts/model-selection/review"))
    parser.add_argument("--benchmarks", type=Path, default=ROOT)
    parser.add_argument("--history", type=Path, default=Path("artifacts/lahore-full/dataset.json"))
    parser.add_argument(
        "--acquisition", type=Path, default=Path("artifacts/lahore-full/audit/manifest.json")
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    arguments = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(arguments)
    started = monotonic()
    try:
        plan, binding = authorize(args)
        if args.worker:
            from atmosiq.explain import check_comparison

            attempt = OUTPUT / "attempt"
            if (
                json.loads((attempt / "binding.json").read_bytes()) != binding
                or (attempt / "supervisor.json").exists()
                or (OUTPUT / "generation").exists()
            ):
                raise ValueError("evaluation worker requires an active approved attempt")
            (attempt / "worker.claim").touch(exist_ok=False)
            generations = load_generations(args.benchmarks)
            check_comparison(args.comparison, plan["comparison_id"], generations)
            run(args, plan, generations, attempt / "staging")
            return 0

        attempt = reserve(OUTPUT, binding)
        command = [sys.executable, "-u", "-m", "atmosiq.final_run", *arguments, "--worker"]
        write_snapshot(attempt / "command.json", {"command": command}, overwrite=False)
        print(f"Final evaluation diagnostics in {attempt}", flush=True)
        result = monitor(command, attempt, started)
        if result["status"] != "complete":
            return 1
        stage = attempt / "staging"
        write_snapshot(stage / "execution.json", {**binding, **result}, overwrite=False)

        def check_publication_budget():
            if monotonic() - started >= TIME_LIMIT:
                raise TimeoutError("evaluation deadline reached before publication")
            process = psutil.Process().memory_info()
            if max(process.rss, getattr(process, "peak_wset", 0)) >= MEMORY_LIMIT:
                raise MemoryError("publication process reached the memory ceiling")

        try:
            identity = publish_result(
                stage, OUTPUT / "generation", plan, before_rename=check_publication_budget
            )
        except (OSError, ValueError, KeyError, MemoryError) as error:
            write_snapshot(
                attempt / "publication.json",
                {"status": "incomplete", "reason": str(error)},
                overwrite=False,
            )
            raise
        print(f"Published final evaluation generation {identity}")
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        MemoryError,
        subprocess.CalledProcessError,
    ) as error:
        print(f"AtmosIQ final evaluation failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
