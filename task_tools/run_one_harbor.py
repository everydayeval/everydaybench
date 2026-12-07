#!/usr/bin/env python3
"""Run EverydayBench through Harbor.

The authored suite is stored encoded and is never handed to Harbor directly.
This launcher first materializes a Harbor-ready copy in a temporary folder --
task files decoded and the step instructions copied where the judge can read
them -- and then starts one Harbor job over it. Calendar-dependent tasks use
the judge's execution date; the registry is not frozen to a build date.
"""
import argparse
from datetime import date, datetime
import difflib
import fnmatch
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import tomllib

from runtime_templates import materialize_suite, parse_reference_date
from task_encoding import read_task_file, task_directories

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SUITE = ROOT / "tasks"
RUN_ARGUMENTS = ("agent", "model", "version")


def select_tasks(patterns: list[str]) -> list[str]:
    """The suite's task names matched by the given names or shell-style patterns."""
    names = [task.name for task in task_directories(SUITE)]
    selected: set[str] = set()
    for pattern in patterns:
        matches = fnmatch.filter(names, pattern)
        if not matches:
            close = difflib.get_close_matches(pattern, names, n=3, cutoff=0.5)
            hint = f"; did you mean {', '.join(close)}?" if close else ""
            raise SystemExit(
                f"--task: no task matches {pattern!r}{hint} "
                "(--list-tasks shows every task)"
            )
        selected.update(matches)
    return [name for name in names if name in selected]


def list_tasks() -> None:
    for task in task_directories(SUITE):
        config = tomllib.loads(read_task_file(task, "task.toml").decode("utf-8"))
        metadata = config.get("metadata") or {}
        print(f"{task.name}\t{metadata.get('category', '')}")


def default_job_name(agent: str, model: str) -> str:
    """A job name that tells runs of different agents, models and times apart."""
    label = re.sub(r"[^A-Za-z0-9._-]+", "-", f"{agent}-{model}").strip("-")
    return f"everydaybench-{label}-{datetime.now():%Y%m%d-%H%M%S}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", help="Harbor agent name (required to run)")
    parser.add_argument("--model", help="Agent model (required to run)")
    parser.add_argument("--version", help="Agent CLI version (required to run)")
    parser.add_argument("--reasoning-effort")
    parser.add_argument(
        "--task",
        action="append",
        dest="tasks",
        metavar="TASK",
        help=(
            "Run only this task instead of all 77; repeat for several. A task is "
            "named by its folder under tasks/, and a shell-style pattern such as "
            "'task-shop*' selects every match"
        ),
    )
    parser.add_argument("--list-tasks", action="store_true", help="List the tasks and exit")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--jobs-dir", default=str(HERE / "jobs"))
    parser.add_argument(
        "--job-name",
        help="Harbor job name; defaults to everydaybench-<agent>-<model>-<start time>",
    )
    parser.add_argument(
        "--reference-date",
        default=os.environ.get("EVERYDAYBENCH_REFERENCE_DATE", date.today().isoformat()),
        help="Compatibility materialization date; task semantics use the judge execution date",
    )
    parser.add_argument(
        "--grounding-codex-auth",
        type=Path,
        metavar="PATH",
        help=(
            "Codex auth.json for the agent that re-reads disputed pages while "
            "judging; alternatively export EVERYDAYBENCH_GROUNDING_CODEX_API_KEY"
        ),
    )
    parser.add_argument(
        "--materialize-only",
        type=Path,
        metavar="PATH",
        help=(
            "Write the Harbor-ready suite to PATH and exit without running "
            "Harbor, for a manual Harbor invocation"
        ),
    )
    args = parser.parse_args()
    if args.list_tasks:
        list_tasks()
        return 0
    reference_date = parse_reference_date(args.reference_date)
    tasks = select_tasks(args.tasks) if args.tasks else None

    if args.materialize_only:
        report = materialize_suite(SUITE, args.materialize_only, reference_date, tasks)
        print(json.dumps(report.as_dict(), indent=2))
        return 0

    missing = [f"--{name}" for name in RUN_ARGUMENTS if not getattr(args, name)]
    if missing:
        parser.error("the following arguments are required: " + ", ".join(missing))
    if not os.environ.get("EVERYDAYBENCH_JUDGE_API_KEY"):
        raise SystemExit("EVERYDAYBENCH_JUDGE_API_KEY is required")
    env = os.environ.copy()
    env.setdefault("EVERYDAYBENCH_JUDGE_BASE_URL", "https://openrouter.ai/api/v1")
    env.setdefault("JUDGE_MODEL", "openai/gpt-5.4")
    env.setdefault("JUDGE_RUNS", "1")
    if args.grounding_codex_auth:
        try:
            login = json.loads(args.grounding_codex_auth.expanduser().read_text())
        except (OSError, ValueError) as exc:
            raise SystemExit(f"--grounding-codex-auth: cannot use {args.grounding_codex_auth}: {exc}")
        env["EVERYDAYBENCH_GROUNDING_CODEX_AUTH_JSON"] = json.dumps(login, separators=(",", ":"))
    if not any(
        env.get(name)
        for name in ("EVERYDAYBENCH_GROUNDING_CODEX_AUTH_JSON", "EVERYDAYBENCH_GROUNDING_CODEX_API_KEY")
    ):
        print(
            "note: no Codex login for the grounding recheck; pages the judge could "
            "not read or match will not be re-read by an agent. Set "
            "EVERYDAYBENCH_GROUNDING_CODEX_API_KEY or pass --grounding-codex-auth.",
            file=sys.stderr,
        )
    job_name = args.job_name or default_job_name(args.agent, args.model)
    with tempfile.TemporaryDirectory(prefix="everydaybench-") as runtime_root:
        runtime_suite = Path(runtime_root) / "suite"
        report = materialize_suite(SUITE, runtime_suite, reference_date, tasks)
        print(json.dumps(report.as_dict(), indent=2), flush=True)
        command = [
            sys.executable, "-m", "harbor.cli.main", "run", "--yes",
            "--path", str(runtime_suite), "--env", "docker",
            "--agent", args.agent, "--model", args.model,
            "--ak", f"version={args.version}", "--n-attempts", "1",
            "--agent-setup-timeout-multiplier", "3",
            "--n-concurrent", str(args.concurrency), "--resume-trajectory",
            "--job-name", job_name, "--jobs-dir", args.jobs_dir,
        ]
        if args.reasoning_effort:
            command.extend(("--ak", f"reasoning_effort={args.reasoning_effort}"))
        returncode = subprocess.run(command, env=env, check=False).returncode
    print_pass_rate(Path(args.jobs_dir) / job_name)
    if tasks is not None:
        total = len(task_directories(SUITE))
        print(
            f"note: this run covers {len(tasks)} of the {total} tasks; the benchmark "
            f"result is the pass rate over all {total}."
        )
    return returncode


def print_pass_rate(job_dir: Path) -> None:
    """Print the benchmark pass rate of the finished run."""
    sys.path.insert(0, str(ROOT))
    from everydaybench.results import print_summary

    print(flush=True)
    print_summary(job_dir)


if __name__ == "__main__":
    raise SystemExit(main())
