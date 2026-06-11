import shutil
from pathlib import Path

from .checks import run_task_checks
from .checks.report import print_report


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _template_dir() -> Path:
    candidates = [
        Path.cwd() / "templates" / "task",
        _repo_root() / "templates" / "task",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def check_task(task_dir: Path) -> int:
    task_dir = task_dir.resolve()
    results = run_task_checks(task_dir, "curator")
    return print_report(f"Task check: {task_dir}", results)


def review_task(task_dir: Path) -> int:
    task_dir = task_dir.resolve()
    results = run_task_checks(task_dir, "reviewer")
    return print_report(f"Task review: {task_dir}", results)


def init_task(task_dir: Path, *, force: bool = False) -> int:
    task_dir = task_dir.resolve()
    template = _template_dir()
    if task_dir.exists() and any(task_dir.iterdir()) and not force:
        print(f"ERROR: {task_dir} already exists and is not empty")
        return 1
    task_dir.mkdir(parents=True, exist_ok=True)

    if template.exists():
        shutil.copytree(template, task_dir, dirs_exist_ok=True)

    files = {
        "instruction.md": "Return a short final answer for this template task.\n",
        "task.toml": """version = "1.0"

[metadata]
category = "Template"
tags = ["evolvebench"]

[agent]
timeout_sec = 900.0

[verifier]
timeout_sec = 300.0

[verifier.env]
OPENAI_API_KEY = "${OPENAI_API_KEY:-}"
OPENAI_BASE_URL = "${OPENAI_BASE_URL:-}"
JUDGE_MODEL = "${JUDGE_MODEL:-gpt-4.1-mini}"
JUDGE_MODE = "${JUDGE_MODE:-agentic_llm}"
JUDGE_RUNS = "${JUDGE_RUNS:-1}"

[environment]
build_timeout_sec = 1200.0
cpus = 2
memory = "4G"
storage = "10G"
gpus = 0
allow_internet = true
""",
        "environment/Dockerfile": """FROM evolvebench2-harness:local

COPY data/ /app/data/

WORKDIR /app
""",
        "environment/data/.keep": "",
        "tests/test.sh": """#!/usr/bin/env bash
set -euo pipefail

python -m evolvebench_harness.result_adapter \\
  --agent-logs /logs/agent \\
  --output /logs/agent/agent_result.json

mkdir -p /logs/verifier /logs/artifacts
cp /logs/agent/agent_result.json /logs/verifier/agent_result.json
cp /logs/agent/agent_result.json /logs/artifacts/agent_result.json

python -m evolvebench_harness.run_judge \\
  --tests-dir /tests \\
  --agent-result /logs/agent/agent_result.json \\
  --output-dir /logs/verifier \\
  --n-runs "${JUDGE_RUNS:-1}"
""",
        "tests/test_task.py": """from evolvebench_harness.evaluator import make_result


def test(result):
    task_result = result.get("task_result") or ""
    passed = bool(task_result.strip())
    return make_result(
        passed=passed,
        overall_score=5.0 if passed else 0.0,
        feedback="Template judge: non-empty agent response passes.",
    )
""",
    }

    for rel, content in files.items():
        path = task_dir / rel
        if path.exists() and not force:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)

    test_sh = task_dir / "tests" / "test.sh"
    if test_sh.exists():
        test_sh.chmod(0o755)

    print(f"Created task template: {task_dir}")
    return 0
