#!/usr/bin/env python3
"""Verify the 77-task suite and the judge embedded in every task.

The suite is stored encoded (see ``task_encoding.py``). Every check runs on a
decoded copy, and the manifest records digests of the decoded files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import tomllib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SUITE = ROOT / "tasks"
CENTRAL_HARNESS = ROOT / "everydaybench_harness"
sys.path.insert(0, str(CENTRAL_HARNESS.parent))

from everydaybench_harness.grounding import JUDGE_RULESET_VERSION
from everydaybench_harness.success_eval import DELIVERY_PREAMBLE, STEP_INSTRUCTIONS
from judge_code_check import tree_digest
from runtime_templates import (
    DATASET_FILES,
    DATASET_MANIFEST,
    JUDGE_CODE_FILES,
    JUDGE_STEP_COPIES,
    dataset_info,
    is_registry_name_part,
    judging_container_settings,
    validate_template_tree,
)
from task_encoding import decode_suite, task_directories, validate_suite

MANIFEST = HERE / "SUITE_MANIFEST.json"
TASK_COUNT = 77
# Every task reads the judge's key, endpoint, model and run count, and the
# login of the agent that re-reads disputed pages, from the same variables. A
# task may also pin how its own score is combined. Any other variable would be
# a per-task judge switch.
JUDGE_ENV = {
    "OPENAI_API_KEY": "${EVERYDAYBENCH_JUDGE_API_KEY:-}",
    "OPENAI_BASE_URL": "${EVERYDAYBENCH_JUDGE_BASE_URL:-https://openrouter.ai/api/v1}",
    "JUDGE_MODEL": "${JUDGE_MODEL:-openai/gpt-5.4}",
    "JUDGE_RUNS": "${JUDGE_RUNS:-1}",
    "GROUNDING_CODEX_API_KEY": "${EVERYDAYBENCH_GROUNDING_CODEX_API_KEY:-}",
    "GROUNDING_CODEX_AUTH_JSON": "${EVERYDAYBENCH_GROUNDING_CODEX_AUTH_JSON:-}",
}
TASK_SCORING_ENV = {"EVALUATION_SCORE_POLICY"}
# Every task container gets 2 CPUs, 4 GB of memory and 10 GB of storage.
TASK_RESOURCES = {"cpus": 2, "memory_mb": 4096, "storage_mb": 10240}
# Seconds allowed for each agent step and for judging the delivered work.
AGENT_STEP_SECONDS = 3000.0
JUDGING_SECONDS = 3600.0
# Judging never runs in the agent's container: the launcher makes every task
# judge in a fresh container started from the task image, so no task file says
# where it is judged. Harbor copies in what the judge reads of the agent's work:
# the deliverables and the agent's log.
AGENT_WORK_FOR_JUDGE = ["/output", "/logs/agent"]


def build_manifest() -> dict:
    """Check the stored suite and describe its decoded content."""
    # Task files are stored encoded; the digests below are of the decoded files.
    validate_suite(SUITE)
    with tempfile.TemporaryDirectory(prefix="everydaybench-verify-") as scratch:
        readable = Path(scratch) / "suite"
        decode_suite(SUITE, readable, link=True)
        return _build_manifest(readable)


def check_registry_entry() -> None:
    """The stored Harbor registry entry names the dataset and nothing else."""
    dataset_info()
    stored = tomllib.loads(DATASET_MANIFEST.read_text(encoding="utf-8"))
    if stored.get("tasks") or stored.get("files"):
        raise RuntimeError(
            f"{DATASET_MANIFEST.name}: the task list is written by harbor_dataset.py "
            "and must not be stored"
        )
    for name, role in (
        ("README.md", "the registry page text"),
        ("test.sh", "the judging entry script of a published task"),
    ):
        if not (DATASET_FILES / name).is_file():
            raise RuntimeError(f"registry_entry/{name}, {role}, is missing")


def suite_statistics(suite: Path) -> dict:
    """The figures the README and the registry page quote, counted from the tasks."""
    domains: dict[str, int] = {}
    criteria: list[int] = []
    components: list[int] = []
    routes: dict[str, int] = {}
    for task in task_directories(suite):
        domain = tomllib.loads((task / "task.toml").read_text())["metadata"]["category"]
        domains[domain] = domains.get(domain, 0) + 1
        spec = json.loads((task / "tests" / "task_spec.json").read_text())
        criteria.append(len(spec["criteria"]))
        components.append(len(spec["components"]))
        for criterion in spec["criteria"]:
            routes[criterion["type"]] = routes.get(criterion["type"], 0) + 1

    def spread(counts: list[int]) -> dict:
        return {
            "total": sum(counts),
            "mean_per_task": round(sum(counts) / len(counts), 1),
            "fewest_in_a_task": min(counts),
            "most_in_a_task": max(counts),
        }

    return {
        "tasks": len(criteria),
        "tasks_by_domain": domains,
        "success_criteria": spread(criteria),
        "success_criteria_by_route": routes,
        "outcome_components": spread(components),
    }


def _build_manifest(suite: Path) -> dict:
    validate_template_tree(suite)
    check_registry_entry()
    tasks = task_directories(suite)
    if len(tasks) != TASK_COUNT:
        raise RuntimeError(f"expected {TASK_COUNT} tasks, found {len(tasks)}")

    central_hash, central_count = tree_digest(CENTRAL_HARNESS)
    task_rows = []
    for task in tasks:
        # The two step files are the only instructions in the suite. A run
        # copies them under tests/ for the judge; no copy is stored here.
        research, deliver = (
            (task / relative).read_text(encoding="utf-8") for relative in STEP_INSTRUCTIONS
        )
        if not research.strip():
            raise RuntimeError(f"{task.name}: the research instruction is empty")
        preamble, _, contract = deliver.partition("\n\n")
        if preamble != DELIVERY_PREAMBLE or not contract.strip():
            raise RuntimeError(
                f"{task.name}: the deliver instruction must open with the standard "
                "delivery preamble followed by the output contract"
            )
        generated_for_a_run = (Path("tests") / "instruction.md", JUDGE_STEP_COPIES, *JUDGE_CODE_FILES)
        for generated in (task / relative for relative in generated_for_a_run):
            if generated.exists():
                raise RuntimeError(
                    f"{task.name}: {generated.relative_to(task).as_posix()} is "
                    "written for each run and must not be stored in the suite"
                )
        task_toml_text = (task / "task.toml").read_text()
        task_toml = tomllib.loads(task_toml_text)
        test_task_text = (task / "tests" / "test_task.py").read_text()
        test_sh_text = (task / "tests" / "test.sh").read_text()
        guard_path = task / "tests" / "evaluation_guard.py"
        guard_text = guard_path.read_text() if guard_path.is_file() else ""
        full_entry_text = test_task_text + "\n" + guard_text
        if (
            "everydaybench_harness.success_eval import evaluate_task" not in full_entry_text
            and "success_eval.evaluate_task" not in full_entry_text
        ):
            raise RuntimeError(f"{task.name}: verifier does not use the full success evaluator")
        if "everydaybench_harness.run_judge" not in test_sh_text:
            raise RuntimeError(f"{task.name}: verifier entry point does not run the judge")
        # Every task judges the delivered work with the same entry script, and
        # that script checks the judge code before it runs any of it.
        if test_sh_text != (tasks[0] / "tests" / "test.sh").read_text():
            raise RuntimeError(f"{task.name}: tests/test.sh differs from {tasks[0].name}")
        if test_sh_text.find(JUDGE_CODE_FILES[0].name) not in range(
            0, test_sh_text.find("everydaybench_harness")
        ):
            raise RuntimeError(f"{task.name}: tests/test.sh runs judge code before checking it")
        verifier_env = (task_toml.get("verifier") or {}).get("env") or {}
        for name, value in JUDGE_ENV.items():
            if verifier_env.get(name) != value:
                raise RuntimeError(f"{task.name}: verifier env {name} is not {value!r}")
        unexpected = set(verifier_env) - set(JUDGE_ENV) - TASK_SCORING_ENV
        if unexpected:
            raise RuntimeError(
                f"{task.name}: unexpected verifier env variables: {sorted(unexpected)}"
            )

        environment = task_toml.get("environment") or {}
        for name, value in TASK_RESOURCES.items():
            if environment.get(name) != value:
                raise RuntimeError(
                    f"{task.name}: environment {name} is {environment.get(name)!r}, "
                    f"expected {value}"
                )

        steps = {step.get("name"): step for step in task_toml.get("steps") or []}
        if sorted(steps) != ["deliver", "research"]:
            raise RuntimeError(f"{task.name}: steps are not research and deliver")
        for name, step in steps.items():
            if (step.get("agent") or {}).get("timeout_sec") != AGENT_STEP_SECONDS:
                raise RuntimeError(f"{task.name}: {name} agent time limit is not {AGENT_STEP_SECONDS}")
        for label, verifier in (
            ("judging", steps["deliver"].get("verifier")),
            ("task-level judging", task_toml.get("verifier")),
        ):
            if (verifier or {}).get("timeout_sec") != JUDGING_SECONDS:
                raise RuntimeError(f"{task.name}: {label} time limit is not {JUDGING_SECONDS}")
        own_judging_container = judging_container_settings(task_toml)
        if own_judging_container:
            raise RuntimeError(
                f"{task.name}: a task does not choose where it is judged, but "
                + "; ".join(own_judging_container)
            )
        # On the Harbor registry a task is named after the dataset's
        # organisation and its own folder; the launcher writes that name.
        if "task" in task_toml:
            raise RuntimeError(
                f"{task.name}: a task does not choose its registry name, but "
                "task.toml has a [task] section"
            )
        if not is_registry_name_part(task.name):
            raise RuntimeError(f"{task.name}: the folder name cannot be a registry name")
        if steps["deliver"].get("artifacts") != AGENT_WORK_FOR_JUDGE:
            raise RuntimeError(
                f"{task.name}: the deliver step must hand {AGENT_WORK_FOR_JUDGE} to the judge"
            )
        if "artifacts" in steps["research"] or "artifacts" in task_toml:
            raise RuntimeError(f"{task.name}: only the deliver step hands work to the judge")

        embedded = task / "environment" / "everydaybench_harness"
        embedded_hash, embedded_count = tree_digest(embedded)
        if (embedded_hash, embedded_count) != (central_hash, central_count):
            raise RuntimeError(f"{task.name}: embedded judge differs from everydaybench_harness")

        task_hash, task_count = tree_digest(task)
        task_rows.append({
            "task": task.name,
            "task_tree_sha256": task_hash,
            "task_file_count": task_count,
        })

    return {
        "schema_version": "everydaybench-suite-manifest-v1",
        "task_count": len(task_rows),
        "judge_ruleset": JUDGE_RULESET_VERSION,
        "judge_provider_default": "OpenRouter",
        "judge_model_default": "openai/gpt-5.4",
        "judge_runs_default": 1,
        "harness_sha256": central_hash,
        "harness_file_count": central_count,
        "statistics": suite_statistics(suite),
        "tasks": task_rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    manifest = build_manifest()
    rendered = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    if args.write:
        MANIFEST.write_text(rendered)
    elif not MANIFEST.is_file() or MANIFEST.read_text() != rendered:
        raise RuntimeError("SUITE_MANIFEST.json is missing or stale; run with --write")
    print(json.dumps({
        "tasks": manifest["task_count"],
        "harness_sha256": manifest["harness_sha256"],
        "manifest": str(MANIFEST),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
