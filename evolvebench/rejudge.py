from __future__ import annotations

import importlib.util
import json
import os
from datetime import datetime
from pathlib import Path


def _load_test_module(task_dir: Path):
    test_file = task_dir / "tests" / "test_task.py"
    spec = importlib.util.spec_from_file_location("evolvebench_rejudge_task", test_file)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {test_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _score_from_result(result: dict) -> float:
    if "reward" in result:
        return float(result["reward"])
    details = result.get("details") or {}
    if "overall_score" in details:
        return float(details["overall_score"])
    return 1.0 if result.get("passed") else 0.0


def _safe_name(path: Path) -> str:
    return path.name.replace("/", "-").replace(":", "-")


def _discover_agent_results(run_path: Path) -> list[Path]:
    if run_path.is_file():
        return [run_path]

    preferred: list[Path] = []
    for pattern in ("**/artifacts/agent_result.json", "**/agent/agent_result.json"):
        preferred.extend(sorted(run_path.glob(pattern)))

    seen_trials = set()
    unique: list[Path] = []
    for path in preferred:
        trial_dir = path.parents[1].resolve()
        if trial_dir in seen_trials:
            continue
        seen_trials.add(trial_dir)
        unique.append(path)
    return unique


def _write_judge_outputs(output_dir: Path, result: dict, agent_result: dict) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    reward = {"reward": _score_from_result(result)}
    judge_trajectory = result.get("judge_trajectory") or [
        {
            "judge_type": result.get("judge_type", "local_test_task"),
            "input": agent_result,
            "output": result,
        }
    ]

    (output_dir / "reward.json").write_text(json.dumps(reward, indent=2))
    (output_dir / "judge_runs.json").write_text(json.dumps([result], indent=2))
    (output_dir / "judge_trajectory.json").write_text(
        json.dumps(judge_trajectory, indent=2)
    )
    (output_dir / "feedback.txt").write_text(result.get("feedback", ""))
    return reward


def _agreement(records: list[dict]) -> dict:
    if not records:
        return {
            "repeats": 0,
            "pass_count": 0,
            "fail_count": 0,
            "pass_agreement": 0.0,
            "score_mean": 0.0,
            "score_min": 0.0,
            "score_max": 0.0,
        }

    scores = [float(record["score"]) for record in records]
    pass_count = sum(1 for record in records if record["passed"])
    fail_count = len(records) - pass_count
    return {
        "repeats": len(records),
        "pass_count": pass_count,
        "fail_count": fail_count,
        "pass_agreement": max(pass_count, fail_count) / len(records),
        "score_mean": sum(scores) / len(scores),
        "score_min": min(scores),
        "score_max": max(scores),
    }


def rejudge(args) -> int:
    task_dir = args.task.resolve()
    run_path = args.run.resolve()
    agent_result_paths = _discover_agent_results(run_path)
    if not agent_result_paths:
        print(f"ERROR: no agent_result.json found under {run_path}")
        return 1

    repo_root = Path(__file__).resolve().parents[1]
    harness_path = repo_root
    if str(harness_path) not in os.sys.path:
        os.sys.path.insert(0, str(harness_path))

    test_module = _load_test_module(task_dir)
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    model_part = args.judge_model.replace("/", "-").replace(":", "-")
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir
        else run_path / "rejudge" / f"{run_id}-{args.judge_mode}-{model_part}"
    )

    old_model = os.environ.get("JUDGE_MODEL")
    old_mode = os.environ.get("JUDGE_MODE")
    os.environ["JUDGE_MODEL"] = args.judge_model
    os.environ["JUDGE_MODE"] = args.judge_mode

    summary = {
        "task": str(task_dir),
        "source_run": str(run_path),
        "judge_model": args.judge_model,
        "judge_mode": args.judge_mode,
        "repeats": args.repeats,
        "agent_results": [],
    }

    try:
        for index, agent_result_path in enumerate(agent_result_paths, start=1):
            agent_result = json.loads(agent_result_path.read_text())
            trial_name = _safe_name(agent_result_path.parents[1])
            trial_dir = output_dir / f"{index:03d}-{trial_name}"
            records = []

            for repeat in range(1, args.repeats + 1):
                result = test_module.test(agent_result)
                repeat_dir = trial_dir / f"rejudge-{repeat:03d}"
                reward = _write_judge_outputs(repeat_dir, result, agent_result)
                records.append(
                    {
                        "repeat": repeat,
                        "passed": bool(result.get("passed")),
                        "score": float(reward["reward"]),
                        "judge_type": result.get("judge_type"),
                        "output_dir": str(repeat_dir),
                    }
                )

            entry = {
                "agent_result": str(agent_result_path),
                "output_dir": str(trial_dir),
                "records": records,
                "agreement": _agreement(records),
            }
            summary["agent_results"].append(entry)
    finally:
        if old_model is None:
            os.environ.pop("JUDGE_MODEL", None)
        else:
            os.environ["JUDGE_MODEL"] = old_model
        if old_mode is None:
            os.environ.pop("JUDGE_MODE", None)
        else:
            os.environ["JUDGE_MODE"] = old_mode

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"Rejudge output: {output_dir}")
    for entry in summary["agent_results"]:
        agreement = entry["agreement"]
        print(
            f"{Path(entry['agent_result']).parent.parent.name}: "
            f"pass={agreement['pass_count']}/{agreement['repeats']} "
            f"agreement={agreement['pass_agreement']:.2f} "
            f"mean={agreement['score_mean']:.3f}"
        )
    return 0
