from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
from pathlib import Path


def _load_test_module(tests_dir: Path):
    test_file = tests_dir / "test_task.py"
    spec = importlib.util.spec_from_file_location("everydaybench_test_task", test_file)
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


def _aggregate_reward(runs: list[dict]) -> tuple[dict, dict]:
    scores = [_score_from_result(result) for result in runs]
    passed = [bool(result.get("passed")) for result in runs]
    pass_count = sum(1 for value in passed if value)
    fail_count = len(passed) - pass_count
    mean_score = statistics.mean(scores) if scores else 0.0
    summary = {
        "reward": mean_score,
        "n_judge_runs": len(runs),
        "pass_count": pass_count,
        "fail_count": fail_count,
        "pass_agreement": max(pass_count, fail_count) / len(passed) if passed else 0.0,
        "score_min": min(scores) if scores else 0.0,
        "score_max": max(scores) if scores else 0.0,
    }
    if len(scores) > 1:
        summary["score_std"] = statistics.stdev(scores)
    return {"reward": mean_score}, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tests-dir", required=True)
    parser.add_argument("--agent-result", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--n-runs", type=int, default=1)
    args = parser.parse_args()

    tests_dir = Path(args.tests_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # A repeated judge invocation must grade one frozen observation of each URL.
    # The first run writes the capture; later runs reuse it instead of silently
    # changing the experimental input when a live page moves.
    os.environ.setdefault(
        "GROUNDING_CAPTURE_SNAPSHOT_DIR",
        str(output_dir / "grounding_snapshots"),
    )
    # Keep what the in-container retrieval agent was asked and what it saved
    # next to the judge record.
    os.environ.setdefault(
        "GROUNDING_CODEX_RUNS_DIR",
        str(output_dir / "grounding_agent_runs"),
    )

    agent_result = json.loads(Path(args.agent_result).read_text())
    test_module = _load_test_module(tests_dir)

    runs = []
    judge_trajectory = []
    for index in range(1, max(args.n_runs, 1) + 1):
        result = test_module.test(agent_result)
        runs.append(result)
        trajectory = result.get("judge_trajectory")
        if trajectory:
            for event in trajectory:
                event_with_index = dict(event)
                event_with_index["judge_run_index"] = index
                judge_trajectory.append(event_with_index)
        else:
            judge_trajectory.append(
                {
                    "judge_run_index": index,
                    "judge_type": result.get("judge_type", "local_test_task"),
                    "input": agent_result,
                    "output": result,
                }
            )

    reward, summary = _aggregate_reward(runs)

    (output_dir / "reward.json").write_text(json.dumps(reward, indent=2))
    (output_dir / "judge_summary.json").write_text(json.dumps(summary, indent=2))
    (output_dir / "judge_runs.json").write_text(json.dumps(runs, indent=2))
    (output_dir / "judge_trajectory.json").write_text(
        json.dumps(judge_trajectory, indent=2)
    )
    feedback = []
    for index, result in enumerate(runs, start=1):
        feedback.append(f"--- Judge run {index} ---")
        feedback.append(result.get("feedback", ""))
        feedback.append("")
    (output_dir / "feedback.txt").write_text("\n".join(feedback))


if __name__ == "__main__":
    main()
