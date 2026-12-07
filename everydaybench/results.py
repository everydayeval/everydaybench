"""Summarize a Harbor run of the benchmark: the pass rate and the mean score."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

# Used for wording only when a run holds no judge record that states the rule.
PASS_SCORE = 0.85
PASS_COMPONENT = 3

NOT_JUDGED = "not judged"


@dataclass
class TrialOutcome:
    task: str
    trial_dir: Path
    judged: bool
    passed: bool
    score: float
    reason: str | None = None
    judge_runs_disagree: bool = False


def _load_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _is_trial(folder: Path) -> bool:
    config = _load_json(folder / "config.json")
    return isinstance(config, dict) and "trial_name" in config


def trial_dirs(run_dir: Path) -> list[Path]:
    """The Harbor trial folders of a trial, a job, or a folder of jobs."""
    if _is_trial(run_dir):
        return [run_dir]
    if not run_dir.is_dir():
        return []
    found = []
    for child in sorted(path for path in run_dir.iterdir() if path.is_dir()):
        if _is_trial(child):
            found.append(child)
            continue
        # A job inside a folder of jobs. A trial's own folders are never
        # searched, so a config.json among its artifacts is not taken for one.
        found.extend(sorted(
            path for path in child.iterdir() if path.is_dir() and _is_trial(path)
        ))
    return found


def _judge_runs(trial_dir: Path) -> list[dict]:
    candidates = [trial_dir / "steps" / "deliver" / "verifier" / "judge_runs.json"]
    candidates += sorted(trial_dir.glob("steps/*/verifier/judge_runs.json"), reverse=True)
    candidates.append(trial_dir / "verifier" / "judge_runs.json")
    for path in candidates:
        runs = _load_json(path)
        if isinstance(runs, list) and runs:
            return [run for run in runs if isinstance(run, dict)]
    return []


def _task_name(trial_dir: Path) -> str:
    result = _load_json(trial_dir / "result.json")
    if isinstance(result, dict) and result.get("task_name"):
        # Harbor reports a task as organisation/name. The organisation is the
        # same for every task, so only the name is shown.
        return str(result["task_name"]).rsplit("/", 1)[-1]
    config = _load_json(trial_dir / "config.json") or {}
    path = (config.get("task") or {}).get("path") if isinstance(config.get("task"), dict) else None
    return Path(path).name if path else trial_dir.name.split("__")[0]


def _pass_rule(run: dict) -> dict:
    rule = (run.get("details") or {}).get("pass_rule")
    return rule if isinstance(rule, dict) else {}


def _percent(value: float) -> str:
    return f"{value * 100:g}%"


def _reason_not_passed(run: dict) -> str:
    if (run.get("details") or {}).get("status") == "judge_code_changed":
        return "not scored, judge code differs from the run's"
    rule = _pass_rule(run)
    score_needed = float(rule.get("reward_threshold", PASS_SCORE))
    component_needed = rule.get("minimum_component_threshold", PASS_COMPONENT)
    lowest = rule.get("minimum_component_score")
    if lowest is None:
        return "no rubric scores"
    if float(run.get("reward", 0.0)) < score_needed:
        return f"score below {_percent(score_needed)}"
    return f"score at least {_percent(score_needed)}, rubric component below {component_needed:g}"


def _not_judged_reason(trial_dir: Path) -> str:
    result = _load_json(trial_dir / "result.json")
    error = result.get("exception_info") if isinstance(result, dict) else None
    kind = error.get("exception_type") if isinstance(error, dict) else None
    return f"{NOT_JUDGED} ({kind})" if kind else NOT_JUDGED


def trial_outcome(trial_dir: Path) -> TrialOutcome:
    """Apply the benchmark's pass rule to one trial, as its judge recorded it."""
    task = _task_name(trial_dir)
    runs = _judge_runs(trial_dir)
    if not runs:
        # A trial without a judge record did not deliver work that passes.
        return TrialOutcome(task, trial_dir, False, False, 0.0, _not_judged_reason(trial_dir))
    verdicts = [bool(run.get("passed")) for run in runs]
    score = sum(float(run.get("reward", 0.0)) for run in runs) / len(runs)
    # With repeated judge runs, a trial passes when most of them pass it.
    passed = sum(verdicts) * 2 > len(verdicts)
    reason = None
    if not passed:
        reason = _reason_not_passed(next(run for run in runs if not run.get("passed")))
    return TrialOutcome(task, trial_dir, True, passed, score, reason, len(set(verdicts)) > 1)


def _rule_text(trials: list[Path]) -> str:
    score_needed, component_needed = PASS_SCORE, PASS_COMPONENT
    for trial_dir in trials:
        rule = next((_pass_rule(run) for run in _judge_runs(trial_dir) if _pass_rule(run)), None)
        if rule:
            score_needed = float(rule.get("reward_threshold", score_needed))
            component_needed = rule.get("minimum_component_threshold", component_needed)
            break
    return (
        f"a task passes when its overall score is at least {_percent(score_needed)} "
        f"and no rubric component scores below {component_needed:g}"
    )


def print_summary(run_dir: Path, *, list_tasks: bool = False) -> int:
    run_dir = Path(run_dir)
    trials = trial_dirs(run_dir)
    if not trials:
        print(f"ERROR: no Harbor trials found under {run_dir}")
        return 1
    outcomes = sorted(
        (trial_outcome(trial) for trial in trials),
        key=lambda outcome: (outcome.task, outcome.trial_dir.name),
    )
    total = len(outcomes)
    passed = sum(outcome.passed for outcome in outcomes)
    tasks = len({outcome.task for outcome in outcomes})

    print(f"run: {run_dir}")
    print(f"trials: {total}" + ("" if tasks == total else f" across {tasks} tasks"))
    print(f"pass rate: {passed}/{total} = {passed / total * 100:.2f}%")
    print(f"  {_rule_text(trials)}")
    print(f"mean score: {sum(outcome.score for outcome in outcomes) / total * 100:.2f}%")

    reasons: dict[str, int] = {}
    for outcome in outcomes:
        if not outcome.passed:
            key = NOT_JUDGED if not outcome.judged else outcome.reason or "not passed"
            reasons[key] = reasons.get(key, 0) + 1
    if reasons:
        print(f"not passed: {total - passed}")
        ordered = sorted(reasons.items(), key=lambda item: (item[0] == NOT_JUDGED, item[0]))
        for reason, count in ordered:
            note = " (counted as not passed, score 0)" if reason == NOT_JUDGED else ""
            print(f"  {reason}: {count}{note}")
    disagreements = sum(outcome.judge_runs_disagree for outcome in outcomes)
    if disagreements:
        print(
            f"judge runs disagree on {disagreements} trial(s); "
            "each counts as passed when most runs pass it"
        )

    job = _load_json(run_dir / "result.json")
    expected = job.get("n_total_trials") if isinstance(job, dict) else None
    if isinstance(expected, int) and expected > total:
        print(
            f"warning: this job has {expected} trials but only {total} have a folder; "
            f"the figures above cover those {total}"
        )

    if list_tasks:
        print()
        for outcome in outcomes:
            label = "PASS" if outcome.passed else "FAIL"
            score = f"{outcome.score * 100:6.2f}%" if outcome.judged else "      -"
            reason = f"  {outcome.reason}" if outcome.reason else ""
            print(f"{label}  {score}  {outcome.task}{reason}")
    return 0
