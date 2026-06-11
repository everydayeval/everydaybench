import ast
from pathlib import Path

from .base import CheckLevel, CheckResult, fail_result, pass_result, warn_result


def _contains_any(text: str, needles: tuple[str, ...]) -> bool:
    return any(needle in text for needle in needles)


def check_verifier(task_dir: Path, level: CheckLevel) -> list[CheckResult]:
    results: list[CheckResult] = []
    test_sh = task_dir / "tests" / "test.sh"
    test_task = task_dir / "tests" / "test_task.py"

    if not test_sh.is_file():
        results.append(fail_result("verifier_entrypoint", "missing tests/test.sh"))
    else:
        text = test_sh.read_text(errors="replace")
        if "evolvebench_harness.result_adapter" in text:
            results.append(pass_result("result_adapter_call", "tests/test.sh calls result_adapter"))
        else:
            results.append(fail_result("result_adapter_call", "tests/test.sh does not call result_adapter"))

        if "evolvebench_harness.run_judge" in text:
            results.append(pass_result("run_judge_call", "tests/test.sh calls run_judge"))
        else:
            results.append(fail_result("run_judge_call", "tests/test.sh does not call run_judge"))

        if "/logs/artifacts" in text and "agent_result.json" in text:
            results.append(pass_result("agent_artifact_copy", "agent_result.json is copied to artifacts"))
        else:
            results.append(warn_result("agent_artifact_copy", "agent_result.json is not copied to artifacts"))

    if not test_task.is_file():
        results.append(fail_result("test_task_exists", "missing tests/test_task.py"))
        return results

    source = test_task.read_text(errors="replace")
    try:
        ast.parse(source, filename=str(test_task))
    except SyntaxError as exc:
        results.append(fail_result("test_task_syntax", f"{exc.msg} at line {exc.lineno}"))
        return results
    results.append(pass_result("test_task_syntax", "tests/test_task.py parses"))

    if "def test(" in source:
        results.append(pass_result("test_function", "test(result) function exists"))
    else:
        results.append(fail_result("test_function", "tests/test_task.py should define test(result)"))

    if level == "reviewer":
        if _contains_any(source, ("DIMENSION_WEIGHTS", "constraint", "rubric", "pass_threshold")):
            results.append(pass_result("judge_rubric_present", "judge rubric signals found"))
        else:
            results.append(fail_result("judge_rubric_present", "no obvious judge rubric or constraints"))

        if _contains_any(source, ("reward", "overall_score", "make_result", "evaluate(")):
            results.append(pass_result("reward_source", "test_task.py returns a score path"))
        else:
            results.append(fail_result("reward_source", "no obvious reward or overall_score path"))

    return results
