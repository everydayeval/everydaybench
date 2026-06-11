import json
from pathlib import Path

from .base import CheckLevel, CheckResult, fail_result, pass_result, warn_result


CALIBRATION_FILES = (
    "curator/calibration.json",
    "curator/examples/strong_result.json",
    "curator/examples/weak_result.json",
    "curator/examples/borderline_result.json",
)


def check_calibration(task_dir: Path, level: CheckLevel) -> list[CheckResult]:
    results: list[CheckResult] = []
    present = [rel for rel in CALIBRATION_FILES if (task_dir / rel).is_file()]

    if not present:
        message = "calibration files are optional in the first version"
        if level == "reviewer":
            results.append(warn_result("calibration_files", message))
        else:
            results.append(warn_result("calibration_files", message))
        return results

    invalid = []
    for rel in present:
        path = task_dir / rel
        try:
            json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            invalid.append(f"{rel}: {exc}")

    if invalid:
        results.append(fail_result("calibration_json", "; ".join(invalid)))
    else:
        results.append(pass_result("calibration_json", "present calibration files parse as JSON"))

    if level == "reviewer":
        strong = task_dir / "curator" / "examples" / "strong_result.json"
        weak = task_dir / "curator" / "examples" / "weak_result.json"
        if strong.is_file() and weak.is_file():
            results.append(pass_result("calibration_strong_weak", "strong and weak examples exist"))
        else:
            results.append(warn_result("calibration_strong_weak", "strong/weak examples are recommended"))

    return results
