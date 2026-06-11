from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal


CheckStatus = Literal["PASS", "WARN", "FAIL"]
CheckLevel = Literal["curator", "reviewer"]


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: CheckStatus
    message: str
    required: bool = True


CheckFn = Callable[[Path, CheckLevel], list[CheckResult]]


def pass_result(name: str, message: str = "ok") -> CheckResult:
    return CheckResult(name=name, status="PASS", message=message)


def warn_result(name: str, message: str) -> CheckResult:
    return CheckResult(name=name, status="WARN", message=message, required=False)


def fail_result(name: str, message: str) -> CheckResult:
    return CheckResult(name=name, status="FAIL", message=message)


def run_task_checks(task_dir: Path, level: CheckLevel) -> list[CheckResult]:
    from .calibration import check_calibration
    from .files import check_files
    from .harness import check_harness
    from .task_toml import check_task_toml
    from .verifier import check_verifier

    checks: list[CheckFn] = [
        check_files,
        check_task_toml,
        check_harness,
        check_verifier,
        check_calibration,
    ]
    results: list[CheckResult] = []
    for check in checks:
        results.extend(check(task_dir, level))
    return results
