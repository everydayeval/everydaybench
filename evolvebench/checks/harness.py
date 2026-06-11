from pathlib import Path

from .base import CheckLevel, CheckResult, fail_result, pass_result, warn_result


FORBIDDEN_ENVIRONMENT_NAMES = {
    "run_task.py",
    "skill_store.py",
    "skill_extractor.py",
    "evaluator.py",
    "adapters",
    "configs",
}

ALLOWED_BASE_MARKERS = (
    "evolvebench2-harness",
    "evolvebench-harness",
    "ttl.sh/",
    "ghcr.io/",
)


def check_harness(task_dir: Path, level: CheckLevel) -> list[CheckResult]:
    results: list[CheckResult] = []
    env_dir = task_dir / "environment"
    dockerfile = env_dir / "Dockerfile"

    if not dockerfile.is_file():
        return [fail_result("dockerfile_exists", "missing environment/Dockerfile")]

    text = dockerfile.read_text(errors="replace")
    from_lines = [line.strip() for line in text.splitlines() if line.strip().startswith("FROM ")]
    if not from_lines:
        results.append(fail_result("dockerfile_from", "Dockerfile has no FROM line"))
    else:
        base = from_lines[0].removeprefix("FROM ").strip()
        results.append(pass_result("dockerfile_from", base))
        if any(marker in base for marker in ALLOWED_BASE_MARKERS):
            results.append(pass_result("harness_base_image", "base image looks allowed"))
        else:
            results.append(warn_result("harness_base_image", f"base image is not recognized: {base}"))
        if "ttl.sh/" in base:
            results.append(warn_result("temporary_image", "ttl.sh is only for temporary smoke tests"))

    copied = []
    if env_dir.is_dir():
        for child in env_dir.iterdir():
            if child.name in FORBIDDEN_ENVIRONMENT_NAMES:
                copied.append(f"environment/{child.name}")
    if copied:
        results.append(fail_result("no_copied_harness", "found: " + ", ".join(copied)))
    else:
        results.append(pass_result("no_copied_harness", "no copied harness files under environment/"))

    return results
