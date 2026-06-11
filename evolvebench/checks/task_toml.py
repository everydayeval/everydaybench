import tomllib
from pathlib import Path

from .base import CheckLevel, CheckResult, fail_result, pass_result, warn_result


REQUIRED_SECTIONS = ("metadata", "agent", "verifier", "environment")


def _load_task_toml(path: Path) -> tuple[dict, str | None]:
    try:
        return tomllib.loads(path.read_text()), None
    except tomllib.TOMLDecodeError as exc:
        return {}, str(exc)


def check_task_toml(task_dir: Path, level: CheckLevel) -> list[CheckResult]:
    path = task_dir / "task.toml"
    if not path.is_file():
        return [fail_result("task_toml_exists", "missing task.toml")]

    data, error = _load_task_toml(path)
    if error:
        return [fail_result("task_toml_parse", error)]

    results: list[CheckResult] = [pass_result("task_toml_parse", "task.toml parses")]
    missing = [section for section in REQUIRED_SECTIONS if section not in data]
    if missing:
        results.append(fail_result("task_toml_sections", "missing: " + ", ".join(missing)))
    else:
        results.append(pass_result("task_toml_sections", "required Harbor sections exist"))

    metadata = data.get("metadata") or {}
    if metadata.get("category"):
        results.append(pass_result("metadata_category", str(metadata.get("category"))))
    else:
        results.append(warn_result("metadata_category", "metadata.category is missing"))

    verifier_env = (data.get("verifier") or {}).get("env") or {}
    if verifier_env.get("OPENAI_API_KEY") is not None:
        results.append(pass_result("verifier_env_openai_key", "OPENAI_API_KEY is declared"))
    else:
        results.append(warn_result("verifier_env_openai_key", "OPENAI_API_KEY is not declared"))
    if verifier_env.get("OPENAI_BASE_URL") is not None:
        results.append(pass_result("verifier_env_openai_base_url", "OPENAI_BASE_URL is declared"))
    else:
        results.append(warn_result("verifier_env_openai_base_url", "OPENAI_BASE_URL is not declared"))
    if verifier_env.get("JUDGE_MODE") is not None:
        results.append(pass_result("verifier_env_judge_mode", "JUDGE_MODE is declared"))
    else:
        results.append(warn_result("verifier_env_judge_mode", "JUDGE_MODE is not declared"))
    if verifier_env.get("JUDGE_RUNS") is not None:
        results.append(pass_result("verifier_env_judge_runs", "JUDGE_RUNS is declared"))
    else:
        results.append(warn_result("verifier_env_judge_runs", "JUDGE_RUNS is not declared"))

    environment = data.get("environment") or {}
    if level == "reviewer" and environment.get("allow_internet") is not True:
        results.append(warn_result("environment_internet", "allow_internet is not true"))
    elif "allow_internet" in environment:
        results.append(pass_result("environment_internet", f"allow_internet={environment.get('allow_internet')}"))

    return results
