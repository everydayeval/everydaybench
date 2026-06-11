from pathlib import Path

from .base import CheckLevel, CheckResult, fail_result, pass_result, warn_result


REQUIRED_FILES = (
    "instruction.md",
    "task.toml",
    "environment/Dockerfile",
    "tests/test.sh",
    "tests/test_task.py",
)

PLACEHOLDERS = ("TODO", "PLACEHOLDER", "<task-id>", "<judge", "Replace this placeholder")


def _read_text(path: Path) -> str:
    return path.read_text(errors="replace")


def check_files(task_dir: Path, level: CheckLevel) -> list[CheckResult]:
    results: list[CheckResult] = []
    if not task_dir.is_dir():
        return [fail_result("task_dir_exists", f"not a directory: {task_dir}")]
    results.append(pass_result("task_dir_exists", str(task_dir)))

    missing = [rel for rel in REQUIRED_FILES if not (task_dir / rel).is_file()]
    if missing:
        results.append(fail_result("required_files", "missing: " + ", ".join(missing)))
    else:
        results.append(pass_result("required_files", "all required files exist"))

    placeholder_hits = []
    for rel in ("instruction.md", "task.toml", "tests/test_task.py"):
        path = task_dir / rel
        if not path.is_file():
            continue
        text = _read_text(path)
        for marker in PLACEHOLDERS:
            if marker in text:
                placeholder_hits.append(f"{rel}: {marker}")
    if placeholder_hits:
        results.append(fail_result("placeholder_text", "; ".join(placeholder_hits)))
    else:
        results.append(pass_result("placeholder_text", "no obvious placeholders"))

    instruction = task_dir / "instruction.md"
    if instruction.is_file() and not _read_text(instruction).strip():
        results.append(fail_result("instruction_nonempty", "instruction.md is empty"))
    elif instruction.is_file():
        results.append(pass_result("instruction_nonempty", "instruction.md has content"))

    if level == "reviewer":
        curator_dir = task_dir / "curator"
        if curator_dir.exists():
            results.append(warn_result("curator_notes_present", "curator/ exists; reviewer should inspect it"))
        else:
            results.append(warn_result("curator_notes_present", "curator/ is optional and not present"))

    return results
