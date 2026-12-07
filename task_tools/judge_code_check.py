#!/usr/bin/env python3
"""Confirm that the judge code in the judging container is the code the run shipped.

Judging runs in a container of its own, started from the task image. Each run
copies this file and the expected digest into the task's ``tests/`` folder,
which reaches that container when judging starts. ``tests/test.sh`` runs the
check first and scores the work only if the judge code matches, so an image
built from other judge code cannot score a run.

    python -I judge_code_check.py <judge-root> <expected-digest-file> <output-dir>

Exit status: 0 unchanged, 3 different (a not-passed result is written to the
output folder), 2 the task was not prepared by the launcher.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import sys

PACKAGE = "everydaybench_harness"
EXPECTED_DIGEST_FILE = "judge_code.sha256"
UNCHANGED, NOT_PREPARED, CHANGED = 0, 2, 3


def included_files(root: Path) -> list[Path]:
    files = [
        path for path in root.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    ]
    return sorted(files, key=lambda path: path.relative_to(root).as_posix())


def tree_digest(root: Path) -> tuple[str, int]:
    """One digest over the names and contents of every file under a folder."""
    digest = hashlib.sha256()
    files = included_files(root)
    for path in files:
        relative = path.relative_to(root).as_posix().encode()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        content = path.read_bytes()
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest(), len(files)


def inspect(judge_root: Path) -> tuple[str | None, list[str]]:
    """The digest of the judge package and anything else found beside it."""
    # Compiled files left in these folders would be loaded in place of the source.
    for cache in sorted(judge_root.rglob("__pycache__")):
        shutil.rmtree(cache, ignore_errors=True)
    package = judge_root / PACKAGE
    unexpected = sorted(
        path.relative_to(judge_root).as_posix()
        for path in judge_root.rglob("*")
        if (path.parent == judge_root and path.name != PACKAGE) or path.suffix == ".pyc"
    )
    found = tree_digest(package)[0] if package.is_dir() else None
    return found, unexpected


def not_scored_result(expected: str, found: str | None, unexpected: list[str]) -> dict:
    problems = []
    if found != expected:
        problems.append(
            "the judge code is missing" if found is None
            else "the judge code differs from the code this run shipped"
        )
    if unexpected:
        problems.append("files were added beside the judge code: " + ", ".join(unexpected))
    return {
        "passed": False,
        "reward": 0.0,
        "judge_type": "judge_code_check",
        "feedback": (
            "Not scored. The judge code in the judging container is not the code "
            "this run shipped: " + "; ".join(problems) + "."
        ),
        "details": {
            "status": "judge_code_changed",
            "expected_sha256": expected,
            "found_sha256": found,
            "unexpected_files": unexpected,
        },
    }


def main(arguments: list[str]) -> int:
    if len(arguments) != 3:
        print(__doc__, file=sys.stderr)
        return NOT_PREPARED
    judge_root, expected_file, output_dir = (Path(value) for value in arguments)
    try:
        expected = expected_file.read_text(encoding="utf-8").strip()
    except OSError:
        expected = ""
    if not expected:
        print(
            f"{expected_file} is missing. Start runs with run_one_harbor.py, or "
            "prepare the suite with its --materialize-only option.",
            file=sys.stderr,
        )
        return NOT_PREPARED

    found, unexpected = inspect(judge_root)
    if found == expected and not unexpected:
        return UNCHANGED

    result = not_scored_result(expected, found, unexpected)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "judge_runs.json").write_text(json.dumps([result], indent=2))
    (output_dir / "evaluation.json").write_text(json.dumps(result, indent=2))
    (output_dir / "reward.json").write_text(json.dumps({"reward": 0.0}, indent=2))
    (output_dir / "feedback.txt").write_text(result["feedback"] + "\n")
    print(result["feedback"], file=sys.stderr)
    return CHANGED


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
