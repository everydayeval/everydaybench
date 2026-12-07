#!/usr/bin/env python3
"""Store the task files encoded, and decode them for a run.

Task requests, rubrics and tests are kept out of search indexes and training
crawls in the same format as CocoaBench: the bytes of a file are XORed with a
repeated SHA-256 digest of the task's canary and stored Base64-encoded as
``<name>.enc``. The canary is derived from the task's folder name and stored
beside the files as ``canary.txt``, so this is obfuscation against casual
reading and indexing, not access control.

Everything in a task folder is encoded except ``environment/``, which holds
the image definition and the judge code shared by every task.

    task_encoding.py validate            check the stored suite
    task_encoding.py decode  FOLDER      write a readable copy of the suite
    task_encoding.py encode  FOLDER      replace the stored suite with the
                                         encoding of a readable copy
    task_encoding.py decode-folder FOLDER
                                         decode the encoded files of one folder
                                         in place, with the canary stored in it

To edit a task: decode, edit the copy, encode it, then refresh the manifest
with ``verify_suite.py --write``. Do not publish a decoded copy.

A task published to the Harbor registry carries this file in ``tests/``. Its
judging script runs ``decode-folder`` on that folder inside the judging
container, so the rubric and checks stay encoded everywhere else.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile

SCHEME = "cocoabench-xor-sha256-base64-v1"
SUITE = Path(__file__).resolve().parent.parent / "tasks"
CANARY_FILE = "canary.txt"
ENCODED_SUFFIX = ".enc"
# Left readable in every task: the image definition and the shared judge code.
READABLE_FOLDER = "environment"
TASK_FILE = "task.toml"


def derive_key(password: str, length: int) -> bytes:
    digest = hashlib.sha256(password.encode()).digest()
    return digest * (length // len(digest)) + digest[: length % len(digest)]


def encode_bytes(content: bytes, password: str) -> str:
    key = derive_key(password, len(content))
    return base64.b64encode(bytes(a ^ b for a, b in zip(content, key))).decode()


def decode_bytes(encoded: str, password: str) -> bytes:
    content = base64.b64decode(encoded, validate=True)
    key = derive_key(password, len(content))
    return bytes(a ^ b for a, b in zip(content, key))


def canary_for(task_name: str) -> str:
    return hashlib.sha256(task_name.encode()).hexdigest()[:16]


def task_directories(suite: Path) -> list[Path]:
    """The task folders of a suite, encoded or readable."""
    return sorted(
        path for path in suite.iterdir()
        if path.is_dir()
        and ((path / TASK_FILE).is_file() or (path / (TASK_FILE + ENCODED_SUFFIX)).is_file())
    )


def _files(task: Path) -> list[Path]:
    return sorted(
        path for path in task.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    )


def _is_readable_part(task: Path, path: Path) -> bool:
    return path.relative_to(task).parts[0] == READABLE_FOLDER


def read_task_file(task: Path, relative: str) -> bytes:
    """One file of a stored task, decoded."""
    canary = (task / CANARY_FILE).read_text(encoding="utf-8").strip()
    encoded = (task / (relative + ENCODED_SUFFIX)).read_text(encoding="utf-8").strip()
    return decode_bytes(encoded, canary)


def _link_or_copy(source: Path, destination: Path) -> None:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def decode_task(task: Path, destination: Path, *, link: bool = False) -> int:
    """Write a readable copy of one stored task. Returns the files decoded.

    With ``link``, files that are stored readable are hard-linked instead of
    copied. Only a disposable copy that is never edited may use it.
    """
    canary_path = task / CANARY_FILE
    if not canary_path.is_file():
        raise ValueError(f"{task.name}: {CANARY_FILE} is missing")
    canary = canary_path.read_text(encoding="utf-8").strip()
    if canary != canary_for(task.name):
        raise ValueError(f"{task.name}: {CANARY_FILE} does not belong to this task")
    decoded = 0
    for path in _files(task):
        relative = path.relative_to(task)
        if path == canary_path:
            continue
        if _is_readable_part(task, path):
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if link:
                _link_or_copy(path, target)
            else:
                shutil.copy2(path, target)
            continue
        if path.suffix != ENCODED_SUFFIX:
            raise ValueError(f"{task.name}: {relative.as_posix()} is stored without encoding")
        target = destination / relative.with_suffix("")
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            content = decode_bytes(path.read_text(encoding="utf-8").strip(), canary)
        except ValueError as exc:
            raise ValueError(f"{task.name}: {relative.as_posix()} cannot be decoded") from exc
        target.write_bytes(content)
        target.chmod(stat.S_IMODE(path.stat().st_mode))
        decoded += 1
    if not decoded:
        raise ValueError(f"{task.name}: the task holds no encoded files")
    return decoded


def decode_suite(
    source: Path,
    destination: Path,
    tasks: list[str] | None = None,
    *,
    link: bool = False,
) -> int:
    """Write a readable copy of the stored suite, or of the named tasks only."""
    if destination.exists():
        raise FileExistsError(f"destination already exists: {destination}")
    destination.mkdir(parents=True)
    decoded = 0
    for task in task_directories(source):
        if tasks is None or task.name in tasks:
            decoded += decode_task(task, destination / task.name, link=link)
    return decoded


def encode_task(task: Path, destination: Path) -> int:
    """Write the stored form of one readable task. Returns the files encoded."""
    canary = canary_for(task.name)
    encoded = 0
    for path in _files(task):
        relative = path.relative_to(task)
        if _is_readable_part(task, path):
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            continue
        if path.name == CANARY_FILE or path.suffix == ENCODED_SUFFIX:
            raise ValueError(f"{task.name}: {relative.as_posix()} is already in stored form")
        target = destination / relative.with_name(relative.name + ENCODED_SUFFIX)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(encode_bytes(path.read_bytes(), canary), encoding="utf-8")
        target.chmod(stat.S_IMODE(path.stat().st_mode))
        encoded += 1
    if not encoded:
        raise ValueError(f"{task.name}: the task holds nothing to encode")
    (destination / CANARY_FILE).write_text(canary, encoding="utf-8")
    return encoded


def encode_suite(source: Path, destination: Path) -> int:
    """Replace the stored suite with the encoding of a readable copy."""
    tasks = task_directories(source)
    if not tasks:
        raise ValueError(f"no tasks found in {source}")
    if destination.exists():
        known = {path.name for path in task_directories(destination)}
        other = sorted(path.name for path in destination.iterdir() if path.name not in known)
        if other:
            raise ValueError(f"{destination} holds more than tasks: {', '.join(other)}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    built = Path(tempfile.mkdtemp(prefix=".encoding-", dir=destination.parent))
    try:
        encoded = sum(encode_task(task, built / task.name) for task in tasks)
        if destination.exists():
            shutil.rmtree(destination)
        built.rename(destination)
    finally:
        if built.exists():
            shutil.rmtree(built)
    return encoded


def encode_folder(folder: Path, canary: str) -> int:
    """Replace every file of a folder with its encoding and store the canary in it."""
    encoded = 0
    for path in _files(folder):
        relative = path.relative_to(folder).as_posix()
        if path.name == CANARY_FILE or path.suffix == ENCODED_SUFFIX:
            raise ValueError(f"{relative} is already in stored form")
        target = path.with_name(path.name + ENCODED_SUFFIX)
        target.write_text(encode_bytes(path.read_bytes(), canary), encoding="utf-8")
        target.chmod(stat.S_IMODE(path.stat().st_mode))
        path.unlink()
        encoded += 1
    if not encoded:
        raise ValueError(f"{folder} holds nothing to encode")
    (folder / CANARY_FILE).write_text(canary, encoding="utf-8")
    return encoded


def decode_folder(folder: Path) -> int:
    """Decode the encoded files of a folder beside their encodings.

    The canary is the one stored in the folder. Files stored readable are left
    as they are.
    """
    canary_path = folder / CANARY_FILE
    if not canary_path.is_file():
        raise ValueError(f"{folder}: {CANARY_FILE} is missing")
    canary = canary_path.read_text(encoding="utf-8").strip()
    decoded = 0
    for path in _files(folder):
        if path.suffix != ENCODED_SUFFIX:
            continue
        try:
            content = decode_bytes(path.read_text(encoding="utf-8").strip(), canary)
        except ValueError as exc:
            raise ValueError(
                f"{path.relative_to(folder).as_posix()} cannot be decoded"
            ) from exc
        target = path.with_suffix("")
        target.write_bytes(content)
        target.chmod(stat.S_IMODE(path.stat().st_mode))
        decoded += 1
    if not decoded:
        raise ValueError(f"{folder} holds no encoded files")
    return decoded


def validate_suite(suite: Path = SUITE) -> dict[str, int | str]:
    """Check that every task is stored encoded and decodes with its canary."""
    tasks = task_directories(suite)
    if not tasks:
        raise ValueError(f"no tasks found in {suite}")
    encoded = 0
    for task in tasks:
        if (task / TASK_FILE).exists():
            raise ValueError(f"{task.name}: {TASK_FILE} is stored without encoding")
        canary_path = task / CANARY_FILE
        if not canary_path.is_file():
            raise ValueError(f"{task.name}: {CANARY_FILE} is missing")
        canary = canary_path.read_text(encoding="utf-8").strip()
        if canary != canary_for(task.name):
            raise ValueError(f"{task.name}: {CANARY_FILE} does not belong to this task")
        for path in _files(task):
            if path == canary_path or _is_readable_part(task, path):
                continue
            relative = path.relative_to(task).as_posix()
            if path.suffix != ENCODED_SUFFIX:
                raise ValueError(f"{task.name}: {relative} is stored without encoding")
            try:
                decode_bytes(path.read_text(encoding="utf-8").strip(), canary)
            except ValueError as exc:
                raise ValueError(f"{task.name}: {relative} cannot be decoded") from exc
            encoded += 1
    return {"scheme": SCHEME, "tasks": len(tasks), "encoded_files": encoded}


def main(arguments: list[str]) -> int:
    if not arguments or arguments[0] in {"-h", "--help"}:
        print(__doc__)
        return 0
    command, *rest = arguments
    if command == "validate" and not rest:
        print(json.dumps(validate_suite(SUITE), indent=2))
        return 0
    if command == "decode" and len(rest) == 1:
        files = decode_suite(SUITE, Path(rest[0]))
        print(f"decoded {files} files to {rest[0]}; do not publish this copy")
        return 0
    if command == "encode" and len(rest) == 1:
        files = encode_suite(Path(rest[0]), SUITE)
        print(json.dumps(validate_suite(SUITE), indent=2))
        print(f"encoded {files} files from {rest[0]}")
        return 0
    if command == "decode-folder" and len(rest) == 1:
        files = decode_folder(Path(rest[0]))
        print(f"decoded {files} files in {rest[0]}")
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
