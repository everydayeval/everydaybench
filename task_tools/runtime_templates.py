#!/usr/bin/env python3
"""Build the disposable, Harbor-ready copy of the authored suite.

The authored suite is stored encoded (see ``task_encoding.py``). It holds each
task's two step instructions and may contain run-relative date tokens.
Materializing it decodes the task files, resolves those tokens and places a
verbatim copy of both step instructions under ``tests/``, the only directory
Harbor shows the verifier, so the judge can read what the agent was asked. It
also places there the check that the judge code in the container is unchanged,
makes every task judge in a container of its own, and gives each task its name
on the Harbor registry.
Nothing is ever written back into the authored tree.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import tomllib
from typing import Any

import judge_code_check
import task_encoding
from task_encoding import task_directories


YEAR_TOKEN = re.compile(r"\{\{CURRENT_YEAR(?P<offset>[+-]\d+)?\}\}")
REFERENCE_DATE_TOKEN = "{{REFERENCE_DATE}}"
RUNTIME_MARKER = re.compile(r"\{\{(?:CURRENT_YEAR[^}]*|REFERENCE_DATE[^}]*)\}\}")
# A schema bound that depends on the run's year is authored under these keys and
# becomes the standard keyword with a number in the runtime copy.
JSON_RUNTIME_KEYS = {
    "x-runtime-minimum": "minimum",
    "x-runtime-maximum": "maximum",
}
# The same bound inside a schema that an instruction quotes as text.
TEXT_RUNTIME_KEY = re.compile(
    r'"(?P<key>' + "|".join(re.escape(key) for key in JSON_RUNTIME_KEYS) + r')"'
    r'(?P<gap>\s*:\s*)"(?P<token>\{\{CURRENT_YEAR(?:[+-]\d+)?\}\})"'
)
# The deliver instruction quotes the judge's outcome schema between these marks.
# A schema value that is exactly a year token is a number in the judge's JSON
# file, so it must be a number in the quoted copy too, not a year in quotes.
QUOTED_SCHEMA = re.compile(
    r"(?P<start><!-- OUTCOME_SCHEMA_START -->)(?P<body>.*?)(?P<end><!-- OUTCOME_SCHEMA_END -->)",
    re.DOTALL,
)
QUOTED_YEAR_VALUE = re.compile(r'"(?P<token>\{\{CURRENT_YEAR(?:[+-]\d+)?\}\})"(?!\s*:)')
STEP_INSTRUCTION_GLOB = "steps/*/instruction.md"
JUDGE_STEP_COPIES = Path("tests") / "steps"
# Written into each task's tests/ for a run: the check that the judge code in the
# container is unchanged, and the digest of the code the task image is built from.
JUDGE_CODE_CHECK = Path(judge_code_check.__file__).resolve()
JUDGE_CODE_FILES = (
    Path("tests") / JUDGE_CODE_CHECK.name,
    Path("tests") / judge_code_check.EXPECTED_DIGEST_FILE,
)
# Judging never runs in the agent's container. Harbor reads where to judge from
# each task's task.toml and has no run option for it, so the stored task files
# leave it out and every runtime copy gets this one setting.
JUDGING_CONTAINER_KEYS = ("environment_mode", "environment")
JUDGING_CONTAINER_SETTING = 'environment_mode = "separate"'
VERIFIER_TABLE = re.compile(r"^\[verifier\][ \t]*$", re.MULTILINE)
# The benchmark's entry on the Harbor registry. A task's registry name is the
# dataset's organisation followed by the task's folder name, so the stored task
# files leave it out and every runtime copy gets it. A local run and the
# published dataset then use the same task files.
DATASET_FILES = Path(__file__).resolve().parent / "registry_entry"
DATASET_MANIFEST = DATASET_FILES / "dataset.toml"
REGISTRY_NAME_PART = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
FIRST_TABLE = re.compile(r"^\[", re.MULTILINE)


@dataclass(frozen=True)
class MaterializationReport:
    reference_date: str
    source: str
    destination: str
    files_resolved: int
    replacements: int
    step_instructions_for_judge: int
    values: dict[str, int | str]

    def as_dict(self) -> dict[str, object]:
        return {
            "reference_date": self.reference_date,
            "source": self.source,
            "destination": self.destination,
            "files_resolved": self.files_resolved,
            "replacements": self.replacements,
            "step_instructions_for_judge": self.step_instructions_for_judge,
            "values": self.values,
        }


def parse_reference_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"reference date must be ISO YYYY-MM-DD, got {value!r}") from exc


def _token_value(match: re.Match[str], reference_date: date) -> int:
    return reference_date.year + int(match.group("offset") or 0)


def resolve_text(text: str, reference_date: date) -> tuple[str, int, dict[str, int | str]]:
    values: dict[str, int | str] = {}

    def replace(match: re.Match[str]) -> str:
        value = _token_value(match, reference_date)
        values[match.group(0)] = value
        return str(value)

    resolved, year_count = YEAR_TOKEN.subn(replace, text)
    date_count = resolved.count(REFERENCE_DATE_TOKEN)
    if date_count:
        resolved = resolved.replace(REFERENCE_DATE_TOKEN, reference_date.isoformat())
        values[REFERENCE_DATE_TOKEN] = reference_date.isoformat()
    if "{{CURRENT_YEAR" in resolved or "{{REFERENCE_DATE" in resolved:
        unsupported = sorted(set(RUNTIME_MARKER.findall(resolved)))
        detail = ", ".join(unsupported) if unsupported else "unclosed runtime token"
        raise ValueError("unsupported runtime token(s): " + detail)
    count = year_count + date_count
    return resolved, count, values


def resolve_document(text: str, reference_date: date) -> tuple[str, int, dict[str, int | str]]:
    """Resolve a text file, such as an instruction that quotes its output schema."""
    values: dict[str, int | str] = {}

    def replace(match: re.Match[str]) -> str:
        token = match.group("token")
        number = _token_value(YEAR_TOKEN.fullmatch(token), reference_date)
        values[token] = number
        return f'"{JSON_RUNTIME_KEYS[match.group("key")]}"{match.group("gap")}{number}'

    text, bound_count = TEXT_RUNTIME_KEY.subn(replace, text)
    leftover = sorted(key for key in JSON_RUNTIME_KEYS if f'"{key}"' in text)
    if leftover:
        raise ValueError(
            "runtime schema key(s) without a year token: " + ", ".join(leftover)
        )

    year_values = 0

    def replace_year_value(match: re.Match[str]) -> str:
        nonlocal year_values
        token = match.group("token")
        number = _token_value(YEAR_TOKEN.fullmatch(token), reference_date)
        values[token] = number
        year_values += 1
        return str(number)

    def replace_quoted_schema(match: re.Match[str]) -> str:
        body = QUOTED_YEAR_VALUE.sub(replace_year_value, match.group("body"))
        return match.group("start") + body + match.group("end")

    text = QUOTED_SCHEMA.sub(replace_quoted_schema, text)
    resolved, count, text_values = resolve_text(text, reference_date)
    values.update(text_values)
    return resolved, bound_count + year_values + count, values


def _resolve_json(value: Any, reference_date: date) -> tuple[Any, int, dict[str, int | str]]:
    if isinstance(value, str):
        exact = YEAR_TOKEN.fullmatch(value)
        if exact:
            number = _token_value(exact, reference_date)
            return number, 1, {value: number}
        return resolve_text(value, reference_date)
    if isinstance(value, list):
        output = []
        count = 0
        values: dict[str, int | str] = {}
        for item in value:
            resolved, item_count, item_values = _resolve_json(item, reference_date)
            output.append(resolved)
            count += item_count
            values.update(item_values)
        return output, count, values
    if isinstance(value, dict):
        output = {}
        overrides: list[tuple[str, Any]] = []
        count = 0
        values: dict[str, int | str] = {}
        for key, item in value.items():
            if key in JSON_RUNTIME_KEYS:
                resolved_item, item_count, item_values = _resolve_json(item, reference_date)
                if not isinstance(resolved_item, int) or isinstance(resolved_item, bool):
                    raise ValueError(f"{key} must resolve to an integer, got {resolved_item!r}")
                overrides.append((JSON_RUNTIME_KEYS[key], resolved_item))
                count += item_count
                values.update(item_values)
                continue
            resolved_key, key_count, key_values = resolve_text(key, reference_date)
            resolved_item, item_count, item_values = _resolve_json(item, reference_date)
            output[resolved_key] = resolved_item
            count += key_count + item_count
            values.update(key_values)
            values.update(item_values)
        for key, item in overrides:
            output[key] = item
        return output, count, values
    return value, 0, {}


def copy_step_instructions_for_judge(suite: Path) -> int:
    """Copy each task's step instructions to where the verifier can read them."""
    count = 0
    for task in task_directories(suite):
        for source in sorted(task.glob(STEP_INSTRUCTION_GLOB)):
            destination = task / JUDGE_STEP_COPIES / source.parent.name / source.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            # Materialized files may be hard links to the authored tree; replace
            # the directory entry instead of writing through it.
            destination.unlink(missing_ok=True)
            shutil.copyfile(source, destination)
            count += 1
    return count


def write_judge_code_check(suite: Path) -> int:
    """Give each task the judge-code check and the digest it must find."""
    count = 0
    for task in task_directories(suite):
        package = task / "environment" / judge_code_check.PACKAGE
        if not package.is_dir():
            raise RuntimeError(f"{task.name}: the task has no judge code at {package}")
        check, expected = (task / relative for relative in JUDGE_CODE_FILES)
        for path in (check, expected):
            path.unlink(missing_ok=True)
        shutil.copyfile(JUDGE_CODE_CHECK, check)
        expected.write_text(judge_code_check.tree_digest(package)[0] + "\n", encoding="utf-8")
        count += 1
    return count


def judging_container_settings(config: dict[str, Any]) -> list[str]:
    """Where a task.toml says for itself in which container it is judged."""
    verifiers = [("the task", config.get("verifier") or {})]
    verifiers += [
        (f"the {step.get('name')} step", step.get("verifier") or {})
        for step in config.get("steps") or []
    ]
    return [
        f"{owner} sets {key}"
        for owner, verifier in verifiers
        for key in JUDGING_CONTAINER_KEYS
        if key in verifier
    ]


def set_judging_container(suite: Path) -> int:
    """Make every task of a runtime copy judge in a container of its own."""
    count = 0
    for task in task_directories(suite):
        path = task / "task.toml"
        text = path.read_text(encoding="utf-8")
        own = judging_container_settings(tomllib.loads(text))
        if own:
            raise RuntimeError(
                f"{task.name}: a task does not choose where it is judged, but "
                + "; ".join(own)
            )
        if len(VERIFIER_TABLE.findall(text)) != 1:
            raise RuntimeError(f"{task.name}: task.toml needs exactly one [verifier] table")
        resolved = VERIFIER_TABLE.sub(
            lambda match: f"{match.group(0)}\n{JUDGING_CONTAINER_SETTING}", text
        )
        expected = tomllib.loads(JUDGING_CONTAINER_SETTING)
        verifier = tomllib.loads(resolved)["verifier"]
        if {key: verifier.get(key) for key in expected} != expected:
            raise RuntimeError(f"{task.name}: could not set where the task is judged")
        _atomic_write(path, resolved)
        count += 1
    return count


def is_registry_name_part(value: str) -> bool:
    """Whether Harbor accepts the text as an organisation or a package name."""
    return bool(REGISTRY_NAME_PART.match(value)) and ".." not in value


def dataset_info(manifest: Path = DATASET_MANIFEST) -> dict[str, Any]:
    """The [dataset] section of the benchmark's Harbor registry entry."""
    info = tomllib.loads(manifest.read_text(encoding="utf-8")).get("dataset") or {}
    organisation, _, name = str(info.get("name", "")).partition("/")
    if not (is_registry_name_part(organisation) and is_registry_name_part(name)):
        raise ValueError(f"{manifest}: the dataset name must be organisation/name")
    return info


def registry_organisation() -> str:
    return dataset_info()["name"].split("/")[0]


def set_registry_name(suite: Path, organisation: str) -> int:
    """Give every task of a runtime copy its name on the Harbor registry."""
    count = 0
    for task in task_directories(suite):
        path = task / "task.toml"
        text = path.read_text(encoding="utf-8")
        config = tomllib.loads(text)
        if "task" in config:
            raise RuntimeError(
                f"{task.name}: a task does not choose its registry name, but "
                "task.toml has a [task] section"
            )
        if not is_registry_name_part(task.name):
            raise RuntimeError(f"{task.name}: the folder name cannot be a registry name")
        package = {"name": f"{organisation}/{task.name}"}
        # The one-line summary of the request, shown in the registry's task list.
        spec = task / "tests" / "task_spec.json"
        if spec.is_file():
            summary = json.loads(spec.read_text(encoding="utf-8")).get("instruction")
            if isinstance(summary, str) and summary.strip():
                package["description"] = " ".join(summary.split())
        section = "[task]\n" + "".join(
            f"{key} = {json.dumps(value, ensure_ascii=False)}\n"
            for key, value in package.items()
        )
        first_table = FIRST_TABLE.search(text)
        position = first_table.start() if first_table else len(text)
        resolved = text[:position] + section + text[position:]
        named = tomllib.loads(resolved)
        if named.pop("task", None) != package or named != config:
            raise RuntimeError(f"{task.name}: could not set the task's registry name")
        _atomic_write(path, resolved)
        count += 1
    return count


def _atomic_write(path: Path, content: str) -> None:
    mode = path.stat().st_mode
    handle = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    )
    temporary = Path(handle.name)
    try:
        with handle:
            handle.write(content)
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _template_files(root: Path) -> list[Path]:
    files = []
    for path in root.rglob("*"):
        if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        try:
            content = path.read_bytes()
            if b"{{CURRENT_YEAR" in content or b"{{REFERENCE_DATE" in content:
                files.append(path)
        except OSError as exc:
            raise RuntimeError(f"cannot inspect runtime template {path}") from exc
    return sorted(files)


def validate_template_tree(root: Path) -> dict[str, int]:
    """Fail on malformed tokens while leaving supported authoring tokens unresolved."""
    counts: dict[str, int] = {}
    for path in _template_files(root):
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"runtime token appears in non-UTF-8 file: {path}") from exc
        markers = RUNTIME_MARKER.findall(text)
        unresolved = YEAR_TOKEN.sub("", text).replace(REFERENCE_DATE_TOKEN, "")
        malformed = sorted({
            marker for marker in markers
            if YEAR_TOKEN.fullmatch(marker) is None and marker != REFERENCE_DATE_TOKEN
        })
        if malformed or "{{CURRENT_YEAR" in unresolved or "{{REFERENCE_DATE" in unresolved:
            detail = malformed or ["unclosed runtime token"]
            raise ValueError(f"unsupported runtime token in {path}: {detail}")
        counts[path.relative_to(root).as_posix()] = len(markers)
    return counts


def materialize_suite(
    source: Path,
    destination: Path,
    reference_date: date,
    tasks: list[str] | None = None,
    *,
    link: bool = True,
) -> MaterializationReport:
    """Build the runtime copy of the suite, or of the named tasks only.

    A copy that outlives the run, such as the folder published to the Harbor
    registry, is built with ``link=False`` so that it shares no file with the
    stored suite.
    """
    source = source.resolve()
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(f"materialized destination already exists: {destination}")
    # The suite is stored encoded. Its readable files are linked, not copied;
    # everything below replaces a file instead of writing through a link.
    task_encoding.decode_suite(source, destination, tasks, link=link)
    validate_template_tree(destination)

    files_resolved = 0
    replacements = 0
    values: dict[str, int | str] = {}
    for path in _template_files(destination):
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".json":
            data = json.loads(text)
            resolved_data, count, file_values = _resolve_json(data, reference_date)
            resolved = json.dumps(resolved_data, indent=2, ensure_ascii=False) + "\n"
        else:
            resolved, count, file_values = resolve_document(text, reference_date)
        if count:
            _atomic_write(path, resolved)
            files_resolved += 1
            replacements += count
            values.update(file_values)

    step_instructions_for_judge = copy_step_instructions_for_judge(destination)
    write_judge_code_check(destination)
    set_judging_container(destination)
    set_registry_name(destination, registry_organisation())

    leftovers = _template_files(destination)
    if leftovers:
        raise RuntimeError(
            "runtime materialization left unresolved tokens in: "
            + ", ".join(str(path.relative_to(destination)) for path in leftovers)
        )
    return MaterializationReport(
        reference_date=reference_date.isoformat(),
        source=str(source),
        destination=str(destination),
        files_resolved=files_resolved,
        replacements=replacements,
        step_instructions_for_judge=step_instructions_for_judge,
        values=dict(sorted(values.items())),
    )
