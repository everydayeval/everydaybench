"""Read spreadsheet deliverables with their formula results filled in.

A workbook written by a library such as openpyxl stores each formula without a
result; a spreadsheet application calculates the result when a person opens the
file. Reading such a workbook for values alone returns blanks for exactly the
cells that person would see filled in. This module calculates the missing
results with a pinned formula engine, so the judge reads what the person sees.

Results the file does store are never recalculated.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Task images install the engine here at build time. The folder is not on the
# default Python path, so the task agent's own Python environment is unchanged.
ENGINE_ROOT = Path("/opt/everydaybench_formula_engine")
ENGINE_REQUIREMENTS = (
    "formulas==1.3.4",
    "schedula==1.6.15",
    "regex==2026.12.2",
    "numpy==2.5.5",
    "scipy==1.18.1",
    "numpy-financial==1.0.0",
    "python-dateutil==4.0.0",
    "tzdata==2026.6",
    "click==8.5.1",
    "tqdm==4.70.1",
)
DEFAULT_TIMEOUT_SECONDS = 120
ENGINE_MISSING_EXIT = 3

_ENGINE_CELL = re.compile(r"^'\[[^\]]*\](?P<sheet>.+)'!(?P<cell>[A-Z]{1,3}[0-9]+)$")
_SPREADSHEET_DAY_ZERO = dt.datetime(1899, 12, 30)
_CALCULATIONS: dict[tuple[str, int, int], tuple[dict, str | None]] = {}


@dataclass
class WorkbookReading:
    """A workbook opened for its values.

    ``calculated`` and ``uncalculated`` map ``(sheet title, cell)`` to the formula
    of each cell the file stored without a result. Calculated cells hold their
    value in ``workbook``; uncalculated cells are still blank there.
    """

    workbook: Any
    calculated: dict[tuple[str, str], str] = field(default_factory=dict)
    uncalculated: dict[tuple[str, str], str] = field(default_factory=dict)
    reason: str | None = None


def read_workbook(path: Path) -> WorkbookReading:
    """Open ``path`` for its values and fill in formula results the file lacks."""
    from openpyxl import load_workbook

    path = Path(path)
    try:
        workbook = load_workbook(path, data_only=True)
        missing = _formulas_without_results(path, workbook)
    except Exception:
        # A workbook the full reader rejects is still read for its stored values.
        return WorkbookReading(load_workbook(path, read_only=True, data_only=True))
    reading = WorkbookReading(workbook)
    if not missing:
        return reading
    results, reading.reason = _calculate(path, missing, workbook.properties.modified)
    for (title, cell), formula in missing.items():
        result = results.get(title.upper(), {}).get(cell)
        if result is not None and _store(workbook, title, cell, result):
            reading.calculated[(title, cell)] = formula
        else:
            reading.uncalculated[(title, cell)] = formula
    if reading.uncalculated and reading.reason is None:
        reading.reason = "the formula engine does not support them"
    return reading


def open_values_workbook(path: Path) -> Any:
    """Open ``path`` as an openpyxl workbook of values, formula results included."""
    return read_workbook(path).workbook


def workbook_text(path: Path) -> str:
    """Render a workbook as text: one line per row, cells separated by tabs."""
    reading = read_workbook(path)
    try:
        lines = []
        for sheet in reading.workbook.worksheets:
            lines.append(f"# Sheet: {sheet.title}")
            lines.extend(_sheet_notes(reading, sheet.title))
            for row in sheet.iter_rows():
                cells = [_cell_text(reading, sheet.title, cell) for cell in row]
                if any(cells):
                    lines.append("\t".join(cells).rstrip("\t"))
        return "\n".join(lines)
    finally:
        reading.workbook.close()


def _sheet_notes(reading: WorkbookReading, title: str) -> list[str]:
    calculated = sum(1 for sheet, _ in reading.calculated if sheet == title)
    uncalculated = sum(1 for sheet, _ in reading.uncalculated if sheet == title)
    notes = []
    if calculated:
        notes.append(
            f"# Note: {calculated} formula cell(s) on this sheet were saved without a "
            "result; the values shown for them were calculated by the judge."
        )
    if uncalculated:
        notes.append(
            f"# Note: {uncalculated} formula cell(s) on this sheet were saved without a "
            f"result and could not be calculated ({reading.reason}); they are shown as "
            "formulas."
        )
    return notes


def _cell_text(reading: WorkbookReading, title: str, cell: Any) -> str:
    key = (title, getattr(cell, "coordinate", None))
    value = cell.value
    if value is None:
        return reading.uncalculated.get(key, "")
    if isinstance(value, str) and value.startswith("#") and key in reading.calculated:
        # The engine may fail where a spreadsheet application would not, so an
        # error it produced is shown together with the formula behind it.
        return f"{value} (formula: {reading.calculated[key]})"
    return str(value)


def _formula_text(value: Any) -> str:
    text = getattr(value, "text", None)
    if isinstance(text, str) and text:
        return text if text.startswith("=") else f"={text}"
    return str(value)


def _formulas_without_results(path: Path, values: Any) -> dict[tuple[str, str], str]:
    from openpyxl import load_workbook

    missing = {}
    formulas_book = load_workbook(path, read_only=True, data_only=False)
    try:
        for sheet in formulas_book.worksheets:
            stored = values[sheet.title]
            for row in sheet.iter_rows():
                for cell in row:
                    if getattr(cell, "data_type", None) != "f":
                        continue
                    if stored[cell.coordinate].value is None:
                        missing[(sheet.title, cell.coordinate)] = _formula_text(cell.value)
    finally:
        formulas_book.close()
    return missing


def _store(workbook: Any, title: str, cell: str, result: dict) -> bool:
    """Put a calculated result in its cell, shaped like a stored one."""
    from openpyxl.styles.numbers import is_date_format, is_timedelta_format
    from openpyxl.utils.datetime import from_excel

    target = workbook[title][cell]
    if "error" in result:
        value: Any = str(result["error"])
    else:
        value = result.get("value")
    if isinstance(value, float):
        # Spreadsheet files keep 15 significant digits and write whole numbers
        # without a decimal point.
        value = float(f"{value:.15g}")
        if value.is_integer() and abs(value) < 1e15:
            value = int(value)
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and is_date_format(target.number_format)
    ):
        try:
            value = from_excel(
                value, workbook.epoch, timedelta=is_timedelta_format(target.number_format)
            )
        except (ValueError, OverflowError, TypeError):
            pass
    try:
        target.value = value
        if isinstance(value, str) and "error" not in result:
            target.data_type = "s"
    except Exception:
        return False
    return True


def _engine_root() -> Path | None:
    configured = os.environ.get("WORKBOOK_FORMULA_ENGINE")
    if configured:
        return Path(configured)
    return ENGINE_ROOT if ENGINE_ROOT.is_dir() else None


def _timeout_seconds() -> float:
    try:
        return max(1.0, float(os.environ.get("WORKBOOK_FORMULA_TIMEOUT_SECONDS", "")))
    except ValueError:
        return float(DEFAULT_TIMEOUT_SECONDS)


def _calculate(
    path: Path, missing: dict[tuple[str, str], str], saved_at: dt.datetime | None
) -> tuple[dict, str | None]:
    """Return ``({SHEET TITLE IN CAPITALS: {cell: result}}, reason for any gap)``."""
    if any("'" in title for title, _ in missing):
        return {}, "the formula engine does not support apostrophes in sheet names"
    stat = path.stat()
    cache_key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    if cache_key not in _CALCULATIONS:
        _CALCULATIONS[cache_key] = _run_engine(path, missing, saved_at)
    return _CALCULATIONS[cache_key]


def _run_engine(
    path: Path, missing: dict[tuple[str, str], str], saved_at: dt.datetime | None
) -> tuple[dict, str | None]:
    timeout = _timeout_seconds()
    root = _engine_root()
    cells: dict[str, list[str]] = {}
    for title, cell in missing:
        cells.setdefault(title, []).append(cell)
    with tempfile.TemporaryDirectory(prefix="workbook-formulas-") as scratch:
        # The engine works on a private copy in an empty folder and without the
        # judge's environment: the workbook was written by the agent under test.
        copy = Path(scratch) / "workbook.xlsx"
        result_path = Path(scratch) / "result.json"
        shutil.copyfile(path, copy)
        request = {
            "workbook": str(copy),
            "result": str(result_path),
            "engine": str(root) if root else None,
            "saved_at": saved_at.isoformat() if saved_at else None,
            "cells": cells,
        }
        environment = {
            "PATH": os.defpath,
            "HOME": scratch,
            "TMPDIR": scratch,
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        }
        for name in ("LANG", "LC_ALL", "LD_LIBRARY_PATH"):
            if os.environ.get(name):
                environment[name] = os.environ[name]
        try:
            completed = subprocess.run(
                [sys.executable, "-I", str(Path(__file__).resolve()), "calculate"],
                input=json.dumps(request),
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=scratch,
                env=environment,
            )
        except subprocess.TimeoutExpired:
            return {}, f"calculation took longer than {timeout:g} seconds"
        except OSError as exc:
            return {}, f"the formula engine could not start: {exc}"
        if completed.returncode == ENGINE_MISSING_EXIT:
            return {}, "the formula engine is not installed"
        if completed.returncode != 0:
            detail = (completed.stderr.strip().splitlines() or ["no detail"])[-1]
            return {}, f"the formula engine failed: {detail[:200]}"
        try:
            results = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}, "the formula engine returned no result"
    return (results if isinstance(results, dict) else {}), None


# --- engine process ------------------------------------------------------------
# Everything below runs in the separate interpreter started by ``_run_engine``.


def _plain_result(value: Any) -> dict | None:
    item = getattr(value, "item", None)
    if callable(item):  # NumPy scalar
        value = item()
    if type(value).__name__ == "XlError":
        # "#NAME?" is also what the engine gives for a function it does not
        # provide, so that result is withheld and the formula is shown instead.
        return None if str(value) == "#NAME?" else {"error": str(value)}
    if isinstance(value, bool):
        return {"value": value}
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return {"error": "#NUM!"}
        return {"value": value}
    if type(value) is str:
        return {"value": value}
    if isinstance(value, str):  # the engine's marker for an empty cell
        return {"value": None}
    return None


def _engine_main() -> int:
    request = json.loads(sys.stdin.read())
    if request.get("engine"):
        sys.path.insert(0, request["engine"])
    try:
        import formulas
        from formulas.excel import xlreader
    except ImportError as exc:
        print(f"formula engine unavailable: {exc}", file=sys.stderr)
        return ENGINE_MISSING_EXIT

    workbook = os.path.realpath(request["workbook"])
    load_workbook = xlreader.load_workbook

    def load_only_this_workbook(filename, *args, **kwargs):
        # A formula may name another workbook; no other file is ever opened.
        if os.path.realpath(filename) != workbook:
            name = os.path.basename(str(filename))
            raise FileNotFoundError(f"linked workbook is not read: {name}")
        return load_workbook(filename, *args, **kwargs)

    xlreader.load_workbook = load_only_this_workbook

    functions = formulas.get_functions()
    # A link cell shows its label, or the address when it has no label.
    functions["HYPERLINK"] = lambda address, label=None: address if label is None else label
    if request.get("saved_at"):
        # TODAY() and NOW() are taken as of the moment the workbook was saved, so
        # judging the same file on a later day gives the same values.
        saved_at = dt.datetime.fromisoformat(request["saved_at"]).replace(tzinfo=None)
        elapsed = saved_at - _SPREADSHEET_DAY_ZERO
        functions["TODAY"] = lambda: elapsed.days
        functions["NOW"] = lambda: elapsed.days + elapsed.seconds / 86400

    solution = formulas.ExcelModel().loads(workbook).finish().calculate()
    wanted = {title.upper(): set(cells) for title, cells in request["cells"].items()}
    results: dict[str, dict[str, dict]] = {}
    for key, cell_range in solution.items():
        match = _ENGINE_CELL.match(str(key))
        if not match:
            continue
        title = match["sheet"].replace("''", "'")
        if match["cell"] not in wanted.get(title, ()):
            continue
        try:
            result = _plain_result(cell_range.value[0][0])
        except Exception:
            continue
        if result is not None:
            results.setdefault(title, {})[match["cell"]] = result
    Path(request["result"]).write_text(json.dumps(results), encoding="utf-8")
    return 0


# --- command line --------------------------------------------------------------


def install_engine(root: Path = ENGINE_ROOT) -> Path:
    """Install the pinned formula engine into ``root`` and check that it works."""
    subprocess.run(
        [
            sys.executable, "-m", "pip", "install", "--no-cache-dir", "--no-deps",
            "--target", str(root), *ENGINE_REQUIREMENTS,
        ],
        check=True,
    )
    from openpyxl import Workbook

    with tempfile.TemporaryDirectory() as scratch:
        sample = Path(scratch) / "sample.xlsx"
        book = Workbook()
        book.active["A1"] = 2
        book.active["B1"] = "=A1*21"
        book.save(sample)
        previous = os.environ.get("WORKBOOK_FORMULA_ENGINE")
        os.environ["WORKBOOK_FORMULA_ENGINE"] = str(root)
        try:
            reading = read_workbook(sample)
        finally:
            if previous is None:
                os.environ.pop("WORKBOOK_FORMULA_ENGINE", None)
            else:
                os.environ["WORKBOOK_FORMULA_ENGINE"] = previous
        if reading.workbook.active["B1"].value != 42:
            raise RuntimeError(f"the formula engine in {root} did not calculate: {reading.reason}")
    return root


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    install = commands.add_parser("install", help="install the pinned formula engine")
    install.add_argument("--root", type=Path, default=ENGINE_ROOT)
    show = commands.add_parser("show", help="print a workbook the way the scorer reads it")
    show.add_argument("workbook", type=Path)
    commands.add_parser("calculate", help="engine process; reads its request on standard input")
    arguments = parser.parse_args(argv)
    if arguments.command == "calculate":
        return _engine_main()
    if arguments.command == "install":
        print(f"formula engine installed in {install_engine(arguments.root)}")
        return 0
    print(workbook_text(arguments.workbook))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
