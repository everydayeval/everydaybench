import datetime
import importlib.util
import os
import re
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from openpyxl import Workbook


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from everydaybench_harness import workbook_values  # noqa: E402
from everydaybench_harness.success_eval import _scorer_artifact_evidence  # noqa: E402


def engine_available() -> bool:
    root = workbook_values._engine_root()
    if root is not None:
        return (root / "formulas").is_dir()
    return importlib.util.find_spec("formulas") is not None


needs_engine = unittest.skipUnless(
    engine_available(), "the formula engine is not installed"
)


class WorkbookCase(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.folder = Path(scratch.name)
        workbook_values._CALCULATIONS.clear()

    def save(self, build, name="tracker.xlsx") -> Path:
        book = Workbook()
        build(book)
        path = self.folder / name
        book.save(path)
        return path


def tracker(book):
    jobs = book.active
    jobs.title = "Jobs"
    jobs.append(["Company", "Salary", "Bonus", "Total", "Deadline", "Reminder"])
    jobs.append(["Acme", 120000, 0.1, "=B2*(1+C2)", datetime.date(2026, 12, 20), "=E2-7"])
    jobs.append(["Globex", 95000, 0.05, "=B3*(1+C3)", datetime.date(2026, 12, 10), "=E3-7"])
    jobs["F2"].number_format = "yyyy-mm-dd"
    jobs["F3"].number_format = "yyyy-mm-dd"
    jobs["A5"] = "All"
    jobs["B5"] = "=SUM(B2:B3)"
    jobs["D5"] = "=SUM(D2:D3)"
    summary = book.create_sheet("Top Pick")
    summary["A1"] = "=INDEX(Jobs!A2:A3,MATCH(MAX(Jobs!D2:D3),Jobs!D2:D3,0))"
    summary["B1"] = "=Jobs!D5/2"


@needs_engine
class CalculatedResultTests(WorkbookCase):
    def test_formula_results_are_shown_to_the_scorer(self):
        path = self.save(tracker)

        text = workbook_values.workbook_text(path)

        self.assertIn("Acme\t120000\t0.1\t132000\t2026-12-20 00:00:00\t2026-12-13 00:00:00", text)
        self.assertIn("All\t215000\t\t231750", text)
        self.assertIn("# Sheet: Top Pick\n# Note: 2 formula cell(s)", text)
        self.assertIn("Acme\t115875", text)
        self.assertNotIn("=SUM", text)
        self.assertIn("calculated by the judge", text)

    def test_direct_tests_read_the_same_values(self):
        path = self.save(tracker)

        book = workbook_values.open_values_workbook(path)
        rows = list(book["Jobs"].iter_rows(values_only=True))

        self.assertEqual(rows[1][3], 132000)
        self.assertIsInstance(rows[1][3], int)
        self.assertEqual(rows[1][5], datetime.datetime(2026, 12, 13))
        self.assertEqual(book["Top Pick"]["A1"].value, "Acme")

    def test_results_stored_in_the_file_are_kept(self):
        path = self.save(tracker)
        edited = self.folder / "stored.xlsx"
        with zipfile.ZipFile(path) as source, zipfile.ZipFile(edited, "w") as target:
            for item in source.infolist():
                data = source.read(item.filename)
                if item.filename == "xl/worksheets/sheet1.xml":
                    sheet, count = re.subn(
                        r'(<c r="B5"[^>]*><f>SUM\(B2:B3\)</f>)<v\s*/>',
                        r"\1<v>999</v>",
                        data.decode("utf-8"),
                    )
                    self.assertEqual(count, 1)
                    data = sheet.encode("utf-8")
                target.writestr(item, data)

        reading = workbook_values.read_workbook(edited)

        self.assertEqual(reading.workbook["Jobs"]["B5"].value, 999)
        self.assertNotIn(("Jobs", "B5"), reading.calculated)
        self.assertEqual(reading.workbook["Jobs"]["D5"].value, 231750)

    def test_today_is_the_day_the_workbook_was_saved(self):
        def build(book):
            book.active["A1"] = "=TODAY()"
            book.active["A1"].number_format = "yyyy-mm-dd"
            book.active["A2"] = "=TODAY()+30"

        path = self.save(build)
        saved = datetime.datetime(2026, 3, 9, 15, 30)
        missing = {("Sheet", "A1"): "=TODAY()", ("Sheet", "A2"): "=TODAY()+30"}
        results, reason = workbook_values._calculate(path, missing, saved)

        self.assertIsNone(reason)
        self.assertEqual(results["SHEET"]["A1"], {"value": 46090})
        self.assertEqual(results["SHEET"]["A2"]["value"], 46120)

    def test_an_error_result_is_shown_with_its_formula(self):
        def build(book):
            book.active["A1"] = 0
            book.active["B1"] = "=10/A1"

        text = workbook_values.workbook_text(self.save(build))

        self.assertIn("0\t#DIV/0! (formula: =10/A1)", text)

    def test_a_link_cell_shows_its_label_or_its_address(self):
        def build(book):
            book.active["A1"] = "https://example.com/jobs/1"
            book.active["B1"] = '=HYPERLINK(A1,"Apply")'
            book.active["C1"] = '=HYPERLINK("https://example.com/jobs/2")'

        text = workbook_values.workbook_text(self.save(build))

        self.assertIn("https://example.com/jobs/1\tApply\thttps://example.com/jobs/2", text)

    def test_a_function_the_engine_lacks_leaves_the_formula_visible(self):
        def build(book):
            book.active["A1"] = 3
            book.active["B1"] = "=SUBTOTAL(9,A1:A1)"
            book.active["C1"] = "=B1*2"
            book.active["D1"] = "=A1*2"

        reading = workbook_values.read_workbook(self.save(build))
        text = workbook_values.workbook_text(self.folder / "tracker.xlsx")

        self.assertIsNone(reading.workbook.active["B1"].value)
        self.assertEqual(reading.workbook.active["D1"].value, 6)
        self.assertIn("3\t=SUBTOTAL(9,A1:A1)\t=B1*2\t6", text)
        self.assertIn("could not be calculated (the formula engine does not support them)", text)

    def test_other_workbooks_are_never_opened(self):
        def other(book):
            book.active["A1"] = 4242

        def build(book):
            book.active["A1"] = "='[other.xlsx]Sheet'!A1"
            book.active["A2"] = "=1+1"

        self.save(other, name="other.xlsx")
        reading = workbook_values.read_workbook(self.save(build))

        self.assertNotEqual(reading.workbook.active["A1"].value, 4242)
        self.assertEqual(reading.workbook.active["A2"].value, 2)

    def test_the_engine_does_not_see_the_judge_environment(self):
        path = self.save(tracker)
        seen = {}
        real_run = subprocess.run

        def recording_run(command, **options):
            seen.update(options["env"])
            return real_run(command, **options)

        with patch.dict(os.environ, {"OPENAI_API_KEY": "judge-secret"}), patch.object(
            workbook_values.subprocess, "run", recording_run
        ):
            workbook_values.read_workbook(path)

        self.assertNotIn("OPENAI_API_KEY", seen)
        self.assertNotIn("judge-secret", " ".join(seen.values()))

    def test_scorer_evidence_carries_calculated_values(self):
        output = self.folder / "output"
        output.mkdir()
        outcome = output / "summary.json"
        outcome.write_text("{}", encoding="utf-8")
        book = Workbook()
        tracker(book)
        book.save(output / "tracker.xlsx")

        evidence = _scorer_artifact_evidence(output, outcome)

        record = next(row for row in evidence if row["path"].endswith("tracker.xlsx"))
        self.assertIn("All\t215000\t\t231750", record["text_excerpt"])


class WithoutCalculationTests(WorkbookCase):
    def completed(self, returncode, stderr=""):
        return subprocess.CompletedProcess([], returncode, stdout="", stderr=stderr)

    def test_no_engine_process_for_a_workbook_without_formulas(self):
        def build(book):
            book.active.append(["Name", "Score"])
            book.active.append(["Acme", 3])

        path = self.save(build)
        with patch.object(workbook_values.subprocess, "run", side_effect=AssertionError):
            text = workbook_values.workbook_text(path)

        self.assertEqual(text, "# Sheet: Sheet\nName\tScore\nAcme\t3")

    def test_formulas_are_shown_when_the_engine_is_missing(self):
        path = self.save(tracker)
        missing = self.completed(workbook_values.ENGINE_MISSING_EXIT)
        with patch.object(workbook_values.subprocess, "run", return_value=missing):
            text = workbook_values.workbook_text(path)
            book = workbook_values.open_values_workbook(path)

        self.assertIn("All\t=SUM(B2:B3)\t\t=SUM(D2:D3)", text)
        self.assertIn("could not be calculated (the formula engine is not installed)", text)
        self.assertIsNone(book["Jobs"]["B5"].value)

    def test_formulas_are_shown_when_calculation_runs_out_of_time(self):
        path = self.save(tracker)
        slow = subprocess.TimeoutExpired(cmd="engine", timeout=5)
        with patch.dict(os.environ, {"WORKBOOK_FORMULA_TIMEOUT_SECONDS": "5"}), patch.object(
            workbook_values.subprocess, "run", side_effect=slow
        ):
            text = workbook_values.workbook_text(path)

        self.assertIn("Acme\t120000\t0.1\t=B2*(1+C2)", text)
        self.assertIn("calculation took longer than 5 seconds", text)

    def test_formulas_are_shown_when_the_engine_fails(self):
        path = self.save(tracker)
        failed = self.completed(1, stderr="Traceback\nValueError: unreadable")
        with patch.object(workbook_values.subprocess, "run", return_value=failed):
            text = workbook_values.workbook_text(path)

        self.assertIn("the formula engine failed: ValueError: unreadable", text)

    def test_sheet_names_with_apostrophes_are_not_calculated(self):
        def build(book):
            book.active.title = "Q1's plan"
            book.active["A1"] = "=1+1"

        path = self.save(build)
        with patch.object(workbook_values.subprocess, "run", side_effect=AssertionError):
            text = workbook_values.workbook_text(path)

        self.assertIn("=1+1", text)
        self.assertIn("apostrophes in sheet names", text)

    def test_one_calculation_serves_the_scorer_and_the_direct_tests(self):
        path = self.save(tracker)
        missing = self.completed(workbook_values.ENGINE_MISSING_EXIT)
        with patch.object(workbook_values.subprocess, "run", return_value=missing) as run:
            workbook_values.workbook_text(path)
            workbook_values.open_values_workbook(path)

        self.assertEqual(run.call_count, 1)

    def test_a_file_that_is_not_a_workbook_is_reported_as_before(self):
        path = self.folder / "broken.xlsx"
        path.write_text("not a workbook", encoding="utf-8")

        with self.assertRaises(Exception):
            workbook_values.read_workbook(path)


if __name__ == "__main__":
    unittest.main()
