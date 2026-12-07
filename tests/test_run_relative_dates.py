"""Regression coverage for the suite's judge-time calendar policy."""

from __future__ import annotations

from datetime import date
from pathlib import Path
import runpy
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "task_tools"
sys.path.insert(0, str(TOOLS))

from task_encoding import decode_suite  # noqa: E402


AFFECTED = (
    "task-edu02-grad-program-comparison",
    "task-edu05-stanford-course-plan",
    "task-edu06-cs-phd-program-finder",
    "task-edu08-professor-research-chain",
    "task-edu09-scholarship-finder",
    "task-health05-go-to-the-uscis",
    "task-leisure06-you-are-helping-plan-an",
    "task-research02-go-to-the-uspto",
    "task-research08-ml-conference-calendar",
    "task-shop08-compile-table-car-models-automated-parking",
    "task-travel05-search-online-to-find-information",
)


class RunRelativeDateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scratch = tempfile.TemporaryDirectory(prefix="everydaybench-run-relative-")
        cls.suite = Path(cls.scratch.name) / "suite"
        decode_suite(ROOT / "tasks", cls.suite, link=True)

    @classmethod
    def tearDownClass(cls):
        cls.scratch.cleanup()

    def test_no_authored_runtime_tokens_remain(self):
        markers = (b"{{CURRENT_YEAR", b"{{REFERENCE_DATE")
        offenders = []
        for path in self.suite.rglob("*"):
            if path.is_file() and any(marker in path.read_bytes() for marker in markers):
                offenders.append(str(path.relative_to(self.suite)))
        self.assertEqual(offenders, [])

    def test_all_affected_judges_roll_over_on_new_year(self):
        before = date(2030, 12, 31)
        after = date(2031, 1, 1)
        for task in AFFECTED:
            direct = self.suite / task / "tests" / "direct_eval.py"
            namespace = runpy.run_path(str(direct))
            context = namespace.get("runtime_context")
            self.assertTrue(callable(context), task)
            with self.subTest(task=task):
                self.assertEqual(context(before), {"reference_date": before, "current_year": 2030})
                self.assertEqual(context(after), {"reference_date": after, "current_year": 2031})

    def test_derived_windows_cross_the_year_boundary(self):
        patent = runpy.run_path(
            str(self.suite / "task-research02-go-to-the-uspto" / "tests" / "direct_eval.py")
        )
        self.assertEqual(
            patent["date_window"](date(2030, 12, 31)),
            (date(2026, 1, 1), date(2030, 12, 31)),
        )
        self.assertEqual(
            patent["date_window"](date(2031, 1, 1)),
            (date(2027, 1, 1), date(2031, 1, 1)),
        )

        courses = runpy.run_path(
            str(self.suite / "task-edu05-stanford-course-plan" / "tests" / "direct_eval.py")
        )
        self.assertTrue(courses["course_table"](date(2030, 12, 31))["CS111"][3].startswith("2031-"))
        self.assertTrue(courses["course_table"](date(2031, 1, 1))["CS111"][3].startswith("2032-"))


if __name__ == "__main__":
    unittest.main()
