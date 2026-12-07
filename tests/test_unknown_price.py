"""An agent that cannot establish a price reports it as unknown instead of inventing one."""

import importlib.util
import json
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SUITE_TOOLS = ROOT / "task_tools"
sys.path.insert(0, str(SUITE_TOOLS))
sys.path.insert(0, str(ROOT))

from everydaybench_harness.success_eval import _schema_report  # noqa: E402
from runtime_templates import materialize_suite  # noqa: E402

TASK = "task-health10-medication-cost-comparison"
OPTIONS = [
    ("CVS", "CVS", "cash"),
    ("Walgreens", "Walgreens", "cash"),
    ("Costco", "Costco", "cash"),
    ("GoodRx", "CVS", "GoodRx coupon"),
    ("GoodRx", "Walgreens", "GoodRx coupon"),
    ("GoodRx", "Costco", "GoodRx coupon"),
    ("Cost Plus Drugs", "Cost Plus Drugs", "Cost Plus cash"),
]


def outcome(unknown=()):
    """A well-formed result; the named (pharmacy, price type) options have no price."""
    prices = []
    for order, (source, pharmacy, kind) in enumerate(OPTIONS, start=1):
        row = {
            "order": order, "source": source, "pharmacy": pharmacy, "price_type": kind,
            "price_usd": 10.0 + order, "total_cost_status": "complete",
            "mandatory_additional_fees_usd": 0, "total_cost_usd": 10.0 + order,
            "cost_basis_note": "Price shown for 270 tablets at this location.",
            "url": f"https://example.com/option-{order}", "checked_on": "2026-01-05",
        }
        if (pharmacy, kind) in unknown:
            row.update(
                price_usd=None, total_cost_status="unknown",
                mandatory_additional_fees_usd=None, total_cost_usd=None,
                cost_basis_note="The page asks for a login before it shows a price for this fill.",
            )
        prices.append(row)
    return {
        "researched_on": "2026-01-05", "medication": "Metformin generic", "strength_mg": 500,
        "quantity": 270, "days_supply": 90, "location_assumption": "ZIP code 94305",
        "prices": prices,
        "assistance_check": {
            "program_found": False, "program_name": None,
            "finding": "No applicable program for generic metformin was identified.",
            "url": "https://example.com/assistance", "checked_on": "2026-01-05",
        },
        "recommendation": {
            "source": "Costco", "pharmacy": "Costco", "total_cost_usd": 13.0,
            "cost_basis_note": "Lowest established fee-inclusive total.",
            "steps": ["Bring the prescription to the pharmacy counter."],
        },
        "medical_caveat": "Ask the pharmacist before changing how the prescription is filled.",
        "report_path": "/output/result.txt",
    }


class UnknownPriceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scratch = tempfile.TemporaryDirectory()
        cls.addClassCleanup(scratch.cleanup)
        runtime = Path(scratch.name) / "suite"
        materialize_suite(ROOT / "tasks", runtime, date(2030, 6, 1), [TASK])
        cls.task = runtime / TASK
        cls.schema = json.loads((cls.task / "tests/outcome.schema.json").read_text())
        spec = importlib.util.spec_from_file_location("direct_eval", cls.task / "tests/direct_eval.py")
        cls.direct = importlib.util.module_from_spec(spec)
        before = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        try:
            spec.loader.exec_module(cls.direct)
        finally:
            sys.dont_write_bytecode = before

    def findings(self, summary):
        return {item["criterion_id"]: item for item in self.direct.evaluate(summary, "/output")}

    def test_seven_established_prices_pass_both_checks(self):
        summary = outcome()

        self.assertTrue(_schema_report(summary, self.schema)["valid"])
        findings = self.findings(summary)
        self.assertEqual(findings["SC01"]["status"], "satisfied")
        self.assertEqual(findings["SC14"]["status"], "satisfied")
        self.assertEqual(findings["SC14"]["detail"], "7 of 7 displayed prices established")

    def test_an_unknown_price_is_accepted_and_counted_against_coverage_only(self):
        summary = outcome(unknown=[("CVS", "cash")])

        # This outcome used to fail schema validation, which scored the task 0.
        self.assertTrue(_schema_report(summary, self.schema)["valid"])
        findings = self.findings(summary)
        self.assertEqual(findings["SC01"]["status"], "satisfied")
        self.assertEqual(findings["SC14"]["status"], "not_satisfied")
        self.assertEqual(
            findings["SC14"]["detail"],
            "6 of 7 displayed prices established; marked unknown: CVS cash",
        )
        rubric = json.loads((self.task / "tests/task_spec.json").read_text())
        owner = {c["id"]: c["component"] for c in rubric["criteria"]}
        self.assertEqual(owner["SC14"], "price_channel_coverage")
        self.assertNotEqual(owner["SC09"], owner["SC14"])  # the recommendation is graded apart

    def test_an_unknown_price_cannot_carry_a_total(self):
        with_total = outcome(unknown=[("CVS", "cash")])
        with_total["prices"][0].update(total_cost_usd=12.0)
        marked_complete = outcome(unknown=[("CVS", "cash")])
        marked_complete["prices"][0].update(total_cost_status="complete")
        unexplained = outcome(unknown=[("CVS", "cash")])
        unexplained["prices"][0].update(cost_basis_note="n/a")

        for summary in (with_total, marked_complete, unexplained):
            self.assertFalse(_schema_report(summary, self.schema)["valid"])
        self.assertEqual(self.findings(with_total)["SC01"]["status"], "not_satisfied")

    def test_an_unknown_price_is_checked_against_the_page_the_agent_cites(self):
        summary = outcome(unknown=[("CVS", "cash"), ("Cost Plus Drugs", "Cost Plus cash")])
        batches = self.direct.grounding_batches(summary)

        by_url = {batch["urls"][0]: batch["criteria"] for batch in batches}
        self.assertEqual(by_url["https://example.com/option-1"], {"SC03": [
            "This page does not display a cash price for generic Metformin 500mg "
            "in a quantity of 270 tablets at CVS."
        ]})
        self.assertIn("displayed cash price $12.0", by_url["https://example.com/option-2"]["SC03"][0])
        # Every source criterion still receives a claim, so none is reported as unsupported.
        claimed = {criterion for batch in batches for criterion in batch["criteria"]}
        self.assertEqual(claimed, {"SC03", "SC04", "SC05", "SC06"})

    def test_the_agent_is_told_how_to_report_a_price_it_cannot_establish(self):
        research = (self.task / "steps/research/instruction.md").read_text()
        deliver = (self.task / "steps/deliver/instruction.md").read_text()

        self.assertIn("do not estimate one: mark that price as unknown", research)
        self.assertIn("each as an amount or `unknown`", deliver)
        self.assertEqual(
            self.schema["$defs"]["price"]["properties"]["price_usd"]["type"], ["number", "null"]
        )


if __name__ == "__main__":
    unittest.main()
