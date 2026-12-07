import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from everydaybench_harness.success_eval import (  # noqa: E402
    DELIVERY_PREAMBLE,
    _create_chat_completion,
    _official_pass_rule,
    _schema_report,
    _scorer_artifact_evidence,
    load_task_instruction,
)


class SchemaReportTests(unittest.TestCase):
    def setUp(self):
        self.schema = {
            "type": "object",
            "required": ["answer"],
            "additionalProperties": False,
            "properties": {"answer": {"type": "string"}},
        }

    def test_ignores_root_schema_declaration_without_mutating_summary(self):
        summary = {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "answer": "ok",
        }

        report = _schema_report(summary, self.schema)

        self.assertTrue(report["valid"], report["errors"])
        self.assertIn("$schema", summary)

    def test_does_not_ignore_other_unexpected_root_fields(self):
        summary = {"$schema": "ignored", "answer": "ok", "type": "object"}

        report = _schema_report(summary, self.schema)

        self.assertFalse(report["valid"])
        self.assertTrue(any("type" in error for error in report["errors"]))

    def test_does_not_ignore_nested_schema_fields(self):
        schema = {
            "type": "object",
            "required": ["payload"],
            "additionalProperties": False,
            "properties": {
                "payload": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {},
                }
            },
        }

        report = _schema_report({"payload": {"$schema": "not-root"}}, schema)

        self.assertFalse(report["valid"])
        self.assertTrue(any("$schema" in error for error in report["errors"]))


class OfficialPassRuleTests(unittest.TestCase):
    def test_requires_reward_at_least_point_eight_five(self):
        components = {"a": {"score": 5}, "b": {"score": 3}}

        self.assertEqual(_official_pass_rule(0.85, components), (True, 3.0))
        self.assertEqual(_official_pass_rule(0.84, components), (False, 3.0))
        # A weighted component score of exactly 4.25 is the 85% boundary.
        self.assertEqual(_official_pass_rule(4.25 / 5.0, components), (True, 3.0))
        self.assertEqual(_official_pass_rule(4.249 / 5.0, components), (False, 3.0))

    def test_requires_every_component_at_least_three(self):
        components = {"a": {"score": 5}, "b": {"score": 2.99}}

        self.assertEqual(_official_pass_rule(0.95, components), (False, 2.99))

    def test_missing_or_malformed_components_do_not_pass(self):
        self.assertEqual(_official_pass_rule(1.0, {}), (False, None))
        self.assertEqual(
            _official_pass_rule(1.0, {"a": {"score": 5}, "b": {}}),
            (False, None),
        )


class TaskInstructionTests(unittest.TestCase):
    def _tests_dir(self, root, files):
        tests_dir = Path(root) / "task" / "tests"
        for relative, text in files.items():
            path = tests_dir.parent / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        tests_dir.mkdir(parents=True, exist_ok=True)
        return tests_dir

    def test_reads_the_two_step_instructions_as_one_request(self):
        with tempfile.TemporaryDirectory() as root:
            tests_dir = self._tests_dir(root, {
                "tests/steps/research/instruction.md": "Find a backpack under $80.\n",
                "tests/steps/deliver/instruction.md": (
                    DELIVERY_PREAMBLE + "\n\nWrite /output/summary.json.\n"
                ),
            })

            instruction = load_task_instruction(tests_dir, {})

        self.assertEqual(
            instruction,
            "Find a backpack under $80.\n\nWrite /output/summary.json.\n",
        )

    def test_keeps_a_deliver_step_that_has_no_preamble(self):
        with tempfile.TemporaryDirectory() as root:
            tests_dir = self._tests_dir(root, {
                "tests/steps/research/instruction.md": "Find a backpack.\n",
                "tests/steps/deliver/instruction.md": "Write the file.\n\nUse JSON.\n",
            })

            instruction = load_task_instruction(tests_dir, {})

        self.assertEqual(instruction, "Find a backpack.\n\nWrite the file.\n\nUse JSON.\n")

    def test_step_instructions_outside_tests_are_not_read(self):
        # The authored step files may still hold run-relative date tokens; only
        # the copies a run places under tests/ are what the agent was asked.
        with tempfile.TemporaryDirectory() as root:
            tests_dir = self._tests_dir(root, {
                "steps/research/instruction.md": "Find a backpack.\n",
                "steps/deliver/instruction.md": DELIVERY_PREAMBLE + "\n\nWrite it.\n",
            })

            with self.assertRaises(FileNotFoundError) as raised:
                load_task_instruction(tests_dir, {})

        self.assertIn("Materialize the suite", str(raised.exception))

    def test_single_instruction_tasks_still_load(self):
        with tempfile.TemporaryDirectory() as root:
            tests_dir = self._tests_dir(root, {"instruction.md": "Answer briefly.\n"})

            self.assertEqual(load_task_instruction(tests_dir, {}), "Answer briefly.\n")
            self.assertEqual(
                load_task_instruction(Path(root) / "empty" / "tests", {"instruction": "From spec."}),
                "From spec.",
            )


class JudgeEndpointTests(unittest.TestCase):
    class _Client:
        def __init__(self, rejects):
            self.requests = []
            self.chat = self
            self.completions = self
            self._rejects = rejects

        def create(self, **request):
            self.requests.append(request)
            if self._rejects in request:
                raise ValueError(
                    "Unsupported parameter: 'max_tokens' is not supported with this "
                    "model. Use 'max_completion_tokens' instead."
                )
            return "response"

    def test_openrouter_request_is_sent_once_as_written(self):
        client = self._Client(rejects="none")

        response = _create_chat_completion(client, model="m", max_tokens=5, temperature=0.0)

        self.assertEqual(response, "response")
        self.assertEqual(client.requests, [{"model": "m", "max_tokens": 5, "temperature": 0.0}])

    def test_openai_output_limit_is_renamed_and_nothing_else_changes(self):
        client = self._Client(rejects="max_tokens")

        response = _create_chat_completion(client, model="m", max_tokens=5, temperature=0.0)

        self.assertEqual(response, "response")
        self.assertEqual(
            client.requests[-1],
            {"model": "m", "max_completion_tokens": 5, "temperature": 0.0},
        )

    def test_other_endpoint_errors_are_not_retried(self):
        class Refusing(self._Client):
            def create(self, **request):
                self.requests.append(request)
                raise ValueError("Unsupported value: 'temperature' does not support 0.0")

        client = Refusing(rejects="none")
        with self.assertRaises(ValueError):
            _create_chat_completion(client, model="m", max_tokens=5, temperature=0.0)
        self.assertEqual(len(client.requests), 1)


class WorkbookArtifactEvidenceTests(unittest.TestCase):
    def test_xlsx_cells_are_visible_to_the_scorer(self):
        from openpyxl import Workbook

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            outcome = output / "summary.json"
            outcome.write_text("{}")
            workbook = Workbook()
            sheet = workbook.active
            sheet.title = "Comparison"
            sheet.append(["Vendor", "Price"])
            sheet.append(["Example", 42])
            workbook.save(output / "comparison.xlsx")

            evidence = _scorer_artifact_evidence(output, outcome)

        record = next(row for row in evidence if row["path"].endswith("comparison.xlsx"))
        self.assertIn("# Sheet: Comparison", record["text_excerpt"])
        self.assertIn("Example\t42", record["text_excerpt"])


if __name__ == "__main__":
    unittest.main()
