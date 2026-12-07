#!/usr/bin/env python3
"""Regression tests for run-relative suite materialization."""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path
import py_compile
import tempfile
import tomllib
import unittest

from runtime_templates import (
    dataset_info,
    judging_container_settings,
    materialize_suite,
    resolve_document,
    resolve_text,
    set_judging_container,
    set_registry_name,
    task_directories,
)
from task_encoding import read_task_file


HERE = Path(__file__).resolve().parent
SUITE = HERE.parent / "tasks"


class RuntimeTemplateTests(unittest.TestCase):
    def test_relative_year_syntax(self):
        resolved, count, values = resolve_text(
            "years {{CURRENT_YEAR-2}}, {{CURRENT_YEAR}}, {{CURRENT_YEAR+3}}",
            date(2030, 6, 1),
        )
        self.assertEqual(resolved, "years 2028, 2030, 2033")
        self.assertEqual(count, 3)
        self.assertEqual(values["{{CURRENT_YEAR-2}}"], 2028)

    def test_reference_date_syntax(self):
        resolved, count, values = resolve_text(
            "date {{REFERENCE_DATE}}; year {{CURRENT_YEAR}}",
            date(2030, 6, 1),
        )
        self.assertEqual(resolved, "date 2030-06-01; year 2030")
        self.assertEqual(count, 2)
        self.assertEqual(values["{{REFERENCE_DATE}}"], "2030-06-01")

    def test_malformed_year_token_fails_closed(self):
        with self.assertRaises(ValueError):
            resolve_text("{{CURRENT_YEAR_MINUS_2}}", date(2030, 6, 1))
        with self.assertRaises(ValueError):
            resolve_text("{{CURRENT_YEAR-2}", date(2030, 6, 1))
        with self.assertRaises(ValueError):
            resolve_text("{{REFERENCE_DATE+1}}", date(2030, 6, 1))

    def test_a_quoted_schema_bound_becomes_the_standard_keyword(self):
        authored = (
            '"year": {\n  "type": "integer",\n'
            '  "x-runtime-minimum": "{{CURRENT_YEAR-2}}",\n'
            '  "x-runtime-maximum": "{{CURRENT_YEAR}}"\n}\nDue {{REFERENCE_DATE}}.'
        )

        resolved, count, values = resolve_document(authored, date(2030, 6, 1))

        self.assertEqual(
            resolved,
            '"year": {\n  "type": "integer",\n'
            '  "minimum": 2028,\n  "maximum": 2030\n}\nDue 2030-06-01.',
        )
        self.assertEqual(count, 3)
        self.assertEqual(values["{{CURRENT_YEAR-2}}"], 2028)
        with self.assertRaises(ValueError):
            resolve_document('"x-runtime-minimum": 2020 {{CURRENT_YEAR}}', date(2030, 6, 1))

    def test_a_year_value_in_a_quoted_schema_is_a_number_as_in_the_judge_s_file(self):
        instruction = (
            'Report fiscal year {{CURRENT_YEAR-3}} as "{{CURRENT_YEAR-3}}".\n'
            "<!-- OUTCOME_SCHEMA_START -->\n"
            '{"properties": {"fiscal_year": {"const": "{{CURRENT_YEAR-3}}"},\n'
            ' "label": {"const": "FY{{CURRENT_YEAR-3}}"},\n'
            ' "{{CURRENT_YEAR}}": {"type": "string"}}}\n'
            "<!-- OUTCOME_SCHEMA_END -->\n"
            'MINIMUM_YEAR = int("{{CURRENT_YEAR-2}}")\n'
        )
        resolved, _, values = resolve_document(instruction, date(2030, 6, 1))
        schema = json.loads(
            resolved.split("<!-- OUTCOME_SCHEMA_START -->")[1].split("<!-- OUTCOME_SCHEMA_END -->")[0]
        )

        # The judge's JSON file resolves the same three entries the same way.
        self.assertEqual(schema["properties"]["fiscal_year"], {"const": 2027})
        self.assertEqual(schema["properties"]["label"], {"const": "FY2027"})
        self.assertIn("2030", schema["properties"])
        # Outside the quoted schema, a year in quotes stays in quotes.
        self.assertIn('Report fiscal year 2027 as "2027".', resolved)
        self.assertIn('MINIMUM_YEAR = int("2028")', resolved)
        self.assertEqual(values["{{CURRENT_YEAR-3}}"], 2027)

    def test_the_agent_is_shown_the_schema_the_judge_enforces(self):
        with tempfile.TemporaryDirectory() as root:
            runtime = Path(root) / "suite"
            materialize_suite(SUITE, runtime, date(2030, 6, 1))
            tasks = task_directories(runtime)
            self.assertEqual(len(tasks), 77)
            for task in tasks:
                instruction = (task / "steps/deliver/instruction.md").read_text()
                quoted = instruction.split("<!-- OUTCOME_SCHEMA_START -->")[1]
                quoted = quoted.split("<!-- OUTCOME_SCHEMA_END -->")[0].strip()
                quoted = quoted.removeprefix("```json").removesuffix("```")
                enforced = json.loads((task / "tests/outcome.schema.json").read_text())
                self.assertEqual(json.loads(quoted), enforced, task.name)
            fiscal_year = json.loads(
                (runtime / "task-health05-go-to-the-uscis/tests/outcome.schema.json").read_text()
            )["properties"]["fiscal_year"]
            self.assertEqual(fiscal_year, {"type": "integer"})

    def test_no_instruction_shows_an_authoring_key(self):
        with tempfile.TemporaryDirectory() as root:
            runtime = Path(root) / "suite"
            materialize_suite(SUITE, runtime, date(2030, 6, 1))
            for task in task_directories(runtime):
                for path in task.glob("**/instruction.md"):
                    self.assertNotIn("x-runtime-", path.read_text(), path)
            quoted = (
                runtime / "task-research08-ml-conference-calendar/steps/deliver/instruction.md"
            ).read_text()
            judged = json.loads(
                (runtime / "task-research08-ml-conference-calendar/tests/outcome.schema.json").read_text()
            )
            self.assertEqual(
                judged["$defs"]["conference"]["properties"]["occurrence_year"],
                {"type": "integer"},
            )
            self.assertNotIn("x-runtime-", json.dumps(judged))

    def test_every_task_is_judged_in_a_container_of_its_own(self):
        source = SUITE
        for task in task_directories(source):
            stored = tomllib.loads(read_task_file(task, "task.toml").decode())
            self.assertEqual(judging_container_settings(stored), [], task.name)

        with tempfile.TemporaryDirectory() as root:
            runtime = Path(root) / "suite"
            materialize_suite(source, runtime, date(2030, 6, 1))
            tasks = task_directories(runtime)
            self.assertEqual(len(tasks), 77)
            for task in tasks:
                config = tomllib.loads((task / "task.toml").read_text())
                self.assertEqual(config["verifier"]["environment_mode"], "separate", task.name)
                self.assertNotIn("environment", config["verifier"], task.name)
                for step in config["steps"]:
                    # A step that set its own would override the task's.
                    self.assertEqual(
                        judging_container_settings({"steps": [step]}), [], task.name
                    )

    def test_a_task_that_sets_its_own_judging_container_is_refused(self):
        for own in (
            '[verifier]\nenvironment_mode = "shared"\n',
            '[verifier]\n[[steps]]\nname = "deliver"\n[steps.verifier]\nenvironment_mode = "shared"\n',
            '[verifier]\n[verifier.environment]\ncpus = 1\n',
        ):
            with self.subTest(own=own), tempfile.TemporaryDirectory() as root:
                task = Path(root) / "task-example"
                task.mkdir()
                (task / "task.toml").write_text(own)
                with self.assertRaisesRegex(RuntimeError, "does not choose where it is judged"):
                    set_judging_container(Path(root))
                self.assertEqual((task / "task.toml").read_text(), own)

    def test_every_task_gets_its_registry_name_in_the_runtime_copy(self):
        source = SUITE
        organisation = dataset_info()["name"].split("/")[0]
        self.assertEqual(dataset_info()["name"], "everydayeval/everydaybench")
        stored = {}
        for task in task_directories(source):
            stored[task.name] = tomllib.loads(read_task_file(task, "task.toml").decode())
            self.assertNotIn("task", stored[task.name], task.name)

        with tempfile.TemporaryDirectory() as root:
            runtime = Path(root) / "suite"
            materialize_suite(source, runtime, date(2030, 6, 1))
            for task in task_directories(runtime):
                config = tomllib.loads((task / "task.toml").read_text())
                package = config.pop("task")
                self.assertEqual(package["name"], f"{organisation}/{task.name}")
                self.assertTrue(package["description"].strip(), task.name)
                self.assertNotIn("{{", package["description"], task.name)
                self.assertEqual(sorted(package), ["description", "name"])
                # Apart from the name and where it is judged, the task is as stored.
                self.assertEqual(config["verifier"].pop("environment_mode"), "separate")
                self.assertEqual(config, stored[task.name], task.name)

    def test_a_task_that_names_itself_is_refused(self):
        with tempfile.TemporaryDirectory() as root:
            task = Path(root) / "task-example"
            task.mkdir()
            own = '[task]\nname = "another-org/task-example"\n[verifier]\n'
            (task / "task.toml").write_text(own)
            with self.assertRaisesRegex(RuntimeError, "does not choose its registry name"):
                set_registry_name(Path(root), "everydayeval")
            self.assertEqual((task / "task.toml").read_text(), own)

    def test_step_instructions_reach_the_judge_only_in_the_runtime_copy(self):
        source = SUITE
        tasks = task_directories(source)
        self.assertEqual(len(tasks), 77)

        def stored_copies():
            # The suite is stored encoded, so look for either form.
            return [
                path
                for task in tasks
                for path in (
                    task / "tests/instruction.md",
                    task / "tests/instruction.md.enc",
                    task / "tests/steps",
                )
                if path.exists()
            ]

        self.assertEqual(stored_copies(), [])
        with tempfile.TemporaryDirectory() as root:
            runtime = Path(root) / "suite"
            report = materialize_suite(source, runtime, date(2030, 6, 1))
            self.assertEqual(report.step_instructions_for_judge, 154)
            for task in task_directories(runtime):
                self.assertFalse((task / "tests/instruction.md").exists(), task.name)
                for step in ("research", "deliver"):
                    agent = (task / "steps" / step / "instruction.md").read_bytes()
                    judge = (task / "tests/steps" / step / "instruction.md").read_bytes()
                    self.assertEqual(agent, judge, f"{task.name}:{step}")
                    self.assertNotIn(b"{{CURRENT_YEAR", judge)
                    self.assertNotIn(b"{{REFERENCE_DATE", judge)
        self.assertEqual(stored_copies(), [])

    def test_agent_and_all_judge_surfaces_remain_run_relative(self):
        source = SUITE
        authored = read_task_file(
            source / "task-travel05-search-online-to-find-information",
            "steps/research/instruction.md",
        ).decode("utf-8")
        self.assertIn("current calendar year", authored)
        self.assertNotIn("{{CURRENT_YEAR", authored)

        with tempfile.TemporaryDirectory() as root:
            runtime = Path(root) / "suite"
            report = materialize_suite(source, runtime, date(2030, 6, 1))
            self.assertEqual(report.values, {})
            self.assertEqual(report.files_resolved, 0)

            surfaces = {
                "agent": runtime / "task-travel05-search-online-to-find-information/steps/research/instruction.md",
                "judge": runtime / "task-travel05-search-online-to-find-information/tests/steps/research/instruction.md",
                "rubric": runtime / "task-travel05-search-online-to-find-information/tests/task_spec.json",
                "direct": runtime / "task-travel05-search-online-to-find-information/tests/direct_eval.py",
                "schema": runtime / "task-travel05-search-online-to-find-information/tests/outcome.schema.json",
            }
            for label, path in surfaces.items():
                with self.subTest(label=label):
                    self.assertNotIn("{{CURRENT_YEAR", path.read_text())
                    self.assertNotIn("2030-06-01", path.read_text())

            award_schema = json.loads(surfaces["schema"].read_text())
            self.assertEqual(award_schema["$defs"]["a"]["properties"]["year"], {"type": "integer"})

            for task in (
                "task-travel05-search-online-to-find-information",
                "task-shop08-compile-table-car-models-automated-parking",
                "task-leisure06-you-are-helping-plan-an",
            ):
                research = runtime / task / "steps/research/instruction.md"
                self.assertIn("calendar year", research.read_text())
                self.assertNotIn("{{CURRENT_YEAR", research.read_text())
                for json_path in (runtime / task / "tests").rglob("*.json"):
                    json.loads(json_path.read_text())
                py_compile.compile(
                    str(runtime / task / "tests/direct_eval.py"),
                    doraise=True,
                )

            temporal_tasks = (
                "task-research02-go-to-the-uspto",
                "task-edu06-cs-phd-program-finder",
                "task-edu08-professor-research-chain",
                "task-edu09-scholarship-finder",
                "task-edu02-grad-program-comparison",
                "task-research08-ml-conference-calendar",
                "task-edu05-stanford-course-plan",
                "task-health05-go-to-the-uscis",
            )
            for task in temporal_tasks:
                with self.subTest(task=task):
                    task_root = runtime / task
                    combined = "\n".join(
                        path.read_text(encoding="utf-8")
                        for path in task_root.rglob("*")
                        if path.is_file()
                        and "environment" not in path.parts
                        and path.suffix in {".md", ".json", ".py"}
                    )
                    self.assertNotIn("{{CURRENT_YEAR", combined)
                    self.assertNotIn("{{REFERENCE_DATE", combined)
                    self.assertNotIn("2030-06-01", combined)
                    for json_path in (task_root / "tests").rglob("*.json"):
                        json.loads(json_path.read_text())
                    py_compile.compile(
                        str(task_root / "tests/direct_eval.py"),
                        doraise=True,
                    )

        # Materializing never writes back into the stored suite.
        self.assertEqual(
            authored,
            read_task_file(
                source / "task-travel05-search-online-to-find-information",
                "steps/research/instruction.md",
            ).decode("utf-8"),
        )


if __name__ == "__main__":
    unittest.main()
