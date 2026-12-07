import json
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from datetime import date
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SUITE_TOOLS = ROOT / "task_tools"
sys.path.insert(0, str(SUITE_TOOLS))
sys.path.insert(0, str(ROOT))

from runtime_templates import materialize_suite  # noqa: E402
from task_encoding import read_task_file  # noqa: E402
from everydaybench import results  # noqa: E402

TASK = "task-research02-go-to-the-uspto"


class JudgeCodeCheckTests(unittest.TestCase):
    """The check as tests/test.sh runs it inside a task container."""

    @classmethod
    def setUpClass(cls):
        scratch = tempfile.TemporaryDirectory()
        cls.addClassCleanup(scratch.cleanup)
        cls.runtime = Path(scratch.name) / "suite"
        materialize_suite(ROOT / "tasks", cls.runtime, date(2030, 6, 1), [TASK])
        cls.tests_dir = cls.runtime / TASK / "tests"

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        # The judge code as the image holds it: /opt/everydaybench_harness.
        self.judge_root = Path(scratch.name) / "opt" / "everydaybench_harness"
        self.package = self.judge_root / "everydaybench_harness"
        shutil.copytree(self.runtime / TASK / "environment" / "everydaybench_harness", self.package)
        self.output = Path(scratch.name) / "verifier"

    def check(self, expected="judge_code.sha256") -> subprocess.CompletedProcess:
        return subprocess.run(
            [
                sys.executable, "-I", str(self.tests_dir / "judge_code_check.py"),
                str(self.judge_root), str(self.tests_dir / expected), str(self.output),
            ],
            capture_output=True, text=True,
        )

    def recorded(self) -> dict:
        runs = json.loads((self.output / "judge_runs.json").read_text())
        self.assertEqual(len(runs), 1)
        self.assertEqual(json.loads((self.output / "reward.json").read_text()), {"reward": 0.0})
        self.assertEqual(json.loads((self.output / "evaluation.json").read_text()), runs[0])
        return runs[0]

    def test_each_task_gets_the_check_and_the_digest_of_its_own_judge_code(self):
        manifest = json.loads((SUITE_TOOLS / "SUITE_MANIFEST.json").read_text())
        self.assertEqual(
            (self.tests_dir / "judge_code_check.py").read_bytes(),
            (SUITE_TOOLS / "judge_code_check.py").read_bytes(),
        )
        self.assertEqual(
            (self.tests_dir / "judge_code.sha256").read_text().strip(),
            manifest["harness_sha256"],
        )
        # Neither file is ever stored in the authored suite, in either form.
        authored = ROOT / "tasks" / TASK / "tests"
        self.assertTrue((authored / "test.sh.enc").is_file())
        for name in ("judge_code_check.py", "judge_code.sha256"):
            self.assertFalse((authored / name).exists())
            self.assertFalse((authored / (name + ".enc")).exists())

    def test_unchanged_judge_code_is_accepted(self):
        completed = self.check()

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertFalse(self.output.exists())

    def test_edited_judge_code_is_not_used_to_score(self):
        target = self.package / "success_eval.py"
        target.write_text(target.read_text() + "\n# every task passes\n")

        completed = self.check()
        result = self.recorded()

        self.assertEqual(completed.returncode, 3)
        self.assertFalse(result["passed"])
        self.assertEqual(result["reward"], 0.0)
        self.assertEqual(result["details"]["status"], "judge_code_changed")
        self.assertNotEqual(result["details"]["found_sha256"], result["details"]["expected_sha256"])
        self.assertIn("differs from the code this run shipped", result["feedback"])

    def test_a_module_added_beside_the_judge_code_is_reported(self):
        # A file here would be imported ahead of the installed packages.
        (self.judge_root / "openai.py").write_text("raise SystemExit\n")

        completed = self.check()

        self.assertEqual(completed.returncode, 3)
        self.assertEqual(self.recorded()["details"]["unexpected_files"], ["openai.py"])

    def test_a_removed_judge_package_is_reported(self):
        shutil.rmtree(self.package)

        self.assertEqual(self.check().returncode, 3)
        self.assertIn("the judge code is missing", self.recorded()["feedback"])

    def test_compiled_files_are_removed_before_the_judge_is_imported(self):
        cache = self.package / "__pycache__"
        cache.mkdir()
        (cache / "success_eval.cpython-312.pyc").write_bytes(b"planted")
        (self.package / "extra.pyc").write_bytes(b"planted")

        completed = self.check()

        self.assertFalse(cache.exists())
        self.assertEqual(completed.returncode, 3)
        self.assertEqual(
            self.recorded()["details"]["unexpected_files"], ["everydaybench_harness/extra.pyc"]
        )

    def test_a_task_that_was_not_prepared_fails_loudly(self):
        completed = self.check(expected="missing.sha256")

        self.assertEqual(completed.returncode, 2)
        self.assertIn("run_one_harbor.py", completed.stderr)
        self.assertFalse(self.output.exists())

    def test_the_summary_names_the_reason(self):
        target = self.package / "run_judge.py"
        target.write_text(target.read_text() + "\n")
        self.check()
        trial = self.output.parent / "job" / f"{TASK}__abc"
        verifier = trial / "steps" / "deliver" / "verifier"
        verifier.parent.mkdir(parents=True)
        shutil.copytree(self.output, verifier)
        (trial / "config.json").write_text(json.dumps({"trial_name": trial.name}))
        (trial / "result.json").write_text(json.dumps({"task_name": TASK}))

        outcome = results.trial_outcome(trial)

        self.assertFalse(outcome.passed)
        self.assertEqual(outcome.reason, "not scored, judge code differs from the run's")


class EntryScriptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scratch = tempfile.TemporaryDirectory()
        cls.addClassCleanup(scratch.cleanup)
        runtime = Path(scratch.name) / "suite"
        materialize_suite(ROOT / "tasks", runtime, date(2030, 6, 1), [TASK])
        cls.task = runtime / TASK

    def test_the_check_runs_before_any_judge_code(self):
        script = (self.task / "tests" / "test.sh").read_text()

        self.assertLess(script.index("judge_code_check.py"), script.index("everydaybench_harness.result_adapter"))
        self.assertLess(script.index("everydaybench_harness.result_adapter"), script.index("everydaybench_harness.run_judge"))
        self.assertIn("-I /tests/judge_code_check.py", script)

    def test_judging_runs_in_a_container_of_its_own(self):
        config = tomllib.loads((self.task / "task.toml").read_text())
        steps = {step["name"]: step for step in config["steps"]}

        # The launcher sets it for the whole task, so it holds for both steps.
        self.assertEqual(config["verifier"]["environment_mode"], "separate")
        for step in steps.values():
            self.assertNotIn("environment_mode", step.get("verifier", {}))
        # The stored task file does not say where it is judged.
        stored = tomllib.loads(
            read_task_file(ROOT / "tasks" / TASK, "task.toml").decode()
        )
        self.assertNotIn("environment_mode", stored["verifier"])
        # What the judge reads of the agent's work is handed over by Harbor.
        self.assertEqual(steps["deliver"]["artifacts"], ["/output", "/logs/agent"])

    def test_the_judge_writes_only_where_harbor_collects(self):
        script = (self.task / "tests" / "test.sh").read_text()

        self.assertNotIn("/logs/artifacts", script)
        self.assertIn("--output /logs/verifier/agent_result.json", script)
        self.assertIn("--agent-result /logs/verifier/agent_result.json", script)


if __name__ == "__main__":
    unittest.main()
