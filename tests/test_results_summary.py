import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from everydaybench import results  # noqa: E402
from everydaybench.cli import main as cli_main  # noqa: E402


def judge_run(reward, lowest, passed=None):
    if passed is None:
        passed = lowest is not None and reward >= 0.85 and lowest >= 3
    return {
        "passed": passed,
        "reward": reward,
        "details": {"pass_rule": {
            "reward_threshold": 0.85,
            "minimum_component_threshold": 3,
            "minimum_component_score": lowest,
        }},
    }


class RunCase(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.job = Path(scratch.name) / "jobs" / "everydaybench-codex-m-20261204-101500"
        self.job.mkdir(parents=True)
        (self.job / "config.json").write_text(json.dumps({"job_name": self.job.name}))

    def trial(self, task, runs=None, *, error=None, step="deliver", suffix="abc123"):
        folder = self.job / f"{task}__{suffix}"
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps({
            "trial_name": folder.name, "task": {"path": f"/tmp/suite/{task}"},
        }))
        result = {"task_name": task, "trial_name": folder.name}
        if error:
            result["exception_info"] = {"exception_type": error}
        (folder / "result.json").write_text(json.dumps(result))
        if runs is not None:
            verifier = folder / "steps" / step / "verifier"
            verifier.mkdir(parents=True)
            (verifier / "judge_runs.json").write_text(json.dumps(runs))
        return folder

    def summary(self, path=None, **options) -> str:
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            self.code = results.print_summary(path or self.job, **options)
        return printed.getvalue()


class PassRateTests(RunCase):
    def test_pass_rate_follows_the_judge_record_of_every_trial(self):
        self.trial("task-a", [judge_run(0.91, 4)])
        self.trial("task-b", [judge_run(0.95, 3)])
        self.trial("task-c", [judge_run(0.80, 4)])
        self.trial("task-d", [judge_run(0.90, 2)])

        text = self.summary()

        self.assertEqual(self.code, 0)
        self.assertIn("trials: 4\n", text)
        self.assertIn("pass rate: 2/4 = 50.00%", text)
        self.assertIn(
            "a task passes when its overall score is at least 85% and no rubric "
            "component scores below 3",
            text,
        )
        self.assertIn("mean score: 89.00%", text)
        self.assertIn("not passed: 2", text)
        self.assertIn("  score below 85%: 1", text)
        self.assertIn("  score at least 85%, rubric component below 3: 1", text)

    def test_a_trial_without_a_judge_record_counts_as_not_passed(self):
        self.trial("task-a", [judge_run(1.0, 5)])
        self.trial("task-b", error="AgentTimeoutError")
        self.trial("task-c", [])

        text = self.summary(list_tasks=True)

        self.assertIn("pass rate: 1/3 = 33.33%", text)
        self.assertIn("mean score: 33.33%", text)
        self.assertIn("  not judged: 2 (counted as not passed, score 0)", text)
        self.assertIn("FAIL        -  task-b  not judged (AgentTimeoutError)", text)

    def test_a_score_that_is_high_enough_still_fails_without_rubric_scores(self):
        self.trial("task-a", [judge_run(0.0, None)])

        text = self.summary()

        self.assertIn("pass rate: 0/1 = 0.00%", text)
        self.assertIn("  no rubric scores: 1", text)

    def test_repeated_judge_runs_pass_a_trial_when_most_of_them_do(self):
        self.trial("task-a", [judge_run(0.9, 4), judge_run(0.9, 4), judge_run(0.7, 4)])
        self.trial("task-b", [judge_run(0.9, 4), judge_run(0.7, 4)])

        text = self.summary()

        self.assertIn("pass rate: 1/2 = 50.00%", text)
        self.assertIn("judge runs disagree on 2 trial(s)", text)

    def test_every_task_can_be_listed(self):
        self.trial("task-b", [judge_run(0.6, 2)])
        self.trial("task-a", [judge_run(0.912, 4)])

        lines = self.summary(list_tasks=True).splitlines()

        self.assertEqual(lines[-2], "PASS   91.20%  task-a")
        self.assertEqual(lines[-1], "FAIL   60.00%  task-b  score below 85%")

    def test_a_task_named_by_the_registry_is_listed_by_its_name(self):
        # Harbor reports organisation/name once a task has a registry name.
        trial = self.trial("task-a", [judge_run(0.912, 4)])
        result = json.loads((trial / "result.json").read_text())
        result["task_name"] = "everydayeval/task-a"
        (trial / "result.json").write_text(json.dumps(result))

        lines = self.summary(list_tasks=True).splitlines()

        self.assertEqual(lines[-1], "PASS   91.20%  task-a")

    def test_files_among_a_trial_s_artifacts_are_not_taken_for_trials(self):
        folder = self.trial("task-a", [judge_run(0.9, 4)])
        stray = folder / "steps" / "deliver" / "artifacts" / "output"
        stray.mkdir(parents=True)
        (stray / "config.json").write_text(json.dumps({"trial_name": "not-a-trial"}))
        (folder / "artifacts").mkdir()
        (folder / "artifacts" / "config.json").write_text(json.dumps({"trial_name": "no"}))

        self.assertIn("trials: 1\n", self.summary())

    def test_a_folder_of_jobs_and_a_single_trial_can_be_summarized(self):
        folder = self.trial("task-a", [judge_run(0.9, 4)])
        self.trial("task-b", [judge_run(0.5, 1)])

        self.assertIn("pass rate: 1/2", self.summary(self.job.parent))
        self.assertIn("pass rate: 1/1", self.summary(folder))

    def test_an_unfinished_job_is_reported(self):
        self.trial("task-a", [judge_run(0.9, 4)])
        (self.job / "result.json").write_text(json.dumps({"n_total_trials": 77, "stats": {}}))

        text = self.summary()

        self.assertIn("warning: this job has 77 trials but only 1 have a folder", text)

    def test_a_folder_without_trials_is_an_error(self):
        text = self.summary()

        self.assertEqual(self.code, 1)
        self.assertIn("no Harbor trials found", text)

    def test_the_command_line_prints_the_same_summary(self):
        self.trial("task-a", [judge_run(0.9, 4)])
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            code = cli_main(["results", "summary", str(self.job), "--tasks"])

        self.assertEqual(code, 0)
        self.assertIn("pass rate: 1/1 = 100.00%", printed.getvalue())
        self.assertIn("PASS   90.00%  task-a", printed.getvalue())


class TraceViewerTests(RunCase):
    def test_a_two_step_trial_is_one_row_with_both_agent_logs(self):
        trial = self.trial("task-a", [judge_run(0.9, 4)])
        for step, log in (("research", "searched the web"), ("deliver", "wrote the summary")):
            agent = trial / "steps" / step / "agent"
            agent.mkdir(parents=True, exist_ok=True)
            (agent / "codex.txt").write_text(log)
            (trial / "steps" / step / "verifier").mkdir(exist_ok=True)
        (trial / "steps/deliver/verifier/reward.json").write_text(json.dumps({"reward": 0.9}))
        self.trial("task-b", error="AgentTimeoutError", suffix="def456")

        with contextlib.redirect_stdout(io.StringIO()) as printed:
            code = cli_main(["visualize", str(self.job)])
        index = (self.job / "trace_viewer.html").read_text()
        pages = sorted((self.job / "trace_viewer_files").iterdir())

        self.assertEqual(code, 0)
        self.assertIn("Trials: 2", printed.getvalue())
        self.assertEqual(len(pages), 2)
        self.assertIn(">task-a</a>", index)
        self.assertIn("<td>pass</td>", index)
        self.assertIn("<td>not judged (AgentTimeoutError)</td>", index)
        detail = pages[0].read_text()
        self.assertLess(detail.index("searched the web"), detail.index("wrote the summary"))
        self.assertIn("Agent Raw Log: research step", detail)
        self.assertIn("steps/deliver/verifier/judge_runs.json", detail)


FAKE_HARBOR = """import json, sys
from pathlib import Path
arguments = sys.argv[1:]
option = lambda name: arguments[arguments.index(name) + 1]
job = Path(option("--jobs-dir")) / option("--job-name")
suite = Path(option("--path"))
tasks = sorted(path.name for path in suite.iterdir())
prepared = all((suite / task / "tests" / "judge_code.sha256").is_file() for task in tasks)
for task, reward, lowest in (("task-a", 0.9, 4), ("task-b", 0.6, 2)):
    trial = job / f"{task}__x"
    verifier = trial / "steps" / "deliver" / "verifier"
    verifier.mkdir(parents=True)
    (trial / "config.json").write_text(json.dumps({"trial_name": trial.name}))
    (trial / "result.json").write_text(json.dumps({"task_name": task}))
    (verifier / "judge_runs.json").write_text(json.dumps([{
        "passed": reward >= 0.85 and lowest >= 3, "reward": reward,
        "details": {"pass_rule": {"reward_threshold": 0.85,
                                  "minimum_component_threshold": 3,
                                  "minimum_component_score": lowest}},
    }]))
(job / "seen.json").write_text(json.dumps({"tasks": tasks, "prepared": prepared}))
sys.exit(7)
"""

LAUNCHER = ROOT / "task_tools/run_one_harbor.py"


class LauncherTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.scratch = Path(scratch.name)
        package = self.scratch / "stub" / "harbor" / "cli"
        package.mkdir(parents=True)
        for folder in (package.parent, package):
            (folder / "__init__.py").write_text("")
        (package / "main.py").write_text(FAKE_HARBOR)
        self.jobs = self.scratch / "jobs"

    def launch(self, *arguments, key="test-key"):
        environment = {**os.environ, "PYTHONPATH": str(self.scratch / "stub")}
        environment.pop("EVERYDAYBENCH_JUDGE_API_KEY", None)
        if key:
            environment["EVERYDAYBENCH_JUDGE_API_KEY"] = key
        return subprocess.run(
            [sys.executable, str(LAUNCHER), "--jobs-dir", str(self.jobs), *arguments],
            env=environment, capture_output=True, text=True,
        )

    def seen(self, job):
        return json.loads((self.jobs / job / "seen.json").read_text())

    def test_the_launcher_prints_the_pass_rate_when_the_run_ends(self):
        completed = self.launch(
            "--agent", "codex", "--model", "m", "--version", "1", "--job-name", "job",
        )

        # Harbor's own exit status is still the launcher's.
        self.assertEqual(completed.returncode, 7, completed.stderr)
        self.assertIn("pass rate: 1/2 = 50.00%", completed.stdout)
        self.assertIn("mean score: 75.00%", completed.stdout)
        self.assertNotIn("this run covers", completed.stdout)
        seen = self.seen("job")
        self.assertEqual(len(seen["tasks"]), 77)
        self.assertTrue(seen["prepared"])

    def test_selected_tasks_are_the_only_ones_given_to_harbor(self):
        completed = self.launch(
            "--agent", "codex", "--model", "m", "--version", "1", "--job-name", "job",
            "--task", "task-research02-go-to-the-uspto", "--task", "task-edu0*",
        )

        self.assertEqual(completed.returncode, 7, completed.stderr)
        tasks = self.seen("job")["tasks"]
        self.assertIn("task-research02-go-to-the-uspto", tasks)
        self.assertTrue(all(
            name == "task-research02-go-to-the-uspto" or name.startswith("task-edu0") for name in tasks
        ))
        self.assertGreater(len(tasks), 1)
        self.assertLess(len(tasks), 77)
        self.assertIn(
            f"note: this run covers {len(tasks)} of the 77 tasks", completed.stdout
        )

    def test_an_unknown_task_stops_the_run_with_a_suggestion(self):
        completed = self.launch(
            "--agent", "codex", "--model", "m", "--version", "1", "--task", "task-research02",
        )

        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("did you mean task-research02-go-to-the-uspto", completed.stderr)
        self.assertFalse(self.jobs.exists())

    def test_the_default_job_name_tells_agents_and_models_apart(self):
        first = self.launch("--agent", "codex", "--model", "openai/gpt-5.5", "--version", "1")
        second = self.launch("--agent", "claude-code", "--model", "m", "--version", "1")

        self.assertEqual((first.returncode, second.returncode), (7, 7), first.stderr)
        names = sorted(path.name for path in self.jobs.iterdir())
        self.assertEqual(len(names), 2)
        self.assertRegex(names[0], r"^everydaybench-claude-code-m-\d{8}-\d{6}$")
        self.assertRegex(names[1], r"^everydaybench-codex-openai-gpt-5\.5-\d{8}-\d{6}$")

    def test_every_task_can_be_listed_without_a_key(self):
        completed = self.launch("--list-tasks", key=None)

        lines = completed.stdout.splitlines()
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(len(lines), 77)
        self.assertIn("task-research02-go-to-the-uspto\tResearch", lines)


if __name__ == "__main__":
    unittest.main()
