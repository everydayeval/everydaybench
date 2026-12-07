import importlib.util
import json
import os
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

import harbor_dataset  # noqa: E402
import task_encoding  # noqa: E402
from runtime_templates import (  # noqa: E402
    DATASET_FILES,
    DATASET_MANIFEST,
    dataset_info,
    materialize_suite,
)
from task_encoding import SUITE, task_directories  # noqa: E402

STATISTICS = json.loads((SUITE_TOOLS / "SUITE_MANIFEST.json").read_text())["statistics"]
HARBOR_INSTALLED = importlib.util.find_spec("harbor") is not None
# What a published task keeps readable in tests/: it runs before the decoding.
READABLE_IN_TESTS = {"test.sh", "task_encoding.py", "canary.txt"}


def files_of(folder):
    return {
        path.relative_to(folder).as_posix(): path
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


class RegistryEntryTests(unittest.TestCase):
    def test_the_stored_entry_names_the_dataset_and_lists_no_task(self):
        stored = tomllib.loads(DATASET_MANIFEST.read_text())

        self.assertEqual(dataset_info()["name"], "everydayeval/everydaybench")
        self.assertEqual(stored["dataset"]["version"], "1.0.0")
        self.assertEqual(len(stored["dataset"]["authors"]), 18)
        self.assertNotIn("tasks", stored)
        self.assertIn(str(STATISTICS["tasks"]), stored["dataset"]["description"])


class QuotedStatisticsTests(unittest.TestCase):
    """The figures in both introductions are the ones counted from the tasks."""

    def introductions(self):
        return {
            "README.md": (ROOT / "README.md").read_text(),
            "registry_entry/README.md": (DATASET_FILES / "README.md").read_text(),
        }

    def test_the_suite_is_counted_as_stored(self):
        self.assertEqual(STATISTICS["tasks"], len(task_directories(SUITE)))
        self.assertEqual(sum(STATISTICS["tasks_by_domain"].values()), STATISTICS["tasks"])
        self.assertEqual(
            sum(STATISTICS["success_criteria_by_route"].values()),
            STATISTICS["success_criteria"]["total"],
        )

    def test_both_introductions_quote_the_task_and_domain_counts(self):
        for name, text in self.introductions().items():
            with self.subTest(introduction=name):
                self.assertIn(f"{STATISTICS['tasks']} human-authored tasks", text)
                for domain, count in STATISTICS["tasks_by_domain"].items():
                    row = f"| {domain.replace('&', 'and').lower()} | {count} |"
                    self.assertIn(row, text.lower())

    def test_both_introductions_quote_the_criteria_and_component_counts(self):
        criteria = STATISTICS["success_criteria"]
        components = STATISTICS["outcome_components"]
        routes = STATISTICS["success_criteria_by_route"]
        figures = [
            criteria["total"], criteria["mean_per_task"],
            f"from {criteria['fewest_in_a_task']} to {criteria['most_in_a_task']}",
            routes["direct"], routes["grounding"], routes["scorer"],
            components["total"], components["mean_per_task"],
            f"from {components['fewest_in_a_task']} to {components['most_in_a_task']}",
        ]
        for name, text in self.introductions().items():
            for figure in figures:
                with self.subTest(introduction=name, figure=figure):
                    self.assertIn(str(figure), text)
            with self.subTest(introduction=name):
                self.assertNotIn("7.6", text)


class PublishedJudgeFilesTests(unittest.TestCase):
    """A published task keeps what it hands to the judge encoded."""

    @classmethod
    def setUpClass(cls):
        scratch = tempfile.TemporaryDirectory()
        cls.addClassCleanup(scratch.cleanup)
        cls.scratch = Path(scratch.name)
        cls.prepared = cls.scratch / "prepared"
        cls.published = cls.scratch / "published"
        for folder in (cls.prepared, cls.published):
            materialize_suite(SUITE, folder, date(2030, 6, 1))
        cls.encoded = harbor_dataset.encode_judge_files(cls.published)

    def test_only_what_runs_before_the_decoding_is_readable_in_tests(self):
        encoded = 0
        for task in task_directories(self.published):
            for name in files_of(task / "tests"):
                if name.endswith(".enc"):
                    encoded += 1
                else:
                    self.assertIn(name, READABLE_IN_TESTS, task.name)
            canary = (task / "tests" / "canary.txt").read_text()
            self.assertEqual(canary, task_encoding.canary_for(task.name))
        self.assertEqual(encoded, self.encoded)

    def test_what_harbor_reads_itself_is_the_prepared_text(self):
        for task in task_directories(self.published):
            prepared = files_of(self.prepared / task.name)
            for name, path in files_of(task).items():
                if not name.startswith("tests/"):
                    self.assertEqual(path.read_bytes(), prepared[name].read_bytes(), name)

    def test_decoding_gives_the_judge_every_prepared_file(self):
        for task in task_directories(self.published):
            tests = self.scratch / "decoded" / task.name
            shutil.copytree(task / "tests", tests)
            task_encoding.decode_folder(tests)
            decoded = files_of(tests)
            prepared = files_of(self.prepared / task.name / "tests")
            # The task's own judging script runs after the published entry script.
            prepared["judging.sh"] = prepared.pop("test.sh")
            for name, path in prepared.items():
                self.assertEqual(decoded[name].read_bytes(), path.read_bytes(), f"{task.name}/{name}")
            self.assertEqual(
                {name for name in decoded if not name.endswith(".enc")},
                set(prepared) | READABLE_IN_TESTS,
                task.name,
            )

    def test_a_published_task_carries_the_decoder_and_it_runs_on_its_own(self):
        task = task_directories(self.published)[0]
        tests = self.scratch / "isolated"
        shutil.copytree(task / "tests", tests)
        self.assertEqual(
            (tests / "task_encoding.py").read_bytes(),
            (SUITE_TOOLS / "task_encoding.py").read_bytes(),
        )

        done = subprocess.run(
            [sys.executable, "-I", "task_encoding.py", "decode-folder", "."],
            cwd=tests, capture_output=True, text=True,
        )

        self.assertEqual(done.returncode, 0, done.stderr)
        json.loads((tests / "task_spec.json").read_text())

    def test_the_entry_script_decodes_and_then_runs_the_judging_script(self):
        tests = self.scratch / "entry"
        tests.mkdir()
        (tests / "judging.sh").write_text('cat "$(dirname "$0")/rubric.txt"\n')
        (tests / "rubric.txt").write_text("the rubric\n")
        task_encoding.encode_folder(tests, "a canary")
        shutil.copyfile(DATASET_FILES / "test.sh", tests / "test.sh")
        shutil.copyfile(SUITE_TOOLS / "task_encoding.py", tests / "task_encoding.py")

        done = subprocess.run(
            ["sh", str(tests / "test.sh")],
            env={**os.environ, "PYTHON_BIN": sys.executable},
            capture_output=True, text=True,
        )

        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertTrue(done.stdout.endswith("the rubric\n"), done.stdout)

    def test_judging_stops_when_the_judge_files_cannot_be_decoded(self):
        tests = self.scratch / "damaged"
        tests.mkdir()
        (tests / "judging.sh").write_text("echo judged\n")
        task_encoding.encode_folder(tests, "a canary")
        (tests / "judging.sh.enc").write_text("not base64 !")
        shutil.copyfile(DATASET_FILES / "test.sh", tests / "test.sh")
        shutil.copyfile(SUITE_TOOLS / "task_encoding.py", tests / "task_encoding.py")

        done = subprocess.run(
            ["sh", str(tests / "test.sh")],
            env={**os.environ, "PYTHON_BIN": sys.executable},
            capture_output=True, text=True,
        )

        self.assertNotEqual(done.returncode, 0)
        self.assertNotIn("judged", done.stdout)


@unittest.skipUnless(HARBOR_INSTALLED, "Harbor computes the task digests")
class PublishableFolderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scratch = tempfile.TemporaryDirectory()
        cls.addClassCleanup(scratch.cleanup)
        cls.folder = Path(scratch.name) / "everydaybench"
        cls.report = harbor_dataset.write_dataset(cls.folder, date(2030, 6, 1))
        cls.manifest = tomllib.loads((cls.folder / "dataset.toml").read_text())

    def test_the_folder_lists_every_task_with_the_digest_harbor_publishes(self):
        from harbor.publisher.packager import Packager

        tasks = task_directories(self.folder)
        listed = {entry["name"]: entry["digest"] for entry in self.manifest["tasks"]}

        self.assertEqual(self.report["tasks"], 77)
        self.assertEqual(sorted(listed), sorted(f"everydayeval/{task.name}" for task in tasks))
        for task in tasks:
            digest, _ = Packager.compute_content_hash(task)
            self.assertEqual(listed[f"everydayeval/{task.name}"], f"sha256:{digest}", task.name)

    def test_harbor_reads_the_folder_as_the_dataset(self):
        from harbor.models.dataset.manifest import DatasetManifest
        from harbor.models.task.task import Task
        from harbor.models.task.verifier_mode import task_has_any_shared_verifier

        manifest = DatasetManifest.from_toml_file(self.folder / "dataset.toml")

        self.assertEqual(manifest.dataset.name, "everydayeval/everydaybench")
        self.assertEqual(len(manifest.dataset.authors), 18)
        for directory in task_directories(self.folder):
            task = Task(directory)
            self.assertEqual(task.name, f"everydayeval/{directory.name}")
            self.assertFalse(task_has_any_shared_verifier(task.config), directory.name)

    def test_the_folder_is_run_relative_and_shares_no_file_with_the_store(self):
        page = (self.folder / "README.md").read_text()

        self.assertIn("judge's execution date", page)
        self.assertNotIn("2030-06-01", page)
        self.assertNotIn("{{", page)
        linked = [path for path in self.folder.rglob("*") if path.is_file() and path.stat().st_nlink > 1]
        self.assertEqual(linked, [])

    def test_the_folder_holds_no_readable_rubric_schema_or_check(self):
        for task in task_directories(self.folder):
            readable = {name for name in files_of(task / "tests") if not name.endswith(".enc")}
            self.assertEqual(readable, READABLE_IN_TESTS, task.name)
            # Harbor reads these itself, so they cannot be encoded.
            self.assertTrue((task / "task.toml").is_file())
            for step in ("research", "deliver"):
                self.assertTrue((task / "steps" / step / "instruction.md").is_file())
        self.assertEqual(self.report["encoded_judge_files"], len(list(self.folder.rglob("*.enc"))))


if __name__ == "__main__":
    unittest.main()
