import base64
import hashlib
import json
import stat
import subprocess
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SUITE_TOOLS = ROOT / "task_tools"
sys.path.insert(0, str(SUITE_TOOLS))

import task_encoding  # noqa: E402
import verify_suite  # noqa: E402
from runtime_templates import materialize_suite  # noqa: E402

STORED = ROOT / "tasks"
TASK = "task-research02-go-to-the-uspto"


class EncodingTests(unittest.TestCase):
    def test_the_format_is_cocoabench_s(self):
        canary = task_encoding.canary_for("task-example")

        self.assertEqual(canary, "2a4570c6f28ada4e")
        self.assertEqual(len(task_encoding.derive_key(canary, 97)), 97)
        # XOR with the repeated SHA-256 digest of the canary, then Base64.
        digest = hashlib.sha256(canary.encode()).digest()
        content = b"a request longer than one digest, so the key repeats" * 2
        expected = bytes(byte ^ digest[index % 32] for index, byte in enumerate(content))
        self.assertEqual(
            task_encoding.encode_bytes(content, canary), base64.b64encode(expected).decode()
        )

    def test_text_and_binary_files_round_trip(self):
        for content in ("request with unicode: café\n".encode(), bytes(range(256)) * 3, b""):
            encoded = task_encoding.encode_bytes(content, "0123456789abcdef")
            self.assertEqual(task_encoding.decode_bytes(encoded, "0123456789abcdef"), content)

    def test_encoded_text_does_not_show_the_original(self):
        encoded = task_encoding.encode_bytes(b"Find five waterproof backpacks", "0123456789abcdef")

        self.assertNotIn("backpack", encoded)
        self.assertRegex(encoded, r"^[A-Za-z0-9+/=]+$")


class StoredSuiteTests(unittest.TestCase):
    def test_every_task_file_outside_the_image_folder_is_encoded(self):
        report = task_encoding.validate_suite(STORED)

        self.assertEqual(report["tasks"], 77)
        self.assertEqual(report["scheme"], "cocoabench-xor-sha256-base64-v1")
        for task in task_encoding.task_directories(STORED):
            self.assertEqual(
                (task / "canary.txt").read_text(), task_encoding.canary_for(task.name)
            )
            for path in task.rglob("*"):
                if not path.is_file() or "__pycache__" in path.parts:
                    continue
                relative = path.relative_to(task)
                if relative.parts[0] == "environment" or relative.name == "canary.txt":
                    continue
                self.assertEqual(path.suffix, ".enc", f"{task.name}/{relative}")
            # The image definition and the shared judge code stay readable.
            self.assertTrue((task / "environment" / "Dockerfile").is_file())

    def test_the_published_description_matches_the_store(self):
        described = json.loads((SUITE_TOOLS / "ENCRYPTION.json").read_text())
        report = task_encoding.validate_suite(STORED)

        self.assertEqual(described["scheme"], report["scheme"])
        self.assertEqual(described["task_count"], report["tasks"])
        self.assertEqual(described["encoded_file_count"], report["encoded_files"])

    def test_the_manifest_describes_the_decoded_files(self):
        stored = json.loads((SUITE_TOOLS / "SUITE_MANIFEST.json").read_text())

        self.assertEqual(verify_suite.build_manifest(), stored)

    def test_one_file_can_be_read_without_decoding_the_suite(self):
        request = task_encoding.read_task_file(STORED / TASK, "steps/research/instruction.md")

        self.assertIn(b"Google Patents", request)


class FolderRoundTripTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.scratch = Path(scratch.name)
        self.readable = self.scratch / "readable"
        task = self.readable / "task-example"
        (task / "environment").mkdir(parents=True)
        (task / "tests" / "data").mkdir(parents=True)
        (task / "task.toml").write_text('schema_version = "1.4"\n')
        (task / "environment" / "Dockerfile").write_text("FROM scratch\n")
        (task / "tests" / "test.sh").write_text("#!/bin/sh\necho ok\n")
        (task / "tests" / "test.sh").chmod(0o755)
        (task / "tests" / "data" / "picture.bin").write_bytes(bytes(range(256)))

    def test_encode_then_decode_gives_back_every_file_and_mode(self):
        stored = self.scratch / "stored"
        self.assertEqual(task_encoding.encode_suite(self.readable, stored), 3)

        task = stored / "task-example"
        self.assertEqual(
            sorted(path.relative_to(task).as_posix() for path in task.rglob("*") if path.is_file()),
            ["canary.txt", "environment/Dockerfile", "task.toml.enc",
             "tests/data/picture.bin.enc", "tests/test.sh.enc"],
        )
        self.assertEqual((task / "environment" / "Dockerfile").read_text(), "FROM scratch\n")
        self.assertNotIn("schema_version", (task / "task.toml.enc").read_text())
        self.assertEqual(task_encoding.validate_suite(stored)["encoded_files"], 3)

        decoded = self.scratch / "decoded"
        self.assertEqual(task_encoding.decode_suite(stored, decoded), 3)
        for path in self.readable.rglob("*"):
            if path.is_file():
                copy = decoded / path.relative_to(self.readable)
                self.assertEqual(copy.read_bytes(), path.read_bytes())
                self.assertEqual(stat.S_IMODE(copy.stat().st_mode), stat.S_IMODE(path.stat().st_mode))
        self.assertFalse((decoded / "task-example" / "canary.txt").exists())

    def test_a_readable_file_left_in_the_store_is_reported(self):
        stored = self.scratch / "stored"
        task_encoding.encode_suite(self.readable, stored)
        (stored / "task-example" / "tests" / "notes.md").write_text("rubric notes")

        with self.assertRaisesRegex(ValueError, "tests/notes.md is stored without encoding"):
            task_encoding.validate_suite(stored)
        with self.assertRaisesRegex(ValueError, "stored without encoding"):
            task_encoding.decode_suite(stored, self.scratch / "decoded")

    def test_a_canary_from_another_task_is_refused(self):
        stored = self.scratch / "stored"
        task_encoding.encode_suite(self.readable, stored)
        (stored / "task-example").rename(stored / "task-renamed")

        with self.assertRaisesRegex(ValueError, "does not belong to this task"):
            task_encoding.validate_suite(stored)

    def test_a_decoded_copy_for_editing_shares_no_file_with_the_store(self):
        stored = self.scratch / "stored"
        task_encoding.encode_suite(self.readable, stored)
        decoded = self.scratch / "decoded"
        task_encoding.decode_suite(stored, decoded)

        (decoded / "task-example" / "environment" / "Dockerfile").write_text("FROM edited\n")

        self.assertEqual(
            (stored / "task-example" / "environment" / "Dockerfile").read_text(), "FROM scratch\n"
        )


class EncodedFolderTests(unittest.TestCase):
    """One folder encoded in place, as the judge files of a published task are."""

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.folder = Path(scratch.name) / "tests"
        (self.folder / "data").mkdir(parents=True)
        (self.folder / "judging.sh").write_text("#!/bin/sh\necho ok\n")
        (self.folder / "judging.sh").chmod(0o755)
        (self.folder / "data" / "picture.bin").write_bytes(bytes(range(256)))

    def test_encoding_leaves_only_encodings_and_the_canary(self):
        encoded = task_encoding.encode_folder(self.folder, "a canary")

        names = sorted(path.relative_to(self.folder).as_posix() for path in self.folder.rglob("*") if path.is_file())
        self.assertEqual(encoded, 2)
        self.assertEqual(names, ["canary.txt", "data/picture.bin.enc", "judging.sh.enc"])
        self.assertNotIn("echo ok", (self.folder / "judging.sh.enc").read_text())

    def test_decoding_writes_every_file_and_mode_beside_its_encoding(self):
        task_encoding.encode_folder(self.folder, "a canary")
        (self.folder / "test.sh").write_text("stored readable\n")

        decoded = task_encoding.decode_folder(self.folder)

        self.assertEqual(decoded, 2)
        self.assertEqual((self.folder / "judging.sh").read_text(), "#!/bin/sh\necho ok\n")
        self.assertEqual(stat.S_IMODE((self.folder / "judging.sh").stat().st_mode), 0o755)
        self.assertEqual((self.folder / "data" / "picture.bin").read_bytes(), bytes(range(256)))
        self.assertEqual((self.folder / "test.sh").read_text(), "stored readable\n")
        self.assertTrue((self.folder / "judging.sh.enc").is_file())

    def test_a_folder_that_cannot_be_decoded_is_refused(self):
        with self.assertRaisesRegex(ValueError, "canary.txt is missing"):
            task_encoding.decode_folder(self.folder)

        (self.folder / "canary.txt").write_text("a canary")
        with self.assertRaisesRegex(ValueError, "holds no encoded files"):
            task_encoding.decode_folder(self.folder)

        (self.folder / "judging.sh.enc").write_text("not base64 !")
        with self.assertRaisesRegex(ValueError, "judging.sh.enc cannot be decoded"):
            task_encoding.decode_folder(self.folder)

    def test_a_folder_is_not_encoded_twice(self):
        task_encoding.encode_folder(self.folder, "a canary")

        with self.assertRaisesRegex(ValueError, "already in stored form"):
            task_encoding.encode_folder(self.folder, "a canary")


class RunCopyTests(unittest.TestCase):
    def test_a_run_gets_readable_task_files_and_no_stored_form(self):
        with tempfile.TemporaryDirectory() as scratch:
            runtime = Path(scratch) / "suite"
            materialize_suite(STORED, runtime, date(2030, 6, 1), [TASK])
            names = sorted(
                path.relative_to(runtime / TASK).as_posix()
                for path in (runtime / TASK).rglob("*")
                if path.is_file() and "everydaybench_harness" not in path.parts
            )

            self.assertIn("task.toml", names)
            self.assertIn("steps/research/instruction.md", names)
            self.assertIn("tests/task_spec.json", names)
            self.assertFalse([name for name in names if name.endswith(".enc")])
            self.assertNotIn("canary.txt", names)
            mode = (runtime / TASK / "tests" / "test.sh").stat().st_mode
            self.assertTrue(mode & stat.S_IXUSR)
        # Nothing readable was written back into the store.
        self.assertFalse((STORED / TASK / "task.toml").exists())

    def test_the_command_line_validates_the_store(self):
        completed = subprocess.run(
            [sys.executable, str(SUITE_TOOLS / "task_encoding.py"), "validate"],
            capture_output=True, text=True,
        )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(json.loads(completed.stdout)["tasks"], 77)


if __name__ == "__main__":
    unittest.main()
