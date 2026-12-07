#!/usr/bin/env python3
"""Write the folder that publishes EverydayBench to the Harbor registry.

    harbor_dataset.py FOLDER [--reference-date YYYY-MM-DD]

FOLDER receives the Harbor-ready tasks, a ``dataset.toml`` that lists them and
the ``README.md`` shown on the registry page. The dataset's name, version,
description and authors come from ``registry_entry/dataset.toml`` and the page
text from ``registry_entry/README.md``.

Calendar-dependent tasks remain run-relative in the published registry. Their
prompts use natural relative wording and their direct evaluators derive the
effective date when judging runs, so publishing does not freeze a date.

Harbor reads ``task.toml`` and the two step requests itself and the registry
stores their text, so those are readable in FOLDER. Everything under
``tests/`` (rubric, schema, checks) stays encoded and is decoded inside the
judging container.

To publish, log in once and upload the folder. It is private unless you add
``--public``:

    harbor auth login
    harbor publish FOLDER

Anyone with access then runs the benchmark without this repository:

    harbor run -d everydayeval/everydaybench --agent <agent> --model <model> \\
        --n-attempts 1 --agent-setup-timeout-multiplier 3 --resume-trajectory
"""

from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib

from runtime_templates import (
    DATASET_FILES,
    DATASET_MANIFEST,
    dataset_info,
    materialize_suite,
    parse_reference_date,
    resolve_text,
)
import task_encoding
from task_encoding import SUITE, canary_for, task_directories

MANIFEST_NAME = "dataset.toml"
README_NAME = "README.md"
# Harbor starts judging with tests/test.sh. In a published task that is the
# script below, which decodes the folder and then runs the task's own script.
ENTRY_SCRIPT = "test.sh"
JUDGING_SCRIPT = "judging.sh"
DECODER = Path(task_encoding.__file__).resolve()
# Harbor replaces this with each task's content digest when it syncs the folder.
DIGEST_NOT_SET = "sha256:" + "0" * 64


def encode_judge_files(folder: Path) -> int:
    """Encode what each task hands to the judge. Returns the files encoded.

    Only ``tests/`` can be encoded: Harbor copies it into the judging container
    without reading it. The entry script, the decoder and the canary are added
    readable, because they run before anything is decoded.
    """
    encoded = 0
    for task in task_directories(folder):
        tests = task / "tests"
        (tests / ENTRY_SCRIPT).rename(tests / JUDGING_SCRIPT)
        encoded += task_encoding.encode_folder(tests, canary_for(task.name))
        shutil.copyfile(DATASET_FILES / ENTRY_SCRIPT, tests / ENTRY_SCRIPT)
        (tests / ENTRY_SCRIPT).chmod(0o755)
        shutil.copyfile(DECODER, tests / DECODER.name)
    return encoded


def write_dataset(folder: Path, reference_date: date) -> dict[str, object]:
    """Write the publishable folder and return what it holds."""
    info = dataset_info()
    organisation = info["name"].split("/")[0]
    # The folder outlives this command, so it shares no file with the stored suite.
    materialize_suite(SUITE, folder, reference_date, link=False)
    encoded = encode_judge_files(folder)
    tasks = [f"{organisation}/{task.name}" for task in task_directories(folder)]

    entries = "".join(
        f'\n[[tasks]]\nname = "{name}"\ndigest = "{DIGEST_NOT_SET}"\n' for name in tasks
    )
    manifest = folder / MANIFEST_NAME
    manifest.write_text(
        DATASET_MANIFEST.read_text(encoding="utf-8").rstrip("\n") + "\n" + entries,
        encoding="utf-8",
    )
    page, _, _ = resolve_text(
        (DATASET_FILES / README_NAME).read_text(encoding="utf-8"), reference_date
    )
    (folder / README_NAME).write_text(page, encoding="utf-8")

    # Harbor computes the digests itself, so they are the ones it will publish.
    synced = subprocess.run(
        [sys.executable, "-m", "harbor.cli.main", "sync", str(folder)],
        capture_output=True,
        text=True,
        check=False,
    )
    if synced.returncode != 0:
        raise RuntimeError(
            "harbor sync failed. Run this command with uv run, which provides Harbor.\n"
            + (synced.stderr or synced.stdout).strip()
        )
    listed = tomllib.loads(manifest.read_text(encoding="utf-8")).get("tasks") or []
    digests = {entry["name"]: entry["digest"] for entry in listed}
    not_set = sorted(name for name in tasks if digests.get(name, DIGEST_NOT_SET) == DIGEST_NOT_SET)
    if sorted(digests) != sorted(tasks) or not_set:
        raise RuntimeError(
            f"{manifest} does not list every task with its digest"
            + (f": {', '.join(not_set[:5])}" if not_set else "")
        )
    return {
        "dataset": info["name"],
        "version": info.get("version"),
        "tasks": len(tasks),
        "build_reference_date": reference_date.isoformat(),
        "date_policy": "judge_execution_date",
        "encoded_judge_files": encoded,
        "folder": str(folder),
    }


def main(arguments: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("folder", type=Path, help="Folder to create; it must not exist yet")
    parser.add_argument(
        "--reference-date",
        default=date.today().isoformat(),
        help="Compatibility build date; task semantics use the judge execution date",
    )
    args = parser.parse_args(arguments)
    report = write_dataset(args.folder.resolve(), parse_reference_date(args.reference_date))
    print(json.dumps(report, indent=2))
    print(
        f"\nThe task requests in {report['folder']} are readable; the judge files are"
        f" encoded. To publish:\n  harbor auth login\n  harbor publish {report['folder']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
