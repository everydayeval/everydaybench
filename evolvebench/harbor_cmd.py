import shlex
from pathlib import Path


def build_harbor_run_command(
    *,
    env: str,
    agent: str,
    path: Path,
    output_dir: Path,
    n: int,
    model: str | None = None,
    concurrency: int | None = None,
    job_name: str | None = None,
    task_names: list[str] | None = None,
    export_traces: bool = False,
    force_build: bool = False,
    debug: bool = False,
) -> list[str]:
    cmd = [
        "harbor",
        "run",
        "-e",
        env,
        "-a",
        agent,
        "-p",
        str(path),
        "-o",
        str(output_dir),
        "-n",
        str(n),
    ]
    if model:
        cmd.extend(["-m", model])
    if concurrency:
        cmd.extend(["--n-concurrent", str(concurrency)])
    if job_name:
        cmd.extend(["--job-name", job_name])
    for task_name in task_names or []:
        cmd.extend(["--task-name", task_name])
    if export_traces:
        cmd.append("--export-traces")
    if force_build:
        cmd.append("--force-build")
    if debug:
        cmd.append("--debug")
    return cmd


def quote_command(cmd: list[str]) -> str:
    return " ".join(shlex.quote(part) for part in cmd)
