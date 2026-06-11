import subprocess
from datetime import datetime
from pathlib import Path

from .harbor_cmd import build_harbor_run_command, quote_command


def task_id_from_path(path: Path) -> str:
    return path.name.rstrip("/")


def make_run_id(*, env: str, agent: str, model: str | None) -> str:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    model_part = model.replace("/", "-").replace(":", "-") if model else "default"
    return f"{timestamp}-{env}-{agent}-{model_part}"


def make_output_dir(output_root: Path, role: str, path: Path, run_id: str) -> Path:
    task_part = task_id_from_path(path) if path.name != "tasks" else "all-tasks"
    return output_root / role / task_part / run_id


def run_harbor(args) -> int:
    path = args.path.resolve()
    output_root = args.output_root.resolve()
    run_id = make_run_id(env=args.env, agent=args.agent, model=args.model)
    output_dir = make_output_dir(output_root, args.run_role, path, run_id)
    job_name = args.job_name or f"{args.run_role}-{task_id_from_path(path)}-{args.env}-{args.agent}"

    cmd = build_harbor_run_command(
        env=args.env,
        agent=args.agent,
        model=args.model,
        path=path,
        output_dir=output_dir,
        n=args.n,
        concurrency=args.concurrency,
        job_name=job_name,
        task_names=args.task_name,
        export_traces=args.export_traces,
        force_build=args.force_build,
        debug=args.debug,
    )

    print(quote_command(cmd))
    if args.dry_run:
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(cmd)
    return completed.returncode
