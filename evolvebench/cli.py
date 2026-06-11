import argparse
import sys
from pathlib import Path

from . import images, rejudge, results, runs, tasks, visualize


def _add_tasks_parser(subparsers: argparse._SubParsersAction) -> None:
    tasks_parser = subparsers.add_parser("tasks", help="Task template and check commands.")
    task_subparsers = tasks_parser.add_subparsers(dest="task_command", required=True)

    init_parser = task_subparsers.add_parser("init", help="Create a new task from template.")
    init_parser.add_argument("task_dir", type=Path)
    init_parser.add_argument("--force", action="store_true")

    check_parser = task_subparsers.add_parser("check", help="Check one task directory.")
    check_parser.add_argument("task_dir", type=Path)

    review_parser = task_subparsers.add_parser("review", help="Run reviewer checks on one task directory.")
    review_parser.add_argument("task_dir", type=Path)


def _add_run_parser(subparsers: argparse._SubParsersAction) -> None:
    run_parser = subparsers.add_parser("run", help="Run tasks through Harbor.")
    run_subparsers = run_parser.add_subparsers(dest="run_role", required=True)

    for role in ("curator", "reviewer", "experiment"):
        parser = run_subparsers.add_parser(role, help=f"Run a {role} Harbor job.")
        parser.add_argument("path", type=Path, help="Task directory or tasks root.")
        parser.add_argument("--env", choices=("docker", "modal"), default="docker")
        parser.add_argument("--agent", required=True)
        parser.add_argument("--model")
        parser.add_argument("--n", type=int, default=1)
        parser.add_argument("--concurrency", type=int)
        parser.add_argument("--job-name")
        parser.add_argument("--task-name", action="append", default=[])
        parser.add_argument("--output-root", type=Path, default=Path("runs"))
        parser.add_argument("--export-traces", action="store_true")
        parser.add_argument("--force-build", action="store_true")
        parser.add_argument("--dry-run", action="store_true")
        parser.add_argument("--debug", action="store_true")


def _add_results_parser(subparsers: argparse._SubParsersAction) -> None:
    results_parser = subparsers.add_parser("results", help="Read Harbor run outputs.")
    results_subparsers = results_parser.add_subparsers(dest="results_command", required=True)

    summary_parser = results_subparsers.add_parser("summary", help="Print a compact result summary.")
    summary_parser.add_argument("run_dir", type=Path)


def _add_images_parser(subparsers: argparse._SubParsersAction) -> None:
    images_parser = subparsers.add_parser("images", help="Harness image helper commands.")
    image_subparsers = images_parser.add_subparsers(dest="images_command", required=True)

    show_parser = image_subparsers.add_parser("show-task-base", help="Show a task Dockerfile base image.")
    show_parser.add_argument("task_dir", type=Path)

    set_parser = image_subparsers.add_parser("set-task-base", help="Set a task Dockerfile base image.")
    set_parser.add_argument("task_dir", type=Path)
    set_parser.add_argument("--image", required=True)

    build_parser = image_subparsers.add_parser("build-local", help="Build the local harness image.")
    build_parser.add_argument("--tag", default=images.LOCAL_HARNESS_IMAGE)
    build_parser.add_argument("--dry-run", action="store_true")


def _add_rejudge_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("rejudge", help="Rejudge a saved agent run.")
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--judge-model", required=True)
    parser.add_argument("--judge-mode", default="agentic_llm")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output-dir", type=Path)


def _add_visualize_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("visualize", help="Create local trace viewer HTML.")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="eb")
    subparsers = parser.add_subparsers(dest="command", required=True)
    _add_tasks_parser(subparsers)
    _add_run_parser(subparsers)
    _add_results_parser(subparsers)
    _add_images_parser(subparsers)
    _add_rejudge_parser(subparsers)
    _add_visualize_parser(subparsers)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "tasks":
        if args.task_command == "init":
            return tasks.init_task(args.task_dir, force=args.force)
        if args.task_command == "check":
            return tasks.check_task(args.task_dir)
        if args.task_command == "review":
            return tasks.review_task(args.task_dir)

    if args.command == "run":
        return runs.run_harbor(args)

    if args.command == "results":
        if args.results_command == "summary":
            return results.print_summary(args.run_dir)

    if args.command == "images":
        if args.images_command == "show-task-base":
            return images.show_task_base(args.task_dir)
        if args.images_command == "set-task-base":
            return images.set_task_base(args.task_dir, args.image)
        if args.images_command == "build-local":
            return images.build_local(args.tag, dry_run=args.dry_run)

    if args.command == "rejudge":
        return rejudge.rejudge(args)

    if args.command == "visualize":
        return visualize.write_run_visualizer(args.run_dir, args.output)

    raise AssertionError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    sys.exit(main())
