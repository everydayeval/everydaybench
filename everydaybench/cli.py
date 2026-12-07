import argparse
from pathlib import Path

from . import results, visualize


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="everydaybench")
    subparsers = parser.add_subparsers(dest="command", required=True)

    results_parser = subparsers.add_parser("results", help="Read Harbor run outputs.")
    results_subparsers = results_parser.add_subparsers(dest="results_command", required=True)
    summary_parser = results_subparsers.add_parser(
        "summary", help="Print the pass rate and mean score of a Harbor run."
    )
    summary_parser.add_argument("run_dir", type=Path)
    summary_parser.add_argument(
        "--tasks", action="store_true", help="Also list the result of every task."
    )

    visualize_parser = subparsers.add_parser(
        "visualize", help="Create a local trace viewer for a Harbor run."
    )
    visualize_parser.add_argument("run_dir", type=Path)
    visualize_parser.add_argument("--output", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "results":
        return results.print_summary(args.run_dir, list_tasks=args.tasks)
    return visualize.write_run_visualizer(args.run_dir, args.output)


if __name__ == "__main__":
    raise SystemExit(main())
