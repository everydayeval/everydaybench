import json
from pathlib import Path


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _find_result_json(run_dir: Path) -> Path | None:
    candidates = sorted(run_dir.glob("**/result.json"))
    if not candidates:
        return None
    for path in candidates:
        data = _load_json(path)
        if "stats" in data:
            return path
    return candidates[0]


def print_summary(run_dir: Path) -> int:
    result_path = _find_result_json(run_dir)
    if result_path is None:
        print(f"ERROR: no result.json found under {run_dir}")
        return 1

    data = _load_json(result_path)
    stats = data.get("stats", {})
    print(f"result: {result_path}")
    print(f"trials: {stats.get('n_trials', 0)}")
    print(f"errors: {stats.get('n_errors', 0)}")

    for eval_name, eval_stats in (stats.get("evals") or {}).items():
        metrics = eval_stats.get("metrics") or []
        mean = metrics[0].get("mean") if metrics else None
        print(f"{eval_name}: mean={mean} trials={eval_stats.get('n_trials', 0)} errors={eval_stats.get('n_errors', 0)}")
    return 0
