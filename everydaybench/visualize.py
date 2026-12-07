from __future__ import annotations

import html
import json
import re
from pathlib import Path

from . import results


RAW_TEXT_LIMIT = 80000


def _read_text(path: Path | None, limit: int = RAW_TEXT_LIMIT) -> str:
    if path is None or not path.is_file():
        return ""
    text = path.read_text(errors="replace")
    if len(text) > limit:
        return text[:limit] + "\n\n[truncated]"
    return text


def _read_json(path: Path | None) -> object:
    if path is None or not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return {"error": f"Could not parse {path}"}


def _json_block(data: object) -> str:
    if data is None:
        return '<p class="muted">missing</p>'
    return f"<pre>{html.escape(json.dumps(data, indent=2, ensure_ascii=False))}</pre>"


def _text_block(text: str) -> str:
    if not text:
        return '<p class="muted">missing</p>'
    return f"<pre>{html.escape(text)}</pre>"


STEP_ORDER = ("research", "deliver")


def _steps(trial_dir: Path) -> list[Path]:
    """The folders holding each step's agent logs, in the order the steps ran."""
    steps = [path for path in (trial_dir / "steps").glob("*") if (path / "agent").is_dir()]
    steps.sort(key=lambda path: (
        STEP_ORDER.index(path.name) if path.name in STEP_ORDER else len(STEP_ORDER), path.name
    ))
    return steps or [trial_dir]


def _judged_dir(trial_dir: Path) -> Path:
    """The folder whose verifier holds the judge record: the deliver step."""
    judged = [step for step in _steps(trial_dir) if (step / "verifier" / "judge_runs.json").is_file()]
    return judged[-1] if judged else _steps(trial_dir)[-1]


def _safe_slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-")
    return slug or "trial"


def _agent_log_path(agent_dir: Path) -> Path | None:
    for name in ("qwen-code.txt", "codex.txt", "claude-code.txt"):
        path = agent_dir / name
        if path.is_file():
            return path
    text_logs = sorted(agent_dir.glob("*.txt"))
    return text_logs[0] if text_logs else None


def _extract_task_name(trial_dir: Path) -> str:
    result = _read_json(trial_dir / "result.json")
    if isinstance(result, dict) and result.get("task_name"):
        # Harbor reports a task as organisation/name; show the name.
        return str(result["task_name"]).rsplit("/", 1)[-1]
    config = _read_json(trial_dir / "config.json")
    if isinstance(config, dict):
        task = config.get("task") or {}
        if isinstance(task, dict) and task.get("path"):
            return Path(str(task["path"])).name
    name = trial_dir.name
    return name.split("__", 1)[0]


def _score_from_reward(reward: object) -> str:
    if isinstance(reward, dict) and "reward" in reward:
        return str(reward["reward"])
    return ""


def _first_judge_type(judge_runs: object) -> str:
    if isinstance(judge_runs, list) and judge_runs:
        first = judge_runs[0]
        if isinstance(first, dict):
            return str(first.get("judge_type") or "")
    return ""


def _agent_preview(agent_result: object) -> str:
    if not isinstance(agent_result, dict):
        return ""
    text = str(agent_result.get("task_result") or "").replace("\n", " ").strip()
    return text[:220]


def _trial_summary(run_dir: Path, trial_dir: Path, detail_href: str) -> dict:
    judged = _judged_dir(trial_dir)
    agent_dir = judged / "agent"
    verifier_dir = judged / "verifier"
    agent_result = _read_json(verifier_dir / "agent_result.json")
    reward = _read_json(verifier_dir / "reward.json")
    judge_runs = _read_json(verifier_dir / "judge_runs.json")
    judge_trajectory = _read_json(verifier_dir / "judge_trajectory.json")
    agent_log = _agent_log_path(agent_dir)
    outcome = results.trial_outcome(trial_dir)
    return {
        "task": _extract_task_name(trial_dir),
        "trial": trial_dir.name,
        "relative_path": str(trial_dir.relative_to(run_dir)),
        "detail_href": detail_href,
        "agent_log": str(agent_log.relative_to(run_dir)) if agent_log else "",
        "agent_result": "yes" if (verifier_dir / "agent_result.json").is_file() else "no",
        "judge_trace": "yes" if (verifier_dir / "judge_trajectory.json").is_file() else "no",
        "result": "pass" if outcome.passed else (outcome.reason or "not passed"),
        "score": _score_from_reward(reward),
        "judge_type": _first_judge_type(judge_runs),
        "judge_events": len(judge_trajectory) if isinstance(judge_trajectory, list) else 0,
        "preview": _agent_preview(agent_result),
    }


def _common_css() -> str:
    return """
    :root {
      color-scheme: light;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: #f7f7f4;
      color: #242424;
    }
    body { margin: 0; }
    header {
      position: sticky;
      top: 0;
      z-index: 1;
      background: #ffffff;
      border-bottom: 1px solid #d8d8d0;
      padding: 14px 20px;
    }
    main { padding: 18px 20px 28px; }
    h1 { font-size: 20px; margin: 0 0 4px; }
    h2 { font-size: 18px; margin: 0 0 12px; }
    h3 { font-size: 14px; margin: 0 0 6px; }
    a { color: #175ea8; }
    .path, .muted { color: #666; font-size: 12px; margin: 0 0 8px; }
    .toolbar { display: flex; gap: 10px; align-items: center; margin: 0 0 14px; }
    input {
      width: min(520px, 100%);
      padding: 8px 10px;
      border: 1px solid #c8c8c0;
      border-radius: 6px;
      font: inherit;
      background: #fff;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      background: #fff;
      border: 1px solid #d8d8d0;
      border-radius: 6px;
      overflow: hidden;
    }
    th, td {
      border-bottom: 1px solid #ecece6;
      padding: 8px 10px;
      vertical-align: top;
      text-align: left;
      font-size: 13px;
    }
    th { background: #f0f0eb; font-weight: 650; }
    tr:last-child td { border-bottom: 0; }
    .preview { max-width: 520px; color: #444; }
    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
      gap: 12px;
      align-items: start;
    }
    article {
      background: #fff;
      border: 1px solid #d8d8d0;
      border-radius: 6px;
      padding: 12px;
      min-width: 0;
    }
    pre {
      white-space: pre-wrap;
      overflow-wrap: anywhere;
      max-height: 620px;
      overflow: auto;
      margin: 0;
      font-size: 12px;
      line-height: 1.45;
    }
    """


def _agent_log_articles(run_dir: Path, trial_dir: Path) -> str:
    articles = []
    for step in _steps(trial_dir):
        agent_log = _agent_log_path(step / "agent")
        title = "Agent Raw Log" if step == trial_dir else f"Agent Raw Log: {step.name} step"
        articles.append(f"""
      <article>
        <h3>{html.escape(title)}</h3>
        <p class="path">{html.escape(str(agent_log.relative_to(run_dir) if agent_log else ""))}</p>
        {_text_block(_read_text(agent_log))}
      </article>""")
    return "".join(articles)


def _render_detail_page(run_dir: Path, trial_dir: Path, index_href: str) -> str:
    judged = _judged_dir(trial_dir)
    verifier_dir = judged / "verifier"
    rel = trial_dir.relative_to(run_dir)
    # Where the files below are, relative to the trial folder.
    at = "" if judged == trial_dir else judged.relative_to(trial_dir).as_posix() + "/"
    agent_result = _read_json(verifier_dir / "agent_result.json")
    reward = _read_json(verifier_dir / "reward.json")
    judge_summary = _read_json(verifier_dir / "judge_summary.json")
    judge_runs = _read_json(verifier_dir / "judge_runs.json")
    judge_trajectory = _read_json(verifier_dir / "judge_trajectory.json")
    feedback = _read_text(verifier_dir / "feedback.txt")
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(trial_dir.name)} - EverydayBench Trace</title>
  <style>{_common_css()}</style>
</head>
<body>
  <header>
    <h1>{html.escape(trial_dir.name)}</h1>
    <p class="path">{html.escape(str(rel))}</p>
    <p class="path"><a href="{html.escape(index_href)}">Back to run index</a></p>
  </header>
  <main>
    <div class="grid">{_agent_log_articles(run_dir, trial_dir)}
      <article>
        <h3>Agent Result</h3>
        <p class="path">{at}verifier/agent_result.json</p>
        {_json_block(agent_result)}
      </article>
      <article>
        <h3>Reward</h3>
        <p class="path">{at}verifier/reward.json</p>
        {_json_block(reward)}
      </article>
      <article>
        <h3>Judge Summary</h3>
        <p class="path">{at}verifier/judge_summary.json</p>
        {_json_block(judge_summary)}
      </article>
      <article>
        <h3>Judge Runs</h3>
        <p class="path">{at}verifier/judge_runs.json</p>
        {_json_block(judge_runs)}
      </article>
      <article>
        <h3>Judge Trajectory</h3>
        <p class="path">{at}verifier/judge_trajectory.json</p>
        {_json_block(judge_trajectory)}
      </article>
      <article>
        <h3>Feedback</h3>
        <p class="path">{at}verifier/feedback.txt</p>
        {_text_block(feedback)}
      </article>
    </div>
  </main>
</body>
</html>
"""


def _render_index(run_dir: Path, summaries: list[dict]) -> str:
    rows = []
    for item in summaries:
        haystack = " ".join(str(value) for value in item.values())
        rows.append(
            f"""
        <tr data-search="{html.escape(haystack.lower())}">
          <td><a href="{html.escape(item['detail_href'])}">{html.escape(item['task'])}</a></td>
          <td>{html.escape(item['result'])}</td>
          <td>{html.escape(item['score'])}</td>
          <td>{html.escape(item['judge_type'])}</td>
          <td>{html.escape(str(item['judge_events']))}</td>
          <td>{html.escape(item['agent_result'])}</td>
          <td>{html.escape(item['judge_trace'])}</td>
          <td class="preview">{html.escape(item['preview'])}</td>
          <td class="path">{html.escape(item['relative_path'])}</td>
        </tr>
            """
        )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>EverydayBench Trace Viewer</title>
  <style>{_common_css()}</style>
</head>
<body>
  <header>
    <h1>EverydayBench Trace Viewer</h1>
    <p class="path">{html.escape(str(run_dir))}</p>
  </header>
  <main>
    <div class="toolbar">
      <input id="filter" placeholder="Filter task, trial, score, judge type, preview">
      <span class="muted" id="count">{len(summaries)} trials</span>
    </div>
    <table>
      <thead>
        <tr>
          <th>Task</th>
          <th>Result</th>
          <th>Score</th>
          <th>Judge</th>
          <th>Judge Events</th>
          <th>Agent Result</th>
          <th>Judge Trace</th>
          <th>Preview</th>
          <th>Trial Path</th>
        </tr>
      </thead>
      <tbody id="rows">
        {''.join(rows)}
      </tbody>
    </table>
  </main>
  <script>
    const input = document.getElementById('filter');
    const rows = Array.from(document.querySelectorAll('tbody tr'));
    const count = document.getElementById('count');
    input.addEventListener('input', () => {{
      const q = input.value.trim().toLowerCase();
      let shown = 0;
      rows.forEach(row => {{
        const ok = !q || row.dataset.search.includes(q);
        row.style.display = ok ? '' : 'none';
        if (ok) shown += 1;
      }});
      count.textContent = `${{shown}} / {len(summaries)} trials`;
    }});
  </script>
</body>
</html>
"""


def write_run_visualizer(run_dir: Path, output: Path | None = None) -> int:
    run_dir = run_dir.resolve()
    output = output.resolve() if output else run_dir / "trace_viewer.html"
    asset_dir = output.parent / f"{output.stem}_files"
    trials = results.trial_dirs(run_dir)
    if not trials:
        print(f"ERROR: no Harbor trials found under {run_dir}")
        return 1

    output.parent.mkdir(parents=True, exist_ok=True)
    asset_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    used_names: set[str] = set()
    for index, trial_dir in enumerate(trials, start=1):
        base_name = f"{index:04d}-{_safe_slug(trial_dir.name)}.html"
        detail_name = base_name
        suffix = 2
        while detail_name in used_names:
            detail_name = base_name.replace(".html", f"-{suffix}.html")
            suffix += 1
        used_names.add(detail_name)
        detail_path = asset_dir / detail_name
        detail_path.write_text(
            _render_detail_page(
                run_dir,
                trial_dir,
                index_href=f"../{output.name}",
            )
        )
        summaries.append(
            _trial_summary(
                run_dir,
                trial_dir,
                detail_href=f"{asset_dir.name}/{detail_name}",
            )
        )

    output.write_text(_render_index(run_dir, summaries))
    print(f"Trace viewer: {output}")
    print(f"Detail pages: {asset_dir}")
    print(f"Trials: {len(trials)}")
    return 0
