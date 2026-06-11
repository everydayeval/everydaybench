from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def _redact_secret_text(text: str) -> str:
    text = re.sub(r"sk-[A-Za-z0-9_*.-]{8,}", "sk-[REDACTED]", text)
    return text


def _load_trajectory(logs_dir: Path) -> tuple[str, list[dict], str]:
    trajectory_path = logs_dir / "trajectory.json"
    if not trajectory_path.exists():
        return "", [], ""

    data = json.loads(trajectory_path.read_text())
    steps = data.get("steps") or []
    conversation = []

    for step in steps:
        message = step.get("message")
        if not isinstance(message, str) or not message.strip():
            continue
        source = step.get("source")
        role = "assistant" if source == "agent" else "user"
        conversation.append({"role": role, "content": _redact_secret_text(message)})

    task_result = ""
    for message in reversed(conversation):
        if message["role"] == "assistant":
            task_result = _redact_secret_text(message["content"])
            break

    summary = f"Loaded {len(steps)} trajectory step(s)."
    return task_result, conversation, summary


def _load_codex_log(path: Path) -> tuple[str, list[dict], str, str]:
    conversation = []
    tool_lines = []
    last_assistant = ""
    errors = []
    status = "unknown"

    for line in path.read_text(errors="replace").splitlines():
        line = line.strip()
        if not line or not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue

        event_type = event.get("type", "")
        # Codex 0.146+ reports through item.completed rather than the older
        # agent.message events. Handling only the old shape parses a modern log
        # into an empty result: no assistant text, no conversation, status
        # "unknown" -- which downstream reads as an agent that produced nothing.
        if event_type == "item.completed" and isinstance(event.get("item"), dict):
            item = event["item"]
            item_type = item.get("type")
            if item_type == "agent_message":
                text = item.get("text") or ""
                if isinstance(text, str) and text.strip():
                    last_assistant = _redact_secret_text(text.strip())
                    conversation.append({"role": "assistant", "content": last_assistant})
            elif item_type == "command_execution":
                command = item.get("command") or "command_execution"
                tool_lines.append(str(command)[:500])
        elif event_type in {"agent.message", "assistant.message"}:
            text = event.get("message") or event.get("content") or ""
            if isinstance(text, str) and text.strip():
                last_assistant = _redact_secret_text(text.strip())
                conversation.append({"role": "assistant", "content": last_assistant})
        elif event_type == "user.message":
            text = event.get("message") or event.get("content") or ""
            if isinstance(text, str) and text.strip():
                conversation.append(
                    {"role": "user", "content": _redact_secret_text(text.strip())}
                )
        elif event_type in {"tool.call", "function_call", "shell.call"}:
            name = event.get("name") or event.get("tool") or event_type
            args = event.get("arguments") or event.get("input") or {}
            tool_lines.append(f"{name}({str(args)[:200]})")
        elif event_type == "turn.failed":
            status = "failed"
            error = event.get("error") or {}
            message = error.get("message") if isinstance(error, dict) else str(error)
            if message:
                errors.append(_redact_secret_text(message))
        elif event_type == "error":
            message = event.get("message")
            if message:
                errors.append(_redact_secret_text(str(message)))

    if last_assistant:
        status = "success"
    elif status == "unknown" and errors:
        status = "failed"

    summary_parts = []
    if tool_lines:
        summary_parts.append("\n".join(tool_lines[-60:]))
    if errors:
        summary_parts.append("Errors:\n" + "\n".join(errors[-10:]))

    return last_assistant, conversation, "\n\n".join(summary_parts), status


def _load_text_log(logs_dir: Path) -> tuple[str, list[dict], str, str]:
    codex_log = logs_dir / "codex.txt"
    if codex_log.exists():
        return _load_codex_log(codex_log)

    for path in sorted(logs_dir.glob("*.txt")):
        text = path.read_text(errors="replace").strip()
        if text:
            return _redact_secret_text(text[-4000:]), [], f"Loaded text log: {path.name}", "success"
    return "", [], "", "unknown"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent-logs", default="/logs/agent")
    parser.add_argument("--output", default="/logs/agent/agent_result.json")
    args = parser.parse_args()

    logs_dir = Path(args.agent_logs)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    task_result, conversation, execution_summary = _load_trajectory(logs_dir)
    status = "success" if task_result else "unknown"
    if not task_result:
        task_result, conversation, execution_summary, status = _load_text_log(logs_dir)

    output_path.write_text(
        json.dumps(
            {
                "status": status,
                "task_result": task_result,
                "conversation": conversation,
                "execution_summary": execution_summary,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
