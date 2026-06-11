"""Navigation hints for exact URLs cited by an execution agent.

The agent's turn-2 ``url: {...}`` lines are navigation hints, never evidence. A
validated hint may be passed to the claim-blind page retrieval agent, which
receives no evaluated claim, task instruction, or outcome JSON.
"""

from __future__ import annotations

import json
import re
from urllib.parse import urlsplit


MAX_ACTIONS = 12
MAX_INSTRUCTION_CHARS = 500
UNIVERSAL_RETRIEVAL_INSTRUCTION = (
    "Retrieve the meaningful publicly visible contents of this page. Dismiss a "
    "cookie or consent overlay using a close, reject, or necessary-only choice when "
    "available, and expand visible read-more or details controls needed to read "
    "the page."
)
_ACTION_LINE = re.compile(r"^url:\s*(\{.*\})\s*$", re.IGNORECASE)
_FORBIDDEN_ACTION = re.compile(
    r"\b(?:captcha|sign[ -]?in|log[ -]?in|password|checkout|purchase|pay(?:ment)?|"
    r"send request|submit)\b",
    re.IGNORECASE,
)


def parse_action_hints(text: str, cited_urls: set[str]) -> tuple[dict[str, str], list[dict]]:
    """Accept only bounded JSON lines whose URL exactly matches a cited URL."""
    accepted: dict[str, str] = {}
    rejected: list[dict] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.lower().lstrip().startswith("url:"):
            continue
        match = _ACTION_LINE.fullmatch(line.strip())
        if not match:
            rejected.append({"line": line_number, "reason": "malformed_action_line"})
            continue
        try:
            item = json.loads(match.group(1))
        except json.JSONDecodeError:
            rejected.append({"line": line_number, "reason": "invalid_json"})
            continue
        if not isinstance(item, dict) or set(item) != {"url", "instruction"}:
            rejected.append({"line": line_number, "reason": "invalid_action_shape"})
            continue
        url, instruction = item["url"], item["instruction"]
        if not isinstance(url, str) or url not in cited_urls or urlsplit(url).scheme != "https":
            rejected.append({"line": line_number, "reason": "url_not_exact_citation"})
            continue
        if (not isinstance(instruction, str) or not instruction.strip()
                or len(instruction) > MAX_INSTRUCTION_CHARS or "\n" in instruction):
            rejected.append({"line": line_number, "reason": "invalid_instruction"})
            continue
        if _FORBIDDEN_ACTION.search(instruction):
            rejected.append({"line": line_number, "reason": "unsafe_interaction"})
            continue
        if url in accepted:
            rejected.append({"line": line_number, "reason": "duplicate_url"})
            continue
        if len(accepted) >= MAX_ACTIONS:
            rejected.append({"line": line_number, "reason": "action_limit"})
            continue
        accepted[url] = instruction.strip()
    return accepted, rejected
