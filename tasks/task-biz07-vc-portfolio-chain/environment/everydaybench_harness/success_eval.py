from __future__ import annotations

import html
import hashlib
import importlib.util
import inspect
import json
import os
import platform
import re
import subprocess
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

STATUSES = {"satisfied", "not_satisfied", "not_checked", "error"}
GROUNDING_AUDIT_SCHEMA_VERSION = "grounding-audit-v1"
SCORER_AUDIT_SCHEMA_VERSION = "scorer-audit-v1"
OFFICIAL_PASS_REWARD_THRESHOLD = 0.85
OFFICIAL_PASS_MIN_COMPONENT_SCORE = 3.0
# Each task is two agent turns. Harbor shows the verifier only tests/, so a run
# carries a verbatim copy of both step instructions there for the judge.
STEP_INSTRUCTIONS = (
    Path("steps") / "research" / "instruction.md",
    Path("steps") / "deliver" / "instruction.md",
)
DELIVERY_PREAMBLE = (
    "You have already completed the task above in this conversation. "
    "Now record the result of that work as the requested output files."
)


def _official_pass_rule(reward: float, components: dict[str, Any]) -> tuple[bool, float | None]:
    """Apply the benchmark's score-based pass rule.

    A task passes when its overall reward is at least 0.85 and every scored
    rubric component is at least 3. Criterion-level evaluation status remains
    available separately for diagnosis; it is not the benchmark pass label.
    """
    scores = [
        float(component["score"])
        for component in components.values()
        if isinstance(component, dict) and isinstance(component.get("score"), (int, float))
    ]
    if len(scores) != len(components) or not scores:
        return False, None
    minimum = min(scores)
    return (
        float(reward) >= OFFICIAL_PASS_REWARD_THRESHOLD
        and minimum >= OFFICIAL_PASS_MIN_COMPONENT_SCORE
    ), minimum


def _call_grounding_adapter(adapter, spec: dict[str, Any], batches: list[dict[str, Any]], *, action_text: str):
    """Call task-local wrappers while keeping one official grounding policy.

    Older encrypted-suite guards expose the historical ``(spec, batches, *,
    run_judge=True)`` signature. Newer adapters accept ``action_text``. This
    forwards the optional evidence only when the installed wrapper declares
    that it can receive it.
    """
    parameters = inspect.signature(adapter).parameters.values()
    accepts_action_text = any(
        parameter.name == "action_text" or parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in parameters
    )
    kwargs = {"action_text": action_text} if accepts_action_text else {}
    return adapter(spec, batches, **kwargs)

# Every fetch path is bounded, but the judge's own LLM client was not: a stalled
# connection blocked one task for 48 minutes until the driver's task timeout killed
# it. Tolerable once in 78; not tolerable across the ~1,000-evaluation threshold
# sweep, where a few hangs cost hours and look like nothing at all.
# The benchmark's judging model. Task files always set JUDGE_MODEL; this is the
# value used when the judge runs without one.
DEFAULT_JUDGE_MODEL = "gpt-5.4"
# Keep judge sampling deterministic at the client boundary. Providers may still
# have nondeterministic kernels, so the value is recorded in every call trace.
JUDGE_TEMPERATURE = 0

JUDGE_HTTP_TIMEOUT_SECONDS = float(os.environ.get("JUDGE_HTTP_TIMEOUT_SECONDS", "300"))
JUDGE_HTTP_MAX_RETRIES = int(os.environ.get("JUDGE_HTTP_MAX_RETRIES", "3"))
EVALUATION_AUDIT_SCHEMA_VERSION = "evaluation-audit-v1"
FETCH_USER_AGENT = "Mozilla/5.0 EverydayBench/1.0"
FETCH_TIMEOUT_SECONDS = 20
FETCH_MAX_BYTES = 250_000
# The window the judge reads of any one source. At 5 000 this was the single
# largest false-deduction cause: a 2.2 MB CSV reached the judge as 0.23% of the
# file, so rows the execution agent had read correctly were reported as absent.
# The artifact lookup tool covers the extreme cases; this widens the ordinary one.
FETCH_EXCERPT_CHARS = 10_000
FETCH_RELEVANT_CHUNK_CHARS = 2_000
FETCH_RELEVANT_CHUNK_TOP_K = 6
# A 12k head-only cut lost the end of every long report, which is where a report
# states what it concluded: a 32,329-byte readiness audit reached the judge as its
# first 12,000 characters and nothing else. Measured over 19 rubric calls, 11.8% of
# artifacts were truncated while the total budget was never approached, so the
# per-file cap was the binding constraint and the total had room to give.
SCORER_ARTIFACT_FILE_CHARS = 24_000
SCORER_ARTIFACT_TOTAL_CHARS = 60_000
# Of a truncated file, the share kept from the head; the rest comes from the tail.
SCORER_ARTIFACT_HEAD_SHARE = 0.6
AUDIT_RESPONSE_HEADERS = (
    "content-type",
    "content-length",
    "content-language",
    "etag",
    "last-modified",
    "cache-control",
)


def _finding(cid: str, status: str, detail: str, observed: Any = None) -> dict:
    return {"criterion_id": cid, "status": status, "detail": detail, "observed": observed}


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _json_sha256(value: Any) -> str:
    canonical = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return _sha256_bytes(canonical.encode("utf-8"))


def _file_sha256(path: Path) -> str | None:
    return _sha256_bytes(path.read_bytes()) if path.is_file() else None


def _load_module(path: Path):
    spec = importlib.util.spec_from_file_location(f"success_eval_{path.parent.name}", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _agent_text(result: dict) -> str:
    value = result.get("task_result")
    if isinstance(value, str) and value.strip():
        return value
    for message in reversed(result.get("conversation") or []):
        if isinstance(message, dict) and message.get("role") == "assistant":
            value = message.get("content")
            if isinstance(value, str) and value.strip():
                return value
    return ""


def _summary(result: dict, output_path: Path) -> tuple[dict | None, str, str | None]:
    if output_path.is_file():
        try:
            value = _load_json(output_path)
            return (value, "output-file", None) if isinstance(value, dict) else (None, "output-file", "summary root is not an object")
        except Exception as exc:
            return None, "output-file", f"{type(exc).__name__}: {exc}"
    text = _agent_text(result)
    pattern = re.compile(r"===\s*FILE:\s*summary\.json\s*===\s*(.*?)\s*===\s*END FILE\s*===", re.I | re.S)
    matches = list(pattern.finditer(text))
    for match in reversed(matches):
        try:
            value = json.loads(match.group(1).strip())
            if isinstance(value, dict):
                return value, "agent-file-block", None
        except json.JSONDecodeError:
            pass
    return None, "missing", "no parseable /output/summary.json"


def _schema_report(summary: dict | None, schema: dict) -> dict:
    if summary is None:
        return {"valid": False, "errors": ["summary missing"]}
    try:
        import jsonschema

        # ``$schema`` is a JSON Schema dialect declaration, not task outcome
        # content.  Agents sometimes include it as harmless root-level metadata
        # when emitting an otherwise valid summary.  Validate a shallow copy so
        # the captured artifact remains immutable, and keep nested ``$schema``
        # keys plus every other additional property subject to the task schema.
        summary_for_validation = dict(summary)
        summary_for_validation.pop("$schema", None)
        validator = jsonschema.Draft202012Validator(schema, format_checker=jsonschema.FormatChecker())
        errors = sorted(
            validator.iter_errors(summary_for_validation),
            key=lambda e: list(e.absolute_path),
        )
        rendered = []
        for error in errors[:30]:
            path = ".".join(str(x) for x in error.absolute_path) or "$"
            rendered.append(f"{path}: {error.message}")
        return {"valid": not errors, "errors": rendered}
    except Exception as exc:
        return {"valid": False, "errors": [f"schema evaluator error: {type(exc).__name__}: {exc}"]}


def _scorer_artifact_evidence(output_root: Path, outcome_path: Path) -> list[dict]:
    evidence = []
    remaining = SCORER_ARTIFACT_TOTAL_CHARS
    text_suffixes = {
        ".txt", ".md", ".csv", ".tsv", ".html", ".htm", ".css", ".js", ".json",
        # Execution/proof artifacts: a run log is often the ONLY evidence that a
        # program was actually executed and what it printed. Excluding these made
        # judges report "no captured output shown" for outputs that were on disk.
        ".log", ".out", ".err", ".text", ".yaml", ".yml", ".xml", ".ini", ".cfg",
        ".py", ".sh", ".ics", ".srt", ".sql",
    }
    for path in sorted(output_root.rglob("*")):
        if not path.is_file() or path == outcome_path or remaining <= 0:
            continue
        record = {
            "path": f"/output/{path.relative_to(output_root).as_posix()}",
            "bytes": path.stat().st_size,
            "sha256": _file_sha256(path),
        }
        is_text = path.suffix.casefold() in text_suffixes
        if not is_text and path.stat().st_size <= SCORER_ARTIFACT_FILE_CHARS:
            # Unknown/absent suffix (e.g. `.velato`): sniff for decodable text so
            # small proof artifacts are not silently dropped.
            try:
                raw = path.read_bytes()
                raw.decode("utf-8")
                is_text = b"\x00" not in raw
            except (OSError, UnicodeDecodeError):
                is_text = False
        if is_text:
            try:
                text = path.read_text(errors="replace")
            except OSError:
                text = ""
            budget = min(SCORER_ARTIFACT_FILE_CHARS, remaining)
            if len(text) <= budget:
                excerpt, truncated = text, False
            else:
                # Keep both ends. A report's conclusions live at the bottom, and a
                # head-only window hid them from the only stage that grades them.
                head = int(budget * SCORER_ARTIFACT_HEAD_SHARE)
                tail = budget - head
                omitted = len(text) - head - tail
                excerpt = (
                    text[:head]
                    + f"\n\n[... {omitted} characters omitted from the middle ...]\n\n"
                    + text[-tail:]
                )
                truncated = True
            record["text_excerpt"] = excerpt
            record["excerpt_truncated"] = truncated
            remaining -= len(excerpt)
        elif path.suffix.casefold() == ".xlsx":
            # Formula cells saved without a result are calculated, so the scorer
            # reads the values a person sees on opening the workbook.
            try:
                from .workbook_values import workbook_text

                rendered = workbook_text(path)
            except Exception:
                rendered = ""
            if rendered:
                # The workbook is the deliverable itself, so it may use the
                # remaining aggregate evidence budget rather than the normal
                # per-text-file cap.
                excerpt = rendered[:remaining]
                record["text_excerpt"] = excerpt
                record["excerpt_truncated"] = len(rendered) > len(excerpt)
                remaining -= len(excerpt)
        evidence.append(record)
    return evidence


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _safe_response_headers(headers: Any) -> dict[str, str]:
    result = {}
    for name in AUDIT_RESPONSE_HEADERS:
        value = headers.get(name) if headers is not None else None
        if value is not None:
            result[name] = str(value)
    return result


class _AuditRedirectHandler(urllib.request.HTTPRedirectHandler):
    def __init__(self):
        super().__init__()
        self.redirect_chain: list[dict] = []

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self.redirect_chain.append(
            {
                "status_code": int(code),
                "from_url": req.full_url,
                "to_url": newurl,
            }
        )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _claim_tokens(claims: list[str] | None) -> set[str]:
    tokens = set()
    for claim in claims or []:
        for token in re.findall(r"[A-Za-z0-9_.:+%-]{2,}|[\u3040-\u30ff\u3400-\u9fff]{2,}", claim):
            tokens.add(token.casefold())
    return tokens


def _relevant_chunks(text: str, claims: list[str] | None) -> list[dict]:
    tokens = _claim_tokens(claims)
    if not tokens or not text:
        return []
    candidates = []
    step = FETCH_RELEVANT_CHUNK_CHARS // 2
    for start in range(0, len(text), step):
        chunk = text[start:start + FETCH_RELEVANT_CHUNK_CHARS]
        if not chunk:
            break
        folded = chunk.casefold()
        matched = sorted(token for token in tokens if token in folded)
        if matched:
            candidates.append({
                "start": start,
                "end": start + len(chunk),
                "score": len(matched),
                "matched_tokens": matched[:30],
                "text": chunk,
            })
    candidates.sort(key=lambda item: (-item["score"], item["start"]))
    selected = []
    for candidate in candidates:
        if any(
            candidate["start"] < item["end"] and item["start"] < candidate["end"]
            for item in selected
        ):
            continue
        selected.append(candidate)
        if len(selected) >= FETCH_RELEVANT_CHUNK_TOP_K:
            break
    return selected


def _document_evidence(
    raw: bytes,
    content_type: str,
    claims: list[str] | None = None,
    *,
    include_retrieval_corpus: bool = False,
) -> dict:
    captured_sha256 = hashlib.sha256(raw).hexdigest()
    if "pdf" in content_type.lower() or raw.startswith(b"%PDF"):
        return {
            "page_title": None,
            "excerpt": "[PDF fetched; binary text not extracted]",
            "relevant_excerpts": [],
            "captured_content_sha256": captured_sha256,
            "normalized_text_sha256": None,
        }
    decoded = raw.decode("utf-8", errors="replace")
    title_match = re.search(r"<title[^>]*>(.*?)</title>", decoded, flags=re.I | re.S)
    page_title = None
    if title_match:
        page_title = html.unescape(re.sub(r"<[^>]+>", " ", title_match.group(1)))
        page_title = re.sub(r"\s+", " ", page_title).strip() or None
    text = re.sub(r"<(script|style|noscript)[^>]*>.*?</\1>", " ", decoded, flags=re.I | re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(re.sub(r"\s+", " ", text)).strip()
    result = {
        "page_title": page_title,
        "excerpt": text[:FETCH_EXCERPT_CHARS],
        "relevant_excerpts": _relevant_chunks(text, claims),
        "captured_content_sha256": captured_sha256,
        "normalized_text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }
    if include_retrieval_corpus:
        # Private, in-memory retrieval input for record grounding. Callers that
        # leave the flag off keep the bounded trace.
        result["_retrieval_corpus"] = text
    return result


def _reader_fallback(
    url: str,
    primary: dict,
    started_clock: float,
    claims: list[str] | None = None,
    *,
    include_retrieval_corpus: bool = False,
) -> dict:
    if url.startswith("https://r.jina.ai/"):
        return primary
    adapter_url = f"https://r.jina.ai/{url}"
    request = urllib.request.Request(adapter_url, headers={"User-Agent": FETCH_USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=FETCH_TIMEOUT_SECONDS) as response:
            payload = response.read(FETCH_MAX_BYTES + 1)
            raw = payload[:FETCH_MAX_BYTES]
            content_type = response.headers.get("content-type", "")
            status_code = int(getattr(response, "status", response.getcode()))
            response_headers = _safe_response_headers(response.headers)
        return {
            "requested_url": url,
            "request_method": "GET",
            "started_at": primary.get("started_at"),
            "url": url,
            "final_url": url,
            "redirect_chain": primary.get("redirect_chain", []),
            "ok": True,
            "status_code": status_code,
            "content_type": content_type,
            "response_headers": response_headers,
            "captured_bytes": len(raw),
            "content_truncated": len(payload) > FETCH_MAX_BYTES,
            **_document_evidence(
                raw,
                content_type,
                claims,
                include_retrieval_corpus=include_retrieval_corpus,
            ),
            "evidence_adapter": {
                "type": "jina_reader_fallback",
                "adapter_url": adapter_url,
                "canonical_url": url,
            },
            "primary_fetch": {
                "ok": primary.get("ok"),
                "status_code": primary.get("status_code"),
                "final_url": primary.get("final_url"),
                "error": primary.get("error"),
                "captured_content_sha256": primary.get("captured_content_sha256"),
            },
            "completed_at": _utc_now(),
            "duration_ms": round((time.monotonic() - started_clock) * 1000),
        }
    except Exception as exc:
        result = dict(primary)
        result["reader_fallback"] = {
            "type": "jina_reader_fallback",
            "adapter_url": adapter_url,
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
        result["completed_at"] = _utc_now()
        result["duration_ms"] = round((time.monotonic() - started_clock) * 1000)
        return result


def _decompress(payload: bytes, headers: Any) -> bytes:
    """Undo Content-Encoding before any text decoding.

    Nothing here asked for compression, but CDNs return it anyway, and urllib
    does not undo it. The bytes then failed to decode and reached the judge as
    mojibake, which it reported as "page content is unreadable binary text" and
    scored as a claim the agent had not supported. westerndigital.com is one
    such host: it answers Content-Encoding: gzip to a request with no
    Accept-Encoding header at all.
    """
    encoding = ""
    try:
        encoding = (headers.get("Content-Encoding") or "").strip().lower()
    except Exception:
        return payload
    if not encoding or encoding == "identity":
        return payload
    try:
        if encoding in {"gzip", "x-gzip"}:
            import gzip
            return gzip.decompress(payload)
        if encoding == "deflate":
            import zlib
            try:
                return zlib.decompress(payload)
            except zlib.error:
                return zlib.decompress(payload, -zlib.MAX_WBITS)
        if encoding == "br":
            import brotli  # optional dependency
            return brotli.decompress(payload)
        if encoding == "zstd":
            import zstandard
            return zstandard.ZstdDecompressor().decompress(payload)
    except Exception:
        # A truncated body cannot be decompressed; keep the raw bytes so the
        # capture is still classified rather than crashing the fetch.
        return payload
    return payload


def _fetch(
    url: str,
    claims: list[str] | None = None,
    *,
    include_retrieval_corpus: bool = False,
) -> dict:
    started_at = _utc_now()
    started_clock = time.monotonic()
    redirect_handler = _AuditRedirectHandler()
    opener = urllib.request.build_opener(redirect_handler)
    request = urllib.request.Request(url, headers={"User-Agent": FETCH_USER_AGENT})
    base = {
        "requested_url": url,
        "request_method": "GET",
        "started_at": started_at,
    }
    try:
        with opener.open(request, timeout=FETCH_TIMEOUT_SECONDS) as response:
            payload = _decompress(response.read(FETCH_MAX_BYTES + 1), response.headers)
            truncated = len(payload) > FETCH_MAX_BYTES
            raw = payload[:FETCH_MAX_BYTES]
            content_type = response.headers.get("content-type", "")
            final_url = response.geturl()
            status_code = int(getattr(response, "status", response.getcode()))
            response_headers = _safe_response_headers(response.headers)
        primary = {
            **base,
            "url": url,
            "final_url": final_url,
            "redirect_chain": redirect_handler.redirect_chain,
            "ok": True,
            "status_code": status_code,
            "content_type": content_type,
            "response_headers": response_headers,
            "captured_bytes": len(raw),
            "content_truncated": truncated,
            **_document_evidence(
                raw,
                content_type,
                claims,
                include_retrieval_corpus=include_retrieval_corpus,
            ),
            "completed_at": _utc_now(),
            "duration_ms": round((time.monotonic() - started_clock) * 1000),
        }
        if "pdf" in content_type.casefold() or raw.startswith(b"%PDF"):
            return _reader_fallback(
                url,
                primary,
                started_clock,
                claims,
                include_retrieval_corpus=include_retrieval_corpus,
            )
        return primary
    except urllib.error.HTTPError as exc:
        payload = _decompress(exc.read(FETCH_MAX_BYTES + 1), getattr(exc, "headers", None))
        raw = payload[:FETCH_MAX_BYTES]
        content_type = exc.headers.get("content-type", "") if exc.headers else ""
        primary = {
            **base,
            "url": url,
            "final_url": exc.geturl(),
            "redirect_chain": redirect_handler.redirect_chain,
            "ok": False,
            "status_code": int(exc.code),
            "content_type": content_type,
            "response_headers": _safe_response_headers(exc.headers),
            "captured_bytes": len(raw),
            "content_truncated": len(payload) > FETCH_MAX_BYTES,
            **_document_evidence(
                raw,
                content_type,
                claims,
                include_retrieval_corpus=include_retrieval_corpus,
            ),
            "error": f"HTTPError: {exc}",
            "completed_at": _utc_now(),
            "duration_ms": round((time.monotonic() - started_clock) * 1000),
        }
        return _reader_fallback(
            url,
            primary,
            started_clock,
            claims,
            include_retrieval_corpus=include_retrieval_corpus,
        )
    except Exception as exc:
        primary = {
            **base,
            "url": url,
            "final_url": None,
            "redirect_chain": redirect_handler.redirect_chain,
            "ok": False,
            "status_code": None,
            "error": f"{type(exc).__name__}: {exc}",
            "completed_at": _utc_now(),
            "duration_ms": round((time.monotonic() - started_clock) * 1000),
        }
        return _reader_fallback(
            url,
            primary,
            started_clock,
            claims,
            include_retrieval_corpus=include_retrieval_corpus,
        )



def _create_chat_completion(client, **request):
    """Send one judge request to OpenRouter or to OpenAI itself.

    OpenRouter takes the output limit as ``max_tokens``. OpenAI's own endpoint
    calls it ``max_completion_tokens`` for its current models and rejects the
    older name, so the request is repeated once under that name.
    """
    try:
        return client.chat.completions.create(**request)
    except Exception as exc:
        if "max_tokens" not in request or "max_completion_tokens" not in str(exc):
            raise
        request["max_completion_tokens"] = request.pop("max_tokens")
        return client.chat.completions.create(**request)


def _openai_json(messages: list[dict], max_tokens: int = 3000) -> tuple[dict | None, dict]:
    if os.environ.get("JUDGE_BACKEND", "").strip().lower() == "codex_cli":
        prompt = "\n\n".join(f"{m.get('role','user').upper()}:\n{m.get('content','')}" for m in messages)
        try:
            completed = subprocess.run(
                ["codex", "exec", "--skip-git-repo-check", "--json", "--", prompt],
                text=True, capture_output=True, timeout=600,
            )
            texts = []
            for line in completed.stdout.splitlines():
                try: event = json.loads(line)
                except json.JSONDecodeError: continue
                if event.get("type") in {"agent.message", "assistant.message"}:
                    value = event.get("message") or event.get("content")
                    if isinstance(value, str): texts.append(value)
                item = event.get("item")
                if event.get("type") == "item.completed" and isinstance(item, dict) and item.get("type") == "agent_message" and isinstance(item.get("text"), str):
                    texts.append(item["text"])
            raw = texts[-1] if texts else ""
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.I | re.S)
            match = re.search(r"\{.*\}", cleaned, re.S)
            parsed = json.loads(match.group(0) if match else cleaned)
            return parsed, {"type": "codex_cli_call", "model": "codex-login", "raw_output": raw, "return_code": completed.returncode}
        except Exception as exc:
            return None, {"type": "codex_cli_error", "model": "codex-login", "error": f"{type(exc).__name__}: {exc}"}
    api_key = os.environ.get("OPENAI_API_KEY")
    model = os.environ.get("JUDGE_MODEL", DEFAULT_JUDGE_MODEL)
    if not api_key:
        return None, {"type": "missing_api_key", "model": model}
    try:
        import openai
        client = openai.OpenAI(api_key=api_key, base_url=os.environ.get("OPENAI_BASE_URL") or None,
                               timeout=JUDGE_HTTP_TIMEOUT_SECONDS,
                               max_retries=JUDGE_HTTP_MAX_RETRIES)
        json_mode = os.environ.get("JUDGE_JSON_OBJECT_MODE", "").strip().lower() in {
            "1", "true", "yes", "on",
        }
        response = _create_chat_completion(
            client, model=model, messages=messages, max_tokens=max_tokens,
            temperature=JUDGE_TEMPERATURE,
            **({"response_format": {"type": "json_object"}} if json_mode else {}),
        )
        raw = response.choices[0].message.content or ""
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.I | re.S)
        match = re.search(r"\{.*\}", cleaned, re.S)
        parsed = json.loads(match.group(0) if match else cleaned)
        return parsed, {"type": "llm_call", "model": model,
                        "temperature": JUDGE_TEMPERATURE,
                        "response_format": "json_object" if json_mode else None,
                        "raw_output": raw}
    except Exception as exc:
        return None, {"type": "llm_error", "model": model, "error": f"{type(exc).__name__}: {exc}"}


def _openai_json_tools(
    messages: list[dict],
    tools: list[dict],
    dispatch,
    max_tokens: int = 5000,
    max_rounds: int = 4,
) -> tuple[dict | None, dict]:
    """Chat loop that lets the judge call bounded lookup tools before answering.

    The excerpt a judge normally sees is a tiny window onto its source: a 2.2 MB
    CSV reached it as 5 000 characters, so a row that was demonstrably present
    read as "not shown on the page". Rather than raise the window for everyone,
    the judge may now ask for specific lines. Only the openai_api backend
    supports this; other backends fall back to the plain single-shot call.
    """
    if os.environ.get("JUDGE_BACKEND", "").strip().lower() != "openai_api":
        return _openai_json(messages, max_tokens=max_tokens)
    api_key = os.environ.get("OPENAI_API_KEY")
    model = os.environ.get("JUDGE_MODEL", DEFAULT_JUDGE_MODEL)
    if not api_key:
        return None, {"type": "missing_api_key", "model": model}
    calls_made = []
    try:
        import openai
        client = openai.OpenAI(api_key=api_key, base_url=os.environ.get("OPENAI_BASE_URL") or None,
                               timeout=JUDGE_HTTP_TIMEOUT_SECONDS,
                               max_retries=JUDGE_HTTP_MAX_RETRIES)
        json_mode = os.environ.get("JUDGE_JSON_OBJECT_MODE", "").strip().lower() in {
            "1", "true", "yes", "on",
        }
        json_mode_kwargs = (
            {"response_format": {"type": "json_object"}} if json_mode else {}
        )
        convo = list(messages)
        for _ in range(max_rounds):
            response = _create_chat_completion(
                client, model=model, messages=convo, tools=tools, tool_choice="auto",
                max_tokens=max_tokens, temperature=JUDGE_TEMPERATURE,
                **json_mode_kwargs,
            )
            choice = response.choices[0].message
            tool_calls = getattr(choice, "tool_calls", None)
            if not tool_calls:
                raw = choice.content or ""
                cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.I | re.S)
                match = re.search(r"\{.*\}", cleaned, re.S)
                parsed = json.loads(match.group(0) if match else cleaned)
                return parsed, {"type": "llm_call_with_tools", "model": model,
                                "temperature": JUDGE_TEMPERATURE,
                                "response_format": "json_object" if json_mode else None,
                                "raw_output": raw, "tool_calls": calls_made}
            convo.append({
                "role": "assistant", "content": choice.content,
                "tool_calls": [
                    {"id": c.id, "type": "function",
                     "function": {"name": c.function.name, "arguments": c.function.arguments}}
                    for c in tool_calls
                ],
            })
            for call in tool_calls:
                try:
                    arguments = json.loads(call.function.arguments or "{}")
                except json.JSONDecodeError:
                    arguments = {}
                result = dispatch(call.function.name, arguments)
                calls_made.append({"name": call.function.name, "arguments": arguments,
                                   "result_chars": len(str(result))})
                convo.append({"role": "tool", "tool_call_id": call.id,
                              "content": str(result)[:20_000]})
        # Out of rounds: ask once more with tools withheld so we still get JSON.
        response = _create_chat_completion(
            client, model=model, messages=convo, max_tokens=max_tokens,
            temperature=JUDGE_TEMPERATURE, **json_mode_kwargs)
        raw = response.choices[0].message.content or ""
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.I | re.S)
        match = re.search(r"\{.*\}", cleaned, re.S)
        parsed = json.loads(match.group(0) if match else cleaned)
        return parsed, {"type": "llm_call_with_tools", "model": model,
                        "temperature": JUDGE_TEMPERATURE,
                        "response_format": "json_object" if json_mode else None,
                        "raw_output": raw,
                        "tool_calls": calls_made, "tool_rounds_exhausted": True}
    except Exception as exc:
        return None, {"type": "llm_error", "model": model,
                      "error": f"{type(exc).__name__}: {exc}", "tool_calls": calls_made}


# The agent-visible outcome schema is a delivery contract, not a quality bar.
# It reached the rubric judge verbatim and dominated what the judge read: on
# task-health10-medication-cost-comparison it was 3524 of the 5111 instruction
# characters. The scorer already receives the same schema in structured form
# via `success_components`, `criterion_catalog` and `output_schema`, so the
# inline copy adds tokens and invites the judge to grade JSON shape -- which
# the schema layer has already decided -- instead of the work.
_OUTCOME_SCHEMA_BLOCK_RE = re.compile(
    r"\n*"
    r"(?:\#{1,6}[^\n]*schema[^\n]*\n+)?"          # e.g. "## Agent-visible Outcome JSON Schema"
    r"(?:[^\n]*summary\.json[^\n]*schema[^\n]*\n+)?"  # "Write `/output/summary.json` satisfying ..."
    r"<!--\s*OUTCOME_SCHEMA_START\s*-->.*?<!--\s*OUTCOME_SCHEMA_END\s*-->"
    r"[ \t]*\n?",
    re.IGNORECASE | re.DOTALL,
)


def _instruction_for_scorer(instruction: str) -> str:
    """Drop the inline outcome-schema block from the rubric judge's copy."""
    trimmed = _OUTCOME_SCHEMA_BLOCK_RE.sub("\n\n", instruction or "")
    return re.sub(r"\n{3,}", "\n\n", trimmed).strip()


def _score_components(
    spec: dict,
    instruction: str,
    summary: dict | None,
    findings: list[dict],
    artifact_evidence: list[dict] | None = None,
) -> tuple[dict, dict[str, dict], dict]:
    components = spec.get("components", [])
    scorer_ids = [c["id"] for c in spec["criteria"] if c["type"] == "scorer"]
    criterion_lookup = {c["id"]: c for c in spec["criteria"]}

    # Findings are regrouped under the component they belong to, and stripped of
    # criterion ids. The ids were an internal handle for the direct and grounding
    # layers; surfacing them invited the judge to reason about "SC04" as though it
    # were a separate thing to grade, and to echo ids back instead of judging the
    # work. What the rubric judge needs is the requirement text and its outcome.
    checks_by_component = {c["id"]: {"passed": [], "failed": [], "unverified": []}
                           for c in components}
    orphan_checks = {"passed": [], "failed": [], "unverified": []}
    grounding_by_component = {c["id"]: [] for c in components}
    orphan_grounding = []

    def _bucket(component_id):
        return checks_by_component.get(component_id, orphan_checks)

    for finding in findings:
        criterion = criterion_lookup.get(finding.get("criterion_id")) or {}
        if criterion.get("type") == "scorer":
            # Scorer criteria restate what the anchors already ask for. They are
            # judged from the anchors, not carried as a second checklist.
            continue
        if criterion.get("type") == "grounding":
            advisory = {
                "requirement": criterion.get("description") or "",
                "required": bool(criterion.get("required", True)),
                "aggregate_status": finding.get("status"),
                "record_counts": finding.get("observed") or {},
                "detail": str(finding.get("detail") or "").strip(),
            }
            grounding_by_component.get(
                criterion.get("component"), orphan_grounding
            ).append(advisory)
            continue
        bucket = _bucket(criterion.get("component"))
        requirement = criterion.get("description") or ""
        detail = str(finding.get("detail") or "").strip()
        observed = finding.get("observed")
        status = finding.get("status")
        # Only deterministic constraints remain hard checks. Grounding was split
        # above into proportional advisory context.
        kind = {"direct": "constraint"}.get(
            criterion.get("type"), criterion.get("type") or "check"
        )
        if status == "satisfied":
            # Carry the checker's own words, not just the requirement. Dropping them
            # cost the judge the corroboration that a claim was verified against the
            # real page: on task-software08 every component fell to 1/5 because, with the
            # confirmation text gone, the judge fell back on its own priors and called
            # correctly-grounded model names "invented-looking".
            entry = {"type": kind, "requirement": requirement}
            if detail: entry["confirmed"] = detail
            if observed not in (None, [], {}): entry["observed"] = observed
            bucket["passed"].append(entry)
        elif status in ("not_checked", "error"):
            # An evaluator crash is our failure, not the agent's, so it belongs with
            # the unknowns rather than the failures. Routed to `failed` it fed
            # adverse_components, which both capped the component at 4 and withdrew
            # the unknown floor -- charging the agent twice for our own breakage. Same
            # rule as not_checked: unknown is not false.
            reason = detail
            if status == "error":
                reason = (f"the check itself failed to run, so this requirement is unknown"
                          f" rather than unmet: {detail}" if detail else
                          "the check itself failed to run, so this requirement is unknown")
            bucket["unverified"].append(
                {"type": kind, "requirement": requirement, "reason": reason})
        else:
            entry = {"type": kind, "requirement": requirement, "outcome": detail}
            if observed not in (None, [], {}): entry["observed"] = observed
            bucket["failed"].append(entry)

    unverified_components = {
        cid for cid, b in checks_by_component.items() if b["unverified"]
    }
    adverse_components = {
        cid for cid, b in checks_by_component.items() if b["failed"]
    }

    scored_components = []
    for component in components:
        b = checks_by_component[component["id"]]
        entry = {
            "id": component["id"],
            "description": component.get("description", ""),
            "weight": component.get("weight"),
            "score_anchors": component.get("score_anchors", {}),
        }
        if b["passed"]:     entry["checks_passed"] = b["passed"]
        if b["failed"]:     entry["checks_failed"] = b["failed"]
        if b["unverified"]: entry["checks_unverified"] = b["unverified"]
        if grounding_by_component[component["id"]]:
            entry["grounding_advisory"] = grounding_by_component[component["id"]]
        scored_components.append(entry)

    # Per-component evidence alone lost something the old flat findings list carried:
    # a view of how the submission did overall. A component with no checks of its own
    # then had no corroboration at all, and the judge fell back on its priors -- on
    # task-software08 it scored every component 1-2/5 across three replicates, calling
    # correctly-grounded model names invented, while all 8 grounding records matched.
    # This restores that signal in aggregate, without reintroducing criterion ids.
    # Named static_check_summary: these are the deterministic and source-verified
    # checks that ran before the rubric judge, not the judge's own verification.
    n_passed = sum(len(b["passed"]) for b in checks_by_component.values()) + len(orphan_checks["passed"])
    n_failed = sum(len(b["failed"]) for b in checks_by_component.values()) + len(orphan_checks["failed"])
    n_unver = sum(len(b["unverified"]) for b in checks_by_component.values()) + len(orphan_checks["unverified"])
    all_grounding_advisories = [
        item
        for rows in grounding_by_component.values()
        for item in rows
    ] + orphan_grounding
    grounding_status_counts = {
        status: sum(item.get("aggregate_status") == status for item in all_grounding_advisories)
        for status in ("satisfied", "not_satisfied", "not_checked", "error")
    }

    prompt = {
        "task_instruction": _instruction_for_scorer(instruction),
        "submitted_outcome": summary,
        "submitted_artifact_evidence": artifact_evidence or [],
        "static_check_summary": {
            "checks_passed": n_passed,
            "checks_failed": n_failed,
            "checks_unverified": n_unver,
            "note": (
                "These are deterministic outcome constraints. They remain hard checks. "
                "Source grounding is reported separately as proportional advisory context."
            ),
        },
        "grounding_advisory_summary": {
            "criteria_total": len(all_grounding_advisories),
            "status_counts": grounding_status_counts,
            "note": (
                "Grounding diagnostics describe source support and coverage. They are not "
                "hard failed rubric requirements and do not mechanically cap a component."
            ),
        },
        "components": scored_components,
        "rules": [
            "Score every component from 1 to 5 against its own score_anchors and the submitted work.",
            "Use the full integer scale of 1, 2, 3, 4 or 5. The anchors define only 1, 3 and 5, but 2 and 4 are equally valid and should be used whenever they fit better than an anchor value.",
            "Use 5 when the 5-anchor is fully met. Use 4 when the work clearly exceeds the 3-anchor but falls short of the 5-anchor on a specific, nameable point. Use 3 when the 3-anchor describes the work, use 2 when the work is above the 1-anchor but misses most of what the 3-anchor asks, and use 1 only when the 1-anchor is actually met.",
            "Return a whole number. Never return 2.5, 3.5 or any fraction, and never avoid 2 and 4 simply because no anchor text is written for them.",
            "checks_passed and checks_failed are already-decided deterministic constraints about this component. Take them as settled fact and never re-argue them: a failed constraint cannot be treated as satisfied.",
            "grounding_advisory is diagnostic source-support context, not a hard failed rubric requirement. Use its record_counts and materiality proportionally: an isolated non-material miss may justify a small local reduction, while broad or central non-support may justify more.",
            "For grounding_advisory, partial_match is limited positive support rather than zero support; not_checked, source_access_blocked, and error are unknown rather than adverse. Do not lower a component for unknown grounding evidence.",
            "Do not automatically cap a component merely because a grounding advisory has aggregate_status not_satisfied. Explain any score reduction in terms of the affected claim's materiality to that component's anchors.",
            "A satisfied grounding advisory means the criterion's factual core was established by its cited sources and should be treated as verified even when it looks unfamiliar.",
            "Judge each component only from its own entry. A failure recorded under one component says nothing about any other.",
            "checks_unverified lists requirements that could not be checked because a source was blocked, unreachable or silent. Treat them as unknown rather than as failures, judge the component on the submitted work alone exactly as if the check had not existed, and never withhold points because something is unverified.",
            "Award 1 only when the component's 1-anchor is actually met, and name the anchor you matched.",
            "Do not give credit for unsupported external claims.",
            "Judge artifact-dependent qualities only from submitted_artifact_evidence or the recorded checks. If submitted_artifact_evidence is empty, the graded deliverable is submitted_outcome: judge every component from it, and do not lower a component merely because no separate artifact file was captured.",
            "overall_score must be the weighted mean of the component scores.",
        ],
        "output_schema": {
            "component_scores": {
                c["id"]: {
                    "score": "integer 1-5 (2 and 4 are valid)",
                    "matched_anchor": "1|2|3|4|5 - the anchor used, or the two anchors it sits between",
                    "reason": "short explanation grounded in this component's anchors and checks",
                }
                for c in components
            },
            "overall_score": "number 1-5",
        },
    }
    scorer_messages = [
        {"role": "system", "content": "You are the component rubric judge. Return JSON only."},
        {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
    ]
    # The record judge already retries an unparseable reply; the scorer did not,
    # so one malformed JSON response turned a whole task into an evaluator_error
    # and a reward of 0.0. Observed on task-research03, which scored 1.0 on the run
    # before and 0.0 on the next with no change to the submission. The token
    # ceiling is raised to match the record judge, since a reply cut off
    # mid-object is one way the parse fails.
    parsed, trace = _openai_json(scorer_messages, max_tokens=5000)
    if parsed is None and trace.get("type") not in {"missing_api_key"}:
        retry_parsed, retry_trace = _openai_json(scorer_messages, max_tokens=5000)
        trace["first_attempt"] = {k: v for k, v in trace.items() if k != "first_attempt"}
        trace["retried_after_unparseable_reply"] = True
        if retry_parsed is not None:
            parsed, trace = retry_parsed, {**retry_trace, "retried_after_unparseable_reply": True,
                                           "first_attempt": trace["first_attempt"]}
    canonical_prompt = json.dumps(prompt, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    trace["audit_schema_version"] = SCORER_AUDIT_SCHEMA_VERSION
    trace["audit_recorded_at"] = _utc_now()
    trace["judge_input"] = prompt
    trace["judge_input_sha256"] = hashlib.sha256(canonical_prompt.encode("utf-8")).hexdigest()
    if parsed is None:
        findings_out = {cid: _finding(cid, "not_checked" if trace.get("type") == "missing_api_key" else "error", trace.get("error", "rubric judge unavailable")) for cid in scorer_ids}
        return {"component_scores": {}, "overall_score": 0.0}, findings_out, trace
    component_scores = parsed.get("component_scores", {}) if isinstance(parsed, dict) else {}
    if not component_scores and isinstance(parsed, dict):
        # Some judge replies place the components at the TOP LEVEL rather than under
        # "component_scores". Missing that silently defaulted every component to the
        # 1-point anchor: one observed task scored 3.4/5 in its own raw reply but was
        # recorded as 1.0 across the board (reward 0.68 -> 0.20). Accept that shape.
        recovered = {
            component["id"]: parsed[component["id"]]
            for component in components
            if isinstance(parsed.get(component["id"]), dict) and "score" in parsed[component["id"]]
        }
        if recovered:
            component_scores = recovered
            trace["component_scores_recovered_from_top_level"] = True
    if not component_scores:
        # Never fabricate 1s out of an unparseable reply - say so instead.
        trace["component_scores_missing"] = True
        findings_out = {cid: _finding(cid, "not_checked", "rubric judge returned no component scores") for cid in scorer_ids}
        return {"component_scores": {}, "overall_score": 0.0}, findings_out, trace
    # A component whose only hard-constraint findings are `not_checked` may not be scored
    # below the 3 anchor: the pipeline's own rule is that not_checked means unknown, not
    # false. Without this, a blocked fetch is charged twice - once as not_checked, then
    # again as a 1/2 on the component that depended on it.
    # Backstop for the same rule, because stating it in the prompt was not enough: the
    # judge obeyed the OLD rule text ("may prevent full credit"), so the floor has to
    # hold independently. A component with no adverse finding cannot be pushed below
    # the 3 anchor by an unknown, whether the unknown is its own or imported from
    # another component.
    def _floor_for(component_id: str) -> float:
        if component_id in adverse_components:
            return 1.0
        if component_id in unverified_components:
            return 3.0
        return 1.0

    # The mirror of the floor applies only to deterministic constraints. The
    # grounding advisory is intentionally proportional and carries no mechanical
    # cap. A failed hard constraint still needs a mechanical consequence because
    # rule text alone did not hold: previously, a failed criterion
    # alone did not hold: 4 of the 81 components carrying a not_satisfied
    # finding were still scored 5 (task-leisure01 item_records, task-shop02
    # variant_scoped_price_and_ratings, task-leisure04 candidate_selection,
    # task-travel08 city_metric_evidence). A 5 asserts the 5-anchor is fully met,
    # which cannot be true while a required check demonstrably failed. Capping
    # at 4 rather than lower keeps the judge free to say a component is strong
    # apart from the one failure.
    def _ceiling_for(component_id: str) -> float:
        if component_id in adverse_components:
            return 4.0
        return 5.0
    normalized = {}
    for component in components:
        item = component_scores.get(component["id"], {}) if isinstance(component_scores, dict) else {}
        if not isinstance(item, dict):
            trace.setdefault("malformed_component_scores", []).append(component["id"])
            item = {}
        try:
            # Whole-number 1-5 scale. Anchors are written for 1/3/5 but 2 and 4 are
            # first-class scores, so a fractional reply is rounded rather than kept.
            score = float(max(1, min(5, round(float(item.get("score"))))))
        except (TypeError, ValueError):
            score = 1.0
        floor = _floor_for(component["id"])
        if score < floor:
            trace.setdefault("not_checked_floor_applied", []).append(
                {"component": component["id"], "raw_score": score, "floored_to": floor}
            )
            score = floor
        ceiling = _ceiling_for(component["id"])
        if score > ceiling:
            trace.setdefault("not_satisfied_ceiling_applied", []).append(
                {"component": component["id"], "raw_score": score, "capped_to": ceiling}
            )
            score = ceiling
        normalized[component["id"]] = {
            "score": score,
            "matched_anchor": str(item.get("matched_anchor", "")),
            "criterion_ids": [
                criterion_id for criterion_id in item.get("criterion_ids", [])
                if isinstance(criterion_id, str)
            ] if isinstance(item.get("criterion_ids"), list) else [],
            "reason": str(item.get("reason", "")),
            "weight": float(component.get("weight", 1.0)),
        }
    total_weight = sum(x["weight"] for x in normalized.values()) or 1.0
    overall = sum(x["score"] * x["weight"] for x in normalized.values()) / total_weight
    # A scorer criterion is no longer a separate question for the judge: it restates
    # what its component's anchors already ask. Resolve it from the component score
    # so `status` keeps working for specs that still declare one.
    scorer = {}
    for cid in scorer_ids:
        criterion = criterion_lookup.get(cid) or {}
        component_id = criterion.get("component")
        scored = normalized.get(component_id)
        if scored is None:
            scorer[cid] = _finding(cid, "error", "scorer criterion has no scored component")
            continue
        # The component score already answers this criterion: meeting the 3-anchor
        # is the same bar the criterion described.
        met = scored["score"] >= 3
        scorer[cid] = _finding(
            cid,
            "satisfied" if met else "not_satisfied",
            f"resolved from component '{component_id}' scoring {int(scored['score'])}/5"
            f" against anchor {scored.get('matched_anchor') or 'n/a'}",
        )
    return {"component_scores": normalized, "overall_score": round(overall, 3)}, scorer, trace


def compose_step_instructions(research: str, deliver: str) -> str:
    """Return the request an agent received over its two turns as one text.

    The deliver turn opens with a sentence that only tells the agent its
    research is finished. The request itself is the research instruction
    followed by the delivery contract.
    """
    preamble, separator, contract = deliver.partition("\n\n")
    if preamble != DELIVERY_PREAMBLE or not separator:
        contract = deliver
    return research.rstrip() + "\n\n" + contract.lstrip()


def load_task_instruction(tests_dir: Path, spec: dict) -> str:
    """Load the request the judge scores the work against."""
    steps = [tests_dir / relative for relative in STEP_INSTRUCTIONS]
    if all(path.is_file() for path in steps):
        research, deliver = (path.read_text(encoding="utf-8") for path in steps)
        return compose_step_instructions(research, deliver)
    for single in (tests_dir.parent / "instruction.md", tests_dir / "instruction.md"):
        if single.is_file():
            return single.read_text(encoding="utf-8")
    if spec.get("instruction"):
        return spec["instruction"]
    # Scoring without the request would grade the work against nothing at all.
    raise FileNotFoundError(
        "no task instruction for the judge: expected "
        + " and ".join(str(path) for path in steps)
        + ". Materialize the suite before running it."
    )


def evaluate_task(result: dict, tests_dir: str | Path) -> dict:
    tests_dir = Path(tests_dir)
    task_dir = tests_dir.parent
    spec = _load_json(tests_dir / "task_spec.json")
    schema = _load_json(tests_dir / "outcome.schema.json")
    direct = _load_module(tests_dir / "direct_eval.py")
    instruction = load_task_instruction(tests_dir, spec)
    output_root = Path(os.environ.get("EVAL_OUTPUT_DIR", "/output"))
    output_path = output_root / Path(spec.get("output", {}).get("path", "/output/summary.json")).name
    summary, summary_source, summary_error = _summary(result, output_path)
    schema_report = _schema_report(summary, schema)

    direct_results = {}
    try:
        for item in direct.evaluate(summary or {}, output_root, result):
            direct_results[item["criterion_id"]] = item
    except Exception as exc:
        for criterion in spec["criteria"]:
            if criterion["type"] == "direct":
                direct_results[criterion["id"]] = _finding(criterion["id"], "error", f"direct evaluator crashed: {type(exc).__name__}: {exc}")

    if summary is None or not schema_report["valid"]:
        grounding_results = {c["id"]: _finding(c["id"], "not_checked", "grounding skipped because the outcome is missing or schema-invalid") for c in spec["criteria"] if c["type"] == "grounding"}
        grounding_trace = {
            "type": "grounding_skipped_invalid_outcome",
            "grounding_pipeline": "agentic_retry_advisory",
        }
    else:
        try:
            batches = direct.grounding_batches(summary)
            # There is one official grounding policy. Lazy import avoids the
            # intentional dependency from grounding back to shared helpers.
            from .grounding import ground_batches

            grounding_results, grounding_trace = _call_grounding_adapter(
                ground_batches,
                spec,
                batches,
                action_text=str(result.get("task_result") or ""),
            )
        except Exception as exc:
            grounding_results = {c["id"]: _finding(c["id"], "error", f"grounding adapter crashed: {type(exc).__name__}: {exc}") for c in spec["criteria"] if c["type"] == "grounding"}
            grounding_trace = {
                "type": "grounding_adapter_error",
                "grounding_pipeline": "agentic_retry_advisory",
                "error": f"{type(exc).__name__}: {exc}",
            }

    fixed = []
    for criterion in spec["criteria"]:
        if criterion["type"] == "direct":
            fixed.append(direct_results.get(criterion["id"], _finding(criterion["id"], "error", "direct evaluator omitted criterion")))
        elif criterion["type"] == "grounding":
            fixed.append(grounding_results.get(criterion["id"], _finding(criterion["id"], "error", "grounding evaluator omitted criterion")))

    if summary is None or not schema_report["valid"]:
        scorer_results = {c["id"]: _finding(c["id"], "not_checked", "rubric scoring skipped because the outcome is missing or schema-invalid") for c in spec["criteria"] if c["type"] == "scorer"}
        scoring = {"component_scores": {}, "overall_score": 0.0}
        scorer_trace = {"type": "rubric_skipped_invalid_outcome"}
    else:
        artifact_evidence = _scorer_artifact_evidence(output_root, output_path)
        scoring, scorer_results, scorer_trace = _score_components(
            spec,
            instruction,
            summary,
            fixed,
            artifact_evidence,
        )
    findings = []
    for criterion in spec["criteria"]:
        if criterion["type"] == "direct": item = direct_results.get(criterion["id"])
        elif criterion["type"] == "grounding": item = grounding_results.get(criterion["id"])
        else: item = scorer_results.get(criterion["id"])
        if item is None: item = _finding(criterion["id"], "error", "evaluator omitted criterion")
        item = dict(item); item["evaluator_type"] = criterion["type"]; item["required"] = bool(criterion.get("required", True)); item["component"] = criterion.get("component")
        findings.append(item)

    required = [f for f in findings if f["required"]]
    if any(f["status"] == "error" for f in findings) or any(e.startswith("schema evaluator error") for e in schema_report["errors"]): status = "evaluator_error"
    elif not schema_report["valid"] or any(f["status"] == "not_satisfied" for f in required): status = "failed"
    elif any(f["status"] == "not_checked" for f in required): status = "needs_review"
    else: status = "passed"
    overall = float(scoring.get("overall_score", 0.0))
    # An evaluator error means WE failed to check something, not that the agent
    # produced nothing. Zeroing a task whose components were actually scored
    # reports our own flakiness as agent failure: two tasks in one replay read
    # 0.00 while their components stood at 3/5/5/4 because the judge omitted one
    # scorer criterion. Keep the earned score and mark the task degraded instead;
    # only a genuinely unscored task still returns 0.
    scored_components = bool(scoring.get("component_scores")) and overall > 0.0
    # The rule above covers a PARTIAL evaluator failure, where the components were
    # still scored against real findings. A grounding adapter that crashed is not
    # that: the whole layer produced nothing, so the components were scored with
    # zero claims verified. Two tasks once returned reward 1.0 that way, with their
    # entire grounding layer dead and nothing in the score to show it. An
    # unreadable page is unaffected -- that is source_access_blocked, a deliberate
    # non-judged outcome that is held out of scoring rather than raised.
    grounding_crashed = (
        isinstance(grounding_trace, dict)
        and grounding_trace.get("type") == "grounding_adapter_error"
    )
    if status == "evaluator_error" and scored_components and not grounding_crashed:
        details_reward_note = "evaluator_error_with_scored_components"
        reward = max(0.0, min(1.0, overall / 5.0))
    else:
        details_reward_note = "grounding_adapter_crashed" if grounding_crashed else None
        reward = 0.0 if status == "evaluator_error" else max(0.0, min(1.0, overall / 5.0))
    audit_manifest = {
        "schema_version": EVALUATION_AUDIT_SCHEMA_VERSION,
        "recorded_at": _utc_now(),
        "pipeline": {
            "judge_type": "success_criteria_pipeline",
            "evaluator_module": "everydaybench_harness.success_eval",
            "evaluator_module_sha256": _file_sha256(Path(__file__)),
            "grounding_evaluator_module": "everydaybench_harness.grounding",
            "grounding_evaluator_module_sha256": _file_sha256(
                Path(__file__).with_name("grounding.py")
            ),
            "python_version": platform.python_version(),
            "judge_backend": os.environ.get("JUDGE_BACKEND", "openai_api") or "openai_api",
            "grounding_pipeline": "agentic_retry_advisory",
        },
        "task": {
            "task_id": spec.get("task_id"),
            "task_version": spec.get("version"),
            "instruction_sha256": hashlib.sha256(instruction.encode("utf-8")).hexdigest(),
            "task_spec_sha256": _file_sha256(tests_dir / "task_spec.json"),
            "outcome_schema_sha256": _file_sha256(tests_dir / "outcome.schema.json"),
            "direct_evaluator_sha256": _file_sha256(tests_dir / "direct_eval.py"),
        },
        "inputs": {
            "agent_result_sha256": _json_sha256(result),
            "submitted_outcome_sha256": _json_sha256(summary) if summary is not None else None,
            "summary_source": summary_source,
        },
    }
    # Coverage belongs NEXT TO the score, not inside it. A task that verified 41 of 728
    # records and one that verified 30 of 30 are not the same result even at identical
    # rewards, and unknowns no longer move the score at all - so how much was actually
    # checked has to be visible rather than implied.
    record_decisions = (grounding_trace or {}).get("record_decisions") or {}
    record_statuses = [
        (r.get("status") or r.get("verdict")) for r in record_decisions.values() if isinstance(r, dict)
    ]
    # "Verified" = we read the source and reached a verdict, whatever the verdict.
    # Only source_access_blocked means the claim was never actually checked.
    verified_records = sum(
        1 for s in record_statuses
        if s in {"matched", "partial_match", "not_matched", "supported", "contradicted"}
    )
    criteria_unverified = sum(1 for f in findings if f.get("status") == "not_checked")
    coverage = {
        "records_total": len(record_statuses),
        "records_verified": verified_records,
        "records_unverified": len(record_statuses) - verified_records,
        "record_coverage": round(verified_records / len(record_statuses), 3) if record_statuses else None,
        "criteria_total": len(findings),
        "criteria_unverified": criteria_unverified,
        "criteria_coverage": round((len(findings) - criteria_unverified) / len(findings), 3) if findings else None,
    }
    components = scoring.get("component_scores", {})
    passed, minimum_component_score = _official_pass_rule(reward, components)
    details = {"evaluation_status": status, "summary_source": summary_source, "summary_error": summary_error, "schema": schema_report, "criteria": findings, "components": components, "overall_score": overall, "coverage": coverage, "reward_note": details_reward_note, "audit_manifest": audit_manifest, "grounding_trace": grounding_trace, "scorer_trace": scorer_trace, "pass_rule": {"name": "reward-at-least-0.85-and-every-component-at-least-3", "reward_threshold": OFFICIAL_PASS_REWARD_THRESHOLD, "minimum_component_threshold": OFFICIAL_PASS_MIN_COMPONENT_SCORE, "minimum_component_score": minimum_component_score, "passed": passed}}
    feedback = f"status={status}; schema_valid={schema_report['valid']}; criteria=" + ", ".join(f"{f['criterion_id']}:{f['status']}" for f in findings)
    return {"passed": passed, "reward": reward, "feedback": feedback, "judge_type": "success_criteria_pipeline", "details": details, "judge_trajectory": [grounding_trace, scorer_trace]}
