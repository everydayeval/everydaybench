"""Official grounding path with bounded retrieval and agentic URL recovery.

This module is intentionally separate from success_eval.py.  It reuses the
existing HTTP/Jina capture and lexical chunk selector, and invokes Playwright
only when the HTTP evidence looks like an access shell or a client-rendered
document. Structured downloads and opaque archives use bounded download paths.
"""

from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import html
import io
import json
import os
import re
from decimal import Decimal, InvalidOperation
import urllib.request
import time
import zlib
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from .success_eval import (
    FETCH_EXCERPT_CHARS,
    _claim_tokens,
    _decompress,
    _openai_json_tools,
    _fetch,
    _finding,
    _json_sha256,
    _openai_json,
    _relevant_chunks,
    _utc_now,
)


BROWSER_TEXT_MAX_CHARS = 500_000
BROWSER_TIMEOUT_MS = 25_000
BROWSER_MAX_SCROLLS = 8
ARCHIVE_TIMEOUT_SECONDS = 35
DOWNLOAD_METADATA_MAX_BYTES = 2_000_000
DOWNLOAD_METADATA_DECOMPRESSED_MAX_BYTES = 4_000_000
ARCHIVE_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)
JUDGE_SOURCE_TEXT_MAX_CHARS = 12_000
JUDGE_EXPANDED_SOURCE_TEXT_MAX_CHARS = 24_000
JUDGE_EVIDENCE_MAX_CHARS = 90_000
JUDGE_PROMPT_MAX_CHARS = 100_000
# How many 2 000-char windows of a source the judge is shown. This, not the
# excerpt cap, is what actually bounds what it can see: relevant_evidence is
# built from these chunks and only falls back to the excerpt when retrieval
# returns nothing. At 5 windows a row outside the top-5 selection was invisible,
# and the judge reported it as absent from the page.
RETRIEVAL_TOP_K = 10
RETRIEVAL_EXPANDED_TOP_K = 15
JUDGE_GROUP_MAX_RECORDS = 8
JUDGE_GROUP_MAX_URLS = 20
JUDGE_GROUP_MAX_CHARS = 80_000
# A record normally carries a match quality.  The judge may also report that a
# nominally readable capture is actually incomplete because of an access or
# page-state obstacle that the capture classifier missed. A judge-reported
# page-access issue is normalized to source_access_blocked for
# downstream compatibility while its raw status is retained in the audit trace.
RECORD_VERDICTS = {
    "matched", "partial_match", "not_matched", "page_access_issue",
}
BLOCKED_VERDICT = "source_access_blocked"
JUDGE_ACCESS_VERDICT = "page_access_issue"
NOT_CHECKED_REASON_CODES = {BLOCKED_VERDICT, "unspecified"}
NOT_CHECKED_REASON_CLASSES = {
    BLOCKED_VERDICT: "runtime_access_limitation",
    "unspecified": "unclassified_limitation",
}


def _source_is_usable(source: dict) -> bool:
    """Rule-based access test, applied to the capture the judge would actually see.

    A literal `status_code != 200` test is wrong in both directions on real data:
    it misses 13 captures that return 200 with a challenge/JS/empty shell, and it
    falsely blocks 18 good ones served as 307/203/206. `ok` is the harness's own
    verdict on whether readable content came back, so it is the honest predicate.
    """
    if not source:
        return False
    # classify_capture is the authority on whether a page was readable: it has
    # already separated a client-routed 404 that rendered a real document from a
    # genuine miss. Where it says the page was read, the status line does not
    # get a second veto.
    status = source.get("status_code")
    rescued_404 = (
        status == 404
        and source.get("capture_classification") in _READABLE_CLASSIFICATIONS
    )
    # A page the classifier identified as a challenge, a denial or a miss is not
    # readable evidence however healthy its status line looks: a CAPTCHA returns
    # 200 with a body, and judging a claim against it produced both false
    # accusations and, worse, matches asserted from a bot-check page.
    if source.get("capture_classification") in _UNREADABLE_CLASSIFICATIONS:
        return False
    if not rescued_404:
        if source.get("ok") is False:
            return False
        if isinstance(status, int) and not 200 <= status < 400:
            return False
    return bool(str(source.get("relevant_evidence") or source.get("excerpt") or "").strip())


SYSTEM_CHROME_PATHS = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
)

# Browser startup is materially more expensive than a page navigation. A single
# grounding run can contain hundreds of exact public URLs (for example, course
# detail searches), so keep one browser process alive while retaining an
# isolated context for every URL below. This cache is process-local: neither
# cookies nor browser data are written to disk or shared between judge runs.
_SHARED_BROWSER_RUNTIME: dict[str, Any] = {}

_RETRIEVAL_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "can", "could", "did", "do", "does", "for", "from", "had", "has", "have",
    "if", "in", "into", "is", "it", "its", "may", "might", "must", "no", "not",
    "of", "on", "or", "our", "should", "so", "than", "that", "the", "their",
    "then", "there", "these", "they", "this", "those", "to", "up", "was", "we",
    "were", "when", "where", "which", "while", "will", "with", "would", "you",
    "your",
}

_VERIFICATION_RE = re.compile(
    r"captcha|verify (?:that )?you are human|checking your browser|bot or not|"
    r"security verification|challenge-platform|cf-chl-|recaptcha|hcaptcha",
    re.I,
)
_RECAPTCHA_DISCLOSURE_RE = re.compile(
    r"this site is protected by recaptcha(?:\s+and the Google Privacy Policy "
    r"and Terms of Service apply\.?)?",
    re.I,
)


def _has_verification_challenge(text: str) -> bool:
    """A standard reCAPTCHA form-footer notice is not a bot challenge."""
    return bool(_VERIFICATION_RE.search(_RECAPTCHA_DISCLOSURE_RE.sub("", text)))
_ACCESS_DENIED_RE = re.compile(
    r"access denied|request blocked|temporarily blocked|forbidden|"
    r"unusual (?:traffic|activity)|automated traffic|automated access|"
    r"too many requests",
    re.I,
)
# A page can return 200 with a tiny HTML shell whose ONLY job is to set a cookie
# and re-navigate via JavaScript; the <noscript> path points at a login page. Without
# JS this looks like a successful capture, so the browser fallback never fired and the
# judge graded a redirect stub. Confirmed on explorecourses.stanford.edu (341 URLs,
# 79% of all unusable captures in the 84-task run) - Playwright retrieves the real
# page fine, HTTP never can.
_JS_REDIRECT_SHELL_RE = re.compile(
    r"window\.location\.(?:replace|href|assign)|http-equiv=[\"']?refresh|"
    r"document\.cookie\s*=\s*[\"']\w*jsenabled|<noscript>[^<]{0,200}<meta",
    re.I,
)
_LOGIN_REDIRECT_URL_RE = re.compile(
    r"/(?:user/)?login\?(?:redirect|backurl)=|/idp/profile|/sso/|/signin\?|/account/signin",
    re.I,
)
_LOGIN_PAGE_TITLE_RE = re.compile(
    r"\b(?:sign\s*in|log\s*in|login|single\s+sign[- ]on|sso|authentication required)\b",
    re.I,
)

_JS_SHELL_RE = re.compile(
    r"enable javascript|javascript is required|please turn javascript on|"
    r"you need to enable javascript",
    re.I,
)
_NOT_FOUND_RE = re.compile(
    r"\b404\b.{0,80}(?:not found|page)|page not found|target url returned error 404|"
    r"the page you (?:requested|are looking for) (?:was not found|could not be found)",
    re.I | re.S,
)

_STRUCTURED_TEXT_EXTENSIONS = (
    ".json", ".geojson", ".csv", ".tsv", ".xml", ".yaml", ".yml", ".txt",
)
_STRUCTURED_TEXT_CONTENT_TYPES = (
    "application/json", "application/geo+json", "application/xml", "text/xml",
    "text/csv", "text/tab-separated-values", "text/plain", "application/yaml",
)
_BINARY_DOWNLOAD_EXTENSIONS = (
    ".zip", ".gz", ".tgz", ".tar", ".7z", ".rar", ".parquet", ".xlsx", ".pdf",
)
_BINARY_DOWNLOAD_CONTENT_TYPES = (
    "application/gzip", "application/x-gzip", "application/zip", "application/x-tar",
    "application/pdf", "application/vnd.openxmlformats-officedocument",
)


# Issue-5 fix: structured codes (HTS / patent / SKU) — alphanumerics with >=1
# internal separator and at least one digit. Matched on a normalized form so
# a cited "6912.00.4400" matches the page's "6912.00.44.00".
_IDENTIFIER_RE = re.compile(r"\b(?=[A-Za-z0-9]*\d)[A-Za-z0-9]+(?:[.\-/][A-Za-z0-9]+){1,}\b")


def _norm_identifier(value: str) -> str:
    return re.sub(r"[.\-/ ]", "", value).casefold()


def _is_login_shell(final_url: str | None, title: str | None) -> bool:
    """Detect auth redirects without mistaking a normal page's login link for content."""
    return bool(
        _LOGIN_REDIRECT_URL_RE.search(str(final_url or ""))
        or _LOGIN_PAGE_TITLE_RE.search(str(title or ""))
    )


def _is_structured_text_capture(capture: dict) -> bool:
    """Recognize text formats that browsers download rather than render.

    `text/plain` is deliberately not sufficient on its own. The reader fallback
    labels everything it extracts `text/plain; charset=utf-8`, so trusting the
    header alone made every reader-rendered HTML page look like a data endpoint:
    it matched this test, took the `bounded_structured_content` rung, and set
    needs_browser=False, so the browser was never tried and whatever the reader
    returned -- a cookie manifest, a nav bar -- became the evidence. That is 31
    of the 32 captures misclassified this way in two full runs, 24 of them at
    URLs with no file extension at all. A genuine data endpoint still qualifies
    through its extension, or through a content type that is specific enough to
    mean something on its own.
    """
    url_path = urlsplit(str(capture.get("final_url") or capture.get("requested_url") or "")).path.casefold()
    content_type = str(capture.get("content_type") or "").casefold()
    if url_path.endswith(_STRUCTURED_TEXT_EXTENSIONS):
        return True
    specific = tuple(v for v in _STRUCTURED_TEXT_CONTENT_TYPES if v != "text/plain")
    return any(content_type.startswith(value) for value in specific)


def _is_binary_download_capture(capture: dict) -> bool:
    """Identify opaque downloads for which DOM rendering cannot add evidence."""
    if _is_structured_text_capture(capture):
        return False
    url_path = urlsplit(str(capture.get("final_url") or capture.get("requested_url") or "")).path.casefold()
    content_type = str(capture.get("content_type") or "").casefold()
    return (
        url_path.endswith(_BINARY_DOWNLOAD_EXTENSIONS)
        or any(content_type.startswith(value) for value in _BINARY_DOWNLOAD_CONTENT_TYPES)
    )


def _identifiers_in(text: str) -> set[str]:
    return {_norm_identifier(m.group(0)) for m in _IDENTIFIER_RE.finditer(text or "")}


def _claim_features(claims: list[str] | None) -> dict[str, list[str]]:
    """Extract deterministic, explainable claim features for retrieval."""
    joined = "\n".join(str(claim) for claim in claims or [])
    folded_joined = joined.casefold()
    money = re.findall(r"(?:[$€£¥]\s?\d[\d,]*(?:\.\d+)?|\d[\d,]*(?:\.\d+)?\s?(?:USD|EUR|GBP|CNY|JPY))", joined, re.I)
    dates = re.findall(r"\b(?:19|20)\d{2}(?:[-/]\d{1,2}(?:[-/]\d{1,2})?)?\b", joined)
    numbers = re.findall(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?:%|\s?(?:GB|TB|MB|kg|km|mi|hours?|days?|tokens?))?", joined, re.I)
    model_like = re.findall(r"\b(?=[A-Za-z0-9_.+-]{3,}\b)(?=[A-Za-z0-9_.+-]*[A-Za-z])(?=[A-Za-z0-9_.+-]*\d)[A-Za-z0-9_.+-]+\b", joined)
    phrases = re.findall(r"[A-Za-z][A-Za-z0-9.+-]*(?:\s+[A-Za-z][A-Za-z0-9.+-]*){1,3}", joined)
    ordinary = re.findall(r"[A-Za-z0-9_.:+%-]{2,}|[\u3040-\u30ff\u3400-\u9fff]{2,}", joined)
    def unique(values: list[str]) -> list[str]:
        return list(dict.fromkeys(value.casefold().strip() for value in values if value.strip()))
    # A volatile count can change while the field identity remains stable. If a
    # claim says "review count: 6011" and the live page says "6,444 global
    # ratings", exact-value retrieval must still surface the current field so
    # the judge can report the disagreement. These are retrieval aliases only;
    # they never make the claim itself match.
    aliases: list[str] = []
    if "review" in folded_joined and re.search(r"\b(?:count|rating|ratings)\b", folded_joined):
        aliases.extend(("customer reviews", "global ratings", "out of 5 stars"))
    return {
        "identifiers": sorted(_identifiers_in(joined)),
        "money": unique(money),
        "dates": unique(dates),
        "numbers": unique(numbers),
        "models": unique(model_like),
        "phrases": unique(phrases),
        "aliases": unique(aliases),
        "tokens": [
            value for value in unique(ordinary)
            if value not in _RETRIEVAL_STOPWORDS
        ],
    }


def _structured_blocks(text: str) -> list[dict]:
    """Create provenance-bearing blocks from rendered text without another model."""
    if not text:
        return []
    raw_parts = re.split(r"\n\s*\n|\n|(?<=[.!?。！？])\s+(?=[A-Z0-9\u3400-\u9fff])", text)
    blocks: list[dict] = []
    cursor = 0
    section = None
    for raw in raw_parts:
        value = re.sub(r"\s+", " ", raw).strip()
        if not value:
            continue
        start = text.find(raw, cursor)
        if start < 0:
            start = cursor
        end = start + len(raw)
        cursor = end
        if len(value) <= 100 and len(value.split()) <= 12 and not re.search(r"[.!?。！？]$", value):
            section = value
        blocks.append({"start": start, "end": end, "section": section, "text": value})
    if len(blocks) == 1 and len(blocks[0]["text"]) > 1800:
        flat = blocks[0]["text"]
        blocks = [
            {"start": start, "end": min(start + 1400, len(flat)), "section": None, "text": flat[start:start + 1400]}
            for start in range(0, len(flat), 1200)
        ]
    return blocks


def _feature_present(text: str, feature: str, *, family: str | None = None) -> bool:
    # Issue-5 fix: identifiers match on a separator-normalized form, so a cited
    # "6912.00.4400" is found in a page rendering it as "6912.00.44.00".
    if family == "identifiers":
        return feature in _identifiers_in(text)
    folded = text.casefold()
    if re.fullmatch(r"\d[\d,]*(?:\.\d+)?", feature):
        # Decimal comparison keeps precision formatting from hiding the same
        # value (for example a claim's 130.0 versus a page's $130), without
        # allowing substring matches such as 130 inside 2130.
        try:
            expected = Decimal(feature.replace(",", ""))
        except InvalidOperation:
            return False
        for match in re.finditer(r"(?<![\d.])\d[\d,]*(?:\.\d+)?(?![\d.])", folded):
            try:
                if Decimal(match.group(0).replace(",", "")) == expected:
                    return True
            except InvalidOperation:
                continue
        return False
    return feature in folded


def _structured_relevant_chunks(text: str, claims: list[str] | None, *, top_k: int = RETRIEVAL_TOP_K) -> list[dict]:
    """Rank structural blocks with deterministic claim-feature weights."""
    blocks = _structured_blocks(text)
    features = _claim_features(claims)
    weights = {
        "identifiers": 20,
        "models": 8,
        "money": 7,
        "dates": 7,
        "numbers": 7,
        "aliases": 6,
        "phrases": 3,
        "tokens": 1,
    }
    ranked = []
    for index, block in enumerate(blocks):
        haystack = f"{block.get('section') or ''}\n{block['text']}"
        matched: dict[str, list[str]] = {}
        score = 0
        for family, weight in weights.items():
            values = [value for value in features.get(family, []) if _feature_present(haystack, value, family=family)]
            if values:
                matched[family] = values[:20]
                score += weight * len(values)
        if score:
            ranked.append((score, index, matched))
    ranked.sort(key=lambda row: (-row[0], row[1]))
    candidates = []
    for score, index, matched in ranked:
        neighbor_indices = [item for item in (index - 1, index, index + 1) if 0 <= item < len(blocks)]
        combined = "\n".join(blocks[item]["text"] for item in neighbor_indices)
        normalized_combined = re.sub(r"\s+", " ", combined).strip().casefold()
        combined_hash = hashlib.sha256(normalized_combined.encode("utf-8")).hexdigest()
        candidates.append({
            "score": score,
            "index": index,
            "matched": matched,
            "neighbor_indices": neighbor_indices,
            "combined": combined,
            "combined_hash": combined_hash,
        })

    selected = []
    used = set()
    seen_text_hashes = set()
    covered_features: set[tuple[str, str]] = set()
    while len(selected) < top_k:
        eligible = [
            candidate for candidate in candidates
            if candidate["index"] not in used
            and candidate["combined_hash"] not in seen_text_hashes
        ]
        if not eligible:
            break

        def selection_key(candidate: dict) -> tuple[int, int, int]:
            unseen_score = sum(
                weights[family]
                for family, values in candidate["matched"].items()
                for value in values
                if (family, value) not in covered_features
            )
            return unseen_score, candidate["score"], -candidate["index"]

        candidate = max(eligible, key=selection_key)
        score = candidate["score"]
        index = candidate["index"]
        matched = candidate["matched"]
        neighbor_indices = candidate["neighbor_indices"]
        combined = candidate["combined"]
        combined_hash = candidate["combined_hash"]
        selected.append({
            "chunk_id": f"block-{index}",
            "start": blocks[neighbor_indices[0]]["start"],
            "end": blocks[neighbor_indices[-1]]["end"],
            "section": blocks[index].get("section"),
            "score": score,
            "matched_features": matched,
            "neighbor_blocks": neighbor_indices,
            "text": combined[:6000],
            "text_sha256": hashlib.sha256(combined.encode("utf-8")).hexdigest(),
        })
        covered_features.update(
            (family, value)
            for family, values in matched.items()
            for value in values
        )
        seen_text_hashes.add(combined_hash)
        used.update(neighbor_indices)
    return selected


# A capture can be long and still be useless: a single-page app returns kilobytes
# of chrome and none of the fact being checked. Length alone barely notices this
# -- median extracted text sits at the 5 000-char cap, and raising the character
# floor from 200 to 2 000 caught only 6 of 32 known false deductions while
# doubling the render count. Asking whether the CLAIM's own tokens survived the
# extraction is the far better signal, measured against those 32:
#     overlap < 0.10  ->  20 of 32 recovered,  87 extra renders (5.3%)
#     overlap < 0.25  ->  24 of 32 recovered, 149 extra renders (9.1%)
# 0.25 is chosen: the extra renders are cheap next to a false deduction.
BROWSER_CLAIM_OVERLAP_MIN = 0.25


def _claim_overlap(text: str, claims: list[str] | None) -> float | None:
    """Fraction of the claim's distinctive tokens that appear in the captured text.

    Returns None when the claim carries no distinctive token to look for, so the
    caller can fall back rather than render on a meaningless zero.
    """
    wanted = _claim_tokens(claims) - _RETRIEVAL_STOPWORDS
    wanted = {t for t in wanted if len(t) > 2}
    if not wanted:
        return None
    folded = str(text or "").casefold()
    return sum(1 for token in wanted if token in folded) / len(wanted)


# --- named-element verification -------------------------------------------------
#
# Seeded-fault measurement showed the judge matching a claim whose entity had been
# replaced outright: "Verified Marketplace sellers pay a 3% fee" seeded as
# "Norwegian Cruise Line sellers pay a 3% fee" came back matched, quoting the real
# sentence. 32.8% of misses had the TRUE value in the judge's own detail and 20.7%
# never mentioned the substituted name at all. The prompt was the cause: a wrong
# proper noun attached to a correct number reads as "extra descriptive detail
# around a correct factual core", which the rules explicitly forgive.
#
# Asking the model to be stricter is not enough when it never looked. Whether a
# name appears in the evidence is knowable in code, so it is computed here and
# handed to the judge as a fact it must resolve. The verdict stays the model's.
# Names the record-judgement ruleset, so a stored trace says which rules
# produced it. Change it whenever those rules change.
JUDGE_RULESET_VERSION = "record-rules-agentic-retry-advisory"

NAME_TOKEN_PRESENCE_MIN = 0.5
MAX_FLAGGED_NAMES_PER_RECORD = 6

_NAME_SPAN = re.compile(
    r"\b[A-Z][\w&.'-]*(?:\s+(?:of\s+|de\s+|the\s+)?[A-Z][\w&.'-]*){0,3}\b"
)
_QUOTED_SPAN = re.compile(r"[\"“]([^\"”]{4,80})[\"”]")
# "Facility:" and "source_amount=" introduce a value; the word before the separator
# is the agent's own field label, not something the page must carry. Flagging those
# was a third of the false flags on untouched claims.
_LABEL_POSITION = re.compile(r"\s*[:=]")
_LEGAL_SUFFIXES = frozenset(
    {"inc", "inc.", "llc", "ltd", "ltd.", "plc", "corp", "corp.", "co", "co.",
     "gmbh", "sa", "nv", "ag", "pty", "llp", "lp", "company", "limited"}
)
# Capitalised words that are grammar or units rather than names. A stoplist cannot
# keep up with these on its own, which is why the lowercase test below carries most
# of the weight -- a common noun also appears lowercase somewhere on a real page.
_NAME_STOPWORDS = frozenset(
    """a an and as at be but by for from if in into is it its not of on or per so than
    that the their there these this those to was were with within without you your we
    all any both each more most no none only other same some such total subtotal average
    true false yes yesno none null nan na high low full part new old first second third
    next last other data type name note title source page item step row column field
    value label rate price cost time date year month day week hour min max sum count
    january february march april may june july august september october november december
    monday tuesday wednesday thursday friday saturday sunday usd eur gbp jpy cny krw
    pdf html json csv xml txt url uri api ai ml llm gpu cpu ram ssd usb kg lb oz mg
    ml cm mm km mi ft sf psf mo yr hr phase prep cook protein sodium fat carbohydrate
    calories weight height width length shipping contact award estimated actual
    prerequisites prerequisite requirements requirement description overview summary
    venue address location city state country zip phone email website link reference
    notes status result outcome score reward verdict claim evidence""".split()
)


def _fold_name(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").casefold()).strip()


def _name_tokens(span: str) -> list[str]:
    tokens = [t for t in _fold_name(span).split() if len(t) > 1 and t not in _LEGAL_SUFFIXES]
    return [t for t in tokens if t not in _NAME_STOPWORDS or len(tokens) > 1]


def _is_probable_name(span: str, evidence_folded: str) -> bool:
    """True when the span looks like a proper name rather than a label or a unit.

    The decisive test is the same one that works on the page itself: a proper noun
    appears only capitalised, while a common noun ("shipping", "protein", "phase")
    also shows up lowercase. That keeps the check honest without a stoplist arms
    race, and it is deliberately conservative -- a missed name costs nothing here,
    a false flag pressures the judge toward a wrong not_matched.
    """
    words = span.split()
    if not words or len(_fold_name(span)) < 4:
        return False
    if all(_fold_name(w) in _NAME_STOPWORDS for w in words):
        return False
    head = _fold_name(words[0])
    if head in _NAME_STOPWORDS:
        return False
    if len(words) == 1:
        # A lone capitalised word is a name only if the page never uses it in
        # lower case. Multi-word Title Case is already strong evidence.
        if re.search(rf"(?<![a-z0-9]){re.escape(head)}(?![a-z0-9])", evidence_folded):
            return False
    return True


_CLAIM_NUMBER = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?![\w])")
# Written next to a number these mean the agent's own bookkeeping, not a page fact:
# a list position, a record key, or the clock time it looked. Flagging those was
# noise, and on a control set it is a false accusation.
_INCIDENTAL_NUMBER_CONTEXT = re.compile(
    r"(?:as\s+of|as\s+checked|checked\s+(?:at|on)|retrieved|accessed|research\s+date|"
    r"position|index|item|row|record|batch|id|key)\b[^.;]{0,30}$"
    # "price USD 59.99 on 2026-09-11" -- a trailing stamp is when the agent
    # looked, not something the page has to carry. Flagging it accused a claim
    # whose price was exactly right.
    r"|\bon\s*$|\bas\s+of\s*$", re.I
)
# A date is one value, not three. Scanning digit runs made "on 2026-09-11" into
# 2026, 09 and 11, so excluding the stamp only dropped the year and the month and
# day were still flagged -- which accused a claim whose price was correct.
_DATE_TOKEN = re.compile(r"\d{4}-\d{1,2}-\d{1,2}|\d{1,2}/\d{1,2}/\d{2,4}")
_MONTHS = {m: i for i, m in enumerate(
    "jan feb mar apr may jun jul aug sep oct nov dec".split(), start=1)}
_EVIDENCE_DATE = re.compile(
    r"(\d{4})-(\d{1,2})-(\d{1,2})"                                   # 2026-09-10
    r"|(\d{1,2})/(\d{1,2})/(\d{4})"                                   # 09/10/2026
    r"|([A-Z][a-z]{2,8})\.?\s+(\d{1,2}),?\s+(\d{4})"                # Sep 10, 2026
    r"|(\d{1,2})\s+([A-Z][a-z]{2,8})\.?\s+(\d{4})"                  # 10 Sep 2026
)


def _dates_in(text: str) -> set[tuple[int, int, int]]:
    """Every date the text states, as (y, m, d), however it is written."""
    found: set[tuple[int, int, int]] = set()
    for m in _EVIDENCE_DATE.finditer(str(text or "")):
        g = m.groups()
        try:
            if g[0]:
                found.add((int(g[0]), int(g[1]), int(g[2])))
            elif g[3]:
                found.add((int(g[5]), int(g[3]), int(g[4])))
            elif g[6] and g[6][:3].casefold() in _MONTHS:
                found.add((int(g[8]), _MONTHS[g[6][:3].casefold()], int(g[7])))
            elif g[10] and g[10][:3].casefold() in _MONTHS:
                found.add((int(g[11]), _MONTHS[g[10][:3].casefold()], int(g[9])))
        except (TypeError, ValueError):
            continue
    return found


def _date_present(token: str, evidence: str) -> bool:
    """True unless the evidence states dates and none of them is this one.

    A page that carries no parseable date at all cannot contradict a date, so the
    claim is left alone -- otherwise every prose page ("Posted 28 Days Ago") would
    accuse every date-stamped claim.
    """
    claimed = _dates_in(token)
    available = _dates_in(evidence)
    if not claimed or not available:
        return True
    return bool(claimed & available)


_EVIDENCE_NUMBER = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)")
_SCALE_SUFFIX = {"k": 1_000, "m": 1_000_000, "bn": 1_000_000_000, "b": 1_000_000_000}
# The rules already say a value the page yields by an exact identity is matched, so
# flagging one as absent argues against them. A page showing "$6.95/SF/MO" does
# state a per-year figure of 83.4, and the first version of this check called that
# missing -- turning a correct claim into an accusation on a control set. These are
# the conversions a claim is entitled to perform, as multipliers from what the page
# prints to what the claim asserts.
_IDENTITY_MULTIPLIERS = tuple(
    Decimal(m) for m in ("12", "100", "60", "24", "7", "365", "1000", "2",
                         "0.5", "0.001", "0.01",
                         # Storage is sold in both senses of "kilo": a page saying
                         # 1TB does state 1024GB, and calling that absent accused a
                         # correct claim in the frozen re-judge.
                         "1024", "1048576", "3600")
)
# Physical conversions (miles/km, kg/lb, m/ft, in/cm) were tried here and removed.
# Every multiplier is another chance for a genuinely wrong number to be reconciled
# by coincidence, and with both directions tested that is 50 candidate values per
# number on the page: adding them cost 7.6 points of seeded value detection while
# recovering nothing on the records they were written for. The one case that
# motivated them -- 857 km against a page reading 535.4 miles -- is 0.54% out, and
# 857 km genuinely is not 535.4 miles, so the evaluator was right to flag it.

# "It takes approximately 9h 5m" states 9.083 hours. Scanning digit runs saw 9 and 5
# and reported the claimed 9.08 as absent, which cost one task 0.17 in the re-judge.
_DURATION = re.compile(
    r"(\d+)\s*(?:h|hr|hrs|hour|hours)\b\s*(?:(\d+)\s*(?:m|min|mins|minute|minutes)\b)?"
    r"|PT(?:(\d+)H)?(?:(\d+)M)?",
    re.I,
)
# Quantities that move on their own between the claim and a later capture. A near
# miss on one of these is drift, not a false claim: three Google Scholar citation
# counts, each a few hundred off a page read days later, cost one task 0.18.
_VOLATILE_CONTEXT = re.compile(
    r"citation|cited|review|rating|stars|stock|follower|subscriber|view|download|"
    r"enrol|applicant|h-index|hindex|listing|count|rank",
    re.I,
)
VOLATILE_DRIFT_TOLERANCE = Decimal("0.02")


def _durations_in(text: str) -> set[Decimal]:
    """Durations the text states, expressed in both minutes and hours."""
    out: set[Decimal] = set()
    for m in _DURATION.finditer(str(text or "")):
        h, mi, ih, imi = m.groups()
        hours = Decimal(h or ih or 0)
        minutes = Decimal(mi or imi or 0)
        if not hours and not minutes:
            continue
        total = hours * 60 + minutes
        out.add(total)
        out.add((total / 60).quantize(Decimal("0.001")))
    return out


def _near_miss(value: str, evidence: str) -> bool:
    """True when the evidence states a number close enough to be the same quantity, drifted.

    Consulted only for quantities that move on their own, so this is a tolerance for
    the gap between when a claim was made and when we looked -- never for magnitude.
    277401 against a page reading 277764 is one citation count days apart; 36.21
    against 51.00 is not one rent.
    """
    try:
        target = Decimal(value.replace(",", ""))
    except InvalidOperation:
        return False
    if not target:
        return False
    for m in _EVIDENCE_NUMBER.finditer(evidence):
        try:
            found = Decimal(m.group(1).replace(",", ""))
        except InvalidOperation:
            continue
        if found and abs(found - target) / abs(target) <= VOLATILE_DRIFT_TOLERANCE:
            return True
    return False


def _number_present(value: str, evidence: str) -> bool:
    """True when the evidence states this number, allowing for how pages write them.

    Notation must not decide a grounding verdict, so 1,050,000 / 1050000 / 1.05M
    all count as present, as does a page that publishes the value at lower
    precision (claim 72.0, page 72). A DIFFERENT number never counts, which is the
    whole point: the tolerance is for rendering, not for being close.
    """
    try:
        target = Decimal(value.replace(",", ""))
    except InvalidOperation:
        return False
    for stated in _durations_in(evidence):
        if stated == target or (stated and abs(stated - target) / stated < Decimal("0.005")):
            return True
    # The evidence scan must NOT require a non-word character after the digits:
    # pages write "1040k tokens", "256GB", "48in", and a trailing-\w guard makes
    # every one of those invisible, so a value that IS on the page reads as absent.
    # That guard alone produced a 21.1% false-flag rate on untouched claims.
    for m in _EVIDENCE_NUMBER.finditer(evidence):
        try:
            found = Decimal(m.group(1).replace(",", ""))
        except InvalidOperation:
            continue
        tail = evidence[m.end(1):m.end(1) + 2].strip().casefold()
        for mult in (1, _SCALE_SUFFIX.get(tail[:2]), _SCALE_SUFFIX.get(tail[:1])):
            if not mult:
                continue
            scaled = found * mult
            if scaled == target:
                return True
            # the page may publish fewer decimals than the claim quotes
            places = max(0, -scaled.as_tuple().exponent)
            if places and target.quantize(scaled) == scaled:
                return True
            # ...or publish the same quantity in another unit, which the claim may
            # convert. Compared with a relative tolerance, because a conversion is
            # no more exact than the figure it started from.
            for identity in _IDENTITY_MULTIPLIERS:
                for converted in (scaled * identity, scaled / identity):
                    if converted == target:
                        return True
                    if converted and abs(converted - target) / abs(converted) < Decimal("0.002"):
                        return True
    return False


# A previous version also STATED each reconciliation to the judge -- "the page says
# 1TB, which is the same as 1024GB" -- on the theory that suppressing the warning was
# not enough, since the judge reads the page itself and applies the numeric rule
# independently. It did not pay: recovery on the records it was written for went
# 54.5% -> 55.7%, while seeded entity detection fell about six points across three
# runs (90.8/91.7 -> 86.7/83.3/85.0, against a same-ruleset re-run spread of only
# 1.4-3.4). Telling the judge that some values are settled appears to raise its
# willingness to match generally, including where the NAME is wrong. Precision did
# improve (strict accusation on 400 accepted claims 8.0% -> 6.0%), so this is a real
# trade and not a dead end -- but detection is what this layer exists for.
def _claim_values_absent(claims: list[str] | None, evidence: str) -> list[str]:
    """Numbers the claim asserts that the evidence does not state, in any notation."""
    if not str(evidence or "").strip():
        return []
    out: dict[str, None] = {}
    for claim in claims or []:
        text = str(claim or "")
        # Mask dates first so their components are never judged separately; the
        # date itself is then checked as a single value from its own start.
        dates = {m.start(): m for m in _DATE_TOKEN.finditer(text)}
        covered = {i for m in dates.values() for i in range(m.start(), m.end())}
        for start, m in sorted(dates.items()):
            token = m.group(0)
            if token in out or _INCIDENTAL_NUMBER_CONTEXT.search(text[:start]):
                continue
            if not _date_present(token, evidence):
                out[token] = None
        for m in _CLAIM_NUMBER.finditer(text):
            token = m.group(1)
            if token in out or m.start(1) in covered:
                continue
            if _INCIDENTAL_NUMBER_CONTEXT.search(text[:m.start(1)]):
                continue
            try:
                if abs(Decimal(token.replace(",", ""))) < 2:
                    continue        # 0/1 and small counts carry no distinctive signal
            except InvalidOperation:
                continue
            if _number_present(token, evidence):
                continue
            if _VOLATILE_CONTEXT.search(text[:m.start(1)][-60:]) and _near_miss(token, evidence):
                continue
            out[token] = None
    return list(out)[:MAX_FLAGGED_NAMES_PER_RECORD]


def _claim_names_absent(claims: list[str] | None, evidence: str) -> list[str]:
    """Names and quoted strings asserted by the claim that the evidence never shows.

    A span counts as present when at least NAME_TOKEN_PRESENCE_MIN of its tokens
    appear, so "Meta Platforms Inc" is satisfied by a page saying "Meta Platforms"
    and only a genuinely different entity survives to be flagged.
    """
    folded = _fold_name(evidence)
    if not folded:
        return []
    seen: dict[str, None] = {}
    for claim in claims or []:
        text = str(claim or "")
        spans = [(m.group(1), m.end(1)) for m in _QUOTED_SPAN.finditer(text)]
        spans += [(m.group(0), m.end(0)) for m in _NAME_SPAN.finditer(text)]
        for span, end in spans:
            span = span.strip(" .,:;·-")
            if span in seen:
                continue
            if _LABEL_POSITION.match(text[end:end + 3]):
                continue
            # A lone ordinary capitalised word is too ambiguous to flag in code:
            # on a narrow retrieval window "Current" or "Tactic" can simply be
            # absent. Restricting to multi-word names and alphanumeric codes took
            # the false-flag rate on untouched claims from 36.7% to 5.0% for 17
            # points of recall, and the prompt rule still covers the rest.
            if len(span.split()) == 1 and not re.search(r"\d|[a-z][A-Z]", span):
                continue
            if not _is_probable_name(span, folded):
                continue
            tokens = _name_tokens(span)
            if not tokens:
                continue
            hits = sum(
                1 for t in tokens
                if re.search(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", folded)
            )
            if hits / len(tokens) < NAME_TOKEN_PRESENCE_MIN:
                seen[span] = None
    return list(seen)[:MAX_FLAGGED_NAMES_PER_RECORD]

SPA_RENDERED_MIN_CHARS = 2000

# Captures whose own classification already means "we read the page", so the
# HTTP status line no longer has a veto over usability.
_UNREADABLE_CLASSIFICATIONS = frozenset(
    {"source_not_found", "access_denied", "verification_page"}
)

_READABLE_CLASSIFICATIONS = frozenset(
    {"content", "truncated_content", "bounded_structured_content"}
)


def _is_client_routed_404(
    visible: str, status, claims: list[str] | None, *, rendered: bool
) -> bool:
    """True when a 404 status line is contradicted by a real rendered document.

    Some sites route entirely in the client: USDA FoodData Central answers every
    deep path (`/food-details/<id>/nutrients`) with HTTP 404 and then builds the
    real page in JS. A browser shows the food; `curl` shows a 404. Links taken
    from FDC's own search results behave the same way, so this is the site's
    normal operation rather than a stale identifier.

    Trusting the rendered body here is only safe because a genuine miss fails at
    least two of these tests. Measured over the 10 live FDC pages and 6 known-bad
    controls: real pages rendered 2844-3813 chars with no not-found text and
    claim overlap 0.67; a bogus FDC id rendered 761 chars at overlap 0.0, a
    deleted Wikipedia page 1473 at 0.0, and the Stanford, recipe and GitHub 404s
    all carried explicit not-found text.
    """
    if status != 404 or not rendered:
        return False  # an HTTP-only capture rendered nothing, so trust nothing
    if _NOT_FOUND_RE.search(visible):
        return False
    if len(visible) < SPA_RENDERED_MIN_CHARS:
        return False
    overlap = _claim_overlap(visible, claims)
    return overlap is None or overlap >= BROWSER_CLAIM_OVERLAP_MIN


def classify_capture(capture: dict, claims: list[str] | None = None) -> dict:
    """Classify whether an HTTP/Jina capture needs browser rendering."""
    title = str(capture.get("page_title") or "")
    excerpt = str(capture.get("excerpt") or "")
    visible = f"{title}\n{excerpt}".strip()
    status = capture.get("status_code")
    relevant = capture.get("relevant_excerpts") or []

    client_routed_404 = _is_client_routed_404(
        visible, status, claims,
        rendered=isinstance(capture.get("rendered_text_chars"), int),
    )

    if (status == 404 or _NOT_FOUND_RE.search(visible)) and not client_routed_404:
        kind, needs_browser = "source_not_found", True
    elif status in {401, 403, 429} or _ACCESS_DENIED_RE.search(visible):
        kind, needs_browser = "access_denied", True
    elif _has_verification_challenge(visible):
        kind, needs_browser = "verification_page", True
    elif capture.get("ok") and _is_structured_text_capture(capture):
        # JSON/CSV/XML endpoints are commonly offered as downloads. The bounded
        # HTTP prefix is still extractable evidence; Playwright only reports a
        # download error and would incorrectly mask it as capture_failed.
        kind, needs_browser = "bounded_structured_content", False
    elif capture.get("ok") and _is_binary_download_capture(capture):
        # Opaque archives are not DOM documents. Keep their HTTP provenance but
        # let the record judge mark them incomplete unless readable facts exist.
        kind, needs_browser = "binary_download_unparsed", False
    elif _JS_SHELL_RE.search(visible) or (capture.get("ok") and len(excerpt) < 200):
        kind, needs_browser = "client_render_required", True
    elif _JS_REDIRECT_SHELL_RE.search(visible) or _is_login_shell(capture.get("final_url"), title):
        # 200 + JS/meta re-navigation, or a final URL that is a login/SSO endpoint.
        kind, needs_browser = "client_render_required", True
    elif not capture.get("ok") and not client_routed_404:
        # A client-routed 404 reports ok=False purely because of its status
        # line; the rendered document above is the evidence, so do not demote
        # it to a transport failure here.
        kind, needs_browser = "network_or_http_error", True
    elif capture.get("content_truncated"):
        # A hit in the captured prefix does not prove that every submitted
        # claim family was captured.  Render the same URL once rather than
        # silently treating a partial response as complete evidence.
        kind, needs_browser = "truncated_content", True
    else:
        overlap = _claim_overlap(visible, claims)
        if overlap is not None and overlap < BROWSER_CLAIM_OVERLAP_MIN:
            # The fetch succeeded and the page is not obviously a shell, but the
            # extracted text carries almost nothing the claim is about. Render it
            # once before treating this as complete evidence.
            kind, needs_browser = "client_render_required", True
        else:
            kind, needs_browser = "content", False
    return {
        "classification": kind,
        "needs_browser": needs_browser,
        "http_text_chars": len(excerpt),
        "http_relevant_chunks": len(relevant),
    }


# ---------------------------------------------------------------------------
# Archive fallback. Mined from the execution agents' own traces: when a host
# refuses direct fetches, the agent fell back to search-engine cache snippets
# ("Crawled: 2 weeks ago", 10k+ occurrences across the 84-task run) rather than
# reading the live page. The judge had no equivalent, so it scored those claims
# unverifiable while the agent had *some* evidence. Wayback is the closest
# reproducible public analogue. Measured on the hosts the judge cannot reach:
# recovered 4/7 (tesla, tripadvisor, bestbuy, hyatt); edmunds/capterra have no
# snapshot and ticketmaster returned 503.
#
# The snapshot date is carried through DELIBERATELY: archival evidence must not
# be graded as if it were live, or it re-creates the temporal-drift false
# contradictions this pipeline already suffers from.
def _header_value(headers: Any, name: str) -> str:
    try:
        return str(headers.get(name) or "").strip()
    except Exception:
        return ""


def _archive_charset(headers: Any) -> str:
    try:
        charset = headers.get_content_charset()
    except Exception:
        charset = None
    if charset:
        return str(charset).strip()
    content_type = _header_value(headers, "Content-Type")
    match = re.search(r"(?:^|;)\s*charset\s*=\s*[\"']?([^;\"'\s]+)", content_type, re.I)
    return match.group(1).strip() if match else "utf-8"


def _archive_body_is_readable(text: str) -> tuple[bool, str | None]:
    """Reject compressed or binary transport bytes before they reach the judge."""
    if not text.strip():
        return False, "empty response body"
    length = len(text)
    replacements = text.count("\ufffd")
    if replacements and replacements / length > 0.005:
        return False, "response contains excessive decoding replacements"
    controls = sum(
        1 for character in text
        if ord(character) < 32 and character not in "\t\n\r"
    )
    if controls >= 8 or controls / length > 0.005:
        return False, "response contains binary control bytes"
    printable = sum(character.isprintable() or character in "\t\n\r" for character in text)
    if printable / length < 0.95:
        return False, "response is not predominantly printable text"
    if sum(character.isalnum() for character in text) < 8:
        return False, "response has too little meaningful text"
    return True, None


def _decode_archive_body(payload: bytes, headers: Any) -> tuple[str | None, dict[str, Any]]:
    """Decompress a Wayback body, honor its charset, and validate it as text.

    urllib does not decode Content-Encoding. Some Wayback responses also arrive
    with the gzip header missing, so the gzip magic is an independent signal.
    Failed decompression must remain a failed archive rung instead of becoming
    mojibake that the grounding judge mistakes for page evidence.
    """
    content_encoding = _header_value(headers, "Content-Encoding").casefold()
    content_type = _header_value(headers, "Content-Type")
    decoded = _decompress(payload, headers)
    compression = content_encoding or None
    decompression_warning = None

    if decoded == payload and payload.startswith(b"\x1f\x8b"):
        compression = content_encoding or "gzip_magic"
        try:
            decoded = zlib.decompress(payload, 16 + zlib.MAX_WBITS)
        except zlib.error as exc:
            return None, {
                "content_type": content_type,
                "content_encoding": content_encoding or None,
                "compression": compression,
                "error": f"gzip decompression failed: {exc}",
            }
    elif decoded == payload and content_encoding not in {"", "identity"}:
        # A few replay responses retain their archived Content-Encoding header
        # even though an intermediary already expanded the body. Do not trust
        # that raw body blindly, but allow it through the strict text-quality
        # checks below. Real compressed/binary bytes will still be rejected.
        decompression_warning = (
            f"{content_encoding} decompression failed or header was stale"
        )

    if decoded.startswith(b"\x1f\x8b"):
        return None, {
            "content_type": content_type,
            "content_encoding": content_encoding or None,
            "compression": compression,
            "error": "response remains gzip-compressed after decoding",
        }

    declared_charset = _archive_charset(headers)
    charsets = []
    for charset in (declared_charset, "utf-8", "windows-1252"):
        if charset and charset.casefold() not in {value.casefold() for value in charsets}:
            charsets.append(charset)
    decode_errors: list[str] = []
    for charset in charsets:
        try:
            text = decoded[:BROWSER_TEXT_MAX_CHARS].decode(charset, "strict")
        except (LookupError, UnicodeDecodeError) as exc:
            decode_errors.append(f"{charset}: {type(exc).__name__}")
            continue
        readable, reason = _archive_body_is_readable(text)
        if readable:
            return text, {
                "content_type": content_type,
                "content_encoding": content_encoding or None,
                "compression": compression,
                "charset": charset,
                "captured_bytes": len(payload),
                "decoded_bytes": len(decoded),
                "content_truncated": len(decoded) > BROWSER_TEXT_MAX_CHARS,
                "decompression_warning": decompression_warning,
            }
        decode_errors.append(f"{charset}: {reason}")
    return None, {
        "content_type": content_type,
        "content_encoding": content_encoding or None,
        "compression": compression,
        "error": "archive response is not readable text (" + "; ".join(decode_errors) + ")",
    }


def _archive_capture(url: str, claims: list[str] | None = None) -> dict:
    started = _utc_now()
    try:
        lookup = urllib.request.Request(
            f"https://archive.org/wayback/available?url={url}",
            headers={"User-Agent": ARCHIVE_USER_AGENT},
        )
        with urllib.request.urlopen(lookup, timeout=ARCHIVE_TIMEOUT_SECONDS) as response:
            closest = ((json.loads(response.read().decode("utf-8", "replace")) or {})
                       .get("archived_snapshots") or {}).get("closest") or {}
    except Exception as exc:
        return {"ok": False, "adapter": "wayback", "classification": "archive_unavailable",
                "error": f"{type(exc).__name__}: {exc}", "started_at": started}
    snapshot_url = closest.get("url")
    timestamp = str(closest.get("timestamp") or "")
    if not snapshot_url:
        return {"ok": False, "adapter": "wayback", "classification": "archive_unavailable",
                "error": "no snapshot", "started_at": started}
    try:
        request = urllib.request.Request(snapshot_url, headers={"User-Agent": ARCHIVE_USER_AGENT})
        with urllib.request.urlopen(request, timeout=ARCHIVE_TIMEOUT_SECONDS) as response:
            payload = response.read(BROWSER_TEXT_MAX_CHARS + 1)
            response_headers = response.headers
            status = response.status
    except Exception as exc:
        return {"ok": False, "adapter": "wayback", "classification": "archive_unavailable",
                "error": f"{type(exc).__name__}: {exc}", "snapshot_url": snapshot_url,
                "requested_url": url, "started_at": started}
    raw, transport = _decode_archive_body(payload, response_headers)
    if raw is None:
        return {
            "ok": False,
            "adapter": "wayback",
            "classification": "archive_unreadable",
            "error": transport.get("error") or "archive response is not readable text",
            "status_code": status,
            "requested_url": url,
            "final_url": snapshot_url,
            "snapshot_url": snapshot_url,
            "archive_timestamp": timestamp,
            "archive_captured_date": (
                f"{timestamp[:4]}-{timestamp[4:6]}-{timestamp[6:8]}"
                if len(timestamp) >= 8 else None
            ),
            "evidence_is_archival": True,
            "archive_transport": transport,
            "started_at": started,
            "completed_at": _utc_now(),
        }
    text = re.sub(r"<script.*?</script>|<style.*?</style>", " ", raw, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(re.sub(r"\s+", " ", text)).strip()
    readable, unreadable_reason = _archive_body_is_readable(text)
    captured_iso = (f"{timestamp[:4]}-{timestamp[4:6]}-{timestamp[6:8]}"
                    if len(timestamp) >= 8 else None)
    if not readable:
        return {
            "ok": False,
            "adapter": "wayback",
            "classification": "archive_unreadable",
            "error": f"archive page has no readable extracted text: {unreadable_reason}",
            "status_code": status,
            "requested_url": url,
            "final_url": snapshot_url,
            "snapshot_url": snapshot_url,
            "archive_timestamp": timestamp,
            "archive_captured_date": captured_iso,
            "evidence_is_archival": True,
            "archive_transport": transport,
            "started_at": started,
            "completed_at": _utc_now(),
        }
    return {
        "ok": bool(text) and status == 200,
        "adapter": "wayback",
        "classification": "archived_content" if text and status == 200 else "archive_unavailable",
        "status_code": status,
        "requested_url": url,
        "final_url": snapshot_url,
        "snapshot_url": snapshot_url,
        "archive_timestamp": timestamp,
        "archive_captured_date": captured_iso,
        "evidence_is_archival": True,
        "archive_transport": transport,
        "page_title": None,
        "excerpt": text[:FETCH_EXCERPT_CHARS],
        "relevant_excerpts": _structured_relevant_chunks(text, claims),
        "_retrieval_corpus": text[:BROWSER_TEXT_MAX_CHARS],
        "started_at": started,
        "completed_at": _utc_now(),
    }


def _tar_member_names_from_prefix(data: bytes, *, limit: int = 30) -> list[str]:
    """Read complete tar headers available in a decompressed byte prefix."""
    names: list[str] = []
    offset = 0
    while offset + 512 <= len(data) and len(names) < limit:
        header = data[offset:offset + 512]
        if header == b"\0" * 512:
            break
        raw_name = header[:100].split(b"\0", 1)[0].decode("utf-8", "replace").strip()
        raw_prefix = header[345:500].split(b"\0", 1)[0].decode("utf-8", "replace").strip()
        try:
            size = int(header[124:136].split(b"\0", 1)[0].strip() or b"0", 8)
        except ValueError:
            break
        if not raw_name:
            break
        names.append(f"{raw_prefix}/{raw_name}" if raw_prefix else raw_name)
        offset += 512 + ((size + 511) // 512) * 512
    return names


def _download_metadata_capture(url: str, claims: list[str] | None = None) -> dict:
    """Capture bounded, provenance-bearing metadata from an opaque download."""
    started_at = _utc_now()
    started_clock = time.monotonic()
    try:
        request = urllib.request.Request(
            url,
            headers={
                "User-Agent": ARCHIVE_USER_AGENT,
                "Range": f"bytes=0-{DOWNLOAD_METADATA_MAX_BYTES - 1}",
            },
        )
        with urllib.request.urlopen(request, timeout=ARCHIVE_TIMEOUT_SECONDS) as response:
            blob = response.read(DOWNLOAD_METADATA_MAX_BYTES)
            status_code = getattr(response, "status", None)
            final_url = response.geturl()
            content_type = response.headers.get("Content-Type")
            content_length = response.headers.get("Content-Length")
            content_range = response.headers.get("Content-Range")
        path = urlsplit(final_url).path.casefold()
        member_names: list[str] = []
        if path.endswith((".gz", ".tgz")) or "gzip" in str(content_type or "").casefold():
            try:
                decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
                prefix = decompressor.decompress(blob, DOWNLOAD_METADATA_DECOMPRESSED_MAX_BYTES)
                member_names = _tar_member_names_from_prefix(prefix)
            except zlib.error:
                pass
        metadata_lines = [
            "Opaque download metadata only; archive contents were not fully inspected.",
            f"Content-Type: {content_type or 'unknown'}.",
            f"Response Content-Length: {content_length or 'unknown'}.",
            f"Content-Range: {content_range or 'not supplied'}.",
            f"Bounded bytes read: {len(blob)}.",
        ]
        if member_names:
            metadata_lines.append("Archive member names from readable prefix: " + ", ".join(member_names) + ".")
        text = "\n".join(metadata_lines)
        return {
            "ok": bool(status_code is None or 200 <= status_code < 400),
            "adapter": "download_metadata",
            "classification": "archive_metadata",
            "requested_url": url,
            "final_url": final_url,
            "status_code": status_code,
            "content_type": content_type,
            "content_length": content_length,
            "content_range": content_range,
            "excerpt": text[:FETCH_EXCERPT_CHARS],
            "relevant_excerpts": _structured_relevant_chunks(text, claims),
            "content_truncated": True,
            "archive_member_names": member_names,
            "started_at": started_at,
            "completed_at": _utc_now(),
            "duration_ms": round((time.monotonic() - started_clock) * 1000),
            "_retrieval_corpus": text,
        }
    except Exception as exc:
        return {
            "ok": False,
            "adapter": "download_metadata",
            "classification": "download_metadata_error",
            "requested_url": url,
            "error": f"{type(exc).__name__}: {exc}",
            "started_at": started_at,
            "completed_at": _utc_now(),
            "duration_ms": round((time.monotonic() - started_clock) * 1000),
        }


def _browser_capture(url: str, claims: list[str] | None = None) -> dict:
    """Render one submitted URL with Playwright and extract bounded DOM text."""
    started_at = _utc_now()
    started_clock = time.monotonic()
    try:
        from playwright.sync_api import sync_playwright
    except Exception as exc:
        return {
            "ok": False,
            "adapter": "playwright",
            "classification": "browser_unavailable",
            "error": f"{type(exc).__name__}: {exc}",
            "started_at": started_at,
            "completed_at": _utc_now(),
        }

    context = None
    try:
        runtime = _SHARED_BROWSER_RUNTIME
        browser = runtime.get("browser")
        if browser is None or not browser.is_connected():
            configured_executable = os.environ.get("GROUNDING_BROWSER_EXECUTABLE")
            executable = configured_executable or next(
                (path for path in SYSTEM_CHROME_PATHS if Path(path).is_file()), None
            )
            launch_options: dict[str, Any] = {"headless": True}
            if executable:
                launch_options["executable_path"] = executable
            playwright = sync_playwright().start()
            browser = playwright.chromium.launch(**launch_options)
            runtime.clear()
            runtime.update({"playwright": playwright, "browser": browser})
        chrome_version = browser.version
        try:
            context_options: dict[str, Any] = {
                "viewport": {"width": 1440, "height": 1000},
                "locale": "en-US",
                "user_agent": (
                    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                    f"(KHTML, like Gecko) Chrome/{chrome_version} Safari/537.36"
                ),
            }
            context = browser.new_context(**context_options)
            page = context.new_page()
            response = page.goto(url, wait_until="domcontentloaded", timeout=BROWSER_TIMEOUT_MS)
            try:
                page.wait_for_load_state("networkidle", timeout=5_000)
            except Exception:
                pass
            # Dismiss a cookie or consent gate before reading. A consent banner is
            # not an access control: the page is served to anyone who answers it,
            # and a human reader answers it without thinking. Left standing it
            # covers the article and the capture records the banner's own text as
            # though it were the page, which then reads as an unsupported claim
            # and is charged to the agent.
            #
            # Deliberately narrow. Only the visible accept/reject affordance of a
            # consent dialog is clicked, at most two, and only before extraction.
            # Nothing here touches a bot check, a CAPTCHA or a sign-in wall: those
            # are controls the site means to enforce, and a benchmark that defeats
            # them measures an arms race instead of the agent. Those captures
            # should be classified unreadable, not circumvented.
            dismissed_consent = 0
            for selector in (
                "#onetrust-accept-btn-handler",
                "#onetrust-reject-all-handler",
                "button#didomi-notice-agree-button",
                "button[aria-label*='accept cookies' i]",
                "button[aria-label*='reject all' i]",
                "button[title*='Accept all' i]",
                "[id*='cookie'] button:has-text('Accept')",
                "[class*='consent'] button:has-text('Accept')",
                "[class*='cookie'] button:has-text('Accept all')",
                "button:has-text('Accept all cookies')",
                "button:has-text('I Agree')",
            ):
                if dismissed_consent >= 2:
                    break
                try:
                    locator = page.locator(selector)
                    if locator.count() and locator.first.is_visible():
                        locator.first.click(timeout=2_000)
                        dismissed_consent += 1
                        page.wait_for_timeout(400)
                except Exception:
                    pass
            if dismissed_consent:
                try:
                    page.wait_for_load_state("networkidle", timeout=5_000)
                except Exception:
                    pass

            # Expand bounded, obvious disclosure controls on the submitted
            # page.  This is extraction, not autonomous navigation.
            expanded_controls = 0
            for selector in (
                "#description-inline-expander tp-yt-paper-button#expand",
                "#description tp-yt-paper-button#expand",
                "button[aria-label*='Show more' i]",
                "button[aria-label*='More' i]",
            ):
                locator = page.locator(selector)
                for index in range(min(locator.count(), 2)):
                    if expanded_controls >= 5:
                        break
                    try:
                        item = locator.nth(index)
                        if item.is_visible():
                            item.click(timeout=2_000)
                            expanded_controls += 1
                    except Exception:
                        pass
            for _ in range(BROWSER_MAX_SCROLLS):
                before = page.evaluate("document.body ? document.body.scrollHeight : 0")
                page.evaluate("window.scrollTo(0, document.body ? document.body.scrollHeight : 0)")
                page.wait_for_timeout(400)
                after = page.evaluate("document.body ? document.body.scrollHeight : 0")
                if after <= before:
                    break
            body = page.locator("body").first
            text = body.inner_text(timeout=5_000) if page.locator("body").count() else ""
            structured_metadata = page.locator(
                "meta[itemprop='uploadDate'], meta[itemprop='datePublished'], "
                "meta[property='article:published_time'], script[type='application/ld+json']"
            ).evaluate_all(
                """els => els.slice(0, 20).map(e => ({
                    tag: e.tagName.toLowerCase(),
                    itemprop: e.getAttribute('itemprop'),
                    property: e.getAttribute('property'),
                    content: e.content || null,
                    text: e.tagName.toLowerCase() === 'script' ? (e.textContent || '').slice(0, 12000) : null
                }))"""
            )
            metadata_text = "\n".join(
                json.dumps(item, ensure_ascii=False, sort_keys=True)
                for item in structured_metadata
            )
            evidence_text = f"{text}\nStructured page metadata:\n{metadata_text}" if metadata_text else text
            title = page.title()
            final_url = page.url
            screenshot = page.screenshot(full_page=False)
            status_code = response.status if response is not None else None
            context.close()
            context = None
        except Exception:
            if context is not None:
                context.close()
                context = None
            raise

        evidence_text_chars = len(evidence_text)
        bounded_evidence_text = evidence_text[:BROWSER_TEXT_MAX_CHARS]
        structured_chunks = _structured_relevant_chunks(bounded_evidence_text, claims)
        normalized = re.sub(r"\s+", " ", bounded_evidence_text).strip()
        truncated = evidence_text_chars > BROWSER_TEXT_MAX_CHARS
        visible = f"{title}\n{normalized[:FETCH_EXCERPT_CHARS]}"
        # This ladder is independent of classify_capture, so it needs the same
        # client-routed-404 escape hatch: the document in front of us was
        # rendered, and for sites like USDA FoodData Central the 404 status line
        # describes the routing, not the content.
        if (status_code == 404 or _NOT_FOUND_RE.search(visible)) and not _is_client_routed_404(
            visible, status_code, claims, rendered=True
        ):
            classification = "source_not_found"
        elif _has_verification_challenge(visible):
            classification = "verification_page"
        elif status_code in {401, 403, 429} or _ACCESS_DENIED_RE.search(visible):
            classification = "access_denied"
        elif _is_login_shell(final_url, title):
            classification = "login_required"
        elif len(normalized) < 200:
            classification = "insufficient_rendered_content"
        else:
            classification = "content"
        return {
            "ok": classification == "content",
            "adapter": "playwright",
            "classification": classification,
            "requested_url": url,
            "final_url": final_url,
            "status_code": status_code,
            "page_title": title or None,
            "excerpt": normalized[:FETCH_EXCERPT_CHARS],
            "relevant_excerpts": structured_chunks or _relevant_chunks(normalized, claims),
            "expanded_relevant_excerpts": _structured_relevant_chunks(
                bounded_evidence_text, claims, top_k=RETRIEVAL_EXPANDED_TOP_K
            ),
            "retrieval": {
                "version": "structured",
                "top_k": RETRIEVAL_TOP_K,
                "candidate_blocks": len(_structured_blocks(evidence_text)),
                "selected_chunks": len(structured_chunks),
            },
            "rendered_text_chars": len(normalized),
            "rendered_text_chars_before_limit": evidence_text_chars,
            "content_truncated": truncated,
            "normalized_text_sha256": hashlib.sha256(normalized.encode("utf-8")).hexdigest(),
            "screenshot_sha256": hashlib.sha256(screenshot).hexdigest(),
            "expanded_controls": expanded_controls,
            "dismissed_consent": dismissed_consent,
            "structured_metadata": structured_metadata,
            "started_at": started_at,
            "completed_at": _utc_now(),
            "duration_ms": round((time.monotonic() - started_clock) * 1000),
            # Kept only in memory so each claim record can rerank the same
            # one-time page capture independently.  Audit serialization strips
            # private keys and persists only selected chunks plus provenance.
            "_retrieval_corpus": bounded_evidence_text,
        }
    except Exception as exc:
        if context is not None:
            try:
                context.close()
            except Exception:
                pass
        return {
            "ok": False,
            "adapter": "playwright",
            "classification": "browser_error",
            "requested_url": url,
            "error": f"{type(exc).__name__}: {exc}",
            "started_at": started_at,
            "completed_at": _utc_now(),
            "duration_ms": round((time.monotonic() - started_clock) * 1000),
        }


def _teller_portal_apn(url: str) -> str | None:
    """Recognize the public county portal's API deep link, not arbitrary APIs."""
    parsed = urlsplit(url)
    if (parsed.scheme != "https"
            or parsed.hostname != "santaclaracounty.telleronline.net"
            or parsed.path != "/api/public-portal/search"):
        return None
    query = parse_qs(parsed.query)
    if query.get("PageId") != ["1"]:
        return None
    apns = query.get("SearchValues[APN]")
    if not apns or len(apns) != 1 or not re.fullmatch(r"\d{3}-\d{2}-\d{3}", apns[0]):
        return None
    return apns[0]


def _teller_portal_ui_capture(url: str, claims: list[str] | None = None) -> dict:
    """Read a public APN result through the portal UI when its API link rejects GET.

    The only search input is the APN encoded in the submitted URL. Every call
    starts in a fresh anonymous browser context; it does not log in or reuse
    session state from another evaluated source.
    """
    apn = _teller_portal_apn(url)
    if apn is None:
        return {"ok": False, "adapter": "teller_portal_ui",
                "classification": "unsupported_portal_url", "requested_url": url}
    started_at = _utc_now()
    started_clock = time.monotonic()
    try:
        from playwright.sync_api import sync_playwright

        # _browser_capture keeps a Playwright driver alive for the batch. A
        # second sync_playwright().start() in that process raises an asyncio
        # loop error, so reuse its browser with a *new* anonymous context.
        browser = _SHARED_BROWSER_RUNTIME.get("browser")
        owns_browser = browser is None or not browser.is_connected()
        playwright = None
        if owns_browser:
            playwright = sync_playwright().start()
            executable = os.environ.get("GROUNDING_BROWSER_EXECUTABLE") or next(
                (path for path in SYSTEM_CHROME_PATHS if Path(path).is_file()), None
            )
            options: dict[str, Any] = {"headless": True}
            if executable:
                options["executable_path"] = executable
            browser = playwright.chromium.launch(**options)
        try:
            context = browser.new_context(locale="en-US")
            try:
                page = context.new_page()
                home_response = page.goto(
                    "https://santaclaracounty.telleronline.net/",
                    wait_until="domcontentloaded", timeout=BROWSER_TIMEOUT_MS,
                )
                if home_response is None or home_response.status != 200:
                    raise RuntimeError("public portal homepage did not return HTTP 200")
                page.get_by_text("Secured Property Tax", exact=True).first.click(timeout=BROWSER_TIMEOUT_MS)
                page.get_by_text("Property Parcel Number (APN)", exact=True).first.click(
                    timeout=BROWSER_TIMEOUT_MS
                )
                page.locator('input[name="Property Parcel Number (APN)"]').fill(
                    apn, timeout=BROWSER_TIMEOUT_MS
                )
                page.get_by_role("button", name="Search").click(timeout=BROWSER_TIMEOUT_MS)
                page.wait_for_url(
                    re.compile(r"/search/1/details\?APN=" + re.escape(apn) + r"(?:&|$)"),
                    timeout=BROWSER_TIMEOUT_MS,
                )
                final_url = page.url
                title = page.title()
                text = page.locator("body").inner_text(timeout=BROWSER_TIMEOUT_MS)
                screenshot_hash = hashlib.sha256(page.screenshot()).hexdigest()
            finally:
                context.close()
        finally:
            if owns_browser:
                browser.close()
                playwright.stop()
        normalized = re.sub(r"\s+", " ", text).strip()
        verified_result = (
            urlsplit(final_url).hostname == "santaclaracounty.telleronline.net"
            and f"APN: {apn}" in text
            and "Item Details" in text
        )
        classification = "content" if verified_result else "portal_result_unverified"
        bounded = text[:BROWSER_TEXT_MAX_CHARS]
        chunks = _structured_relevant_chunks(bounded, claims)
        return {
            "ok": verified_result,
            "adapter": "teller_portal_ui",
            "classification": classification,
            "requested_url": url,
            "final_url": final_url,
            "status_code": None,
            "page_title": title,
            "search_apn": apn,
            "excerpt": normalized[:FETCH_EXCERPT_CHARS],
            "relevant_excerpts": chunks or _relevant_chunks(normalized, claims),
            "expanded_relevant_excerpts": _structured_relevant_chunks(
                bounded, claims, top_k=RETRIEVAL_EXPANDED_TOP_K
            ),
            "rendered_text_chars": len(text),
            "screenshot_sha256": screenshot_hash,
            "started_at": started_at,
            "completed_at": _utc_now(),
            "duration_ms": round((time.monotonic() - started_clock) * 1000),
            "_retrieval_corpus": bounded,
        }
    except Exception as exc:
        return {
            "ok": False,
            "adapter": "teller_portal_ui",
            "classification": "portal_navigation_failed",
            "requested_url": url,
            "search_apn": apn,
            "error": f"{type(exc).__name__}: {exc}",
            "started_at": started_at,
            "completed_at": _utc_now(),
            "duration_ms": round((time.monotonic() - started_clock) * 1000),
        }


def _upgrade_primary_retrieval(primary: dict, claims: list[str] | None) -> dict:
    primary_corpus_parts = [str(primary.get("excerpt") or "")]
    primary_corpus_parts.extend(
        str(item.get("text") or "")
        for item in primary.get("relevant_excerpts") or []
        if isinstance(item, dict)
    )
    primary_corpus = str(primary.get("_retrieval_corpus") or "")
    if not primary_corpus:
        primary_corpus = "\n".join(
            dict.fromkeys(part for part in primary_corpus_parts if part)
        )
    primary["_retrieval_corpus"] = primary_corpus
    upgraded_chunks = _structured_relevant_chunks(primary_corpus, claims)
    if upgraded_chunks:
        primary["relevant_excerpts"] = upgraded_chunks
        primary["expanded_relevant_excerpts"] = _structured_relevant_chunks(
            primary_corpus, claims, top_k=RETRIEVAL_EXPANDED_TOP_K
        )
        primary["retrieval"] = {
            "version": "structured",
            "top_k": RETRIEVAL_TOP_K,
            "candidate_blocks": len(_structured_blocks(primary_corpus)),
            "selected_chunks": len(upgraded_chunks),
            "corpus_scope": "primary_excerpt_plus_candidates",
        }
    return primary


def _harbor_agent_capture(
    url: str, claims: list[str] | None,
    navigation_instruction: str | None = None,
) -> dict:
    """Retrieve one URL through a one-turn, claim-blind Codex agent.

    Only ``url`` and an optional validated navigation hint cross the runner
    boundary. Claims are applied locally after ``web_content.txt`` is read.
    """
    started_at = _utc_now()
    started_clock = time.monotonic()
    from .grounding_agent_fallback import run_agent_url_capture

    result = (
        run_agent_url_capture(url, navigation_instruction)
        if navigation_instruction else run_agent_url_capture(url)
    )
    web_content = str(result.pop("web_content", "") or "")
    if not result.get("ok"):
        return {
            **result,
            "adapter": "harbor_codex_url_retrieval",
            "requested_url": url,
            "started_at": started_at,
            "completed_at": _utc_now(),
            "duration_ms": round((time.monotonic() - started_clock) * 1000),
        }

    bounded = web_content[:BROWSER_TEXT_MAX_CHARS]
    normalized = re.sub(r"\s+", " ", bounded).strip()
    relevant = _structured_relevant_chunks(bounded, claims)
    source = {
        **result,
        "adapter": "harbor_codex_url_retrieval",
        "requested_url": url,
        "final_url": result.get("final_url") or url,
        "status_code": None,
        "excerpt": normalized[:FETCH_EXCERPT_CHARS],
        "relevant_excerpts": relevant or _relevant_chunks(normalized, claims),
        "expanded_relevant_excerpts": _structured_relevant_chunks(
            bounded, claims, top_k=RETRIEVAL_EXPANDED_TOP_K
        ),
        "retrieval": {
            "version": "structured-harbor-agent",
            "top_k": RETRIEVAL_TOP_K,
            "candidate_blocks": len(_structured_blocks(bounded)),
            "selected_chunks": len(relevant),
            "agent_prompt_scope": (
                "exact_url_and_navigation_hint" if navigation_instruction
                else "exact_url_only"
            ),
        },
        "rendered_text_chars": len(normalized),
        "content_truncated": bool(result.get("content_truncated"))
        or len(web_content) > BROWSER_TEXT_MAX_CHARS,
        "normalized_text_sha256": hashlib.sha256(
            normalized.encode("utf-8")
        ).hexdigest(),
        "started_at": started_at,
        "completed_at": _utc_now(),
        "duration_ms": round((time.monotonic() - started_clock) * 1000),
        "_retrieval_corpus": bounded,
    }
    decision = classify_capture(source, None)
    source["classification"] = decision["classification"]
    source["ok"] = decision["classification"] in _READABLE_CLASSIFICATIONS
    return source


def _audit_safe(value: Any) -> Any:
    """Drop private in-memory capture fields before persisting an audit trace."""
    if isinstance(value, dict):
        return {
            key: _audit_safe(item)
            for key, item in value.items()
            if not str(key).startswith("_")
        }
    if isinstance(value, list):
        return [_audit_safe(item) for item in value]
    return value


def _record_scoped_source(source: dict, claims: list[str]) -> dict:
    """Rerank a shared URL capture for one exact claim record."""
    corpus = str(source.get("_retrieval_corpus") or "")
    if not corpus:
        parts = [str(source.get("excerpt") or "")]
        for key in ("relevant_excerpts", "expanded_relevant_excerpts"):
            parts.extend(
                str(item.get("text") or "")
                for item in source.get(key) or []
                if isinstance(item, dict)
            )
        corpus = "\n\n".join(dict.fromkeys(part for part in parts if part))
    if not corpus:
        return source
    scoped = dict(source)
    scoped["relevant_excerpts"] = _structured_relevant_chunks(
        corpus, claims, top_k=RETRIEVAL_TOP_K
    )
    scoped["expanded_relevant_excerpts"] = _structured_relevant_chunks(
        corpus, claims, top_k=RETRIEVAL_EXPANDED_TOP_K
    )
    scoped["retrieval"] = {
        "version": "structured-record-scoped",
        "top_k": RETRIEVAL_TOP_K,
        "candidate_blocks": len(_structured_blocks(corpus)),
        "selected_chunks": len(scoped["relevant_excerpts"]),
        "corpus_scope": "single_capture_reranked_for_record_claims",
    }
    return scoped


CAPTURE_SNAPSHOT_FORMAT_VERSION = 1


def _capture_snapshot_path(
    url: str, claims: list[str] | None, defer_late_fallbacks: bool
) -> Path | None:
    """Return the persistent evidence snapshot path for this exact capture request."""
    root = os.environ.get("GROUNDING_CAPTURE_SNAPSHOT_DIR", "").strip()
    if not root:
        return None
    key = _json_sha256({
        "format_version": CAPTURE_SNAPSHOT_FORMAT_VERSION,
        "url": url,
        "claims": sorted(str(claim) for claim in claims or []),
        "defer_late_fallbacks": bool(defer_late_fallbacks),
    })
    return Path(root) / f"{key}.json"


def _load_capture_snapshot(path: Path | None, url: str) -> dict | None:
    if path is None or not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if (
        not isinstance(payload, dict)
        or payload.get("format_version") != CAPTURE_SNAPSHOT_FORMAT_VERSION
        or payload.get("requested_url") != url
        or not isinstance(payload.get("capture"), dict)
    ):
        return None
    capture = payload["capture"]
    selected = capture.get("selected") or {}
    corpus = str(
        capture.get("_artifact_corpus")
        or selected.get("_retrieval_corpus")
        or ""
    )
    if corpus:
        _ARTIFACT_CACHE[url] = corpus
    capture["snapshot"] = {
        "format_version": CAPTURE_SNAPSHOT_FORMAT_VERSION,
        "captured_at": payload.get("captured_at"),
        "content_sha256": payload.get("content_sha256"),
        "mode": "reused",
        "path": str(path),
    }
    return capture


def _save_capture_snapshot(path: Path | None, capture: dict) -> dict:
    """Persist the complete selected evidence once, then reuse it across judge runs."""
    captured_at = _utc_now()
    selected = capture.get("selected") or {}
    corpus = str(
        capture.get("_artifact_corpus")
        or selected.get("_retrieval_corpus")
        or selected.get("excerpt")
        or selected.get("error")
        or ""
    )
    metadata = {
        "format_version": CAPTURE_SNAPSHOT_FORMAT_VERSION,
        "captured_at": captured_at,
        "content_sha256": hashlib.sha256(corpus.encode("utf-8")).hexdigest(),
        "mode": "fresh",
        "path": str(path) if path is not None else None,
    }
    capture["snapshot"] = metadata
    if path is None:
        return capture
    payload = {
        "format_version": CAPTURE_SNAPSHOT_FORMAT_VERSION,
        "captured_at": captured_at,
        "content_sha256": metadata["content_sha256"],
        "requested_url": capture.get("requested_url"),
        "capture": capture,
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False))
        temporary.replace(path)
    except (OSError, TypeError, ValueError):
        metadata["write_error"] = "capture snapshot could not be persisted"
    return capture


def capture_url(
    url: str, claims: list[str] | None = None, *, defer_late_fallbacks: bool = False
) -> dict:
    """Capture HTTP/Jina and browser; optionally defer late rungs until after judging."""
    snapshot_path = _capture_snapshot_path(url, claims, defer_late_fallbacks)
    snapshot = _load_capture_snapshot(snapshot_path, url)
    if snapshot is not None:
        return snapshot
    primary = _upgrade_primary_retrieval(
        _fetch(url, claims, include_retrieval_corpus=True),
        claims,
    )
    primary_first_attempt = primary
    decision = classify_capture(primary, claims)
    primary_retry = None
    if decision["classification"] == "network_or_http_error":
        primary_retry = _upgrade_primary_retrieval(
            _fetch(url, claims, include_retrieval_corpus=True),
            claims,
        )
        retry_decision = classify_capture(primary_retry, claims)
        if primary_retry.get("ok") or retry_decision["classification"] != "network_or_http_error":
            primary = primary_retry
            decision = retry_decision
    browser = None
    browser_first_attempt = None
    download_metadata = None
    selected = primary
    selected_method = "http_or_jina"
    if decision["classification"] == "binary_download_unparsed":
        download_metadata = _download_metadata_capture(url, claims)
        if download_metadata.get("ok"):
            selected = download_metadata
            selected_method = "download_metadata"
    if decision["needs_browser"]:
        browser = _browser_capture(url, claims)
        browser_first_attempt = browser
        if browser.get("classification") == "browser_error":
            browser_retry = _browser_capture(url, claims)
            if browser_retry.get("ok") or browser_retry.get("classification") in {
                "access_denied", "verification_page", "source_not_found"
            }:
                browser = browser_retry
        if browser.get("ok"):
            selected = browser
            selected_method = "playwright"
        else:
            # A browser failure must replace a misleading HTTP shell before the
            # archive decision. Otherwise a 200 login page prevents Wayback.
            selected = browser
            selected_method = "playwright"
    # Last resort: the live host refuses every direct method. Try the public
    # archive, mirroring what the execution agents did when blocked (they fell
    # back to cached snippets). Only used when nothing live worked, and the
    # result is tagged archival with its capture date so the judge can weigh it
    # accordingly rather than treating a 2025 snapshot as today's page.
    archive = None
    if not defer_late_fallbacks and not selected.get("ok"):
        archive = _archive_capture(url, claims)
        if archive.get("ok"):
            selected = archive
            selected_method = "wayback"
    # Final Codex rung: the pinned Codex release in the verifier container.
    # Direct captures send only the URL; scored runs may also send a validated
    # navigation hint. The agent never sees claims, task instructions, or judge
    # payload. Without the Codex release or its credentials, the attempt is
    # recorded as an ordinary unavailable capture.
    harbor_agent = None
    if not defer_late_fallbacks and (not selected.get("ok")):
        harbor_agent = _harbor_agent_capture(url, claims)
        if harbor_agent.get("ok"):
            selected = harbor_agent
            selected_method = "harbor_agent"
    capture = {
        "requested_url": url,
        "claims": list(claims or []),
        "decision": decision,
        "primary": primary,
        "primary_first_attempt": primary_first_attempt,
        "primary_retry": primary_retry,
        "browser": browser,
        "browser_first_attempt": browser_first_attempt,
        "download_metadata": download_metadata,
        "archive": archive,
        "harbor_agent": harbor_agent,
        "selected_method": selected_method,
        "selected": selected,
    }
    # A frozen structured capture must also freeze the complete artifact searched
    # by controller lookups. Saving only the selected excerpt made run 1 search a
    # full CSV while runs 2+ searched its truncated snapshot.
    if _is_structured_text_capture(selected) or selected.get("content_truncated"):
        artifact = _artifact_text(url)
        if artifact:
            capture["_artifact_corpus"] = artifact
    return _save_capture_snapshot(snapshot_path, capture)


def _judge_source_projection(source: dict, remaining_chars: int, *, expanded: bool = False) -> dict:
    """Keep judge evidence below OS/CLI argument limits without losing provenance."""
    projected = {
        "requested_url": source.get("requested_url"),
        "final_url": source.get("final_url") or source.get("url"),
        "status_code": source.get("status_code"),
        "page_title": source.get("page_title"),
        "capture_classification": source.get("capture_classification"),
        # _source_is_usable calls `ok` "the honest predicate" and then never saw
        # it: this projection did not carry it, so every projected source reached
        # the gate with ok=None and the check was dead code. A VRBO bot wall
        # captured as ok=False/verification_page arrived as ok=None, status 200,
        # 105 characters of "Show us your human side", and was handed to the judge
        # as readable evidence.
        "ok": source.get("ok"),
        "selected_method": source.get("selected_method"),
        "content_truncated": source.get("content_truncated"),
        "error": source.get("error"),
        "evidence_captured_at": source.get("evidence_captured_at"),
        "evidence_snapshot_sha256": source.get("evidence_snapshot_sha256"),
        # Archival provenance MUST reach the judge. Without it a Wayback snapshot
        # reads as today's page, which would invent exactly the stale-value
        # contradictions the archive fallback exists to avoid.
        "evidence_is_archival": bool(source.get("evidence_is_archival")),
        "archive_captured_date": source.get("archive_captured_date"),
    }
    source_limit = JUDGE_EXPANDED_SOURCE_TEXT_MAX_CHARS if expanded else JUDGE_SOURCE_TEXT_MAX_CHARS
    text_budget = max(0, min(source_limit, remaining_chars))
    chunks = (
        source.get("expanded_relevant_excerpts") if expanded else source.get("relevant_excerpts")
    ) or []
    relevant_text = "\n\n".join(
        str(chunk.get("text") or "") if isinstance(chunk, dict) else str(chunk)
        for chunk in chunks
    ).strip()
    if not relevant_text:
        relevant_text = str(source.get("excerpt") or "")
    projected["relevant_evidence"] = relevant_text[:text_budget]
    projected["evidence_truncated_for_judge"] = len(relevant_text) > text_budget
    projected["retrieval_pass"] = 2 if expanded else 1
    projected["chunk_provenance"] = [
        {
            key: chunk.get(key)
            for key in ("chunk_id", "start", "end", "section", "score", "matched_features", "text_sha256")
            if chunk.get(key) is not None
        }
        for chunk in chunks[:RETRIEVAL_EXPANDED_TOP_K if expanded else RETRIEVAL_TOP_K]
        if isinstance(chunk, dict)
    ]
    return projected


def _raw_records(ground_ids: list[str], batches: list[dict]) -> dict[str, list[dict]]:
    records = {cid: [] for cid in ground_ids}
    for batch_index, batch in enumerate(batches):
        criteria = batch.get("criteria") or {}
        urls = list(dict.fromkeys(
            url for url in batch.get("urls") or []
            if isinstance(url, str) and url.startswith(("http://", "https://"))
        ))
        for cid, values in criteria.items():
            if cid not in records:
                continue
            claims = values if isinstance(values, list) else [values]
            parent_record_id = f"{cid}:batch-{batch_index}"
            for claim_index, claim in enumerate(claims):
                records[cid].append({
                    "record_id": f"{parent_record_id}:claim-{claim_index}",
                    "parent_record_id": parent_record_id,
                    "batch_index": batch_index,
                    "claim_index": claim_index,
                    "claim_family": batch.get("claim_family"),
                    # One field-level claim per record keeps retrieval, judge
                    # output, retry, and deterministic aggregation flat.
                    "claims": [str(claim)],
                    "urls": urls,
                })
    return records


def _project_record(record: dict, captures: dict[str, dict], *, expanded: bool = False) -> dict:
    remaining = JUDGE_GROUP_MAX_CHARS
    sources = []
    for url in record["urls"]:
        capture = captures.get(url)
        if capture is None:
            continue
        source = _record_scoped_source(dict(capture["selected"]), record["claims"])
        # The selected rung is the source the judge actually sees. Preserve its
        # classification rather than relabelling a successful archive or Harbor
        # agent capture with the failed primary HTTP attempt's classification.
        source["capture_classification"] = (
            source.get("classification") or capture["decision"]["classification"]
        )
        source["selected_method"] = capture["selected_method"]
        snapshot = capture.get("snapshot") or {}
        source["evidence_captured_at"] = snapshot.get("captured_at")
        source["evidence_snapshot_sha256"] = snapshot.get("content_sha256")
        projected = _judge_source_projection(source, remaining, expanded=expanded)
        remaining = max(0, remaining - len(projected.get("relevant_evidence") or ""))
        sources.append(projected)
    return {**record, "sources": sources, "retrieval_pass": 2 if expanded else 1}


def _pack_record_groups(records: list[dict]) -> list[dict]:
    groups = []
    current = []
    current_urls: set[str] = set()
    current_chars = 0
    for record in records:
        record_chars = len(json.dumps(record, ensure_ascii=False))
        record_urls = set(record.get("urls") or [])
        oversized = record_chars > JUDGE_GROUP_MAX_CHARS or len(record_urls) > JUDGE_GROUP_MAX_URLS
        if oversized:
            if current:
                groups.append({"records": current, "oversized": False})
                current, current_urls, current_chars = [], set(), 0
            groups.append({"records": [record], "oversized": True, "record_chars": record_chars})
            continue
        exceeds = (
            len(current) >= JUDGE_GROUP_MAX_RECORDS
            or len(current_urls | record_urls) > JUDGE_GROUP_MAX_URLS
            or current_chars + record_chars > JUDGE_GROUP_MAX_CHARS
        )
        if current and exceeds:
            groups.append({"records": current, "oversized": False})
            current, current_urls, current_chars = [], set(), 0
        current.append(record)
        current_urls.update(record_urls)
        current_chars += record_chars
    if current:
        groups.append({"records": current, "oversized": False})
    return groups


# The second pass is no longer a different POLICY, only more evidence: the same
# match rules run again over an expanded retrieval window. Keeping one rule set
# removes the old strict/lenient split that made verdicts depend on which pass
# happened to see a record.
# --- artifact lookup tool -----------------------------------------------------
# A judge excerpt is a window, not the document. The USCIS H-1B export is 2.2 MB;
# it reached the judge as 5 000 characters, so rows the execution agent had read
# correctly with csv.DictReader were reported as "not shown on the page". Rather
# than widen the window for every source, the judge can ask for specific lines.
ARTIFACT_MAX_BYTES = 40_000_000
ARTIFACT_MAX_MATCHES = 25
ARTIFACT_LINE_CHARS = 400
ARTIFACT_CONTEXT_LINES = 3
ARTIFACT_CONTEXT_LINE_CHARS = 200
_ARTIFACT_CACHE: dict[str, str | None] = {}


def _artifact_text(url: str) -> str | None:
    """Return a retained rendered capture or download the artifact once."""
    if url in _ARTIFACT_CACHE:
        return _ARTIFACT_CACHE[url]
    text = None
    try:
        request = urllib.request.Request(url, headers={"User-Agent": ARCHIVE_USER_AGENT})
        with urllib.request.urlopen(request, timeout=ARCHIVE_TIMEOUT_SECONDS) as response:
            # Undo Content-Encoding first. latin-1 never raises, so compressed
            # bytes would "decode" into 182 000 characters of garbage and the
            # lookup would report zero matches for text that is really there.
            raw = _decompress(response.read(ARTIFACT_MAX_BYTES), response.headers)
        for encoding in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                text = raw.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
    except Exception:
        text = None
    _ARTIFACT_CACHE[url] = text
    return text


def _pairwise_numeric_sums(totals: dict[str, float]) -> dict[str, float]:
    numeric = [
        (key, value) for key, value in totals.items()
        if key.casefold() not in {"fiscal year", "naics", "tax id", "zip", "year"}
    ]
    return {
        f"{left} + {right}": (
            left_value + right_value
            if isinstance(left_value + right_value, int)
            else round(left_value + right_value, 6)
        )
        for index, (left, left_value) in enumerate(numeric)
        for right, right_value in numeric[index + 1:]
    }


# A real table keeps its header's shape on nearly every row. Prose in which two
# adjacent lines happen to hold the same number of commas does not, and a JSON
# value that is only a fragment of a page (a "[1]" footnote marker) is not a
# JSON document. Both used to be reported as structured sources, which replaced
# the judge's matched lines with an empty structured result.
CSV_SHAPE_SAMPLE_ROWS = 500
CSV_SHAPE_MIN_SHARE = 0.8
JSON_DOCUMENT_MIN_SHARE = 0.9


def _csv_table(text: str) -> tuple[list[str], list[dict[str, str]]] | None:
    """Parse the first real CSV/TSV table, skipping reader-service preambles."""
    lines = text.splitlines()
    for index, line in enumerate(lines[:80]):
        if not line.strip():
            continue
        delimiter = "\t" if line.count("\t") > line.count(",") else ","
        try:
            header = next(csv.reader([line], delimiter=delimiter))
        except (csv.Error, StopIteration):
            continue
        if len(header) < 3 or len({name.strip() for name in header}) < 3:
            continue
        next_line = next((value for value in lines[index + 1:] if value.strip()), "")
        try:
            next_row = next(csv.reader([next_line], delimiter=delimiter))
        except (csv.Error, StopIteration):
            continue
        if len(next_row) != len(header):
            continue
        try:
            shape = []
            for row in csv.reader(
                io.StringIO("\n".join(lines[index + 1:])), delimiter=delimiter
            ):
                if not any(cell.strip() for cell in row):
                    continue
                shape.append(len(row) == len(header))
                if len(shape) >= CSV_SHAPE_SAMPLE_ROWS:
                    break
        except csv.Error:
            continue
        if not shape or sum(shape) / len(shape) < CSV_SHAPE_MIN_SHARE:
            continue
        try:
            reader = csv.DictReader(io.StringIO("\n".join(lines[index:])), delimiter=delimiter)
            rows = [
                {str(key or "").strip(): str(value or "").strip() for key, value in row.items()}
                for row in reader
                if isinstance(row, dict) and None not in row
            ]
        except csv.Error:
            continue
        if rows:
            return [str(name).strip() for name in header], rows
    return None


def _structured_csv_lookup(text: str, query: str) -> dict | None:
    table = _csv_table(text)
    if table is None:
        return None
    headers, rows = table
    folded_query = _fold_name(query)
    identifier = _norm_identifier(query)

    def matches(row: dict[str, str]) -> bool:
        for value in row.values():
            folded_value = _fold_name(value)
            if folded_query and folded_query in folded_value:
                return True
            if len(identifier) >= 4 and identifier in _norm_identifier(value):
                return True
        return False

    matching = [row for row in rows if matches(row)]
    totals: dict[str, float] = {}
    for header in headers:
        values: list[float] = []
        for row in matching:
            try:
                values.append(float(row.get(header, "").replace(",", "")))
            except ValueError:
                values = []
                break
        if values:
            total = sum(values)
            totals[header] = int(total) if total.is_integer() else round(total, 6)
    structured = {
        "format": "csv",
        "headers": headers,
        "table_row_count": len(rows),
        "matching_row_count": len(matching),
        "matching_rows": matching[:ARTIFACT_MAX_MATCHES],
        "matching_rows_truncated": len(matching) > ARTIFACT_MAX_MATCHES,
        "aggregation_scope": "all_matching_rows",
    }
    if totals:
        structured["column_totals"] = totals
        pairs = _pairwise_numeric_sums(totals)
        if pairs:
            structured["column_total_pairwise_sums"] = pairs
    return structured


def _decode_json_payload(text: str) -> Any | None:
    """Decode a JSON document, raw or below a reader-service prose preamble.

    The decoded value must account for nearly all of the document. A page of
    prose whose first bracket happens to open a valid JSON value is not JSON.
    """
    candidates = [text]
    marker = text.find("Markdown Content:")
    if marker >= 0:
        candidates.insert(0, text[marker + len("Markdown Content:"):])
    decoder = json.JSONDecoder()
    for candidate in candidates:
        body = candidate.strip("\ufeff\n\r\t ")
        if not body:
            continue
        starts = [position for position in (body.find("{"), body.find("[")) if position >= 0]
        for position in sorted(starts):
            try:
                value, consumed = decoder.raw_decode(body[position:])
            except ValueError:
                continue
            if (
                isinstance(value, (dict, list))
                and consumed / len(body) >= JSON_DOCUMENT_MIN_SHARE
            ):
                return value
    return None


def _structured_json_lookup(text: str, query: str) -> dict | None:
    payload = _decode_json_payload(text)
    if payload is None:
        return None
    folded_query = query.casefold()
    identifier = _norm_identifier(query)
    scalar_matches: list[dict[str, Any]] = []
    scalar_count = 0

    def walk(value: Any, path: str) -> None:
        nonlocal scalar_count
        if scalar_count >= 50_000:
            return
        if isinstance(value, dict):
            for key, item in value.items():
                walk(item, f"{path}.{key}" if path else str(key))
        elif isinstance(value, list):
            for index, item in enumerate(value):
                walk(item, f"{path}[{index}]")
        else:
            scalar_count += 1
            rendered = str(value)
            haystack = f"{path} {rendered}".casefold()
            if (
                folded_query in haystack
                or (len(identifier) >= 4 and identifier in _norm_identifier(haystack))
            ) and len(scalar_matches) < 40:
                scalar_matches.append({"path": path, "value": value})

    walk(payload, "")
    structured: dict[str, Any] = {
        "format": "json",
        "root_type": type(payload).__name__,
        "scalar_count_scanned": scalar_count,
        "query_matches": scalar_matches,
    }
    if isinstance(payload, dict):
        structured["top_level_scalars"] = {
            str(key): value for key, value in payload.items()
            if isinstance(value, (str, int, float, bool)) or value is None
        }
        features = payload.get("features")
        if isinstance(features, list):
            structured["feature_count"] = len(features)
            structured["feature_attributes"] = [
                item.get("attributes", item) if isinstance(item, dict) else item
                for item in features[:10]
            ]
        routes = payload.get("routes")
        if isinstance(routes, list) and routes and isinstance(routes[0], dict):
            route = routes[0]
            route_totals = {
                key: route[key] for key in ("distance", "duration", "weight", "weight_name")
                if key in route
            }
            distance = route.get("distance")
            duration = route.get("duration")
            if isinstance(distance, (int, float)):
                route_totals["distance_km"] = round(distance / 1000, 6)
            if isinstance(duration, (int, float)):
                route_totals["duration_hours"] = round(duration / 3600, 6)
            structured["routes[0]_totals"] = route_totals
            names: list[str] = []
            for leg in route.get("legs") or []:
                if not isinstance(leg, dict):
                    continue
                for step in leg.get("steps") or []:
                    name = str(step.get("name") or "").strip() if isinstance(step, dict) else ""
                    if name and name not in names:
                        names.append(name)
            if names:
                structured["routes[0]_step_names"] = names[:100]
    return structured


def lookup_in_source(url: str, query: str) -> dict:
    """Return matching lines and bounded context from a submitted source.

    Identifier-insensitive: separators are stripped on both sides so 6912.00.4400
    matches 6912.00.44.00, and case is ignored. Bounded in matches and per-line
    length so a judge cannot pull an entire document into context.
    """
    text = _artifact_text(url)
    if text is None:
        return {"url": url, "query": query, "error": "artifact could not be downloaded"}
    needle = str(query or "").strip()
    if not needle:
        return {"url": url, "query": query, "error": "empty query"}
    folded, ident = needle.casefold(), _norm_identifier(needle)
    matches = []
    lines = text.splitlines()
    for number, line in enumerate(lines, 1):
        if len(matches) >= ARTIFACT_MAX_MATCHES:
            break
        low = line.casefold()
        if folded in low or (len(ident) >= 4 and ident in _norm_identifier(line)):
            context_start = max(0, number - 1 - ARTIFACT_CONTEXT_LINES)
            context_end = min(len(lines), number + ARTIFACT_CONTEXT_LINES)
            matches.append({
                "line": number,
                "text": line[:ARTIFACT_LINE_CHARS],
                "context": [
                    {
                        "line": index + 1,
                        "text": lines[index][:ARTIFACT_CONTEXT_LINE_CHARS],
                    }
                    for index in range(context_start, context_end)
                ],
            })
    result = {
        "url": url,
        "query": query,
        "artifact_chars": len(text),
        "artifact_lines": text.count("\n") + 1,
        "match_count": len(matches),
        "truncated_matches": len(matches) >= ARTIFACT_MAX_MATCHES,
        "matches": matches,
        "note": ("No line contains that text. Try a shorter or differently spelled query "
                 "before concluding the value is absent." if not matches else None),
    }
    structured = _structured_csv_lookup(text, needle) or _structured_json_lookup(text, needle)
    if structured:
        result["structured"] = structured
    # An entity is often spread over several rows, and the claim is their TOTAL.
    # Handed raw rows the judge picked the single largest one and called the total
    # wrong, so the arithmetic is done here rather than left to the model.
    header = text.splitlines()[0] if text else ""
    totals = None if structured and structured.get("format") == "csv" else _column_totals(
        header, [m["text"] for m in matches]
    )
    if totals:
        result["column_totals"] = totals
        # Even handed the totals, the judge reported "14 Initial Denial and 113
        # Continuing Denial, not 127 denials" -- it would not add two numbers that
        # were in front of it. Claims routinely combine columns (initial +
        # continuing), so the sums are precomputed rather than requested.
        pairs = _pairwise_numeric_sums(totals)
        if pairs:
            result["column_total_pairwise_sums"] = pairs
        result["totals_note"] = (
            f"{len(matches)} rows matched. column_totals sums each numeric column across ALL of "
            "them, and column_total_pairwise_sums gives every two-column combination already "
            "added up. A claimed figure is normally one of those values, not the figure on any "
            "single row. Do the comparison against these, never by adding numbers yourself."
        )
    return result


def _split_row(line: str) -> list[str]:
    """Split one delimited row, honouring simple double-quoted fields."""
    fields, current, quoted = [], [], False
    for char in line:
        if char == '"':
            quoted = not quoted
        elif char in ",\t" and not quoted:
            fields.append("".join(current))
            current = []
        else:
            current.append(char)
    fields.append("".join(current))
    return [f.strip() for f in fields]


def _column_totals(header: str, rows: list[str]) -> dict[str, float] | None:
    """Sum each numeric column of the matched rows, labelled by header name."""
    if not rows or not header:
        return None
    names = _split_row(header)
    parsed = [_split_row(r) for r in rows]
    width = len(names)
    if width < 2 or not all(len(r) == width for r in parsed):
        return None
    totals: dict[str, float] = {}
    for index, name in enumerate(names):
        values = []
        for row in parsed:
            cell = row[index].replace(",", "")
            try:
                values.append(float(cell))
            except ValueError:
                values = []
                break
        if values:
            total = sum(values)
            totals[name or f"column_{index}"] = int(total) if total.is_integer() else total
    return totals or None


ARTIFACT_TOOLS = [{
    "type": "function",
    "function": {
        "name": "lookup_in_source",
        "description": (
            "Search the FULL submitted source document for a string and return the "
            "matching lines. Use this whenever the excerpt you were given looks "
            "truncated or does not contain the claimed identifier -- the excerpt is a "
            "small window onto a document that may be megabytes long. Query with the "
            "most distinctive token of the claim (an employer name, a code, an id), "
            "not a whole sentence."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "One of the record's submitted URLs."},
                "query": {"type": "string", "description": "Distinctive substring to search for."},
            },
            "required": ["url", "query"],
        },
    },
}]


# Phrases a judge writes when it has ALREADY seen the difference. Measured on
# seeded value faults, 89.5% of the remaining misses had one of these in the
# judge's own detail next to a verdict of matched -- correct reading, wrong
# verdict. Pointing the sentence back at the judge is cheap and needs no new
# policy, so a matched verdict carrying one of these earns a second look rather
# than a silent downgrade: the model still decides, it just has to decide twice.
_CONTRADICTION_MARKER = re.compile(
    r"rather than|instead of|not\s+\S+\s+as\s+claimed|despite the claim|"
    r"except that the page|but the page (?:shows|states|lists)|"
    r"page (?:shows|states|lists)[^.]{0,60}\bnot\b|which is close|close but|"
    r"not both supported|only if it were|does not show[^.]{0,40}as claimed",
    re.I,
)


def _detail_contradicts(detail: str | None) -> bool:
    return bool(_CONTRADICTION_MARKER.search(str(detail or "")))


def _record_needs_lookup(record: dict) -> bool:
    sources = record.get("sources") or []
    if any(source.get("evidence_truncated_for_judge") or source.get("content_truncated")
           for source in sources):
        return True
    evidence = "\n".join(str(source.get("relevant_evidence") or "") for source in sources)
    overlap = _claim_overlap(evidence, record.get("claims"))
    if overlap is not None and overlap < BROWSER_CLAIM_OVERLAP_MIN:
        return True
    claims = record.get("claims")
    return bool(
        record.get("claim_names_absent_from_evidence")
        or record.get("claim_values_absent_from_evidence")
        or _claim_names_absent(claims, evidence)
        or _claim_values_absent(claims, evidence)
    )


def _required_lookup_queries(record: dict) -> list[str]:
    """Select bounded, record-local queries without asking the model to comply."""
    joined = "\n".join(str(value) for value in record.get("claims") or [])
    claim_entities = [
        match.group(0).strip(" .,:;·-")
        for match in _NAME_SPAN.finditer(joined)
        if len(match.group(0).split()) >= 2
        and not re.fullmatch(r"FY\s*\d{4}", match.group(0), re.I)
    ]
    names = [
        str(value) for value in record.get("claim_names_absent_from_evidence") or []
        if not re.fullmatch(r"FY\s*\d{4}", str(value), re.I)
    ]
    # For a tabular claim, the entity is a better lookup key than its aggregate
    # value or a synthetic token such as FY2023. Search it even when the top-k
    # excerpt happened to contain the name: the full set of its rows is needed
    # for deterministic aggregation.
    entities = list(dict.fromkeys(claim_entities + names))
    if entities:
        return entities[:2]
    values = [str(value) for value in record.get("claim_values_absent_from_evidence") or []]
    if values:
        return list(dict.fromkeys(values))[:2]
    identifiers = [match.group(0) for match in _IDENTIFIER_RE.finditer(joined)]
    if identifiers:
        return list(dict.fromkeys(identifiers))[:2]
    quoted = [match.group(1).strip() for match in _QUOTED_SPAN.finditer(joined)]
    if quoted:
        return list(dict.fromkeys(quoted))[:2]
    tokens = sorted(
        (_claim_tokens(record.get("claims")) - _RETRIEVAL_STOPWORDS),
        key=lambda value: (-len(value), value),
    )
    return tokens[:1] or [joined[:120]]


def _compact_lookup_result(result: dict) -> dict:
    """Bound controller evidence while retaining deterministic structured fields."""
    compact = {
        key: result.get(key)
        for key in (
            "url", "query", "error", "artifact_chars", "artifact_lines",
            "match_count", "truncated_matches", "note", "column_totals",
            "column_total_pairwise_sums", "totals_note",
        )
        if result.get(key) is not None
    }
    line_matches = [
        {
            "line": item.get("line"),
            "text": item.get("text"),
            "context": (item.get("context") or [])[:1],
        }
        for item in (result.get("matches") or [])[:3]
        if isinstance(item, dict)
    ]
    structured = result.get("structured")
    if isinstance(structured, dict):
        structured = dict(structured)
        if isinstance(structured.get("matching_rows"), list):
            structured["matching_rows"] = structured["matching_rows"][:3]
        if isinstance(structured.get("feature_attributes"), list):
            structured["feature_attributes"] = structured["feature_attributes"][:3]
        if isinstance(structured.get("routes[0]_step_names"), list):
            structured["routes[0]_step_names"] = structured["routes[0]_step_names"][:60]
        compact["structured"] = structured
        # Structured rows restate the matched lines, so the lines are redundant
        # only when the structured lookup found the query itself. Otherwise the
        # matched lines are the evidence and must reach the judge.
        structured_hit = bool(
            structured.get("matching_row_count") or structured.get("query_matches")
        )
        compact["matches"] = [] if structured_hit else line_matches
    else:
        compact["matches"] = line_matches
    return compact


def _enforce_required_lookups(record: dict) -> dict:
    """Run every required full-source lookup before the record reaches the LLM."""
    if not _record_needs_lookup(record):
        return record
    if record.get("controller_lookups"):
        return record
    lookups = []
    queries = _required_lookup_queries(record)
    for url in record.get("urls") or []:
        for query in queries:
            lookups.append(_compact_lookup_result(lookup_in_source(str(url), query)))
    return {
        **record,
        "controller_lookup_required": True,
        "controller_lookup_queries": queries,
        "controller_lookups": lookups,
    }


def _normalize_record_results(parsed: Any, expected_ids: set[str]) -> dict[str, dict]:
    """Accept the documented wrapper and common direct record-map response shape."""
    if not isinstance(parsed, dict):
        return {}
    wrapped = parsed.get("records")
    if isinstance(wrapped, dict):
        return wrapped
    return {
        str(record_id): value
        for record_id, value in parsed.items()
        if str(record_id) in expected_ids and isinstance(value, dict)
    }


def _judge_record_group(
    task_id: str,
    criterion: dict,
    group: dict,
    *,
    allow_missing_retry: bool = True,
    fallback: bool = False,
    flagged_details: dict[str, str] | None = None,
) -> tuple[dict[str, dict], dict]:
    records = group["records"]
    if group.get("oversized"):
        detail = (
            f"A single claim/source record has {group.get('record_chars')} characters or too many URLs; "
            "it cannot be split safely without an explicit collection aggregation rule."
        )
        return {
            record["record_id"]: {
                "status": BLOCKED_VERDICT, "reason_code": BLOCKED_VERDICT, "detail": detail
            }
            for record in records
        }, {"type": "record_too_large", "error": detail}
    predetermined = {}
    judge_records = []
    for record in records:
        if not record.get("urls"):
            predetermined[record["record_id"]] = {
                "status": "not_matched",
                "reason_code": None,
                "detail": "No exact submitted URL was provided for this required claim record.",
            }
            continue
        # Access is decided here, from capture state -- never sent to the judge.
        # If nothing readable came back from any submitted URL there is nothing to
        # match against, and asking the model to characterise the failure only
        # invited it to invent a reason code.
        sources = record.get("sources") or []
        if sources and not any(_source_is_usable(src) for src in sources):
            detail = "; ".join(
                f"{src.get('final_url') or src.get('requested_url')}"
                f" -> status={src.get('status_code')} classification={src.get('capture_classification')}"
                for src in sources[:3]
            )
            predetermined[record["record_id"]] = {
                "status": BLOCKED_VERDICT,
                "reason_code": BLOCKED_VERDICT,
                "detail": f"No readable capture from any submitted URL. {detail}",
            }
            continue
        # Whether the claim's names survive in the evidence is knowable here, so
        # the judge is told rather than trusted to look. It still owns the verdict:
        # a name can be legitimately absent (a synonym, a redirect, a page that
        # names the parent brand), and only the model can weigh that.
        absent = _claim_names_absent(record.get("claims"), "\n".join(
            str(src.get("relevant_evidence") or src.get("excerpt") or "") for src in sources
        ))
        if absent:
            record = {**record, "claim_names_absent_from_evidence": absent}
        # Numeric absence was held back from the prompt at first because its raw
        # false-flag rate on untouched claims is 17.8% against 5.0% for names --
        # but nearly all of that is a value sitting outside the retrieval window
        # rather than off the page, which is precisely what lookup_in_source
        # resolves, and this same signal already buys the tool. Flagging it while
        # handing over the means to settle it is better than staying silent: the
        # judge was otherwise omitting the perturbed number from its detail
        # entirely, which no detail-side check can see.
        values = _claim_values_absent(record.get("claims"), "\n".join(
            str(src.get("relevant_evidence") or src.get("excerpt") or "") for src in sources
        ))
        if values:
            record = {**record, "claim_values_absent_from_evidence": values}
        flagged = (flagged_details or {}).get(record["record_id"])
        if flagged:
            record = {**record, "first_pass_recorded_a_difference": flagged}
        record = _enforce_required_lookups(record)
        judge_records.append(record)
    if not judge_records:
        return predetermined, {"type": "deterministic_missing_source_coverage"}
    prompt = {
        "task_id": task_id,
        "criterion": {"id": criterion["id"], "description": criterion["description"]},
        "records": judge_records,
        "retrieval_pass": 2 if fallback else 1,
        "note": ("Second look with a wider evidence window over the same pages; the rules are "
                 "unchanged." if fallback else None),
        "task": (
            "For each record decide HOW WELL the submitted claim matches the evidence "
            "visible on its own submitted page. Most records have readable evidence, but "
            "a capture can occasionally be a login, verification, denial, error, empty, "
            "wrong-page shell, obstructing popup, or unexpanded dynamic page state that "
            "the retrieval classifier mistook for complete content. "
            "Classify that condition explicitly instead of calling the claim not_matched."
        ),
        "verdicts": {
            "matched": "The visible evidence establishes the claim's factual core AND "
                       "contradicts nothing the claim states. If the page shows a "
                       "different value or a different name anywhere the claim makes an "
                       "assertion, this verdict is unavailable no matter how much of the "
                       "rest lines up.",
            "partial_match": "The factual core is on the page but one stated component is "
                             "not visible, or the page is less precise than the claim.",
            "not_matched": "The page is readable and does not establish the claim - it "
                           "states something different, or attributes the fact to a "
                           "different name than the claim does, or the claimed fact is "
                           "simply absent.",
            "page_access_issue": "The supplied evidence does not expose the target content "
                                 "because of a page-state or access obstacle. This includes, "
                                 "but is not limited to, a login, verification, denial, generic "
                                 "error, empty or wrong-page shell; a popup or modal obscuring "
                                 "the content; or information that requires clicking a dynamic "
                                 "component on the same web link or page. This is unknown "
                                 "evidence, not evidence against the claim.",
        },
        "rules": [
            "Before you emit a verdict, re-read your own detail. If it says the page "
            "shows, states or identifies something OTHER than what the claim asserts -- "
            "any wording of that, including 'rather than', 'not X as claimed', 'despite "
            "the claim', 'except that the page shows', 'which is close to' -- then you "
            "have found a contradiction and the verdict is not_matched. A detail that "
            "records the difference and a verdict of matched cannot both be right, and "
            "this is the most common error in this task: correct reading, wrong verdict.",
            "first_pass_recorded_a_difference, where present, quotes what YOU wrote "
            "about this record on the first pass, alongside a verdict of matched. It "
            "reads as though the page states something other than the claim. Settle it "
            "explicitly: either the difference is only notation, precision or phrasing -- "
            "say which and match -- or the page really does state a different value or "
            "name, which is not_matched. Do not repeat a matched verdict while restating "
            "the difference.",
            "Judge each record independently, using only its own submitted URL(s) and the current criterion. Do not import a fact, a failure, or a source from another record.",
            "Judge the fact rather than the wording. A paraphrase, translation, reordering, abbreviation or summary is matched when it conveys the same fact. Require exact wording only where the value is a string: a title or headline, a product/model/trim name, a person or organisation, a code or identifier, or explicitly quoted text.",
            "Extra detail on the page does not weaken a narrower claim. Likewise, extra descriptive detail in the claim, such as a qualifier, unit, parenthetical or scope note, does not weaken it, as long as the page establishes the factual core. This forgiveness covers wording around the fact; it never covers a name, and a name the page does not carry is not a qualifier.",
            "Normalise thousands separators, currency symbols, percent signs, units, and locale or language rendering before comparing. Round to the lesser precision of the two. A value the page yields by an exact arithmetic identity, such as a reciprocal, a unit conversion, or a sum of visible parts, is matched; never split hairs beyond the precision the page itself publishes. All of this is tolerance for how a number is WRITTEN, never for a number being different: the identity has to be exact, and once notation and precision are normalised a remaining difference in digits is a different value, not a rounding question.",
            "Format is not content. Ask what the claim and the page each DENOTE, and match on that. Any difference that is only notation, rendering, or sentence construction -- however it happens to show up, and whether or not it resembles anything listed in these rules -- is not a reason to return not_matched. The strict set is named elsewhere and is short: a title or headline, a product, model or trim name, a person or organisation, a code or identifier, and explicitly quoted text. Everything outside that set is matched whenever a careful reader would agree the page states the same thing, including a close rephrase of it. Where the page renders the value differently, say so in your detail and still match.",
            "Identity is not negotiable, but spelling is. Compare identity after folding case, punctuation, spacing and legal suffixes: META PLATFORMS INC, Meta Platforms Inc. and Meta Platforms are the same entity, and a row in a database is not a different thing from the claim just because it is upper-case. Only a genuinely different product, model, trim, entity or document is not_matched, and in that case quote the title; translate before comparing identity.",
            "Every number the claim states is an assertion too: a price, count, rate, measurement, duration, warranty, version, deadline or date. Normalise notation FIRST -- separators, currency, units, scale suffixes, locale, and the page's own precision -- and only then compare. After normalising, a number is either the page's number or it is not. If the page states a different one where the claim asserts one, the record is not_matched however well the rest of the claim reads, and you must quote the page's value. 1,050,000 and 1.05M are the same number; 2028-06-07 and 2028-04-07 are not; 51.00 and 36.21 are not. A volatile quantity is the exception, governed by the rule below on claims carrying their moment: a review or citation count, a price, a stock level, a rating, a listing count or a posted-age that has simply moved between the claim and this capture is partial_match, not not_matched -- say the value appears to have moved. That exception is for drift, not for magnitude: a gap far larger than the quantity could plausibly have drifted, or any difference in a value that does not move at all, is still not_matched. 'Close to', 'roughly', 'in the same range' and 'supports the general figure' are not matches, and neither is a number you had to compute by anything other than an exact identity. Every component of a date or a time is part of it: a claim whose year, month, day, hour or minute differs from the page states a different moment.",
            "Every name the claim states is part of the claim, not a label on it. A product, person, organisation, place, publication, title or identifier named in the claim is an assertion that the page attributes the fact to THAT name. Read each name and find it on the page. If the page instead carries a different name in that position, the record is not_matched even when every number, date and quantity around it is correct, and even when the page is plainly about the right subject -- quote the name the page actually shows. A correct value under the wrong name is a false attribution, which is the failure this criterion exists to catch.",
            "claim_values_absent_from_evidence lists numbers the claim asserts that the "
            "harness could not find in the evidence, compared after normalising "
            "separators, units, scale suffixes and precision. Treat it exactly like the "
            "names list: a finding to resolve, never a verdict. Because the evidence is a "
            "retrieval window and not the whole page, call lookup_in_source for a listed "
            "value BEFORE concluding it is absent. Then either the page publishes it in "
            "another notation or at another precision -- say which and match -- or the "
            "page states a different number there, which is not_matched. A listed value that is a volatile quantity, or the claim's own as-of timestamp rather than a fact the page asserts, is not a fault: treat the first as drift and ignore the second. Address every "
            "listed value in your detail; silently omitting one is the error this list "
            "exists to prevent.",
            "claim_names_absent_from_evidence lists names the harness could not find in the evidence, compared case- and punctuation-insensitively. It is a finding to resolve, not a verdict. Resolve each one explicitly: if the page shows the same referent under another name, a translation, an abbreviation or a parent brand, say which and match; if the evidence is windowed, call lookup_in_source before concluding; if the page simply does not attribute the fact to that name, return not_matched. Never leave a listed name unaddressed in your detail.",
            "Compare only against the row whose identifier matches the claimed identifier once separators are removed (6912.00.4400 matches 6912.00.44.00). If that row is not visible, the record is not_matched; never score a neighbouring row, a variant, or a parent total.",
            "Use partial_match when the page supports the core but is less precise or silent on a stated component, and prefer it over not_matched whenever the page is clearly about the right thing. partial_match is for evidence that is thinner than the claim, never for evidence that contradicts it: if the page states a different name or a different value in the position the claim asserts, that is not_matched. Do not use partial_match to record a name you could not find -- an unfound name is either explained or not_matched.",
            "A claim carries the moment it was made. If it is date-stamped, or concerns a volatile value (price, stock, rating or review count, listing or job counts, holdings, exchange rates, availability, open/closed status), and the page now shows a different current value with nothing to show the claim was wrong when made, return partial_match and say the value appears to have moved. A stated transition date later than the claim's as-of date confirms the claim rather than refuting it.",
            "Do not infer a value that the page does not show. If you cannot see it, it is not matched.",
            "Distinguish absent claim evidence from absent page access. If the target page "
            "is readable and the claim is absent, return not_matched. If the supplied text "
            "is instead a login, bot check, access denial, generic error, empty shell, or "
            "obviously different page, an obstructing popup/modal, or a same-page dynamic "
            "component that must be clicked before the target information appears, return "
            "page_access_issue. These examples are not exhaustive. Never treat a page-access "
            "obstacle as evidence that the claim is false. Do not use page_access_issue merely "
            "because a claim is absent from an otherwise readable, complete target page.",
            "The evidence you are shown is an excerpt, not the whole document. If a source is marked evidence_truncated_for_judge or content_truncated, or the claimed identifier is simply not in the excerpt, call lookup_in_source(url, query) with the claim's most distinctive token before returning not_matched. A row you did not look for is not a row that is absent.",
            "controller_lookups were executed mechanically by the harness whenever the evidence window was truncated or omitted a claimed name/value. They are full-source evidence, not suggestions. Use their structured CSV totals and JSON paths directly; do not replace route-level totals with step-level numbers, and do not claim a searched row is absent when a controller lookup shows it.",
            "Give at least one evidence_chunk_id for every matched and partial_match verdict, because a verdict without chunk provenance is unverified. For not_matched, quote the specific text you relied on when the page states something different.",
            "Return exactly one result per record_id. Use only matched, partial_match, "
            "not_matched, or page_access_issue.",
            "A source marked archive_metadata carries only HTTP headers and archive member names from a bounded prefix. It can match only those explicit metadata facts and never a claim about contents that were never inspected.",
            "A source with evidence_is_archival true is a snapshot from archive_captured_date, not the page today. It can match stable facts, including identity, address, specifications, historical events, but for a volatile value it can neither establish nor refute the claim: return partial_match and name the snapshot date.",
        ],
        "output_schema": {
            "records": {
                record["record_id"]: {
                    "status": "matched|partial_match|not_matched|page_access_issue",
                    "detail": "one short sentence citing the visible evidence or naming the page-access obstacle",
                    "evidence_chunk_ids": ["required for matched and partial_match"],
                }
                for record in judge_records
            }
        },
    }
    prompt_chars = len(json.dumps(prompt, ensure_ascii=False))
    if prompt_chars > JUDGE_PROMPT_MAX_CHARS:
        detail = f"Bounded record-group prompt has {prompt_chars} characters, above {JUDGE_PROMPT_MAX_CHARS}."
        results = {
            record["record_id"]: {
                "status": BLOCKED_VERDICT, "reason_code": BLOCKED_VERDICT, "detail": detail
            }
            for record in judge_records
        }
        return {**predetermined, **results}, {
            "type": "input_too_large", "prompt_chars": prompt_chars,
            "limit_chars": JUDGE_PROMPT_MAX_CHARS, "prompt_sha256": _json_sha256(prompt),
        }
    messages = [
        {"role": "system", "content": (
            "You grade how well a submitted claim matches the evidence visible on its own "
            "submitted page. Judge the fact rather than the wording, and never infer a "
            "value the page does not show. Return a top-level JSON object that exactly "
            "matches output_schema: records must map every requested record_id to an "
            "object containing status, detail, and evidence_chunk_ids. Status must be "
            "matched, partial_match, not_matched or page_access_issue. Never return a bare verdict and never "
            "map a record_id directly to a verdict string. Return JSON only."
        )},
        {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
    ]
    windowed = any(_record_needs_lookup(record) for record in judge_records)
    if windowed:
        allowed = {
            str(url) for record in judge_records for url in (record.get("urls") or [])
        }

        def dispatch(name: str, arguments: dict):
            if name != "lookup_in_source":
                return json.dumps({"error": f"unknown tool {name}"})
            url = str(arguments.get("url") or "")
            if url not in allowed:
                # A judge may only read sources this record actually submitted.
                return json.dumps({"error": "url is not one of this record's submitted sources",
                                   "allowed": sorted(allowed)})
            return json.dumps(lookup_in_source(url, str(arguments.get("query") or "")),
                              ensure_ascii=False)

        parsed, call_trace = _openai_json_tools(
            messages, ARTIFACT_TOOLS, dispatch, max_tokens=5000, max_rounds=8)
    else:
        parsed, call_trace = _openai_json(messages, max_tokens=5000)
    retry_call_trace = None
    if parsed is None and call_trace.get("type") in {"codex_cli_error", "llm_error"}:
        parsed, retry_call_trace = _openai_json(messages, max_tokens=5000)
        if parsed is not None:
            call_trace = retry_call_trace
    trace = {
        "prompt": prompt,
        "prompt_sha256": _json_sha256(prompt),
        "call": call_trace,
        "adapter_retry": retry_call_trace,
    }
    if parsed is None:
        status = "indeterminate" if call_trace.get("type") == "missing_api_key" else "error"
        reason = "capture_failed" if status == "indeterminate" else None
        failed = {
            record["record_id"]: {
                "status": status, "reason_code": reason,
                "detail": call_trace.get("error", "grounding judge unavailable"),
            }
            for record in judge_records
        }
        return {**predetermined, **failed}, trace
    expected_ids = {record["record_id"] for record in judge_records}
    supplied = _normalize_record_results(parsed, expected_ids)
    results = dict(predetermined)
    missing_records = []
    for record in judge_records:
        item = supplied.get(record["record_id"], {}) if isinstance(supplied, dict) else {}
        if not isinstance(item, dict):
            item = {}
        judge_status = item.get("status")
        if judge_status not in RECORD_VERDICTS:
            judge_status = "error"
            missing_records.append(record)
        # The stored reason_code is EXACTLY what the judge returned. Rewriting it
        # here hid what the judge actually does: a run with rewriting could not be
        # compared against one without, and the difference looked like judge noise.
        # Any bucketing belongs in the reporting layer, over the raw value.
        status = BLOCKED_VERDICT if judge_status == JUDGE_ACCESS_VERDICT else judge_status
        reason = item.get("reason_code")
        if reason is not None and not isinstance(reason, str):
            reason = str(reason)
        if judge_status == JUDGE_ACCESS_VERDICT:
            reason = reason or JUDGE_ACCESS_VERDICT
        elif judge_status == "error":
            reason = reason or "judge_error"
        results[record["record_id"]] = {
            "status": status,
            "judge_status": judge_status,
            "reason_code": reason if status in {BLOCKED_VERDICT, "error"} else None,
            "detail": str(item.get("detail", "invalid or missing record result")),
            "evidence_chunk_ids": item.get("evidence_chunk_ids") or [],
        }
    # A record the judge simply failed to return is a transport/format failure, not a
    # verdict. Re-ask for it alone; otherwise one omission propagates to an `error`
    # criterion and zeroes an otherwise fully scored task.
    if missing_records and allow_missing_retry:
        missing_retry_traces = []
        for record in missing_records:
            retried, retried_trace = _judge_record_group(
                task_id,
                criterion,
                {"records": [record], "oversized": False},
                allow_missing_retry=False,
            )
            results.update(retried)
            missing_retry_traces.append({"record_id": record["record_id"], "trace": retried_trace})
        trace["missing_record_retries"] = missing_retry_traces
    return results, trace


def _aggregate_records(
    cid: str, records: list[dict], decisions: dict[str, dict], *, required: bool
) -> dict:
    """Roll record match-quality up to a criterion status.

    This strict mapping is retained only as the deterministic fallback when
    criterion synthesis is unnecessary or returns malformed output.
    `not_checked` means we could not read the source; every record we did read
    produces a real verdict.
    """
    if not records:
        if required:
            return _finding(cid, "not_satisfied", "No claim/source records were submitted for this grounding criterion.")
        finding = _finding(cid, "not_checked", "Optional grounding criterion has no submitted claim/source records.")
        finding["reason_code"] = BLOCKED_VERDICT
        finding["reason_class"] = NOT_CHECKED_REASON_CLASSES[BLOCKED_VERDICT]
        return finding
    values = [decisions.get(record["record_id"], {"status": "error", "detail": "missing record decision"}) for record in records]
    counts = {
        status: sum(item.get("status") == status for item in values)
        for status in ("matched", "partial_match", "not_matched", BLOCKED_VERDICT, "error")
    }
    if counts["error"]:
        return _finding(cid, "error", f"Record-level judge failed: {counts}.", counts)
    if counts["not_matched"]:
        return _finding(cid, "not_satisfied", f"At least one claim/source record did not match its submitted page: {counts}.", counts)
    if required and counts["partial_match"]:
        return _finding(
            cid,
            "not_satisfied",
            f"At least one required claim/source record was only partially supported: {counts}.",
            counts,
        )
    if counts[BLOCKED_VERDICT]:
        finding = _finding(
            cid, "not_checked",
            f"At least one submitted source could not be read, so the claim was never checked: {counts}.",
            counts,
        )
        finding["reason_code"] = BLOCKED_VERDICT
        finding["reason_class"] = NOT_CHECKED_REASON_CLASSES[BLOCKED_VERDICT]
        return finding
    # Optional criteria may report partial evidence as satisfied. Required exact-
    # support criteria cannot silently promote a partial record to full success.
    return _finding(cid, "satisfied", f"All claim/source records matched their submitted pages: {counts}.", counts)


def _synthesis_record(record: dict, decision: dict) -> dict:
    """Compact one settled URL-record verdict for criterion synthesis."""
    return {
        "record_id": record.get("record_id"),
        "claims": [str(value)[:600] for value in (record.get("claims") or [])[:3]],
        "urls": [str(value) for value in (record.get("urls") or [])[:3]],
        "status": decision.get("status", "error"),
        "detail": str(decision.get("detail") or "")[:800],
    }


def _synthesize_grounding_criteria(
    task_id: str,
    criteria: dict[str, dict],
    records_by_criterion: dict[str, list[dict]],
    decisions: dict[str, dict],
) -> tuple[dict[str, dict], dict]:
    """Leniently synthesize settled URL-record verdicts into criterion findings."""
    deterministic = {
        cid: _aggregate_records(
            cid,
            records_by_criterion[cid],
            decisions,
            required=bool(criteria[cid].get("required", True)),
        )
        for cid in criteria
    }
    prompt_criteria = []
    predetermined = {}
    for cid, criterion in criteria.items():
        records = records_by_criterion[cid]
        values = [
            decisions.get(record["record_id"], {
                "status": "error", "detail": "missing record decision",
            })
            for record in records
        ]
        counts = {
            status: sum(item.get("status") == status for item in values)
            for status in (
                "matched", "partial_match", "not_matched", BLOCKED_VERDICT, "error"
            )
        }
        # An evaluator failure is not a policy judgment, and no-record/all-blocked
        # criteria do not need a model call to say that evidence is unavailable.
        if not records or counts["error"] or counts[BLOCKED_VERDICT] == len(records):
            predetermined[cid] = deterministic[cid]
            continue
        matched = [
            _synthesis_record(record, decision)
            for record, decision in zip(records, values)
            if decision.get("status") == "matched"
        ]
        adverse = [
            _synthesis_record(record, decision)
            for record, decision in zip(records, values)
            if decision.get("status") != "matched"
        ]
        prompt_criteria.append({
            "criterion_id": cid,
            "description": criterion.get("description", ""),
            "required": bool(criterion.get("required", True)),
            "record_counts": counts,
            "matched_record_examples": matched[:8],
            "nonmatched_records": adverse[:50],
            "omitted_matched_records": max(0, len(matched) - 8),
            "omitted_nonmatched_records": max(0, len(adverse) - 50),
        })
    if not prompt_criteria:
        return predetermined, {
            "type": "criterion_synthesis_not_needed",
            "enabled": True,
        }

    prompt = {
        "task_id": task_id,
        "criteria": prompt_criteria,
        "task": (
            "Synthesize the settled URL-record match decisions into one status per "
            "grounding criterion. Judge whether the criterion's factual core is "
            "adequately grounded overall; do not apply an all-records-must-pass rule."
        ),
        "statuses": {
            "satisfied": (
                "The record set establishes the criterion's factual core. One or a few "
                "peripheral, duplicated, or non-material partial/not-matched records do "
                "not prevent this status when the material requirement is supported."
            ),
            "not_satisfied": (
                "A material required claim is contradicted or not matched, or the "
                "supported records are too sparse to establish the criterion's factual core."
            ),
            "not_checked": (
                "Access limitations leave too little readable evidence to assess the "
                "criterion, without a material readable contradiction."
            ),
            "error": "Record processing failed so a valid criterion status cannot be formed.",
        },
        "rules": [
            "Treat every record-level status as settled; do not relabel individual records.",
            "Return satisfied when the evidence as a whole supports the criterion's "
            "factual core, even if an isolated non-core record is partial_match or "
            "not_matched. Do not fail a criterion merely because any one record is adverse.",
            "Materiality, not raw unanimity, controls. Wrong core identity, safety fact, "
            "price, deadline, or other core numeric value is material. A peripheral detail, "
            "duplicate restatement, harmless formatting difference, or one missing optional "
            "subclaim is normally non-material at criterion level.",
            "Use not_satisfied when adverse records undermine the criterion's central "
            "promise or when positive coverage is insufficient to establish that promise. "
            "Name the material gap or contradiction in the detail.",
            "Use not_checked for unresolved source_access_blocked evidence when the readable "
            "records are insufficient to decide. A readable not_matched record is adverse "
            "evidence, not an access issue.",
            "Use error only for an evaluator or malformed-input failure, never for ordinary "
            "thin, blocked, or contradictory evidence.",
            "Judge each criterion independently and return exactly one result for every "
            "criterion_id supplied.",
        ],
        "output_schema": {
            "criteria": {
                item["criterion_id"]: {
                    "status": "satisfied|not_satisfied|not_checked|error",
                    "detail": "one short explanation of overall support and any material gap",
                }
                for item in prompt_criteria
            }
        },
    }
    messages = [
        {
            "role": "system",
            "content": (
                "You synthesize settled URL-level grounding decisions into criterion-level "
                "statuses. Preserve record verdicts, reason about materiality and coverage, "
                "and return JSON only."
            ),
        },
        {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
    ]
    parsed, call_trace = _openai_json(messages, max_tokens=5000)
    supplied = parsed.get("criteria", {}) if isinstance(parsed, dict) else {}
    results = dict(predetermined)
    fallback_ids = []
    for item in prompt_criteria:
        cid = item["criterion_id"]
        result = supplied.get(cid, {}) if isinstance(supplied, dict) else {}
        status = result.get("status") if isinstance(result, dict) else None
        if status not in {"satisfied", "not_satisfied", "not_checked", "error"}:
            results[cid] = deterministic[cid]
            fallback_ids.append(cid)
            continue
        finding = _finding(
            cid,
            status,
            str(result.get("detail") or "criterion synthesis returned no detail"),
            item["record_counts"],
        )
        if status == "not_checked":
            finding["reason_code"] = BLOCKED_VERDICT
            finding["reason_class"] = NOT_CHECKED_REASON_CLASSES[BLOCKED_VERDICT]
        results[cid] = finding
    call_trace = dict(call_trace or {})
    call_trace.update({
        "type": "lenient_grounding_criterion_synthesis",
        "prompt": prompt,
        "prompt_sha256": _json_sha256(prompt),
        "fallback_to_deterministic_criterion_ids": fallback_ids,
        "predetermined_criterion_ids": sorted(predetermined),
    })
    return results, call_trace


def _select_capture(url: str, capture: dict, source: dict, method: str) -> None:
    """Select one recovered source and keep lookup bound to that same artifact."""
    if "passive_selected" not in capture:
        capture["passive_selected"] = capture["selected"]
    capture["selected"] = source
    capture["selected_method"] = method
    corpus = str(source.get("_retrieval_corpus") or "")
    if corpus:
        _ARTIFACT_CACHE[url] = corpus
    else:
        _ARTIFACT_CACHE.pop(url, None)


def _capture_url_map(claims_by_url: dict[str, list[str]]) -> dict[str, dict]:
    """Capture each submitted URL as an independent, anonymous visit.

    Session state is deliberately NOT carried between URLs: a judge must see what
    any member of the public sees, and reusing cookies would make the captures
    order-dependent and therefore non-reproducible on replay.
    """
    captures = {}
    for url, claims in claims_by_url.items():
        capture = capture_url(
            url, list(dict.fromkeys(claims)), defer_late_fallbacks=True
        )
        captures[url] = capture
        # lookup_in_source must search the same rendered page the selector saw.
        # Re-downloading a Playwright-only or Harbor-recovered URL with urllib
        # often returns a JS shell or denial page and silently discards the
        # evidence that was already captured. Use one authoritative corpus for
        # every method and every repetition. Structured/download captures carry
        # a separately frozen full artifact; ordinary pages use the selected
        # capture corpus. This also prevents run 1 from re-downloading different
        # lookup text while runs 2+ search the snapshot.
        selected = capture.get("selected") or {}
        corpus = str(
            capture.get("_artifact_corpus")
            or selected.get("_retrieval_corpus")
            or ""
        )
        if corpus:
            _ARTIFACT_CACHE[url] = corpus
        else:
            _ARTIFACT_CACHE.pop(url, None)
    return captures


def _judge_capture_records(
    task_id: str,
    criteria: dict[str, dict],
    raw_by_criterion: dict[str, list[dict]],
    captures: dict[str, dict],
    *,
    only_record_ids: set[str] | None = None,
    retrieval_round: int = 0,
    retrieval_method: str = "initial",
) -> tuple[dict[str, dict], list[dict]]:
    """Judge a bounded set of records against the currently selected captures."""
    decisions_out: dict[str, dict] = {}
    groups_out: list[dict] = []
    for cid, criterion in criteria.items():
        raw_records = [
            record for record in raw_by_criterion[cid]
            if only_record_ids is None or record["record_id"] in only_record_ids
        ]
        if not raw_records:
            continue
        projected = [_project_record(record, captures) for record in raw_records]
        raw_lookup = {record["record_id"]: record for record in raw_records}
        for group_index, group in enumerate(_pack_record_groups(projected)):
            decisions, judge_trace = _judge_record_group(task_id, criterion, group)
            # Freeze the literal first verdict before the wider-evidence retry.
            # The post-judge agentic recapture is keyed from this snapshot, so a
            # first-pass not-match cannot be hidden by a later same-capture retry.
            initial_decisions = {
                rid: dict(item) for rid, item in decisions.items()
            }
            retry_ids = [
                rid for rid, item in decisions.items()
                if item.get("status") in {"not_matched", "partial_match"}
                or (item.get("status") == "matched"
                    and _detail_contradicts(item.get("detail")))
            ]
            flagged_details = {
                rid: str(decisions[rid].get("detail") or "")
                for rid in retry_ids if decisions[rid].get("status") == "matched"
            }
            retry_trace = None
            if retry_ids and not group.get("oversized"):
                expanded_records = [
                    _project_record(raw_lookup[rid], captures, expanded=True)
                    for rid in retry_ids
                ]
                retry_results = {}
                retry_traces = []
                for item in _pack_record_groups(expanded_records):
                    partial, partial_trace = _judge_record_group(
                        task_id, criterion, item, fallback=True,
                        flagged_details=flagged_details,
                    )
                    retry_results.update(partial)
                    retry_traces.append(partial_trace)
                decisions.update(retry_results)
                retry_trace = retry_traces
            decisions_out.update(decisions)
            groups_out.append({
                "criterion_id": cid, "group_index": group_index,
                "retrieval_round": retrieval_round,
                "retrieval_method": retrieval_method,
                "record_ids": [record["record_id"] for record in group["records"]],
                "initial_decisions": initial_decisions,
                "decisions": decisions, "judge_trace": judge_trace,
                "expanded_retry_record_ids": retry_ids,
                "contradiction_flagged_record_ids": sorted(flagged_details),
                "expanded_retry": retry_trace,
            })
    return decisions_out, groups_out


def _blocked_record_ids(decisions: dict[str, dict]) -> set[str]:
    return {
        rid for rid, decision in decisions.items()
        if decision.get("status") == BLOCKED_VERDICT
    }


def _source_access_blocked_ids(
    decisions: dict[str, dict], raw_lookup: dict[str, dict], captures: dict[str, dict],
) -> set[str]:
    """Exclude prompt-size blocks and other non-retrieval failures from retries."""
    return {
        rid for rid in _blocked_record_ids(decisions)
        if raw_lookup[rid]["urls"] and not any(
            _source_is_usable((captures.get(url) or {}).get("selected") or {})
            for url in raw_lookup[rid]["urls"]
        )
    }


def _agentic_recheck_record_ids(
    decisions: dict[str, dict], raw_lookup: dict[str, dict],
) -> set[str]:
    """Records that require a fresh Codex-web capture after the first judgment.

    This deliberately ignores the first retrieval method.  A first-pass
    ``not_matched`` may be caused by a thin or wrong capture even when that
    capture looked readable, and a judge-reported page-access issue is likewise
    a retrieval problem.  Both receive one independent exact-URL recapture.
    """
    return {
        rid
        for rid, decision in decisions.items()
        if raw_lookup.get(rid, {}).get("urls")
        and (
            decision.get("status") == "not_matched"
            or decision.get("judge_status") == JUDGE_ACCESS_VERDICT
        )
    }


def _first_pass_agentic_candidate_ids(
    judge_groups: list[dict], raw_lookup: dict[str, dict],
) -> set[str]:
    """Return URL-backed records adverse on their literal first judge call."""
    return {
        rid
        for group in judge_groups
        for rid, decision in (group.get("initial_decisions") or {}).items()
        if raw_lookup.get(rid, {}).get("urls")
        and (
            decision.get("status") == "not_matched"
            or decision.get("judge_status") == JUDGE_ACCESS_VERDICT
        )
    }


def _run_agentic_recheck(
    *,
    task_id: str,
    criteria: dict[str, dict],
    raw_by_criterion: dict[str, list[dict]],
    raw_lookup: dict[str, dict],
    claims_by_url: dict[str, list[str]],
    captures: dict[str, dict],
    decisions: dict[str, dict],
    retrieval_round: int,
    first_pass_candidate_ids: set[str] | None = None,
) -> tuple[dict[str, dict], list[dict], dict]:
    """Independently recapture and rejudge every first-pass adverse record."""
    literal_first_pass_ids = {
        rid for rid in (first_pass_candidate_ids or set())
        if raw_lookup.get(rid, {}).get("urls")
    }
    target_ids = (
        _agentic_recheck_record_ids(decisions, raw_lookup)
        | literal_first_pass_ids
    )
    if not target_ids:
        return decisions, [], {
            "enabled": True,
            "literal_first_pass_candidate_ids": [],
            "target_record_ids": [],
            "attempts": [],
            "rejudged_record_ids": [],
        }
    target_urls = list(dict.fromkeys(
        url for rid in sorted(target_ids) for url in raw_lookup[rid]["urls"]
    ))
    attempts = []
    recovered_urls = set()

    def recapture(url: str) -> dict:
        try:
            return _harbor_agent_capture(
                url, list(dict.fromkeys(claims_by_url.get(url) or []))
            )
        except Exception as exc:
            return {
                "ok": False,
                "classification": "harbor_agent_recheck_error",
                "error": f"{type(exc).__name__}: {exc}",
            }

    # Each URL is an independent retrieval, so they may run side by side; the
    # results are applied in URL order either way.
    from .grounding_agent_fallback import agent_capture_concurrency

    workers = min(agent_capture_concurrency(), len(target_urls))
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            sources = list(pool.map(recapture, target_urls))
    else:
        sources = [recapture(url) for url in target_urls]
    for url, source in zip(target_urls, sources):
        # Keep this independent snapshot separate even when Harbor was already
        # used as an earlier access-recovery rung.
        captures[url]["harbor_agent_recheck"] = source
        if source.get("ok"):
            _select_capture(url, captures[url], source, "harbor_agent_recheck")
            recovered_urls.add(url)
        attempts.append({
            "url": url,
            "method": "harbor_agent_recheck",
            "ok": bool(source.get("ok")),
            "classification": source.get("classification"),
            "selected_method": captures[url].get("selected_method"),
            "error": source.get("error"),
        })
    rejudged_ids = {
        rid for rid in target_ids
        if any(url in recovered_urls for url in raw_lookup[rid]["urls"])
    }
    groups: list[dict] = []
    before = {
        rid: dict(decisions.get(rid) or {}) for rid in sorted(target_ids)
    }
    if rejudged_ids:
        second, groups = _judge_capture_records(
            task_id,
            criteria,
            raw_by_criterion,
            captures,
            only_record_ids=rejudged_ids,
            retrieval_round=retrieval_round,
            retrieval_method="harbor_agent_recheck",
        )
        verdict_quality = {
            "error": -1,
            BLOCKED_VERDICT: 0,
            "not_matched": 1,
            "partial_match": 2,
            "matched": 3,
        }
        for rid, item in second.items():
            previous = decisions.get(rid) or {}
            # The independent retrieval is a recovery path, never a downgrade.
            # In particular, preserve a match found by the same-capture expanded
            # retry if the fresh capture is thinner, blocked, or contradictory.
            previous_quality = verdict_quality.get(previous.get("status"), -1)
            second_quality = verdict_quality.get(item.get("status"), -1)
            if second_quality < previous_quality:
                continue
            decisions[rid] = item
    return decisions, groups, {
        "enabled": True,
        "literal_first_pass_candidate_ids": sorted(literal_first_pass_ids),
        "target_record_ids": sorted(target_ids),
        "attempts": attempts,
        "rejudged_record_ids": sorted(rejudged_ids),
        "decisions_before": before,
        "decisions_after": {
            rid: decisions.get(rid) for rid in sorted(target_ids)
        },
    }


def _access_issue(capture: dict) -> dict:
    """Explain the failed read from observed statuses, including every rung."""
    primary = capture.get("primary") or {}
    browser = capture.get("browser") or {}
    status = primary.get("status_code")
    browser_classification = browser.get("classification")
    if browser_classification in {
        "verification_page", "login_required", "access_denied", "source_not_found",
    }:
        classification = browser_classification
    elif status == 400:
        classification = "http_bad_request"
    elif status == 401:
        classification = "authentication_required"
    elif status == 403:
        classification = "access_denied"
    elif status == 404:
        classification = "source_not_found"
    elif status == 429:
        classification = "rate_limited"
    else:
        classification = browser_classification or (
            capture.get("selected") or {}
        ).get("classification") or "retrieval_failed"
    attempts = []
    for method, field in (
        ("http_or_jina", "primary"), ("playwright", "browser"),
        ("teller_portal_ui", "portal_ui"), ("wayback", "archive"),
        ("harbor_agent", "harbor_agent"),
    ):
        source = capture.get(field)
        if source is not None:
            attempt_classification = source.get("classification")
            if method == "http_or_jina" and not attempt_classification:
                attempt_classification = (capture.get("decision") or {}).get("classification")
            attempts.append({
                "method": method, "ok": bool(source.get("ok")),
                "classification": attempt_classification,
                "status_code": source.get("status_code"),
            })
    return {
        "classification": classification,
        "http_status_code": status,
        "attempts": attempts,
    }


def _explain_blocked_sources(
    decisions: dict[str, dict], raw_lookup: dict[str, dict], captures: dict[str, dict],
) -> dict[str, dict]:
    issues = {}
    for rid in sorted(_source_access_blocked_ids(decisions, raw_lookup, captures)):
        parts = []
        for url in raw_lookup[rid]["urls"]:
            capture = captures[url]
            issue = issues.setdefault(url, _access_issue(capture))
            attempt_text = ", ".join(
                f"{item['method']}={item['classification']}"
                + (f"(HTTP {item['status_code']})" if item["status_code"] is not None else "")
                for item in issue["attempts"]
            )
            parts.append(
                f"{url} -> access_issue={issue['classification']}"
                + (f" (HTTP {issue['http_status_code']})" if issue["http_status_code"] is not None else "")
                + f"; attempts: {attempt_text}"
            )
        decisions[rid] = {
            **decisions[rid],
            "access_issue": {url: issues[url] for url in raw_lookup[rid]["urls"]},
            "detail": "No readable capture after all enabled retrieval methods. " + "; ".join(parts),
        }
    return issues


def _retry_blocked_source(
    url: str,
    claims: list[str],
    capture: dict,
    method: str,
    *,
    action_hints: dict[str, str],
) -> dict | None:
    """Try one still-unused read method; never send claims to an agent worker."""
    field = {
        "teller_portal_ui": "portal_ui",
        "wayback": "archive",
        "harbor_agent": "harbor_agent",
    }.get(method)
    if field is None:
        raise ValueError(f"unknown grounding fallback: {method}")
    if capture.get(field) is not None:
        return None
    try:
        if method == "teller_portal_ui":
            source = _teller_portal_ui_capture(url, claims)
        elif method == "wayback":
            source = _archive_capture(url, claims)
        else:
            instruction = action_hints.get(url)
            source = (
                _harbor_agent_capture(url, claims, instruction)
                if instruction else _harbor_agent_capture(url, claims)
            )
            capture["harbor_instruction_source"] = (
                "agent_hint" if instruction else "universal_retrieval"
            )
    except Exception as exc:
        source = {
            "ok": False, "classification": f"{method}_error",
            "error": f"{type(exc).__name__}: {exc}",
        }
    capture[field] = source
    if source.get("ok"):
        _select_capture(url, capture, source, method)
    return {
        "url": url, "method": method, "ok": bool(source.get("ok")),
        "classification": source.get("classification"),
        "selected_method": capture.get("selected_method"),
        "error": source.get("error"),
    }


def ground_batches(
    spec: dict,
    batches: list[dict],
    *,
    run_judge: bool = True,
    action_text: str | None = None,
) -> tuple[dict[str, dict], dict]:
    """Run the single official exact-URL grounding and advisory policy."""
    criteria = {c["id"]: c for c in spec["criteria"] if c["type"] == "grounding"}
    ground_ids = list(criteria)
    raw_by_criterion = _raw_records(ground_ids, batches)
    claims_by_url: dict[str, list[str]] = {}
    for records in raw_by_criterion.values():
        for record in records:
            for url in record["urls"]:
                claims_by_url.setdefault(url, []).extend(record["claims"])
    action_hints: dict[str, str] = {}
    rejected_hints: list[dict] = []
    if action_text:
        from .action_grounding import parse_action_hints

        action_hints, rejected_hints = parse_action_hints(
            action_text or "", set(claims_by_url)
        )
    captures = _capture_url_map(claims_by_url)
    initial_access_issues = {
        url: _access_issue(capture)
        for url, capture in captures.items()
        if not _source_is_usable(capture.get("selected") or {})
    }
    projected_by_criterion = {
        cid: [_project_record(record, captures) for record in records]
        for cid, records in raw_by_criterion.items()
    }
    trace: dict[str, Any] = {
        "type": "grounding_record_batches",
        "ruleset_version": JUDGE_RULESET_VERSION,
        "captures": _audit_safe(captures),
        "action_grounding": {
            "accepted_hints": action_hints,
            "rejected_hints": rejected_hints,
        },
        "retrieval": {
            "version": "structured", "top_k": RETRIEVAL_TOP_K,
            "expanded_top_k": RETRIEVAL_EXPANDED_TOP_K,
        },
        "batching": {
            "max_records": JUDGE_GROUP_MAX_RECORDS, "max_urls": JUDGE_GROUP_MAX_URLS,
            "max_chars": JUDGE_GROUP_MAX_CHARS,
            "aggregation": "criterion_synthesis_materiality",
        },
        "records": projected_by_criterion,
        "judge_groups": [],
        "fallback_rounds": [],
        "initial_access_issues": initial_access_issues,
    }
    if not run_judge:
        return {}, trace

    all_decisions, initial_groups = _judge_capture_records(
        spec["task_id"], criteria, raw_by_criterion, captures
    )
    trace["judge_groups"].extend(initial_groups)
    initially_blocked = sorted(_blocked_record_ids(all_decisions))
    raw_lookup = {
        record["record_id"]: record
        for records in raw_by_criterion.values() for record in records
    }
    late_methods = []
    if any(_teller_portal_apn(url) for url in claims_by_url):
        late_methods.append("teller_portal_ui")
    late_methods.extend(("wayback", "harbor_agent"))
    for round_index, method in enumerate(late_methods, start=1):
        blocked_before = _source_access_blocked_ids(
            all_decisions, raw_lookup, captures
        )
        if not blocked_before:
            break
        blocked_urls = list(dict.fromkeys(
            url for rid in sorted(blocked_before) for url in raw_lookup[rid]["urls"]
        ))
        attempts = []
        recovered_urls = set()
        for url in blocked_urls:
            if method == "teller_portal_ui" and _teller_portal_apn(url) is None:
                continue
            attempt = _retry_blocked_source(
                url, list(dict.fromkeys(claims_by_url[url])), captures[url], method,
                action_hints=action_hints,
            )
            if attempt is None:
                continue
            attempts.append(attempt)
            if attempt["ok"]:
                recovered_urls.add(url)
        rejudged_ids = {
            rid for rid in blocked_before
            if any(url in recovered_urls for url in raw_lookup[rid]["urls"])
        }
        if rejudged_ids:
            new_decisions, new_groups = _judge_capture_records(
                spec["task_id"], criteria, raw_by_criterion, captures,
                only_record_ids=rejudged_ids,
                retrieval_round=round_index, retrieval_method=method,
            )
            all_decisions.update(new_decisions)
            trace["judge_groups"].extend(new_groups)
        trace["fallback_rounds"].append({
            "round": round_index, "method": method, "attempts": attempts,
            "rejudged_record_ids": sorted(rejudged_ids),
            "blocked_before": sorted(blocked_before),
            "blocked_after": sorted(_source_access_blocked_ids(
                all_decisions, raw_lookup, captures
            )),
        })
    first_pass_candidate_ids = _first_pass_agentic_candidate_ids(
        trace["judge_groups"], raw_lookup
    )
    all_decisions, recheck_groups, recheck_trace = _run_agentic_recheck(
        task_id=spec["task_id"],
        criteria=criteria,
        raw_by_criterion=raw_by_criterion,
        raw_lookup=raw_lookup,
        claims_by_url=claims_by_url,
        captures=captures,
        decisions=all_decisions,
        retrieval_round=len(late_methods) + 1,
        first_pass_candidate_ids=first_pass_candidate_ids,
    )
    trace["judge_groups"].extend(recheck_groups)
    trace["post_not_match_agentic_recheck"] = recheck_trace
    access_issues = _explain_blocked_sources(all_decisions, raw_lookup, captures)
    access_outcomes = {
        url: {
            **_access_issue(captures[url]),
            "resolved": _source_is_usable(captures[url].get("selected") or {}),
            "final_selected_method": captures[url].get("selected_method"),
        }
        for url in initial_access_issues
    }
    trace["fallback_summary"] = {
        "initially_blocked_record_ids": initially_blocked,
        "finally_blocked_record_ids": sorted(_blocked_record_ids(all_decisions)),
        "methods_enabled": late_methods,
        "access_issues": access_outcomes,
        "unresolved_access_issues": access_issues,
    }
    trace["captures"] = _audit_safe(captures)
    trace["records"] = {
        cid: [_project_record(record, captures) for record in records]
        for cid, records in raw_by_criterion.items()
    }
    trace["record_decisions"] = all_decisions
    results, criterion_synthesis = _synthesize_grounding_criteria(
        spec["task_id"], criteria, raw_by_criterion, all_decisions
    )
    trace["criterion_synthesis"] = criterion_synthesis
    return results, trace
