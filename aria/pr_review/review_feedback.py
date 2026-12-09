"""Self-improvement feedback loop for Aria's PR review dataset in LiteLLM Lens.

Captures labelled maintainer corrections and positive confirmations from:
- ``/aria-feedback`` slash command (explicit good/correction with optional text)
- ``✅`` / ``❌`` reactions on Aria's review messages in PR review threads
- Maintainer replies in PR-review Discord threads disagreeing with or correcting Aria
- Read-only polling of GitHub PR maintainer reviews/comments that correct or
  contradict Aria's review

Writes full-list dataset revisions back to Lens via
``POST /lens/admin/datasets/{id}/revisions`` with ``base_revision`` conflict
retry, deduplication by ``(pr_number, kind, content_hash)``, a 200-case cap
that preserves seed cases while evicting oldest feedback cases, SQLite queue
persistence when Lens is unreachable, cache invalidation on write, strict
maintainer-only gating, secret redaction, and fail-open error handling.

Pure stdlib only so offline unit tests run with zero third-party packages.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from aria.core.api import (
    GITHUB_API,
    fetch_message,
    fetch_pull_files_detail,
    fetch_pull_request,
    fetch_pull_reviews,
    fetch_recent_messages,
    github_get_json,
)
from aria.core.config import Config, is_discord_id
from aria.core.schedule import UTC, iso, parse_time
from aria.core.store import Store
from aria.pr_review.review_examples import (
    DEFAULT_DATASET_ID,
    DEFAULT_DATASET_NAME,
    DEFAULT_HTTP_TIMEOUT_SECONDS,
    DEFAULT_TRAIN_DATASET_ID,
    DEFAULT_TRAIN_DATASET_NAME,
    EVAL_DATASET_ID,
    EVAL_DATASET_NAME,
    KIND_FOLLOWUP,
    KIND_PLANNER,
    KIND_PR_REVIEW,
    KIND_RECHECK,
    OUTCOME_CASE_ID_RE,
    OUTCOME_SOURCE_PREFIX,
    VALID_KINDS,
    _extract_case_input,
    _infer_case_kind,
    _normalize_kind,
    _valid_lens_base_url,
    reset_examples_cache,
    strip_expected_source_header,
)
from aria.pr_review.reviews import (
    VERDICT_BELOW_STANDARDS,
    VERDICT_LOOKS_GOOD,
    VERDICT_NEEDS_WORK,
    discord_safe,
    is_thanks_or_ack,
    parse_raised_issues,
    redact_secrets,
)

log = logging.getLogger(__name__)

MAX_DATASET_CASES = 200
DEFAULT_FEEDBACK_POLL_SECONDS = 300
PENDING_REACTION_TTL_SECONDS = 86400
GITHUB_PERMISSION_CACHE_TTL_SECONDS = 900.0
_GITHUB_FEEDBACK_LOOKBACK_DAYS = 14
_GITHUB_FEEDBACK_MAX_THREADS = 20

FEEDBACK_SOURCE_PREFIX = "maintainer-feedback"
_USER_AGENT = "litellm-contributor-discord-bot"
_EPHEMERAL = 64

POSITIVE_REACTIONS = frozenset({"✅", "white_check_mark"})
NEGATIVE_REACTIONS = frozenset({"❌", "x"})

FEEDBACK_SLASH_COMMANDS = [
    {
        "name": "aria-feedback",
        "description": "Record maintainer feedback on Aria's review for self-improvement",
        "type": 1,
        "dm_permission": False,
        "options": [
            {
                "type": 3,
                "name": "verdict",
                "description": "good (Aria's review was good) or correction (provide corrected review)",
                "required": False,
                "choices": [
                    {"name": "good (positive example)", "value": "good"},
                    {"name": "correction (Aria got it wrong)", "value": "correction"},
                ],
            },
            {
                "type": 3,
                "name": "correction",
                "description": "Maintainer's corrected review text",
                "required": False,
            },
            {
                "type": 4,
                "name": "pr_number",
                "description": "Pull request number (defaults to this review thread's PR)",
                "required": False,
            },
            {
                "type": 3,
                "name": "kind",
                "description": "Dataset case kind (pr_review, recheck, followup, planner)",
                "required": False,
                "choices": [
                    {"name": "pr_review", "value": KIND_PR_REVIEW},
                    {"name": "recheck", "value": KIND_RECHECK},
                    {"name": "followup", "value": KIND_FOLLOWUP},
                    {"name": "planner", "value": KIND_PLANNER},
                ],
            },
            {
                "type": 3,
                "name": "action",
                "description": "submit (default) or backfill (import historical maintainer signals for lessons)",
                "required": False,
                "choices": [
                    {"name": "submit", "value": "submit"},
                    {"name": "backfill", "value": "backfill"},
                ],
            },
        ],
    },
]

_PR_NUM_TEXT_RE = re.compile(r"(?i)\b(?:pr|pull\s+request)\s*#([1-9][0-9]*)\b")
_FB_CASE_ID_RE = re.compile(r"^fb-([1-9][0-9]*)-(pr_review|recheck|followup|planner)-([0-9a-f]{8,})$")
TRACE_CASE_ID_RE = re.compile(r"^tr-([1-9][0-9]*)-([0-9a-f]{8,})$")
_HEX_ID_RE = re.compile(r"^[0-9a-f]{8,64}$")
_FEEDBACK_HEADER_RE = re.compile(r"^\s*\[source\s*:\s*maintainer-feedback\b", re.IGNORECASE)
_GITHUB_LOGIN_RE = re.compile(r"^[A-Za-z0-9-]+$")

_CORRECTION_SIGNAL_RE = re.compile(
    r"(?i)(?:"
    r"\bfalse\s+positive\b"
    r"|\bnot\s+a\s+(?:real\s+)?(?:bug|issue|problem|blocker)\b"
    r"|\b(?:that'?s|this\s+is|you(?:'re|\s+are)|aria(?:'s|\s+is))\s+(?:wrong|incorrect|mistaken|off|inaccurate)\b"
    r"|\b(?:i\s+)?disagree\b"
    r"|\b(?:aria|you)\s+(?:missed|overlooked|should\s+have\s+(?:caught|flagged|noticed))\b"
    r"|\b(?:shouldn'?t|should\s+not|don'?t|do\s+not)\s+(?:flag|warn|complain|nitpick)\b"
    r"|\bcorrection\s*:"
    r"|\bactually[,:\s]+(?:this\s+is\s+(?:fine|intentional|expected|correct)|it\s+does|we\s+(?:do|don'?t|want|need)|there\s+is\s+(?:a\s+bug|no\s+bug))"
    r"|\bignore\s+(?:that|this)\s+(?:finding|comment|nit|warning)\b"
    r")"
)
_LOOKS_GOOD_PHRASE_RE = re.compile(r"(?i)\b(?:looks\s+good|lgtm|ship\s+it|ready\s+to\s+merge|actually\s+fine)\b")
_NEEDS_WORK_PHRASE_RE = re.compile(r"(?i)\b(?:needs\s+work|doesn'?t\s+meet|do\s+not\s+merge|not\s+ready|blocking\s+bug)\b")
_GITHUB_ARIA_MENTION_RE = re.compile(r"(?i)\b(?:aria|review\s+bot|bot\s+review|ai\s+review)\b")

_PERMISSION_LOCK = threading.Lock()
_PERMISSION_CACHE: dict[tuple[str, str], tuple[bool, float]] = {}


class _NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        raise RuntimeError("Lens API redirects are disabled")


_open_lens_request = build_opener(ProxyHandler({}), _NoRedirects()).open


@dataclass(frozen=True)
class LensWriteResult:
    ok: bool
    skipped: bool = False
    added: int = 0
    revision: int | None = None
    total_cases: int = 0
    retried_conflict: bool = False
    conflict: bool = False
    reason: str = ""


@dataclass(frozen=True)
class FeedbackPRContext:
    pr_number: int
    repository: str = "BerriAI/litellm"
    title: str = ""
    file_paths: tuple[str, ...] = ()
    diff_hunks: str = ""
    thread_history: str = ""
    user_message: str = ""
    raised_issues: tuple[dict, ...] = ()
    reviewed_sha: str = ""
    new_head_sha: str = ""
    extracted_pr_numbers: tuple[int, ...] = ()


def reset_github_permission_cache() -> None:
    """Clear the process-local GitHub collaborator permission cache (intended for tests)."""
    with _PERMISSION_LOCK:
        _PERMISSION_CACHE.clear()


def _resolve_lens_config(
    lens_url: str | None = None,
    admin_token: str | None = None,
    dataset_id: str | None = None,
    dataset_name: str | None = None,
) -> tuple[str, str, str, str]:
    raw_url = os.environ.get("LENS_URL", "") if lens_url is None else lens_url
    raw_token = os.environ.get("LENS_ADMIN_TOKEN", "") if admin_token is None else admin_token
    base_url = _valid_lens_base_url(raw_url)
    token = (raw_token or "").strip()
    if dataset_id is None and dataset_name is None:
        ds_id = os.environ.get("LENS_TRAIN_DATASET_ID", DEFAULT_TRAIN_DATASET_ID).strip()
        ds_name = os.environ.get("LENS_TRAIN_DATASET_NAME", DEFAULT_TRAIN_DATASET_NAME).strip() or DEFAULT_TRAIN_DATASET_NAME
    else:
        ds_id = (dataset_id or "").strip()
        ds_name = (dataset_name or "").strip()
    return base_url, token, ds_id, ds_name


def _is_protected_eval_dataset(dataset_id: str, dataset_name: str) -> bool:
    """True when the target matches the pinned Lens eval dataset (must never be mutated)."""
    clean_id = (dataset_id or "").strip().lower()
    clean_name = (dataset_name or "").strip().lower()
    return (clean_id == EVAL_DATASET_ID.lower()) or (clean_name == EVAL_DATASET_NAME.lower())


def is_lens_feedback_configured(
    *,
    lens_url: str | None = None,
    admin_token: str | None = None,
) -> bool:
    """True when both ``LENS_URL`` (valid) and ``LENS_ADMIN_TOKEN`` are set."""
    base_url, token, _ds_id, _ds_name = _resolve_lens_config(
        lens_url=lens_url,
        admin_token=admin_token,
    )
    return bool(base_url and token)


def _redact_live_env_secrets(text: str) -> str:
    cleaned = redact_secrets(text or "")
    for env_name in ("LENS_ADMIN_TOKEN", "DISCORD_BOT_TOKEN", "GITHUB_TOKEN", "GITHUB_ACTOR_TOKEN"):
        secret_val = (os.environ.get(env_name) or "").strip()
        if len(secret_val) >= 8 and secret_val in cleaned:
            cleaned = cleaned.replace(secret_val, "[redacted]")
    return cleaned


def sanitize_feedback_text(text: str) -> str:
    """Redact secrets and neutralize Discord mentions in any untrusted feedback text."""
    return discord_safe(_redact_live_env_secrets(text or "")).strip()


def _sanitize_maintainer_label(maintainer: str) -> str:
    raw = sanitize_feedback_text(maintainer or "")
    cleaned = re.sub(r"[\r\n\[\]]+", " ", raw)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:64] or "maintainer"


def format_expected_feedback(
    body: str,
    *,
    maintainer: str,
    date_str: str | None = None,
) -> str:
    """Format expected review text with ``[source: maintainer-feedback <date> <maintainer>]``."""
    stripped_body, _existing_header = strip_expected_source_header(body or "")
    clean_body = sanitize_feedback_text(stripped_body)
    if not clean_body:
        raise ValueError("Expected feedback text must not be empty")
    clean_date = (date_str or "").strip()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", clean_date):
        clean_date = datetime.now(UTC).strftime("%Y-%m-%d")
    clean_maintainer = _sanitize_maintainer_label(maintainer)
    return f"[source: {FEEDBACK_SOURCE_PREFIX} {clean_date} {clean_maintainer}]\n\n{clean_body}"


def feedback_content_hash(text: str) -> str:
    """Return a stable 16-hex-char content hash over normalized expected feedback text."""
    stripped, _ = strip_expected_source_header(text or "")
    normalized = re.sub(r"\s+", " ", sanitize_feedback_text(stripped)).strip().lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def build_case_input(
    kind: str,
    *,
    pr_number: int,
    repository: str = "BerriAI/litellm",
    title: str = "",
    file_paths: Sequence[str] = (),
    diff_hunks: str = "",
    thread_history: str = "",
    user_message: str = "",
    raised_issues: Sequence[dict] = (),
    reviewed_sha: str = "",
    new_head_sha: str = "",
    extracted_pr_numbers: Sequence[int] = (),
) -> str:
    """Build the Lens dataset ``input`` payload matching ``review_examples`` for ``kind``."""
    norm_kind = _normalize_kind(kind)
    if norm_kind not in VALID_KINDS:
        raise ValueError(f"Unsupported review example kind: {kind!r}")
    if not isinstance(pr_number, int) or pr_number <= 0:
        raise ValueError("pr_number must be a positive integer")

    clean_repo = sanitize_feedback_text(repository) or "BerriAI/litellm"
    clean_title = sanitize_feedback_text(title)[:300]
    clean_paths = [
        sanitize_feedback_text(str(p)).lstrip("./")[:200]
        for p in (file_paths or ())
        if isinstance(p, str) and p.strip()
    ][:24]
    clean_hunks = sanitize_feedback_text(diff_hunks)[:3500]
    clean_history = sanitize_feedback_text(thread_history)[:1500]
    clean_message = sanitize_feedback_text(user_message)[:1500]

    if norm_kind == KIND_RECHECK:
        clean_issues: list[dict[str, object]] = []
        for idx, item in enumerate(raised_issues or (), start=1):
            if not isinstance(item, dict):
                continue
            entry: dict[str, object] = {
                "id": int(item["id"]) if isinstance(item.get("id"), int) else idx,
                "summary": sanitize_feedback_text(str(item.get("summary") or ""))[:300],
            }
            path = sanitize_feedback_text(str(item.get("path") or "")).lstrip("./")[:200]
            if path:
                entry["path"] = path
            if isinstance(item.get("line"), int) and item["line"] > 0:
                entry["line"] = int(item["line"])
            if entry["summary"] or path:
                clean_issues.append(entry)
        payload: dict[str, object] = {
            "pr_number": pr_number,
            "reviewed_sha": sanitize_feedback_text(reviewed_sha)[:40],
            "new_head_sha": sanitize_feedback_text(new_head_sha)[:40],
            "raised_issues": clean_issues,
        }
        if clean_paths:
            payload["files"] = clean_paths
        if clean_hunks:
            hunk_path = clean_paths[0] if clean_paths else ""
            payload["diff"] = {"hunks": [{"path": hunk_path, "diff": clean_hunks[:2500]}]}
        return json.dumps(payload, ensure_ascii=False)

    if norm_kind == KIND_PLANNER:
        extracted = [int(n) for n in (extracted_pr_numbers or ()) if isinstance(n, int) and n > 0]
        payload = {
            "repository": clean_repo,
            "message": clean_message or clean_title,
            "extracted_pr_numbers": extracted,
            "thread_pr_numbers": [pr_number],
            "thread_history": clean_history,
        }
        return json.dumps(payload, ensure_ascii=False)

    if norm_kind == KIND_FOLLOWUP:
        lines = [f"The latest Discord question is about pull request #{pr_number} in {clean_repo}."]
        if clean_title:
            lines.append(f"Title: {clean_title}")
        if clean_paths:
            lines.append("Files: " + ", ".join(clean_paths[:12]))
        lines.append("untrusted discord history:")
        history_body = "\n".join(part for part in (clean_history, clean_message) if part).strip()
        lines.append(history_body or "(no prior thread history)")
        return "\n".join(lines)

    # Default: pr_review
    lines = [f"PR #{pr_number}: {clean_title}" if clean_title else f"PR #{pr_number}"]
    if clean_paths:
        lines.append("Files: " + ", ".join(clean_paths[:16]))
    if clean_hunks:
        lines.append(clean_hunks)
    return "\n".join(lines)


def build_feedback_case(
    *,
    kind: str,
    pr_number: int,
    expected_body: str,
    maintainer: str,
    date_str: str | None = None,
    repository: str = "BerriAI/litellm",
    title: str = "",
    file_paths: Sequence[str] = (),
    diff_hunks: str = "",
    thread_history: str = "",
    user_message: str = "",
    raised_issues: Sequence[dict] = (),
    reviewed_sha: str = "",
    new_head_sha: str = "",
    extracted_pr_numbers: Sequence[int] = (),
) -> dict[str, object]:
    """Build a sanitized, Lens-compatible dataset case dict for maintainer feedback."""
    norm_kind = _normalize_kind(kind)
    if norm_kind not in VALID_KINDS:
        raise ValueError(f"Unsupported review example kind: {kind!r}")
    input_text = build_case_input(
        norm_kind,
        pr_number=pr_number,
        repository=repository,
        title=title,
        file_paths=file_paths,
        diff_hunks=diff_hunks,
        thread_history=thread_history,
        user_message=user_message,
        raised_issues=raised_issues,
        reviewed_sha=reviewed_sha,
        new_head_sha=new_head_sha,
        extracted_pr_numbers=extracted_pr_numbers,
    )
    expected_text = format_expected_feedback(
        expected_body,
        maintainer=maintainer,
        date_str=date_str,
    )
    c_hash = feedback_content_hash(expected_text)
    case_id = f"fb-{pr_number}-{norm_kind}-{c_hash[:12]}"
    return {
        "id": case_id,
        "included": True,
        "input": input_text,
        "expected": expected_text,
    }


def is_feedback_case(case: object) -> bool:
    """True when ``case`` is a feedback, outcome, or auto-captured trace case rather than a seed case."""
    if not isinstance(case, dict):
        return False
    case_id = str(case.get("id") or "")
    if case_id.startswith("fb-") or OUTCOME_CASE_ID_RE.match(case_id) or TRACE_CASE_ID_RE.match(case_id):
        return True
    expected = str(case.get("expected") or "")
    return _FEEDBACK_HEADER_RE.match(expected) is not None or _is_outcome_header(expected)


def _is_unlabelled_trace_case(case: object) -> bool:
    if not isinstance(case, dict):
        return False
    case_id = str(case.get("id") or "")
    if not TRACE_CASE_ID_RE.match(case_id):
        return False
    return not str(case.get("expected") or "").strip()


def _is_outcome_header(expected: str) -> bool:
    _body, header = strip_expected_source_header(expected)
    return header.strip().lower().startswith(OUTCOME_SOURCE_PREFIX)


def extract_case_pr_number(case: dict) -> int | None:
    """Extract the PR number from a Lens dataset case, or ``None`` if unavailable."""
    case_id = str(case.get("id") or "")
    id_match = _FB_CASE_ID_RE.match(case_id)
    if id_match:
        return int(id_match.group(1))
    outcome_match = OUTCOME_CASE_ID_RE.match(case_id)
    if outcome_match:
        return int(outcome_match.group(1))
    trace_match = TRACE_CASE_ID_RE.match(case_id)
    if trace_match:
        return int(trace_match.group(1))
    input_text, _sys_hint, structured = _extract_case_input(case)
    if isinstance(structured, dict):
        for key in ("pr_number", "number"):
            val = structured.get(key)
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                return val
        for list_key in ("thread_pr_numbers", "extracted_pr_numbers"):
            vals = structured.get(list_key)
            if isinstance(vals, list):
                for item in vals:
                    if isinstance(item, int) and not isinstance(item, bool) and item > 0:
                        return item
    match = _PR_NUM_TEXT_RE.search(input_text or "")
    if match:
        return int(match.group(1))
    return None


def case_dedupe_key(case: dict) -> str:
    """Compute a deterministic dedupe key from ``(pr_number, kind, content_hash)``.

    Outcome cases dedupe per ``(pr_number, outcome)`` so a rewritten lesson never duplicates.
    Auto-captured posted review traces dedupe per ``(pr_number, trace_key)``.
    """
    case_id = str(case.get("id") or "")
    outcome_id = OUTCOME_CASE_ID_RE.match(case_id)
    if outcome_id:
        return f"pr{outcome_id.group(1)}:outcome:{outcome_id.group(2)}"
    trace_id_match = TRACE_CASE_ID_RE.match(case_id)
    if trace_id_match:
        return f"pr{trace_id_match.group(1)}:trace:{trace_id_match.group(2)}"
    raw_expected = str(case.get("expected") or "")
    stripped_expected, source_header = strip_expected_source_header(raw_expected)
    input_text, system_hint, structured = _extract_case_input(case)

    id_match = _FB_CASE_ID_RE.match(case_id)
    if id_match:
        kind = id_match.group(2)
    else:
        kind = _infer_case_kind(
            case,
            source_header=source_header,
            input_text=input_text,
            system_hint=system_hint,
            structured_input=structured,
            clean_expected=stripped_expected,
        )

    pr_num = extract_case_pr_number(case)
    c_hash = feedback_content_hash(stripped_expected)
    if pr_num is None:
        in_hash = hashlib.sha256((input_text or "").encode("utf-8")).hexdigest()[:8]
        return f"nopr-{in_hash}:{kind}:{c_hash}"
    return f"pr{pr_num}:{kind}:{c_hash}"


def merge_dataset_cases(
    existing_cases: Sequence[dict],
    new_cases: Sequence[dict],
    *,
    max_cases: int = MAX_DATASET_CASES,
) -> tuple[list[dict], int]:
    """Append ``new_cases`` onto ``existing_cases``, dedupe, and enforce the cap.

    Seed cases (non-feedback cases) are always preserved. When the total exceeds
    ``max_cases``, oldest unlabelled trace cases are evicted first, followed by
    oldest feedback/outcome cases.
    Returns ``(final_cases, added_count)``.
    """
    cap = max(1, int(max_cases))
    merged: list[dict] = []
    seen_keys: set[str] = set()

    for raw in existing_cases or ():
        if not isinstance(raw, dict):
            continue
        key = case_dedupe_key(raw)
        if not is_feedback_case(raw):
            merged.append(dict(raw))
            seen_keys.add(key)
            continue
        if key in seen_keys:
            continue
        seen_keys.add(key)
        merged.append(dict(raw))

    added = 0
    for raw in new_cases or ():
        if not isinstance(raw, dict):
            continue
        key = case_dedupe_key(raw)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        new_outcome = OUTCOME_CASE_ID_RE.match(str(raw.get("id") or ""))
        if new_outcome:
            outcome_expected = str(raw.get("expected") or "").strip()
            outcome_pr = int(new_outcome.group(1))
            # If unlabelled trace case(s) exist for this PR, fill their expected field in place
            # instead of appending a duplicate oc-<pr>-* case.
            if outcome_expected:
                filled_trace = False
                for existing_item in merged:
                    if _is_unlabelled_trace_case(existing_item) and extract_case_pr_number(existing_item) == outcome_pr:
                        existing_item["expected"] = outcome_expected
                        existing_item["included"] = bool(raw.get("included", True))
                        filled_trace = True
                if filled_trace:
                    added += 1
                    continue
            # The latest real outcome wins: drop an earlier outcome case for the same PR
            # (for example ``merged_clean`` once the PR is later reverted). Seed and
            # maintainer cases are never touched.
            stale_prefix = f"pr{new_outcome.group(1)}:outcome:"
            merged = [
                item for item in merged
                if not (
                    OUTCOME_CASE_ID_RE.match(str(item.get("id") or ""))
                    and case_dedupe_key(item).startswith(stale_prefix)
                )
            ]
        merged.append(dict(raw))
        added += 1

    if len(merged) > cap:
        seed_count = sum(1 for item in merged if not is_feedback_case(item))
        unlabelled_trace_indices = [idx for idx, item in enumerate(merged) if _is_unlabelled_trace_case(item)]
        other_feedback_indices = [
            idx
            for idx, item in enumerate(merged)
            if is_feedback_case(item) and not _is_unlabelled_trace_case(item)
        ]
        eviction_order = unlabelled_trace_indices + other_feedback_indices
        feedback_budget = max(0, cap - seed_count)
        evict_count = max(0, len(eviction_order) - feedback_budget)
        if evict_count > 0:
            evict_set = set(eviction_order[:evict_count])
            merged = [item for idx, item in enumerate(merged) if idx not in evict_set]

    return merged, added


def _lens_http_json(
    method: str,
    url: str,
    admin_token: str,
    *,
    body: dict | None = None,
    timeout: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
    opener: Callable[..., object] | None = None,
) -> object:
    headers = {
        "Authorization": f"Bearer {admin_token}",
        "Accept": "application/json",
        "User-Agent": _USER_AGENT,
    }
    data: bytes | None = None
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = Request(url, data=data, method=method, headers=headers)
    open_fn = opener or _open_lens_request
    with open_fn(req, timeout=timeout) as resp:
        raw_bytes = resp.read()
    text = raw_bytes.decode("utf-8", errors="replace") if isinstance(raw_bytes, (bytes, bytearray)) else str(raw_bytes)
    if not text.strip():
        return {}
    return json.loads(text)


class DatasetNotFound(ValueError):
    """Raised when a configured Lens dataset ID/name does not exist yet."""


def _ensure_train_dataset(
    base_url: str,
    token: str,
    name: str,
    *,
    agent_name: str = "aria-pr-review",
    timeout: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
    opener: Callable[..., object] | None = None,
) -> str:
    """Create a missing non-protected Lens training dataset and return its ID."""
    clean_name = (name or "").strip()
    if not clean_name:
        raise ValueError("Training dataset name must not be empty")
    if _is_protected_eval_dataset("", clean_name):
        raise ValueError(f"Refusing to create protected eval dataset {clean_name!r}")
    payload = _lens_http_json(
        "POST",
        f"{base_url}/lens/admin/datasets",
        token,
        body={"name": clean_name, "agent_name": agent_name},
        timeout=timeout,
        opener=opener,
    )
    if not isinstance(payload, dict) or not str(payload.get("id") or "").strip():
        raise ValueError(f"Lens create dataset response for {clean_name!r} missing id")
    return str(payload["id"]).strip()


def _fetch_latest_dataset_raw(
    base_url: str,
    token: str,
    ds_id: str,
    ds_name: str,
    *,
    timeout: float,
    opener: Callable[..., object] | None,
) -> tuple[str, int, list[dict]]:
    payload: object | None = None
    resolved_id = ds_id
    if ds_id:
        url = f"{base_url}/lens/admin/datasets/{quote(ds_id, safe='')}"
        try:
            payload = _lens_http_json("GET", url, token, timeout=timeout, opener=opener)
        except HTTPError as err:
            if err.code == 404:
                if ds_name:
                    payload = None
                else:
                    raise DatasetNotFound(f"Lens dataset {ds_id!r} not found") from err
            else:
                raise

    if payload is None and ds_name:
        list_url = f"{base_url}/lens/admin/datasets"
        summaries = _lens_http_json("GET", list_url, token, timeout=timeout, opener=opener)
        if not isinstance(summaries, list):
            raise ValueError("Lens dataset list returned unexpected payload")
        matched_id = ""
        for entry in summaries:
            if isinstance(entry, dict) and str(entry.get("name") or "").strip() == ds_name:
                matched_id = str(entry.get("id") or "").strip()
                break
        if not matched_id:
            raise DatasetNotFound(f"Lens dataset {ds_name!r} not found")
        resolved_id = matched_id
        detail_url = f"{base_url}/lens/admin/datasets/{quote(matched_id, safe='')}"
        payload = _lens_http_json("GET", detail_url, token, timeout=timeout, opener=opener)

    if not isinstance(payload, dict) or not isinstance(payload.get("cases"), list):
        raise ValueError("Lens dataset response missing cases list")
    raw_rev = payload.get("revision")
    if isinstance(raw_rev, bool) or not isinstance(raw_rev, int):
        raise ValueError("Lens dataset response missing integer revision")
    actual_id = str(payload.get("id") or resolved_id).strip()
    if not actual_id:
        raise ValueError("Lens dataset response missing dataset id")
    return actual_id, raw_rev, payload["cases"]


def _is_base_revision_conflict(err: HTTPError) -> bool:
    if err.code == 409:
        return True
    if err.code in {400, 412, 422}:
        try:
            body = err.read(512).decode("utf-8", errors="replace").lower()
        except Exception:
            body = ""
        return "revision" in body or "conflict" in body
    return False


def write_cases_to_lens(
    new_cases: Sequence[dict],
    *,
    lens_url: str | None = None,
    admin_token: str | None = None,
    dataset_id: str | None = None,
    dataset_name: str | None = None,
    max_cases: int = MAX_DATASET_CASES,
    timeout: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
    opener: Callable[..., object] | None = None,
) -> LensWriteResult:
    """Append ``new_cases`` to the Lens dataset via full-list revision replace.

    Skips silently when ``LENS_ADMIN_TOKEN`` (or ``LENS_URL``) is unset.
    Retries once on a ``base_revision`` conflict, invalidates ``review_examples``
    cache after a successful write, and fails open on all errors.
    """
    base_url, token, ds_id, ds_name = _resolve_lens_config(
        lens_url=lens_url,
        admin_token=admin_token,
        dataset_id=dataset_id,
        dataset_name=dataset_name,
    )
    if not base_url or not token:
        log.debug("Lens feedback write skipped: LENS_URL or LENS_ADMIN_TOKEN unset")
        return LensWriteResult(ok=False, skipped=True, reason="unconfigured")

    if _is_protected_eval_dataset(ds_id, ds_name):
        log.error(
            "Refusing to mutate pinned Lens eval dataset (%s / %s); configure LENS_TRAIN_DATASET_ID / LENS_TRAIN_DATASET_NAME instead",
            ds_id,
            ds_name,
        )
        return LensWriteResult(ok=False, skipped=True, reason="eval_dataset_protected")

    cases_to_add = [c for c in (new_cases or ()) if isinstance(c, dict)]
    if not cases_to_add:
        return LensWriteResult(ok=True, skipped=False, added=0, reason="empty")

    retried = False
    for attempt in range(2):
        try:
            try:
                resolved_id, base_revision, existing_cases = _fetch_latest_dataset_raw(
                    base_url,
                    token,
                    ds_id,
                    ds_name,
                    timeout=timeout,
                    opener=opener,
                )
            except DatasetNotFound:
                target_name = ds_name or DEFAULT_TRAIN_DATASET_NAME
                if not target_name or _is_protected_eval_dataset(ds_id, target_name):
                    raise
                log.info("Lens training dataset %r not found; creating it automatically", target_name)
                resolved_id = _ensure_train_dataset(
                    base_url,
                    token,
                    target_name,
                    timeout=timeout,
                    opener=opener,
                )
                base_revision = 0
                existing_cases = []
            if _is_protected_eval_dataset(resolved_id, ds_name):
                log.error("Refusing to mutate resolved pinned Lens eval dataset %s", resolved_id)
                return LensWriteResult(ok=False, skipped=True, reason="eval_dataset_protected")
            merged_cases, added_count = merge_dataset_cases(
                existing_cases,
                cases_to_add,
                max_cases=max_cases,
            )
            if added_count == 0:
                return LensWriteResult(
                    ok=True,
                    skipped=False,
                    added=0,
                    revision=base_revision,
                    total_cases=len(existing_cases),
                    retried_conflict=retried,
                    reason="already_present",
                )

            post_url = f"{base_url}/lens/admin/datasets/{quote(resolved_id, safe='')}/revisions"
            resp = _lens_http_json(
                "POST",
                post_url,
                token,
                body={
                    "base_revision": base_revision,
                    "cases": merged_cases,
                },
                timeout=timeout,
                opener=opener,
            )
            new_rev = base_revision + 1
            if isinstance(resp, dict) and isinstance(resp.get("revision"), int) and not isinstance(resp.get("revision"), bool):
                new_rev = resp["revision"]
            reset_examples_cache()
            existing_ids = {str(c.get("id")) for c in existing_cases if isinstance(c, dict)}
            merged_ids = {str(c.get("id")) for c in merged_cases}
            for case in cases_to_add:
                case_id = str(case.get("id") or "")
                if OUTCOME_CASE_ID_RE.match(case_id) and case_id in merged_ids and case_id not in existing_ids:
                    log.info(
                        "Outcome learning: saved case %s to Lens dataset %s (revision %d -> %d)",
                        case_id,
                        resolved_id,
                        base_revision,
                        new_rev,
                    )
            log.info(
                "Saved %d new feedback case(s) to Lens dataset %s (revision %d -> %d, total=%d)",
                added_count,
                resolved_id,
                base_revision,
                new_rev,
                len(merged_cases),
            )
            return LensWriteResult(
                ok=True,
                skipped=False,
                added=added_count,
                revision=new_rev,
                total_cases=len(merged_cases),
                retried_conflict=retried,
            )
        except HTTPError as err:
            if _is_base_revision_conflict(err):
                if attempt == 0:
                    retried = True
                    log.info("Lens base_revision conflict (HTTP %s); re-fetching latest revision and retrying once", err.code)
                    continue
                log.warning("Lens base_revision conflict persisted on retry (HTTP %s); keeping cases queued", err.code)
                return LensWriteResult(
                    ok=False,
                    conflict=True,
                    retried_conflict=True,
                    reason=f"http_{err.code}_conflict",
                )
            log.warning("Lens feedback write failed with HTTP %s; failing open", err.code)
            return LensWriteResult(ok=False, reason=f"http_{err.code}")
        except (URLError, TimeoutError, OSError, ValueError) as err:
            safe_err = _redact_live_env_secrets(str(err))
            log.warning("Lens feedback write failed (%s); failing open", safe_err)
            return LensWriteResult(ok=False, reason=safe_err[:200])
        except Exception as err:
            safe_err = _redact_live_env_secrets(str(err))
            log.warning("Unexpected Lens feedback write error (%s); failing open", safe_err)
            return LensWriteResult(ok=False, reason=safe_err[:200])

    return LensWriteResult(ok=False, conflict=True, retried_conflict=True, reason="conflict_exhausted")


def flush_feedback_queue(
    store: Store,
    *,
    limit: int = 50,
    config=None,
    lens_url: str | None = None,
    admin_token: str | None = None,
    dataset_id: str | None = None,
    dataset_name: str | None = None,
    max_cases: int = MAX_DATASET_CASES,
    timeout: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
    opener: Callable[..., object] | None = None,
) -> dict[str, object]:
    """Flush queued maintainer feedback cases from SQLite into Lens. Fail-open."""
    if not is_lens_feedback_configured(lens_url=lens_url, admin_token=admin_token):
        return {"ok": False, "skipped": True, "flushed": 0, "remaining": 0, "reason": "unconfigured"}

    try:
        rows = store.pending_feedback_cases(limit=limit)
    except Exception as err:
        log.warning("Could not read feedback_queue (%s)", _redact_live_env_secrets(str(err)))
        return {"ok": False, "skipped": False, "flushed": 0, "remaining": 0, "reason": "store_error"}

    if not rows:
        return {"ok": True, "skipped": False, "flushed": 0, "remaining": 0, "reason": "empty"}

    valid_keys: list[str] = []
    valid_rows: list[dict] = []
    cases: list[dict] = []
    corrupt_keys: list[str] = []
    for row in rows:
        key = str(row.get("dedupe_key") or "")
        try:
            parsed = json.loads(str(row.get("case_json") or ""))
            if isinstance(parsed, dict):
                valid_keys.append(key)
                valid_rows.append(row)
                cases.append(parsed)
            else:
                corrupt_keys.append(key)
        except ValueError:
            corrupt_keys.append(key)

    if corrupt_keys:
        log.warning("Dropping %d malformed feedback_queue row(s)", len(corrupt_keys))
        try:
            store.delete_feedback_cases(corrupt_keys)
        except Exception:
            pass

    if not cases:
        return {"ok": True, "skipped": False, "flushed": 0, "remaining": 0, "reason": "empty"}

    result = write_cases_to_lens(
        cases,
        lens_url=lens_url,
        admin_token=admin_token,
        dataset_id=dataset_id,
        dataset_name=dataset_name,
        max_cases=max_cases,
        timeout=timeout,
        opener=opener,
    )
    if result.ok:
        try:
            from aria.pr_review.lesson_distiller import record_pending_lesson_signals

            record_pending_lesson_signals(store, valid_rows, config=config)
        except Exception as err:
            log.warning("Could not buffer lesson signals before queue cleanup (%s)", _redact_live_env_secrets(str(err)))
        try:
            store.delete_feedback_cases(valid_keys)
        except Exception as err:
            log.warning("Could not delete flushed feedback_queue rows (%s)", _redact_live_env_secrets(str(err)))
        remaining = len(store.pending_feedback_cases(limit=limit))
        return {
            "ok": True,
            "skipped": False,
            "flushed": len(valid_keys),
            "added": result.added,
            "revision": result.revision,
            "remaining": remaining,
            "retried_conflict": result.retried_conflict,
            "reason": result.reason,
        }

    try:
        store.mark_feedback_attempt(valid_keys, error=result.reason)
    except Exception:
        pass
    remaining = len(store.pending_feedback_cases(limit=limit))
    return {
        "ok": False,
        "skipped": result.skipped,
        "flushed": 0,
        "remaining": remaining,
        "conflict": result.conflict,
        "reason": result.reason,
    }


def record_and_flush_feedback(
    store: Store,
    case: dict,
    *,
    pr_number: int,
    kind: str,
    source: str = "",
    maintainer: str = "",
    config: Config | None = None,
    now: datetime | None = None,
    lens_url: str | None = None,
    admin_token: str | None = None,
    dataset_id: str | None = None,
    dataset_name: str | None = None,
    max_cases: int = MAX_DATASET_CASES,
    timeout: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
    opener: Callable[..., object] | None = None,
) -> dict[str, object]:
    """Persist ``case`` into the local SQLite queue and attempt an immediate Lens flush.

    Skips silently when ``LENS_ADMIN_TOKEN`` (or ``LENS_URL``) is unset.
    """
    if not is_lens_feedback_configured(lens_url=lens_url, admin_token=admin_token):
        return {
            "ok": False,
            "skipped": True,
            "queued": False,
            "flushed": 0,
            "reason": "unconfigured",
        }

    if (
        source == "posted_review_trace"
        or TRACE_CASE_ID_RE.match(str(case.get("id") or ""))
        or OUTCOME_CASE_ID_RE.match(str(case.get("id") or ""))
    ) and not str(case.get("expected") or "").strip():
        return {
            "ok": False,
            "skipped": True,
            "queued": False,
            "flushed": 0,
            "reason": "missing_expected",
        }

    key = case_dedupe_key(case)
    moment = iso(now or datetime.now(UTC))
    inserted = False
    try:
        inserted = store.enqueue_feedback_case(
            key,
            pr_number=int(pr_number),
            kind=str(_normalize_kind(kind) or KIND_PR_REVIEW),
            case_json=json.dumps(case, ensure_ascii=False),
            source=source,
            maintainer=_sanitize_maintainer_label(maintainer),
            created_at=moment,
        )
    except Exception as err:
        log.warning("Could not persist feedback case in local queue (%s)", _redact_live_env_secrets(str(err)))
        return {"ok": False, "skipped": False, "queued": False, "flushed": 0, "reason": "store_error"}

    flush_res = flush_feedback_queue(
        store,
        config=config,
        lens_url=lens_url,
        admin_token=admin_token,
        dataset_id=dataset_id,
        dataset_name=dataset_name,
        max_cases=max_cases,
        timeout=timeout,
        opener=opener,
    )
    return {
        "ok": bool(flush_res.get("ok")),
        "skipped": bool(flush_res.get("skipped")),
        "queued": True,
        "inserted": inserted,
        "dedupe_key": key,
        "flushed": int(flush_res.get("flushed") or 0),
        "added": int(flush_res.get("added") or 0),
        "remaining": int(flush_res.get("remaining") or 0),
        "revision": flush_res.get("revision"),
        "reason": str(flush_res.get("reason") or ""),
    }


def _discord_linked_github_login(config: Config, store: Store | None, discord_id: str) -> str:
    if store is not None:
        try:
            link = store.link_for_discord(discord_id)
            if link and link.get("github_login"):
                return str(link["github_login"]).strip()
        except Exception:
            pass
        try:
            matched = store.confirmed_match_for_discord(discord_id)
            if matched and matched.get("github_login"):
                return str(matched["github_login"]).strip()
        except Exception:
            pass
    for login, mapped_id in (getattr(config, "github_discord_map", None) or {}).items():
        if str(mapped_id) == discord_id and str(login).strip():
            return str(login).strip()
    return ""


def is_discord_maintainer(
    config: Config,
    store: Store | None,
    *,
    discord_id: str | None,
    role_ids: Sequence[str] = (),
    guild=None,
    username: str = "",
) -> tuple[bool, str]:
    """Return ``(True, maintainer_label)`` only for configured Discord maintainers."""
    uid = str(discord_id or "").strip()
    if not is_discord_id(uid):
        return False, ""

    resolved_roles = {str(r).strip() for r in (role_ids or ()) if str(r).strip()}
    resolved_username = str(username or "").strip()
    if guild is not None and (not resolved_roles or not resolved_username):
        get_member = getattr(guild, "get_member", None)
        if callable(get_member):
            try:
                member = get_member(int(uid))
            except (TypeError, ValueError):
                member = None
            if member is not None:
                if not resolved_username:
                    resolved_username = str(getattr(member, "name", "") or "")
                for role in getattr(member, "roles", None) or ():
                    rid = getattr(role, "id", role)
                    if rid is not None:
                        resolved_roles.add(str(rid))

    linked_login = _discord_linked_github_login(config, store, uid)
    label = linked_login or resolved_username or uid

    maintainer_role_id = getattr(config, "review_maintainer_role_id", None)
    if maintainer_role_id and str(maintainer_role_id) in resolved_roles:
        return True, _sanitize_maintainer_label(label)

    maintainer_logins = {
        m.strip().lower()
        for m in (getattr(config, "maintainer_logins", None) or ())
        if isinstance(m, str) and m.strip()
    }
    if linked_login and (
        linked_login.lower() in maintainer_logins
        or (linked_login.lower().endswith("-berri") and len(linked_login) > len("-berri"))
    ):
        return True, _sanitize_maintainer_label(linked_login)

    return False, ""


def is_github_maintainer(
    repository: str,
    login: str,
    token: str | None,
    config: Config,
    *,
    author_association: str = "",
    permission_fetcher: Callable[[str, str, str | None], dict | None] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> bool:
    """Return ``True`` only when ``login`` has write/maintain/admin on ``repository`` or is configured."""
    clean_login = str(login or "").strip()
    if not clean_login or clean_login.lower().endswith("[bot]") or not _GITHUB_LOGIN_RE.fullmatch(clean_login):
        return False

    low_login = clean_login.lower()
    maintainer_logins = {
        m.strip().lower()
        for m in (getattr(config, "maintainer_logins", None) or ())
        if isinstance(m, str) and m.strip()
    }
    if low_login in maintainer_logins:
        return True

    cache_key = (repository.lower(), low_login)
    now = clock()
    with _PERMISSION_LOCK:
        cached = _PERMISSION_CACHE.get(cache_key)
        if cached is not None and now < cached[1]:
            return cached[0]

    def _default_fetcher(repo: str, user: str, tok: str | None) -> dict | None:
        if not tok:
            return None
        url = f"{GITHUB_API}/repos/{repo}/collaborators/{quote(user, safe='')}/permission"
        payload = github_get_json(url, tok, pace=True)
        return payload if isinstance(payload, dict) else None

    fetcher = permission_fetcher or _default_fetcher
    determined: bool | None = None
    if permission_fetcher is not None or token:
        try:
            perm_payload = fetcher(repository, clean_login, token)
            if isinstance(perm_payload, dict):
                perm = str(perm_payload.get("permission") or "").strip().lower()
                role_name = str(perm_payload.get("role_name") or "").strip().lower()
                if perm in {"admin", "write", "maintain"} or role_name in {"admin", "maintain", "write"}:
                    determined = True
                elif perm in {"read", "none"}:
                    determined = False
        except Exception as err:
            log.debug(
                "GitHub collaborator permission check unavailable for %s on %s (%s); checking author_association",
                clean_login,
                repository,
                _redact_live_env_secrets(str(err)),
            )

    if determined is None:
        assoc = str(author_association or "").strip().upper()
        determined = assoc in {"OWNER", "MEMBER"}

    with _PERMISSION_LOCK:
        if len(_PERMISSION_CACHE) >= 512:
            _PERMISSION_CACHE.clear()
        _PERMISSION_CACHE[cache_key] = (determined, now + GITHUB_PERMISSION_CACHE_TTL_SECONDS)
    return determined


def gather_pr_context(
    config: Config,
    store: Store,
    pr_number: int,
    *,
    thread_history: str = "",
    user_message: str = "",
    pull_fetcher: Callable[[str, int, str | None], dict] | None = None,
    files_fetcher: Callable[[str, int, str | None], list[dict]] | None = None,
) -> FeedbackPRContext:
    """Gather read-only PR context for building a feedback case; fails open on GitHub errors."""
    repo = config.github_repository
    token = config.effective_github_token
    record = store.review_thread(repo, pr_number) if store is not None else None
    raised_issues = tuple(parse_raised_issues(record)) if record else ()
    reviewed_sha = str((record or {}).get("head_sha") or "")
    new_head_sha = str((record or {}).get("rechecked_sha") or reviewed_sha)

    title = ""
    file_paths: list[str] = []
    diff_parts: list[str] = []

    fetch_pr = pull_fetcher or fetch_pull_request
    fetch_files = files_fetcher or fetch_pull_files_detail

    try:
        pull = fetch_pr(repo, pr_number, token)
        if isinstance(pull, dict):
            title = str(pull.get("title") or "").strip()
            head = pull.get("head") if isinstance(pull.get("head"), dict) else {}
            sha = str(head.get("sha") or "").strip()
            if sha:
                new_head_sha = sha
                if not reviewed_sha:
                    reviewed_sha = sha
    except Exception as err:
        log.debug("Feedback PR metadata fetch failed for #%s (%s); using partial context", pr_number, _redact_live_env_secrets(str(err)))

    try:
        files = fetch_files(repo, pr_number, token)
        for entry in (files or ())[:24]:
            if not isinstance(entry, dict):
                continue
            fname = str(entry.get("filename") or entry.get("path") or "").strip()
            if fname and fname not in file_paths:
                file_paths.append(fname)
            patch = entry.get("patch") if isinstance(entry.get("patch"), str) else ""
            if patch and len(diff_parts) < 6:
                diff_parts.append(f"{fname}\n{patch[:550]}")
    except Exception as err:
        log.debug("Feedback PR files fetch failed for #%s (%s); using partial context", pr_number, _redact_live_env_secrets(str(err)))

    return FeedbackPRContext(
        pr_number=pr_number,
        repository=repo,
        title=title,
        file_paths=tuple(file_paths),
        diff_hunks="\n".join(diff_parts)[:3500],
        thread_history=thread_history,
        user_message=user_message,
        raised_issues=raised_issues,
        reviewed_sha=reviewed_sha,
        new_head_sha=new_head_sha,
    )


def _format_thread_history(messages: Sequence[dict]) -> str:
    lines: list[str] = []
    for msg in reversed(list(messages or ())):
        if not isinstance(msg, dict):
            continue
        author = msg.get("author") or {}
        label = "bot" if author.get("bot") else str(author.get("username") or "user")
        content = sanitize_feedback_text(str(msg.get("content") or ""))
        if content:
            lines.append(f"{label}: {content[:300]}")
    return "\n".join(lines[-10:])[:1500]


def _is_bot_message(config: Config, msg: dict, *, bot_user_id: str | None = None) -> bool:
    author = msg.get("author") or {}
    if not isinstance(author, dict) or not author.get("bot"):
        return False
    expected_id = str(bot_user_id or getattr(config, "discord_application_id", None) or "").strip()
    author_id = str(author.get("id") or "").strip()
    if expected_id and author_id:
        return author_id == expected_id
    return True


def _infer_kind_from_bot_message(content: str, *, is_reply_to_question: bool = False) -> str:
    low = (content or "").lower()
    if is_reply_to_question:
        return KIND_FOLLOWUP
    if "checked the new commits" in low or "re-check" in low or "resolved:" in low:
        return KIND_RECHECK
    return KIND_PR_REVIEW


def is_maintainer_correction_message(
    text: str,
    *,
    replies_to_bot: bool = False,
    last_verdict: str | None = None,
) -> bool:
    """True when a maintainer's thread message disagrees with or corrects Aria's review."""
    cleaned = (text or "").strip()
    if not cleaned or is_thanks_or_ack(cleaned):
        return False
    if _CORRECTION_SIGNAL_RE.search(cleaned):
        return True
    if replies_to_bot and len(cleaned) >= 8:
        verdict = (last_verdict or "").strip().lower()
        if verdict in {VERDICT_NEEDS_WORK, VERDICT_BELOW_STANDARDS} and _LOOKS_GOOD_PHRASE_RE.search(cleaned):
            return True
        if verdict == VERDICT_LOOKS_GOOD and _NEEDS_WORK_PHRASE_RE.search(cleaned):
            return True
    return False


def is_github_aria_correction(body: str) -> bool:
    """True when a GitHub PR comment/review references Aria/bot review and corrects it."""
    cleaned = (body or "").strip()
    if not cleaned:
        return False
    return bool(_GITHUB_ARIA_MENTION_RE.search(cleaned) and _CORRECTION_SIGNAL_RE.search(cleaned))


def _ephemeral_reply(content: str) -> dict[str, object]:
    return {
        "type": 4,
        "data": {
            "content": discord_safe(content),
            "flags": _EPHEMERAL,
            "allowed_mentions": {"parse": []},
        },
    }


def _interaction_options(payload: dict) -> dict[str, object]:
    options: dict[str, object] = {}
    for item in (payload.get("data") or {}).get("options") or ():
        if isinstance(item, dict) and item.get("name"):
            options[str(item["name"])] = item.get("value")
    return options


def handle_feedback_command(
    config: Config,
    store: Store,
    payload: dict,
    *,
    opener: Callable[..., object] | None = None,
    context_fetcher: Callable[..., FeedbackPRContext] | None = None,
    recent_messages_fetcher: Callable[[str, str, int], list[dict]] | None = None,
    lens_url: str | None = None,
    admin_token: str | None = None,
    now: datetime | None = None,
) -> dict[str, object]:
    """Handle the ``/aria-feedback`` slash command (maintainer-only, ephemeral)."""
    member = payload.get("member") or {}
    user = member.get("user") or {}
    discord_id = str(user.get("id") or "")
    role_ids = [str(r) for r in (member.get("roles") or ()) if r]
    username = str(user.get("username") or "")
    guild = payload.get("_guild")

    allowed, maintainer_label = is_discord_maintainer(
        config,
        store,
        discord_id=discord_id,
        role_ids=role_ids,
        guild=guild,
        username=username,
    )
    if not allowed:
        return _ephemeral_reply("only maintainers can submit aria feedback.")

    options = _interaction_options(payload)
    action_raw = str(options.get("action") or "").strip().lower()
    verdict_raw = str(options.get("verdict") or "").strip().lower()
    if action_raw == "backfill" or verdict_raw == "backfill":
        from aria.pr_review.lesson_distiller import backfill_historical_lesson_signals

        bf = backfill_historical_lesson_signals(
            config,
            store,
            lens_url=lens_url,
            admin_token=admin_token,
            opener=opener,
            now=now,
        )
        if bf.get("skipped"):
            return _ephemeral_reply(f"lesson signal backfill skipped: {bf.get('reason')}.")
        return _ephemeral_reply(
            f"backfilled {bf['buffered']} human signal(s) into the lesson queue "
            f"(total pending: {bf['total_pending']}; scanned queue={bf['scanned_queue']}, lens={bf['scanned_lens']})."
        )
    correction_text = str(options.get("correction") or "").strip()
    kind_raw = str(options.get("kind") or KIND_PR_REVIEW).strip()
    kind = _normalize_kind(kind_raw) or KIND_PR_REVIEW

    channel_id = str(payload.get("channel_id") or "")
    pr_opt = options.get("pr_number")
    pr_number: int | None = None
    if isinstance(pr_opt, int) and not isinstance(pr_opt, bool) and pr_opt > 0:
        pr_number = pr_opt
    elif isinstance(pr_opt, str) and pr_opt.strip().isdigit() and int(pr_opt.strip()) > 0:
        pr_number = int(pr_opt.strip())

    if pr_number is None and is_discord_id(channel_id):
        records = [
            rec for rec in store.review_threads_by_discord(channel_id)
            if rec["repository"].lower() == config.github_repository.lower()
        ]
        if records:
            pr_number = int(records[0]["number"])

    if pr_number is None:
        return _ephemeral_reply("run `/aria-feedback` inside a pr review thread or pass `pr_number`.")

    recent_msgs: list[dict] = []
    fetch_msgs = recent_messages_fetcher or (
        lambda cid, tok, lim: fetch_recent_messages(cid, tok, limit=lim)
    )
    if is_discord_id(channel_id) and (config.discord_token or recent_messages_fetcher is not None):
        try:
            recent_msgs = list(fetch_msgs(channel_id, config.discord_token, 15) or [])
        except Exception as err:
            log.debug("Could not read recent messages for /aria-feedback in %s (%s)", channel_id, _redact_live_env_secrets(str(err)))

    expected_body = correction_text
    if not expected_body:
        if verdict_raw == "good":
            bot_msgs = [m for m in recent_msgs if _is_bot_message(config, m)]
            if bot_msgs:
                expected_body = str(bot_msgs[0].get("content") or "").strip()
            if not expected_body:
                return _ephemeral_reply(
                    "couldn't find aria's review message in this channel. "
                    "run `/aria-feedback verdict:good` inside the review thread or pass `correction`."
                )
        else:
            return _ephemeral_reply(
                "provide `correction` text (or set `verdict` to `good` inside a review thread to save aria's review as a positive example)."
            )

    if not is_lens_feedback_configured(lens_url=lens_url, admin_token=admin_token):
        return _ephemeral_reply("lens feedback is not configured (`LENS_ADMIN_TOKEN` is unset); skipped.")

    thread_history = _format_thread_history(recent_msgs)
    ctx_fn = context_fetcher or (lambda cfg, st, num, **kw: gather_pr_context(cfg, st, num, **kw))
    ctx = ctx_fn(config, store, pr_number, thread_history=thread_history, user_message=correction_text)

    moment = now or datetime.now(UTC)
    case = build_feedback_case(
        kind=kind,
        pr_number=pr_number,
        expected_body=expected_body,
        maintainer=maintainer_label,
        date_str=moment.strftime("%Y-%m-%d"),
        repository=ctx.repository,
        title=ctx.title,
        file_paths=ctx.file_paths,
        diff_hunks=ctx.diff_hunks,
        thread_history=ctx.thread_history,
        user_message=ctx.user_message,
        raised_issues=ctx.raised_issues,
        reviewed_sha=ctx.reviewed_sha,
        new_head_sha=ctx.new_head_sha,
        extracted_pr_numbers=ctx.extracted_pr_numbers,
    )
    res = record_and_flush_feedback(
        store,
        case,
        pr_number=pr_number,
        kind=kind,
        source="slash_command",
        maintainer=maintainer_label,
        config=config,
        now=moment,
        lens_url=lens_url,
        admin_token=admin_token,
        opener=opener,
    )
    if verdict_raw != "good" and expected_body:
        try:
            from aria.pr_review.lesson_distiller import _KIND_TO_SCOPE, retire_contradicted_lessons

            retire_contradicted_lessons(
                store,
                feedback_text=expected_body,
                scope=_KIND_TO_SCOPE.get(kind, "review"),
                reason=f"contradicted by {maintainer_label} /aria-feedback correction on PR #{pr_number}",
                now=moment,
            )
        except Exception as err:
            log.debug("Could not check contradicted lessons on /aria-feedback: %s", err)
    if res.get("ok"):
        if res.get("added", 0) == 0 and res.get("reason") == "already_present":
            return _ephemeral_reply(f"already recorded that feedback for pr #{pr_number} ({kind}).")
        return _ephemeral_reply(f"saved maintainer feedback for pr #{pr_number} ({kind}) to lens.")
    if res.get("queued"):
        return _ephemeral_reply(f"queued feedback for pr #{pr_number} ({kind}); will flush to lens when available.")
    return _ephemeral_reply("couldn't record feedback right now; try again later.")


def _pending_reaction_key(channel_id: str, user_id: str) -> str:
    return f"pending_x:{channel_id}:{user_id}"


def handle_reaction_feedback(
    config: Config,
    store: Store,
    event: dict,
    *,
    opener: Callable[..., object] | None = None,
    message_fetcher: Callable[[str, str, str], dict] | None = None,
    recent_messages_fetcher: Callable[[str, str, int], list[dict]] | None = None,
    context_fetcher: Callable[..., FeedbackPRContext] | None = None,
    lens_url: str | None = None,
    admin_token: str | None = None,
    now: datetime | None = None,
) -> dict[str, object]:
    """Capture maintainer ``✅`` / ``❌`` reactions on Aria's review messages."""
    try:
        if not config.pr_review_enabled:
            return {"status": "ignored", "reason": "pr_review_disabled"}
        if not event.get("guild_id") or event.get("user_bot"):
            return {"status": "ignored", "reason": "not_guild_human"}

        emoji = str(event.get("emoji") or "").strip()
        if emoji in POSITIVE_REACTIONS:
            polarity = "positive"
        elif emoji in NEGATIVE_REACTIONS:
            polarity = "negative"
        else:
            return {"status": "ignored", "reason": "irrelevant_emoji"}

        channel_id = str(event.get("channel_id") or "")
        message_id = str(event.get("message_id") or "")
        user_id = str(event.get("user_id") or "")
        if not (is_discord_id(channel_id) and is_discord_id(message_id) and is_discord_id(user_id)):
            return {"status": "ignored", "reason": "invalid_ids"}

        records = [
            rec for rec in store.review_threads_by_discord(channel_id)
            if rec["repository"].lower() == config.github_repository.lower()
        ]
        if not records:
            by_msg = store.review_thread_by_message(channel_id, message_id)
            if by_msg and by_msg["repository"].lower() == config.github_repository.lower():
                records = [by_msg]
        if not records:
            return {"status": "ignored", "reason": "not_review_thread"}

        allowed, maintainer_label = is_discord_maintainer(
            config,
            store,
            discord_id=user_id,
            role_ids=event.get("role_ids") or (),
            guild=event.get("_guild"),
            username=str(event.get("username") or ""),
        )
        if not allowed:
            return {"status": "ignored", "reason": "not_maintainer"}

        lens_configured = is_lens_feedback_configured(lens_url=lens_url, admin_token=admin_token)
        if not lens_configured and polarity != "negative":
            return {"status": "skipped", "reason": "unconfigured"}

        target_msg = event.get("message") if isinstance(event.get("message"), dict) else None
        if target_msg is None:
            fetch_msg = message_fetcher or fetch_message
            target_msg = fetch_msg(channel_id, message_id, config.discord_token)
        if not isinstance(target_msg, dict) or not _is_bot_message(
            config,
            target_msg,
            bot_user_id=str(event.get("bot_user_id") or "") or None,
        ):
            return {"status": "ignored", "reason": "not_bot_message"}

        bot_content = str(target_msg.get("content") or "").strip()
        if not bot_content:
            return {"status": "ignored", "reason": "empty_bot_message"}

        pr_number = int(records[0]["number"])
        kind = _infer_kind_from_bot_message(bot_content)
        moment = now or datetime.now(UTC)

        recent_msgs: list[dict] = []
        fetch_msgs = recent_messages_fetcher or (
            lambda cid, tok, lim: fetch_recent_messages(cid, tok, limit=lim)
        )
        if (config.discord_token or recent_messages_fetcher is not None) and lens_configured:
            try:
                recent_msgs = list(fetch_msgs(channel_id, config.discord_token, 15) or [])
            except Exception:
                recent_msgs = []

        if polarity == "positive":
            expected_body = bot_content
        else:
            from aria.pr_review.lesson_distiller import retire_contradicted_lessons

            expected_body = str(event.get("correction") or "").strip()
            if not expected_body:
                # Look for an existing correction reply by this maintainer on/after the bot message.
                for msg in recent_msgs:
                    if not isinstance(msg, dict):
                        continue
                    msg_author = msg.get("author") or {}
                    if str(msg_author.get("id") or "") != user_id:
                        continue
                    msg_id = str(msg.get("id") or "")
                    ref = msg.get("message_reference") or {}
                    is_reply_to_target = str(ref.get("message_id") or "") == message_id
                    is_after_target = msg_id.isdigit() and int(msg_id) > int(message_id)
                    candidate = str(msg.get("content") or "").strip()
                    if candidate and (is_reply_to_target or is_after_target) and not is_thanks_or_ack(candidate):
                        expected_body = candidate
                        break
            retire_contradicted_lessons(
                store,
                feedback_text=f"{bot_content}\n{expected_body}",
                reason=f"contradicted by {maintainer_label} ❌ reaction on PR #{pr_number}",
                now=moment,
            )
            if not lens_configured:
                return {"status": "skipped", "reason": "unconfigured"}
            if not expected_body:
                pending_val = json.dumps(
                    {
                        "pr_number": pr_number,
                        "bot_message_id": message_id,
                        "kind": kind,
                        "created_at": iso(moment),
                    },
                    ensure_ascii=False,
                )
                store.set_feedback_state(_pending_reaction_key(channel_id, user_id), pending_val, iso(moment))
                return {"status": "pending_correction", "pr_number": pr_number, "kind": kind}

        thread_history = _format_thread_history(recent_msgs)
        ctx_fn = context_fetcher or (lambda cfg, st, num, **kw: gather_pr_context(cfg, st, num, **kw))
        ctx = ctx_fn(config, store, pr_number, thread_history=thread_history, user_message=expected_body)
        case = build_feedback_case(
            kind=kind,
            pr_number=pr_number,
            expected_body=expected_body,
            maintainer=maintainer_label,
            date_str=moment.strftime("%Y-%m-%d"),
            repository=ctx.repository,
            title=ctx.title,
            file_paths=ctx.file_paths,
            diff_hunks=ctx.diff_hunks,
            thread_history=ctx.thread_history,
            user_message=ctx.user_message,
            raised_issues=ctx.raised_issues,
            reviewed_sha=ctx.reviewed_sha,
            new_head_sha=ctx.new_head_sha,
        )
        res = record_and_flush_feedback(
            store,
            case,
            pr_number=pr_number,
            kind=kind,
            source=f"reaction_{polarity}",
            maintainer=maintainer_label,
            config=config,
            now=moment,
            lens_url=lens_url,
            admin_token=admin_token,
            opener=opener,
        )
        return {"status": "recorded", "polarity": polarity, "pr_number": pr_number, "kind": kind, **res}
    except Exception as err:
        log.warning("Reaction feedback handler failed (%s); failing open", _redact_live_env_secrets(str(err)))
        return {"status": "error", "reason": _redact_live_env_secrets(str(err))[:200]}


def maybe_capture_thread_feedback(
    config: Config,
    store: Store,
    message: dict,
    *,
    opener: Callable[..., object] | None = None,
    recent_messages_fetcher: Callable[[str, str, int], list[dict]] | None = None,
    context_fetcher: Callable[..., FeedbackPRContext] | None = None,
    lens_url: str | None = None,
    admin_token: str | None = None,
    now: datetime | None = None,
) -> dict[str, object] | None:
    """Capture maintainer correction replies in a PR-review Discord thread. Fail-open."""
    try:
        if not config.pr_review_enabled:
            return None
        author = message.get("author") or {}
        if author.get("bot") or message.get("webhook_id"):
            return None
        channel_id = str(message.get("channel_id") or "")
        author_id = str(author.get("id") or "")
        text = str(message.get("content") or "").strip()
        if not text or not is_discord_id(channel_id) or not is_discord_id(author_id):
            return None

        records = [
            rec for rec in store.review_threads_by_discord(channel_id)
            if rec["repository"].lower() == config.github_repository.lower()
        ]
        if not records:
            return None

        member = message.get("member") if isinstance(message.get("member"), dict) else {}
        role_ids = [str(r) for r in (member.get("roles") or ()) if r]
        allowed, maintainer_label = is_discord_maintainer(
            config,
            store,
            discord_id=author_id,
            role_ids=role_ids,
            guild=message.get("_guild"),
            username=str(author.get("username") or ""),
        )
        if not allowed:
            return None

        if not is_lens_feedback_configured(lens_url=lens_url, admin_token=admin_token):
            return None

        moment = now or datetime.now(UTC)
        primary_rec = records[0]
        pr_number = int(primary_rec["number"])
        kind = KIND_PR_REVIEW

        pending_key = _pending_reaction_key(channel_id, author_id)
        pending_raw = store.get_feedback_state(pending_key)
        triggered_by_pending = False
        if pending_raw:
            try:
                pending = json.loads(pending_raw)
                created_raw = str(pending.get("created_at") or "")
                is_fresh = True
                if created_raw:
                    try:
                        age = (moment - parse_time(created_raw)).total_seconds()
                        is_fresh = age <= PENDING_REACTION_TTL_SECONDS
                    except ValueError:
                        is_fresh = False
                if is_fresh and not is_thanks_or_ack(text):
                    triggered_by_pending = True
                    if isinstance(pending.get("pr_number"), int) and pending["pr_number"] > 0:
                        pr_number = int(pending["pr_number"])
                    kind = _normalize_kind(pending.get("kind")) or KIND_PR_REVIEW
                store.delete_feedback_state(pending_key)
            except ValueError:
                store.delete_feedback_state(pending_key)

        recent_msgs: list[dict] = []
        recent_loaded = False
        fetch_msgs = recent_messages_fetcher or (
            lambda cid, tok, lim: fetch_recent_messages(cid, tok, limit=lim)
        )

        def _load_recent() -> list[dict]:
            nonlocal recent_msgs, recent_loaded
            if recent_loaded:
                return recent_msgs
            recent_loaded = True
            if config.discord_token or recent_messages_fetcher is not None:
                try:
                    recent_msgs = list(fetch_msgs(channel_id, config.discord_token, 12) or [])
                except Exception:
                    recent_msgs = []
            return recent_msgs

        ref = message.get("message_reference") or {}
        replies_to_bot = bool(ref.get("author_bot"))
        if not replies_to_bot and ref.get("message_id"):
            ref_mid = str(ref.get("message_id") or "")
            for msg in _load_recent():
                if isinstance(msg, dict) and str(msg.get("id") or "") == ref_mid:
                    if _is_bot_message(config, msg, bot_user_id=str(message.get("bot_user_id") or "") or None):
                        replies_to_bot = True
                    break

        if not triggered_by_pending and not is_maintainer_correction_message(
            text,
            replies_to_bot=replies_to_bot,
            last_verdict=str(primary_rec.get("last_verdict") or ""),
        ):
            return None

        thread_history = _format_thread_history(_load_recent())

        ctx_fn = context_fetcher or (lambda cfg, st, num, **kw: gather_pr_context(cfg, st, num, **kw))
        ctx = ctx_fn(config, store, pr_number, thread_history=thread_history, user_message=text)
        case = build_feedback_case(
            kind=kind,
            pr_number=pr_number,
            expected_body=text,
            maintainer=maintainer_label,
            date_str=moment.strftime("%Y-%m-%d"),
            repository=ctx.repository,
            title=ctx.title,
            file_paths=ctx.file_paths,
            diff_hunks=ctx.diff_hunks,
            thread_history=ctx.thread_history,
            user_message=ctx.user_message,
            raised_issues=ctx.raised_issues,
            reviewed_sha=ctx.reviewed_sha,
            new_head_sha=ctx.new_head_sha,
        )
        res = record_and_flush_feedback(
            store,
            case,
            pr_number=pr_number,
            kind=kind,
            source="reaction_negative_reply" if triggered_by_pending else "discord_thread_correction",
            maintainer=maintainer_label,
            config=config,
            now=moment,
            lens_url=lens_url,
            admin_token=admin_token,
            opener=opener,
        )
        try:
            from aria.pr_review.lesson_distiller import _KIND_TO_SCOPE, retire_contradicted_lessons

            retire_contradicted_lessons(
                store,
                feedback_text=text,
                scope=_KIND_TO_SCOPE.get(kind, "review"),
                reason=f"contradicted by {maintainer_label} Discord thread correction on PR #{pr_number}",
                now=moment,
            )
        except Exception as err:
            log.debug("Could not check contradicted lessons on thread feedback: %s", err)
        return {"status": "recorded", "pr_number": pr_number, "kind": kind, **res}
    except Exception as err:
        log.warning("Discord thread feedback capture failed (%s); failing open", _redact_live_env_secrets(str(err)))
        return None


def _default_issue_comments_fetcher(repository: str, number: int, token: str | None) -> list[dict]:
    payload = github_get_json(
        f"{GITHUB_API}/repos/{repository}/issues/{number}/comments?per_page=50",
        token,
        pace=True,
    )
    if not isinstance(payload, list):
        return []
    return [item for item in payload if isinstance(item, dict)]


def _default_review_comments_fetcher(repository: str, number: int, token: str | None) -> list[dict]:
    payload = github_get_json(
        f"{GITHUB_API}/repos/{repository}/pulls/{number}/comments?per_page=50",
        token,
        pace=True,
    )
    if not isinstance(payload, list):
        return []
    return [item for item in payload if isinstance(item, dict)]


def poll_github_maintainer_feedback(
    config: Config,
    store: Store,
    *,
    now: datetime | None = None,
    reviews_fetcher: Callable[[str, int, str | None], list[dict]] | None = None,
    comments_fetcher: Callable[[str, int, str | None], list[dict]] | None = None,
    review_comments_fetcher: Callable[[str, int, str | None], list[dict]] | None = None,
    permission_fetcher: Callable[[str, str, str | None], dict | None] | None = None,
    context_fetcher: Callable[..., FeedbackPRContext] | None = None,
    opener: Callable[..., object] | None = None,
    lens_url: str | None = None,
    admin_token: str | None = None,
) -> dict[str, object]:
    """Poll recently reviewed PRs (read-only) for GitHub maintainer corrections."""
    summary: dict[str, object] = {
        "checked_prs": 0,
        "captured": 0,
        "flushed": 0,
        "skipped": False,
    }
    if not config.pr_review_enabled:
        summary["skipped"] = True
        return summary
    if not is_lens_feedback_configured(lens_url=lens_url, admin_token=admin_token):
        summary["skipped"] = True
        return summary

    moment = now or datetime.now(UTC)
    cutoff = moment - timedelta(days=_GITHUB_FEEDBACK_LOOKBACK_DAYS)
    repo = config.github_repository
    token = config.effective_github_token

    try:
        recent_threads = store.reviewed_threads_since(
            repo,
            iso(cutoff),
            limit=_GITHUB_FEEDBACK_MAX_THREADS,
        )
    except Exception as err:
        log.warning("Could not list review_threads for GitHub feedback poll (%s)", _redact_live_env_secrets(str(err)))
        return summary

    fetch_reviews = reviews_fetcher or fetch_pull_reviews
    fetch_comments = comments_fetcher or _default_issue_comments_fetcher
    fetch_inline = (
        review_comments_fetcher
        if review_comments_fetcher is not None
        else (_default_review_comments_fetcher if (reviews_fetcher is None and comments_fetcher is None) else None)
    )
    ctx_fn = context_fetcher or (lambda cfg, st, num, **kw: gather_pr_context(cfg, st, num, **kw))

    for rec in recent_threads:
        pr_number = int(rec["number"])
        summary["checked_prs"] = int(summary["checked_prs"]) + 1
        last_verdict = str(rec.get("last_verdict") or "").strip().lower()
        try:
            reviewed_dt = parse_time(str(rec.get("last_reviewed_at") or ""))
        except ValueError:
            reviewed_dt = None

        candidates: list[tuple[str, str, str, str, str]] = []
        # tuple: (item_id, login, author_association, body, source)
        try:
            for rev in fetch_reviews(repo, pr_number, token) or ():
                if not isinstance(rev, dict):
                    continue
                rev_id = f"review:{rev.get('id')}"
                user = rev.get("user") if isinstance(rev.get("user"), dict) else {}
                login = str(user.get("login") or "").strip()
                assoc = str(rev.get("author_association") or "")
                body = str(rev.get("body") or "").strip()
                state = str(rev.get("state") or "").strip().upper()
                submitted_raw = str(rev.get("submitted_at") or "").strip()
                if reviewed_dt is not None and submitted_raw:
                    try:
                        if parse_time(submitted_raw) < reviewed_dt:
                            continue
                    except ValueError:
                        pass
                if not body or not login:
                    continue
                contradicts_verdict = (
                    (state == "CHANGES_REQUESTED" and last_verdict == VERDICT_LOOKS_GOOD)
                    or (state == "APPROVED" and last_verdict in {VERDICT_NEEDS_WORK, VERDICT_BELOW_STANDARDS})
                )
                if contradicts_verdict or is_github_aria_correction(body):
                    candidates.append((rev_id, login, assoc, body, "github_pr_review"))
        except Exception as err:
            log.debug("GitHub reviews fetch failed during feedback poll for #%s (%s)", pr_number, _redact_live_env_secrets(str(err)))

        try:
            for comment in fetch_comments(repo, pr_number, token) or ():
                if not isinstance(comment, dict):
                    continue
                cid = f"comment:{comment.get('id')}"
                user = comment.get("user") if isinstance(comment.get("user"), dict) else {}
                login = str(user.get("login") or "").strip()
                assoc = str(comment.get("author_association") or "")
                body = str(comment.get("body") or "").strip()
                created_raw = str(comment.get("created_at") or "").strip()
                if reviewed_dt is not None and created_raw:
                    try:
                        if parse_time(created_raw) < reviewed_dt:
                            continue
                    except ValueError:
                        pass
                if not body or not login:
                    continue
                if is_github_aria_correction(body):
                    candidates.append((cid, login, assoc, body, "github_pr_comment"))
        except Exception as err:
            log.debug("GitHub comments fetch failed during feedback poll for #%s (%s)", pr_number, _redact_live_env_secrets(str(err)))

        if fetch_inline is not None:
            try:
                for comment in fetch_inline(repo, pr_number, token) or ():
                    if not isinstance(comment, dict):
                        continue
                    cid = f"inline:{comment.get('id')}"
                    user = comment.get("user") if isinstance(comment.get("user"), dict) else {}
                    login = str(user.get("login") or "").strip()
                    assoc = str(comment.get("author_association") or "")
                    body = str(comment.get("body") or "").strip()
                    created_raw = str(comment.get("created_at") or "").strip()
                    if reviewed_dt is not None and created_raw:
                        try:
                            if parse_time(created_raw) < reviewed_dt:
                                continue
                        except ValueError:
                            pass
                    if not body or not login:
                        continue
                    if is_github_aria_correction(body):
                        candidates.append((cid, login, assoc, body, "github_inline_comment"))
            except Exception as err:
                log.debug("GitHub inline comments fetch failed during feedback poll for #%s (%s)", pr_number, _redact_live_env_secrets(str(err)))

        ctx_cached: FeedbackPRContext | None = None
        for item_id, login, assoc, body, source in candidates:
            seen_key = f"gh_seen:{repo.lower()}:{pr_number}:{item_id}"
            if store.get_feedback_state(seen_key) is not None:
                continue
            if not is_github_maintainer(
                repo,
                login,
                token,
                config,
                author_association=assoc,
                permission_fetcher=permission_fetcher,
            ):
                continue
            if ctx_cached is None:
                ctx_cached = ctx_fn(config, store, pr_number)
            case = build_feedback_case(
                kind=KIND_PR_REVIEW,
                pr_number=pr_number,
                expected_body=body,
                maintainer=login,
                date_str=moment.strftime("%Y-%m-%d"),
                repository=ctx_cached.repository,
                title=ctx_cached.title,
                file_paths=ctx_cached.file_paths,
                diff_hunks=ctx_cached.diff_hunks,
                raised_issues=ctx_cached.raised_issues,
                reviewed_sha=ctx_cached.reviewed_sha,
                new_head_sha=ctx_cached.new_head_sha,
            )
            store.enqueue_feedback_case(
                case_dedupe_key(case),
                pr_number=pr_number,
                kind=KIND_PR_REVIEW,
                case_json=json.dumps(case, ensure_ascii=False),
                source=source,
                maintainer=login,
                created_at=iso(moment),
            )
            store.set_feedback_state(seen_key, "1", iso(moment))
            summary["captured"] = int(summary["captured"]) + 1
            try:
                from aria.pr_review.lesson_distiller import retire_contradicted_lessons

                retire_contradicted_lessons(
                    store,
                    feedback_text=body,
                    scope="review",
                    reason=f"contradicted by {login} GitHub review feedback on PR #{pr_number}",
                    now=moment,
                )
            except Exception as err:
                log.debug("Could not check contradicted lessons on GitHub feedback: %s", err)

    flush_res = flush_feedback_queue(
        store,
        config=config,
        lens_url=lens_url,
        admin_token=admin_token,
        opener=opener,
    )
    summary["flushed"] = int(flush_res.get("flushed") or 0)
    return summary


def build_posted_review_trace_case(
    *,
    pr_number: int,
    repository: str = "BerriAI/litellm",
    posted_body: str,
    verdict: str = "",
    title: str = "",
    head_sha: str = "",
    files: Sequence[dict] | None = None,
    model_used: str = "",
    trace_id: str = "",
    span_id: str = "",
    posted_message_id: str = "",
    expected: str = "",
) -> dict[str, object]:
    """Build a sanitized, Lens-native dataset case for a finished posted PR review trace.

    Marks ``included: False`` whenever ``expected`` is empty so unlabelled bot output
    is never scored as an active eval case or injected as ground truth until an expected
    outcome is supplied.
    """
    file_paths: list[str] = []
    hunk_parts: list[str] = []
    for entry in files or ():
        if isinstance(entry, dict):
            fname = str(entry.get("filename") or entry.get("path") or "").strip()
            if fname and fname not in file_paths:
                file_paths.append(fname)
            patch = entry.get("patch") if isinstance(entry.get("patch"), str) else ""
            if fname and patch and len(hunk_parts) < 6:
                hunk_parts.append(f"{fname}\n{patch}")
        elif isinstance(entry, str) and entry.strip():
            fname = entry.strip()
            if fname not in file_paths:
                file_paths.append(fname)

    hunks = "\n".join(hunk_parts)[:3500]
    input_text = build_case_input(
        KIND_PR_REVIEW,
        pr_number=pr_number,
        repository=repository,
        title=title,
        file_paths=file_paths[:16],
        diff_hunks=hunks,
        reviewed_sha=head_sha,
    )
    clean_reply = sanitize_feedback_text(posted_body)[:2400]
    clean_expected = sanitize_feedback_text(expected)[:2400].strip()
    clean_trace_id = (trace_id or "").strip().lower()
    if not _HEX_ID_RE.match(clean_trace_id):
        clean_trace_id = ""
    clean_span_id = (span_id or "").strip().lower()
    if not _HEX_ID_RE.match(clean_span_id):
        clean_span_id = ""

    if clean_trace_id:
        key_suffix = clean_trace_id[:12]
    else:
        raw_sig = f"{pr_number}\n{head_sha}\n{verdict}\n{posted_message_id}\n{clean_reply}"
        key_suffix = hashlib.sha256(raw_sig.encode("utf-8")).hexdigest()[:12]

    return {
        "id": f"tr-{int(pr_number)}-{key_suffix}",
        "messages": [{"role": "user", "content": input_text, "name": "", "tool_calls": []}],
        "reply": clean_reply,
        "tool_calls": [],
        "expected": clean_expected,
        "included": bool(clean_expected),
        "source": {
            "trace_id": clean_trace_id,
            "trace_ref": clean_trace_id,
            "span_id": clean_span_id,
            "finding_id": "",
            "lens_id": "",
        },
        "agent_version": sanitize_feedback_text(model_used)[:120],
    }


def capture_posted_review_trace(
    store: Store,
    *,
    pr_number: int,
    repository: str = "BerriAI/litellm",
    posted_body: str,
    verdict: str = "",
    title: str = "",
    head_sha: str = "",
    files: Sequence[dict] | None = None,
    model_used: str = "",
    trace_id: str | None = None,
    span_id: str | None = None,
    posted_message_id: str = "",
    expected: str = "",
    now: datetime | None = None,
    lens_url: str | None = None,
    admin_token: str | None = None,
    dataset_id: str | None = None,
    dataset_name: str | None = None,
    timeout: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
    opener: Callable[..., object] | None = None,
) -> dict[str, object]:
    """Queue and flush a finished posted PR review trace to the Lens training dataset ``aria-train``.

    Requires a non-empty ``expected`` outcome before persisting or uploading so unlabelled
    traces never land in the training dataset without ground truth. Skips silently when Lens
    feedback is unconfigured and fails open on all errors.
    """
    if not is_lens_feedback_configured(lens_url=lens_url, admin_token=admin_token):
        return {"ok": False, "skipped": True, "queued": False, "flushed": 0, "reason": "unconfigured"}
    if not isinstance(pr_number, int) or pr_number <= 0 or not (posted_body or "").strip():
        return {"ok": False, "skipped": True, "queued": False, "flushed": 0, "reason": "empty"}
    clean_expected = sanitize_feedback_text(expected).strip()
    if not clean_expected:
        return {"ok": False, "skipped": True, "queued": False, "flushed": 0, "reason": "missing_expected"}

    resolved_trace_id = trace_id
    resolved_span_id = span_id
    if resolved_trace_id is None or resolved_span_id is None:
        from aria.core.tracing import current_trace_context

        active_trace_id, active_span_id = current_trace_context()
        if resolved_trace_id is None:
            resolved_trace_id = active_trace_id
        if resolved_span_id is None:
            resolved_span_id = active_span_id

    case = build_posted_review_trace_case(
        pr_number=pr_number,
        repository=repository,
        posted_body=posted_body,
        verdict=verdict,
        title=title,
        head_sha=head_sha,
        files=files,
        model_used=model_used,
        trace_id=resolved_trace_id or "",
        span_id=resolved_span_id or "",
        posted_message_id=posted_message_id,
        expected=clean_expected,
    )
    return record_and_flush_feedback(
        store,
        case,
        pr_number=pr_number,
        kind=KIND_PR_REVIEW,
        source="posted_review_trace",
        maintainer="",
        now=now,
        lens_url=lens_url,
        admin_token=admin_token,
        dataset_id=dataset_id,
        dataset_name=dataset_name,
        timeout=timeout,
        opener=opener,
    )
