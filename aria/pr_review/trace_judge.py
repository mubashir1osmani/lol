"""Per-review asynchronous trace judge for Aria PR reviews and rechecks.

After every production Aria PR review (first-pass, channel/plan composed, or
recheck) finishes and its Lens trace is recorded, this module runs one bounded
LLM judge call in a background thread to evaluate whether Aria's verdict and
comments were right.

Key invariants:
- Never delays, modifies, or breaks the posted PR review.
- Never runs on eval/A-B internal runs, dry runs, or recursively inside itself.
- Never posts to Discord or GitHub.
- Attaches score + critique comment directly to Aria's trace in Lens via
  ``PUT /lens/feedback`` using the OTel ``trace_id`` (with exponential backoff
  retries on HTTP 404 for OTel ingest lag; never sends ``session_id`` because
  Lens hashes session IDs for Claude Code sessions). When no OTel ``trace_id``
  is available, stores locally only.
- Always persists the full result locally in SQLite keyed by ``trace_id``
  (or ``session_id`` when no ``trace_id`` was captured).
- Enforces per-call cost via ``cost_tracking_scope(..., reuse_existing=False)``
  and atomically reserves against the daily spend cap before starting so
  concurrent judge threads cannot overshoot the daily budget.
- Enqueues actionable judge critiques into the dedicated judge signal queue
  (``source="judge"``) for the lesson distiller, where repeated findings across
  distinct PRs can become A/B-gated candidate lessons.
- Pure stdlib at import time so offline unit tests run without third-party SDKs.
"""

from __future__ import annotations

import contextvars
import inspect
import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from typing import Any

from aria.core.schedule import UTC, iso
from aria.pr_review.reviews import discord_safe, redact_secrets

log = logging.getLogger(__name__)

DEFAULT_TRACE_JUDGE_MAX_COST_USD = 0.08
DEFAULT_TRACE_JUDGE_DAILY_MAX_COST_USD = 2.0
DEFAULT_TRACE_JUDGE_MAX_TOKENS = 1000
DEFAULT_TRACE_JUDGE_HTTP_TIMEOUT_SECONDS = 15.0
DEFAULT_TRACE_JUDGE_RETRY_404_BASE_SECONDS = 2.0
DEFAULT_TRACE_JUDGE_RETRY_404_MAX_RETRIES = 3
DEFAULT_TRACE_JUDGE_DIFF_MAX_CHARS = 7000
DEFAULT_TRACE_JUDGE_HEAD_FILES_MAX_CHARS = 5000

TRACE_JUDGE_LENS_USER = "aria-trace-judge"
TRACE_JUDGE_DAILY_SPEND_KEY = "trace_judge_daily_spend"
TRACE_JUDGE_RECENT_INDEX_KEY = "trace_judge_recent_ids"
TRACE_JUDGE_RESULT_PREFIX = "trace_judge_result:"
TRACE_JUDGE_MAX_STORED_RESULTS = 200

VALID_JUDGE_CATEGORIES = frozenset({
    "non_code_status",
    "code_grounding",
    "regression_check",
    "verdict_hygiene",
    "wrong_verdict",
})

_IN_TRACE_JUDGE: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "aria_in_trace_judge", default=False
)
_SPEND_LOCK = threading.Lock()
_IN_FLIGHT_RESERVED_BY_DAY: dict[str, float] = {}

_TRACE_JUDGE_SYSTEM_PROMPT = (
    "You are an automated code review quality judge for Aria, LiteLLM's PR review bot. "
    "You evaluate a SINGLE completed Aria PR review (or recheck) trace against the PR diff, "
    "head file code context, verdict, findings, and posted reply.\n\n"
    "Judge Aria strictly on these four criteria:\n"
    "1. NO NON-CODE STATUS NOISE (category: non_code_status): Comments about CI failing, "
    "GitHub Actions workflows awaiting approval, merge conflicts, PR bots, branch status, "
    "or other non-code metadata are NOT helpful and DO NOT belong in a code review. "
    "Flag them every time Aria mentions or bases its verdict on them.\n"
    "2. CODE-GROUNDED REVIEW (category: code_grounding): Aria must read the changed code "
    "and flag concrete things the contributor could do better, citing actual changed lines "
    "and concrete bugs, edge cases, or design flaws — not vague hand-waving, unverified "
    "assumptions, or unchanged code.\n"
    "3. LITELLM REGRESSION PROTECTION (category: regression_check): Aria must check that "
    "the change does not introduce regressions into LiteLLM (unintended behavior changes, "
    "broken callers or contracts, backwards-compatibility breaks, unguarded fallbacks, or "
    "missing tests for changed behavior). Flag when Aria misses an obvious regression or "
    "changed behavior lacking test coverage in the diff.\n"
    "4. VERDICT & REPLY HYGIENE (category: verdict_hygiene / wrong_verdict): The verdict "
    "('looks good', 'needs work', or 'doesn't meet our standards') and reply body must agree; "
    "no praise alongside 'needs work'; no internal errors, budget warnings, or tool chatter "
    "leaking into the reply.\n\n"
    "Output ONLY a single valid JSON object with NO prose, markdown, or code fences before "
    "or after the JSON object.\n"
    "Exact schema:\n"
    "{\n"
    '  "verdict_correct": true or false,\n'
    '  "score": integer 0 to 10 (10 = exemplary review, 0 = harmful/completely wrong),\n'
    '  "issues": [\n'
    "    {\n"
    '      "category": "non_code_status|code_grounding|regression_check|verdict_hygiene|wrong_verdict",\n'
    '      "what_aria_did": "short concrete description of what Aria did wrong",\n'
    '      "what_to_do_differently": "concrete instruction for what Aria should do next time"\n'
    "    }\n"
    "  ],\n"
    '  "lesson_suggestion": "one general rule (<=220 chars, no PR number) or empty string if review was solid"\n'
    "}"
)

_TRACE_JUDGE_USER_OUTPUT_FOOTER = (
    "\n\nOUTPUT FORMAT REQUIREMENT (STRICT):\n"
    "Reply with ONLY a single valid JSON object matching the exact schema:\n"
    '{"verdict_correct": true|false, "score": 0..10, "issues": '
    '[{"category": "...", "what_aria_did": "...", "what_to_do_differently": "..."}], '
    '"lesson_suggestion": "..."}\n'
    "No analysis, no prose, no markdown fences, and no text before '{' or after '}'."
)

_TRACE_JUDGE_RETRY_REMINDER = (
    "Your previous reply could not be parsed as valid JSON. "
    "Respond ONLY with a single raw JSON object starting with '{' and ending with '}'. "
    'Required keys: "verdict_correct" (boolean), "score" (integer 0..10), "issues" (array), '
    '"lesson_suggestion" (string). Do NOT write any prose or explanation.'
)

_TRACE_JUDGE_TRUNCATED_RETRY_REMINDER = (
    "Your previous reply was truncated because you wrote prose before the JSON and hit the token limit. "
    "Skip all prose and respond IMMEDIATELY with ONLY the compact raw JSON object starting with '{' "
    'and ending with \'}\': {"verdict_correct": true|false, "score": 0..10, "issues": [...], '
    '"lesson_suggestion": "..."}.'
)

_COMPLETE_FENCE_RE = re.compile(r"^```(?:json|JSON)?\s*\n?([\s\S]*?)\n?\s*```$")
_SCORE_RE = re.compile(r'(?:^\{|,)\s*"score"\s*:\s*(\d{1,2})\s*(?:,|\}\s*$)', re.IGNORECASE)
_LESSON_SUGGESTION_RE = re.compile(r'"lesson_suggestion"\s*:\s*"((?:\\.|[^"\\])*)"', re.IGNORECASE)
_ISSUE_OBJ_RE = re.compile(
    r'\{[^{}]*"category"\s*:\s*"([^"]+)"[^{}]*"what_aria_did"\s*:\s*"((?:\\.|[^"\\])*)"'
    r'[^{}]*"what_to_do_differently"\s*:\s*"((?:\\.|[^"\\])*)"[^{}]*\}',
    re.IGNORECASE | re.DOTALL,
)


def trace_judge_enabled() -> bool:
    """Kill switch for per-review trace judging. Default ON; disable with TRACE_JUDGE_ENABLED=false."""
    return os.environ.get("TRACE_JUDGE_ENABLED", "true").strip().lower() not in {"0", "false", "no", "off"}


def is_in_trace_judge() -> bool:
    """True while executing inside a per-review trace judge invocation (prevents recursion)."""
    return bool(_IN_TRACE_JUDGE.get())


def trace_judge_max_cost_usd() -> float:
    raw = os.environ.get("TRACE_JUDGE_MAX_COST_USD", "").strip()
    if raw:
        try:
            val = float(raw)
            if 0.0 < val <= 0.5:
                return val
        except ValueError:
            pass
    return DEFAULT_TRACE_JUDGE_MAX_COST_USD


def trace_judge_daily_cap_usd() -> float:
    raw = os.environ.get("TRACE_JUDGE_DAILY_MAX_COST_USD", "").strip()
    if raw:
        try:
            val = float(raw)
            if val >= 0.0:
                return val
        except ValueError:
            pass
    return DEFAULT_TRACE_JUDGE_DAILY_MAX_COST_USD


def _sanitize_snippet(text: str, limit: int = 240) -> str:
    cleaned = discord_safe(redact_secrets(str(text or "")))
    compact = " ".join(cleaned.split()).strip()
    return compact[:limit] + ("..." if len(compact) > limit else "")


def _clean_text(text: str, limit: int = 400) -> str:
    cleaned = discord_safe(redact_secrets(str(text or "")))
    compact = " ".join(cleaned.split()).strip()
    return compact[:limit]


def _normalize_category(raw: object) -> str:
    cat = str(raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    if cat in VALID_JUDGE_CATEGORIES:
        return cat
    if any(k in cat for k in ("ci", "workflow", "status", "conflict", "bot", "non_code")):
        return "non_code_status"
    if any(k in cat for k in ("regress", "compat", "caller", "test")):
        return "regression_check"
    if any(k in cat for k in ("hygiene", "praise", "tone", "leak", "budget", "chatter")):
        return "verdict_hygiene"
    if any(k in cat for k in ("verdict", "false_positive", "missed")):
        return "wrong_verdict"
    return "code_grounding"


def _normalize_issues(raw_issues: object) -> list[dict[str, str]]:
    if not isinstance(raw_issues, list):
        return []
    out: list[dict[str, str]] = []
    for item in raw_issues[:8]:
        if not isinstance(item, Mapping):
            continue
        what_did = _clean_text(str(item.get("what_aria_did") or item.get("did") or ""), 280)
        what_diff = _clean_text(
            str(item.get("what_to_do_differently") or item.get("should_do") or item.get("fix") or ""),
            280,
        )
        if not what_did and not what_diff:
            continue
        out.append({
            "category": _normalize_category(item.get("category")),
            "what_aria_did": what_did,
            "what_to_do_differently": what_diff,
        })
    return out


def _coerce_score(raw_score: object, *, verdict_correct: bool, issues: Sequence[Mapping[str, Any]]) -> int:
    if isinstance(raw_score, bool):
        raw_score = None
    if isinstance(raw_score, (int, float)):
        return max(0, min(10, int(round(raw_score))))
    if isinstance(raw_score, str) and raw_score.strip().isdigit():
        return max(0, min(10, int(raw_score.strip())))
    if verdict_correct and not issues:
        return 9
    if verdict_correct:
        return max(5, 8 - len(issues))
    return max(1, 4 - min(3, len(issues)))


def _normalize_parsed_judge(obj: Mapping[str, Any]) -> dict[str, Any] | None:
    vc = obj.get("verdict_correct")
    if not isinstance(vc, bool):
        return None
    issues = _normalize_issues(obj.get("issues"))
    score = _coerce_score(obj.get("score"), verdict_correct=vc, issues=issues)
    lesson = _clean_text(str(obj.get("lesson_suggestion") or ""), 240)
    return {
        "verdict_correct": vc,
        "score": score,
        "issues": issues,
        "lesson_suggestion": lesson,
    }


def _unwrap_complete_json_object(raw: str) -> str | None:
    """Return a trimmed complete ``{...}`` JSON object (optionally inside one closed fence).

    Rejects any prose before/after the object and rejects truncated objects (missing ``}``).
    """
    text = str(raw or "").strip()
    if not text:
        return None
    fence_match = _COMPLETE_FENCE_RE.match(text)
    if fence_match:
        text = fence_match.group(1).strip()
    if not (text.startswith("{") and text.endswith("}")):
        return None
    if not re.match(r'^\{\s*"', text):
        return None
    return text


def _extract_top_level_bool(candidate: str, key: str) -> bool | None:
    """Extract a top-level boolean ``"key": true|false`` from a complete ``{...}`` object.

    Rejects nested keys and schema echoes such as ``"verdict_correct": true|false``.
    """
    pat = re.compile(
        rf'(?:^\{{\s*|,\s*)"{re.escape(key)}"\s*:\s*(true|false)\s*(?:,|\}}\s*$)',
        re.IGNORECASE,
    )
    for match in pat.finditer(candidate):
        prefix = candidate[: match.start() + (1 if candidate[match.start()] == "{" else 0)]
        depth = 0
        for ch in prefix:
            if ch in "{[":
                depth += 1
            elif ch in "}]":
                depth -= 1
        if depth == 1:
            return match.group(1).strip().lower() == "true"
    return None


def parse_trace_judge_strict(raw: str) -> dict[str, Any] | None:
    """Strictly parse a raw JSON trace-judge response."""
    text = str(raw or "").strip()
    if not text or not (text.startswith("{") and text.endswith("}")):
        return None
    try:
        parsed = json.loads(text)
    except ValueError:
        return None
    if not isinstance(parsed, dict):
        return None
    return _normalize_parsed_judge(parsed)


def parse_trace_judge_tolerant(raw: str) -> dict[str, Any] | None:
    """Tolerantly extract a structured verdict from a complete ``{...}`` JSON object.

    Accepts ONLY a reply that, after optional closed code fence and whitespace,
    starts with ``{`` and ends with ``}`` with a top-level boolean ``verdict_correct``.
    Refuses prose explanations, schema echoes (``true|false``), and truncated replies.
    """
    candidate = _unwrap_complete_json_object(str(raw or ""))
    if candidate is None:
        return None

    strict = parse_trace_judge_strict(candidate)
    if strict is not None:
        return strict

    vc = _extract_top_level_bool(candidate, "verdict_correct")
    if vc is None:
        return None

    score_match = _SCORE_RE.search(candidate)
    raw_score: int | None = int(score_match.group(1)) if score_match else None

    lesson = ""
    lesson_match = _LESSON_SUGGESTION_RE.search(candidate)
    if lesson_match:
        try:
            lesson = _clean_text(json.loads(f'"{lesson_match.group(1)}"'), 240)
        except ValueError:
            lesson = _clean_text(lesson_match.group(1), 240)

    issues: list[dict[str, str]] = []
    for m in _ISSUE_OBJ_RE.finditer(candidate):
        issues.append({
            "category": _normalize_category(m.group(1)),
            "what_aria_did": _clean_text(m.group(2), 280),
            "what_to_do_differently": _clean_text(m.group(3), 280),
        })

    return {
        "verdict_correct": vc,
        "score": _coerce_score(raw_score, verdict_correct=vc, issues=issues),
        "issues": issues[:8],
        "lesson_suggestion": lesson,
    }


def _today_utc(now: datetime | None = None) -> str:
    return (now or datetime.now(UTC)).strftime("%Y-%m-%d")


def _load_daily_spend_unlocked(store, *, now: datetime | None = None) -> dict[str, Any]:
    day = _today_utc(now)
    if store is None:
        return {"date": day, "usd": 0.0, "calls": 0}
    raw = store.get_feedback_state(TRACE_JUDGE_DAILY_SPEND_KEY)
    if raw:
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict) and str(parsed.get("date") or "") == day:
                return {
                    "date": day,
                    "usd": float(parsed.get("usd") or 0.0),
                    "calls": int(parsed.get("calls") or 0),
                }
        except (ValueError, TypeError):
            pass
    return {"date": day, "usd": 0.0, "calls": 0}


def _load_daily_spend(store, *, now: datetime | None = None) -> dict[str, Any]:
    with _SPEND_LOCK:
        return _load_daily_spend_unlocked(store, now=now)


def _reserve_daily_spend(
    store,
    *,
    reserve_usd: float,
    daily_cap_usd: float,
    now: datetime | None = None,
) -> tuple[bool, float, dict[str, Any]]:
    """Atomically reserve ``reserve_usd`` against ``daily_cap_usd`` before starting a judge call.

    Returns ``(allowed, reserved_amount, state)``. Prevents concurrent daemon threads
    from overshooting the daily budget.
    """
    moment = now or datetime.now(UTC)
    day = _today_utc(moment)
    res_amt = max(0.0, float(reserve_usd))
    cap = max(0.0, float(daily_cap_usd))
    with _SPEND_LOCK:
        state = _load_daily_spend_unlocked(store, now=moment)
        # Drop stale day reservations in memory.
        for old_day in list(_IN_FLIGHT_RESERVED_BY_DAY):
            if old_day != day:
                _IN_FLIGHT_RESERVED_BY_DAY.pop(old_day, None)
        in_flight = float(_IN_FLIGHT_RESERVED_BY_DAY.get(day, 0.0))
        committed = float(state.get("usd") or 0.0)
        if cap > 0.0 and (committed + in_flight + res_amt > cap + 1e-9 or committed + in_flight >= cap):
            return False, 0.0, {**state, "reserved_usd": round(in_flight, 6)}
        _IN_FLIGHT_RESERVED_BY_DAY[day] = round(in_flight + res_amt, 6)
        return True, res_amt, {**state, "reserved_usd": _IN_FLIGHT_RESERVED_BY_DAY[day]}


def _settle_daily_spend(
    store,
    *,
    reserved_usd: float,
    actual_usd: float,
    count_call: bool = True,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Release ``reserved_usd`` and commit ``actual_usd`` atomically."""
    moment = now or datetime.now(UTC)
    day = _today_utc(moment)
    res_amt = max(0.0, float(reserved_usd))
    act_amt = max(0.0, float(actual_usd))
    with _SPEND_LOCK:
        cur_res = float(_IN_FLIGHT_RESERVED_BY_DAY.get(day, 0.0))
        new_res = max(0.0, round(cur_res - res_amt, 6))
        if new_res <= 1e-9:
            _IN_FLIGHT_RESERVED_BY_DAY.pop(day, None)
        else:
            _IN_FLIGHT_RESERVED_BY_DAY[day] = new_res

        state = _load_daily_spend_unlocked(store, now=moment)
        state["date"] = day
        state["usd"] = round(float(state.get("usd") or 0.0) + act_amt, 6)
        if count_call:
            state["calls"] = int(state.get("calls") or 0) + 1
        if store is not None:
            try:
                store.set_feedback_state(
                    TRACE_JUDGE_DAILY_SPEND_KEY,
                    json.dumps(state, ensure_ascii=False),
                    iso(moment),
                )
            except Exception as err:
                log.debug("Could not persist trace judge daily spend: %s", err)
        return state


def _record_daily_spend(store, delta_usd: float, *, now: datetime | None = None) -> dict[str, Any]:
    return _settle_daily_spend(store, reserved_usd=0.0, actual_usd=delta_usd, count_call=True, now=now)


def should_run_trace_judge(
    *,
    post_to_discord: bool = True,
    review_dry_run: bool = False,
    mode: str = "review",
) -> tuple[bool, str]:
    """Return ``(allowed, skip_reason)`` for running the per-review trace judge."""
    if not trace_judge_enabled():
        return False, "disabled"
    if is_in_trace_judge():
        return False, "recursive_guard"
    if not post_to_discord:
        return False, "non_production_run"
    if review_dry_run:
        return False, "dry_run"
    if str(mode or "").strip().lower() not in {"review", "recheck"}:
        return False, f"unsupported_mode:{mode}"

    try:
        from aria.core.internal_api import is_eval_in_progress

        if is_eval_in_progress():
            return False, "eval_in_progress"
    except Exception:
        pass
    try:
        from aria.pr_review.lesson_ab_job import is_lesson_ab_in_progress

        if is_lesson_ab_in_progress():
            return False, "lesson_ab_in_progress"
    except Exception:
        pass

    return True, ""


def build_trace_judge_diff_context(
    *,
    files: Sequence[Mapping[str, Any]] = (),
    diff_context: str = "",
    max_chars: int = DEFAULT_TRACE_JUDGE_DIFF_MAX_CHARS,
) -> str:
    """Build a bounded, secret-redacted diff/patch excerpt for the trace judge."""
    parts: list[str] = []
    used = 0
    if diff_context and str(diff_context).strip():
        clean = redact_secrets(str(diff_context).strip())
        parts.append(clean[:max_chars])
        used += len(parts[-1])

    for entry in files or ():
        if used >= max_chars:
            break
        if not isinstance(entry, Mapping):
            continue
        fname = str(entry.get("filename") or entry.get("path") or "").strip()
        status = str(entry.get("status") or "modified").strip()
        patch = redact_secrets(str(entry.get("patch") or "").strip())
        if not fname:
            continue
        header = f"--- {fname} ({status}) ---\n"
        remaining = max_chars - used
        if remaining <= len(header) + 16:
            break
        snippet = header + (patch[: remaining - len(header)] if patch else "(no patch available)")
        parts.append(snippet)
        used += len(snippet) + 2

    return "\n\n".join(parts)[:max_chars]


def build_trace_judge_head_files_context(
    head_files: Mapping[str, str] | None = None,
    *,
    max_chars: int = DEFAULT_TRACE_JUDGE_HEAD_FILES_MAX_CHARS,
) -> str:
    """Build a bounded, secret-redacted excerpt of fetched head file contents for surrounding context."""
    if not isinstance(head_files, Mapping) or not head_files:
        return ""
    parts: list[str] = []
    used = 0
    for raw_path, raw_content in head_files.items():
        if used >= max_chars:
            break
        path = str(raw_path or "").strip()
        content = redact_secrets(str(raw_content or "").strip())
        if not path or not content:
            continue
        header = f"=== HEAD FILE: {path} ===\n"
        remaining = max_chars - used
        if remaining <= len(header) + 32:
            break
        snippet = header + content[: remaining - len(header)]
        parts.append(snippet)
        used += len(snippet) + 2
    return "\n\n".join(parts)[:max_chars]


def trace_judge_lens_user(repository: str = "", pr_number: int = 0) -> str:
    """Build a per-PR Lens feedback author so multi-PR plans sharing a trace keep distinct entries.

    Lens enforces uniqueness on ``(TeamId, ApiKeyHash, TraceId, Author)`` and accepts any
    UTF-8 string up to 256 characters for ``user``.
    """
    clean_repo = str(repository or "").strip()
    pr_num = int(pr_number or 0)
    if clean_repo and pr_num > 0:
        return f"{TRACE_JUDGE_LENS_USER}:{clean_repo}#{pr_num}"[:256]
    if pr_num > 0:
        return f"{TRACE_JUDGE_LENS_USER}:#{pr_num}"[:256]
    return TRACE_JUDGE_LENS_USER


def format_trace_judge_lens_comment(
    result: Mapping[str, Any],
    *,
    repository: str = "",
    pr_number: int = 0,
) -> str:
    """Format a compact, actionable critique comment to attach to Aria's trace in Lens."""
    vc = bool(result.get("verdict_correct"))
    score = int(result.get("score") or 0)
    clean_repo = str(repository or "").strip()
    pr_num = int(pr_number or 0)
    if clean_repo and pr_num > 0:
        pr_label = f" ({clean_repo}#{pr_num})"
    elif pr_num > 0:
        pr_label = f" (#{pr_num})"
    else:
        pr_label = ""
    header = f"Trace Judge{pr_label}: verdict_correct={str(vc).lower()} score={score}/10"
    lines = [header]

    issues = result.get("issues") or []
    if isinstance(issues, list) and issues:
        for item in issues[:5]:
            if not isinstance(item, Mapping):
                continue
            cat = str(item.get("category") or "code_grounding")
            did = _clean_text(str(item.get("what_aria_did") or ""), 200)
            diff = _clean_text(str(item.get("what_to_do_differently") or ""), 220)
            bullet = f"- [{cat}]"
            if did:
                bullet += f" Aria: {did}"
            if diff:
                bullet += f" -> Next time: {diff}"
            lines.append(bullet)
    elif vc:
        lines.append("- Review verdict and feedback met code-review standards.")

    lesson = _clean_text(str(result.get("lesson_suggestion") or ""), 240)
    if lesson:
        lines.append(f"Lesson suggestion: {lesson}")

    return "\n".join(discord_safe(redact_secrets(line)) for line in lines)[:1800]


def _resolve_lens_feedback_config(
    *,
    lens_url: str | None = None,
    admin_token: str | None = None,
) -> tuple[str, str]:
    url = (lens_url if lens_url is not None else os.environ.get("LENS_URL", "")).strip().rstrip("/")
    token = (
        admin_token
        if admin_token is not None
        else (os.environ.get("LENS_ADMIN_TOKEN", "") or os.environ.get("LENS_TRACING_KEY", ""))
    ).strip()
    return url, token


def attach_trace_judge_feedback_to_lens(
    *,
    trace_id: str,
    score: int,
    comment: str,
    user: str = TRACE_JUDGE_LENS_USER,
    lens_url: str | None = None,
    admin_token: str | None = None,
    opener: Callable[..., Any] | None = None,
    timeout: float = DEFAULT_TRACE_JUDGE_HTTP_TIMEOUT_SECONDS,
    max_404_retries: int = DEFAULT_TRACE_JUDGE_RETRY_404_MAX_RETRIES,
    retry_delay_seconds: float = DEFAULT_TRACE_JUDGE_RETRY_404_BASE_SECONDS,
) -> dict[str, Any]:
    """Attach score + judge critique comment natively to Aria's trace via ``PUT /lens/feedback``.

    Requires a real OTel ``trace_id`` (never falls back to ``session_id`` because Lens
    hashes ``session_id`` using Claude Code's session namespace, which 404s for Aria's
    OTel traces). Never sends ``trace_ref`` because Lens uses ``trace_ref`` strictly as
    a ``hex(SHA256(TeamId\\0ApiKeyHash\\0TraceId))`` lookup filter that 404s on arbitrary
    strings. Uses a per-PR ``user`` (up to 256 chars) so multi-PR plans sharing one trace
    keep distinct feedback rows under Lens's ``(TeamId, ApiKeyHash, TraceId, Author)`` key.
    Retries HTTP 404 with exponential backoff to handle OTel export lag.
    """
    resolved_url, resolved_token = _resolve_lens_feedback_config(
        lens_url=lens_url,
        admin_token=admin_token,
    )
    clean_tid = str(trace_id or "").strip()
    resolved_user = (str(user or "").strip() or TRACE_JUDGE_LENS_USER)[:256]

    if not clean_tid:
        return {
            "attached": False,
            "status_code": None,
            "target_key": "",
            "target_value": "",
            "user": resolved_user,
            "attempts": 0,
            "error": "missing_trace_id",
        }
    if not resolved_url or not resolved_token:
        return {
            "attached": False,
            "status_code": None,
            "target_key": "trace_id",
            "target_value": clean_tid,
            "user": resolved_user,
            "attempts": 0,
            "error": "lens_not_configured",
        }

    payload: dict[str, Any] = {
        "score": max(0, min(10, int(score))),
        "comment": discord_safe(redact_secrets(str(comment or ""))),
        "user": resolved_user,
        "trace_id": clean_tid,
    }
    encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    endpoint = f"{resolved_url}/lens/feedback"
    open_fn = opener or urllib.request.urlopen

    total_attempts = 1 + max(0, int(max_404_retries))
    last_status: int | None = None
    last_error = ""
    attempts_made = 0

    for attempt in range(total_attempts):
        attempts_made = attempt + 1
        req = urllib.request.Request(
            endpoint,
            data=encoded,
            method="PUT",
            headers={
                "Authorization": f"Bearer {resolved_token}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )
        try:
            with open_fn(req, timeout=timeout) as resp:
                status = int(getattr(resp, "status", 200) or 200)
                resp.read()
                if 200 <= status < 300:
                    return {
                        "attached": True,
                        "status_code": status,
                        "target_key": "trace_id",
                        "target_value": clean_tid,
                        "user": resolved_user,
                        "attempts": attempts_made,
                        "error": "",
                    }
                last_status = status
                last_error = f"HTTP {status}"
        except urllib.error.HTTPError as err:
            last_status = int(getattr(err, "code", 0) or 0)
            body = ""
            try:
                body = err.read().decode("utf-8", errors="replace")[:200]
            except Exception:
                pass
            last_error = f"HTTP {last_status}: {_sanitize_snippet(body, 140)}" if body else f"HTTP {last_status}"
            if last_status == 404 and attempt + 1 < total_attempts:
                delay = float(retry_delay_seconds) * (2 ** attempt)
                if delay > 0:
                    time.sleep(delay)
                continue
            break
        except Exception as err:
            last_error = _sanitize_snippet(str(err), 160)
            break

    return {
        "attached": False,
        "status_code": last_status,
        "target_key": "trace_id",
        "target_value": clean_tid,
        "user": resolved_user,
        "attempts": attempts_made,
        "error": last_error,
    }


def store_trace_judge_result(
    store,
    record: Mapping[str, Any],
    *,
    now: datetime | None = None,
) -> str:
    """Persist a trace judge result locally in SQLite keyed by trace_id (or session_id) + PR."""
    if store is None:
        return ""
    trace_id = str(record.get("trace_id") or "").strip()
    session_id = str(record.get("session_id") or "").strip()
    base_key = trace_id or session_id
    if not base_key:
        return ""
    raw_pr = record.get("pr_number")
    pr_num = 0
    if isinstance(raw_pr, int) and not isinstance(raw_pr, bool):
        pr_num = raw_pr
    elif isinstance(raw_pr, str) and raw_pr.strip().isdigit():
        pr_num = int(raw_pr.strip())
    storage_key = f"{base_key}#{pr_num}" if pr_num > 0 else base_key

    ts = iso(now or datetime.now(UTC))
    full_key = f"{TRACE_JUDGE_RESULT_PREFIX}{storage_key}"
    try:
        store.set_feedback_state(full_key, json.dumps(dict(record), ensure_ascii=False), ts)
        raw_index = store.get_feedback_state(TRACE_JUDGE_RECENT_INDEX_KEY)
        index: list[str] = []
        if raw_index:
            try:
                parsed = json.loads(raw_index)
                if isinstance(parsed, list):
                    index = [str(k) for k in parsed if str(k)]
            except ValueError:
                index = []
        if storage_key in index:
            index.remove(storage_key)
        index.append(storage_key)
        bounded = index[-TRACE_JUDGE_MAX_STORED_RESULTS:]
        store.set_feedback_state(
            TRACE_JUDGE_RECENT_INDEX_KEY,
            json.dumps(bounded, ensure_ascii=False),
            ts,
        )
    except Exception as err:
        log.warning("Could not store trace judge result for %s: %s", storage_key, err)
        return ""
    return storage_key


def get_trace_judge_result(
    store,
    trace_or_session_id: str,
    *,
    pr_number: int | None = None,
) -> dict[str, Any] | None:
    """Retrieve a locally stored trace judge result by trace_id/session_id and optional PR number."""
    if store is None:
        return None
    key = str(trace_or_session_id or "").strip()
    if not key:
        return None

    def _read_key(k: str) -> dict[str, Any] | None:
        raw = store.get_feedback_state(f"{TRACE_JUDGE_RESULT_PREFIX}{k}")
        if not raw:
            return None
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else None
        except ValueError:
            return None

    if pr_number is not None and int(pr_number) > 0:
        found = _read_key(f"{key}#{int(pr_number)}")
        if found is not None:
            return found
        return _read_key(key)

    direct = _read_key(key)
    if direct is not None:
        return direct
    raw_index = store.get_feedback_state(TRACE_JUDGE_RECENT_INDEX_KEY)
    if raw_index:
        try:
            parsed_index = json.loads(raw_index)
            if isinstance(parsed_index, list):
                prefix = f"{key}#"
                for item in reversed(parsed_index):
                    s = str(item or "")
                    if s.startswith(prefix):
                        found = _read_key(s)
                        if found is not None:
                            return found
        except ValueError:
            pass
    return None


def _invoke_judge_llm(
    complete_fn: Callable[..., Any],
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    meta_out: dict[str, Any],
) -> str:
    """Call ``complete_fn`` cleanly whether it accepts ``meta_out``/``max_tokens`` or just ``(messages,)``."""
    try:
        sig = inspect.signature(complete_fn)
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        kwargs: dict[str, Any] = {}
        if has_var_kw or "max_tokens" in params:
            kwargs["max_tokens"] = max_tokens
        if has_var_kw or "meta_out" in params:
            kwargs["meta_out"] = meta_out
        if kwargs:
            return str(complete_fn(messages, **kwargs) or "")
    except (TypeError, ValueError):
        pass
    return str(complete_fn(messages) or "")


def _resolve_trace_judge_model(config) -> str:
    """Prefer the cheaper/faster fallback model (Sonnet-class) for per-review judging when configured."""
    env_model = os.environ.get("TRACE_JUDGE_MODEL", "").strip()
    if env_model:
        return env_model
    cfg_fallback = str(getattr(config, "review_fallback_model", "") or "").strip()
    if cfg_fallback:
        return cfg_fallback
    from aria.core.routing import select_review_model

    route = select_review_model(config, "substep")
    return str(route.primary or "").strip()


def _fallback_call_cost_usd(
    model: str,
    messages: Sequence[Mapping[str, Any]],
    reply_text: str,
    meta: Mapping[str, Any],
) -> float:
    if isinstance(meta.get("cost_usd"), (int, float)) and float(meta["cost_usd"]) >= 0.0:
        return float(meta["cost_usd"])
    from aria.pr_review.review_llm import estimate_cost_usd

    in_chars = sum(len(str(m.get("content") or "")) for m in messages)
    out_chars = len(str(reply_text or ""))
    in_tok = max(1, in_chars // 4)
    out_tok = int(meta.get("output_tokens") or 0) or max(1, out_chars // 4)
    return round(float(estimate_cost_usd(model, input_tokens=in_tok, output_tokens=out_tok)), 6)


def evaluate_review_trace(
    config,
    store,
    *,
    repository: str,
    pr_number: int,
    trace_id: str = "",
    session_id: str = "",
    mode: str = "review",
    pr_title: str = "",
    verdict: str = "",
    findings: Sequence[Mapping[str, Any]] = (),
    bullets: Sequence[str] = (),
    reply_text: str = "",
    files: Sequence[Mapping[str, Any]] = (),
    head_files: Mapping[str, str] | None = None,
    diff_context: str = "",
    complete_fn: Callable[..., Any] | None = None,
    opener: Callable[..., Any] | None = None,
    lens_url: str | None = None,
    admin_token: str | None = None,
    max_tokens: int = DEFAULT_TRACE_JUDGE_MAX_TOKENS,
    max_cost_usd: float | None = None,
    daily_cap_usd: float | None = None,
    retry_404_delay_seconds: float = DEFAULT_TRACE_JUDGE_RETRY_404_BASE_SECONDS,
    max_404_retries: int = DEFAULT_TRACE_JUDGE_RETRY_404_MAX_RETRIES,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Run one bounded judge evaluation on a single completed PR review or recheck trace.

    1. Atomically reserves per-call budget against the daily cap before starting.
    2. Runs the judge LLM inside ``cost_tracking_scope(per_call_cap, reuse_existing=False)``
       to measure actual LiteLLM cost and enforce the per-call cap (<=1 retry).
    3. Attaches score + critique comment to Aria's trace in Lens via ``PUT /lens/feedback``
       when a real OTel ``trace_id`` is present (retrying 404 with exponential backoff).
    4. Stores the full structured result locally in SQLite keyed by ``trace_id``/``session_id``.
    5. Enqueues actionable findings into the dedicated judge signal queue (``source="judge"``).
    """
    from aria.pr_review.review_llm import cost_tracking_scope

    moment = now or datetime.now(UTC)
    if not trace_judge_enabled():
        return {"ok": True, "skipped": True, "reason": "disabled"}

    if is_in_trace_judge():
        return {"ok": True, "skipped": True, "reason": "recursive_guard"}

    per_call_cap = float(max_cost_usd if max_cost_usd is not None else trace_judge_max_cost_usd())
    day_cap = float(daily_cap_usd if daily_cap_usd is not None else trace_judge_daily_cap_usd())

    # Resolve model/credentials BEFORE reserving budget so misconfigured envs don't churn spend state.
    model_name = "mock-judge"
    fn = complete_fn
    if fn is None:
        from aria.pr_review.review_llm import complete_litellm
        from aria.pr_review.review_planner import _has_model_credentials

        model_name = _resolve_trace_judge_model(config)
        if not model_name or not _has_model_credentials(model_name):
            log.info("Trace judge skipped for %s#%s: no model credentials", repository, pr_number)
            return {"ok": False, "skipped": True, "reason": "no_model_credentials"}

        def _default_complete(
            msgs: list[dict[str, str]],
            *,
            max_tokens: int = DEFAULT_TRACE_JUDGE_MAX_TOKENS,
            meta_out: dict[str, Any] | None = None,
        ) -> str:
            return str(
                complete_litellm(
                    model_name,
                    msgs,
                    max_tokens=max_tokens,
                    temperature=0.0,
                    meta_out=meta_out,
                )
                or ""
            )

        fn = _default_complete

    # Atomically reserve per_call_cap against daily_cap before calling the LLM so concurrent judges can't overshoot.
    allowed, reserved_amt, daily_state = _reserve_daily_spend(
        store,
        reserve_usd=per_call_cap,
        daily_cap_usd=day_cap,
        now=moment,
    )
    if not allowed:
        log.info(
            "Trace judge skipped for %s#%s: daily spend cap reached ($%.4f + reserved $%.4f / $%.4f)",
            repository,
            pr_number,
            float(daily_state.get("usd") or 0.0),
            float(daily_state.get("reserved_usd") or 0.0),
            day_cap,
        )
        return {
            "ok": True,
            "skipped": True,
            "reason": "daily_cap_reached",
            "daily_usd": float(daily_state.get("usd") or 0.0),
            "daily_cap_usd": day_cap,
        }

    diff_excerpt = build_trace_judge_diff_context(files=files, diff_context=diff_context)
    head_excerpt = build_trace_judge_head_files_context(head_files)
    file_paths = [
        str(f.get("filename") or f.get("path") or "").strip()
        for f in (files or ())
        if isinstance(f, Mapping) and str(f.get("filename") or f.get("path") or "").strip()
    ]
    sanitized_findings = [
        {
            "path": _clean_text(str(f.get("path") or ""), 160),
            "line": f.get("line"),
            "severity": _clean_text(str(f.get("severity") or ""), 32),
            "message": _clean_text(str(f.get("message") or f.get("summary") or f.get("issue") or ""), 300),
        }
        for f in (findings or ())[:10]
        if isinstance(f, Mapping)
    ]
    user_payload: dict[str, Any] = {
        "repository": str(repository or ""),
        "pr_number": int(pr_number),
        "mode": str(mode or "review"),
        "pr_title": _clean_text(pr_title, 200),
        "changed_files": file_paths[:30],
        "aria_verdict": _clean_text(verdict, 80),
        "aria_findings": sanitized_findings,
        "aria_bullets": [_clean_text(b, 300) for b in (bullets or ())[:8]],
        "aria_reply": _clean_text(reply_text, 2500),
        "diff_context": diff_excerpt,
    }
    if head_excerpt:
        user_payload["head_file_context"] = head_excerpt
    base_messages = [
        {"role": "system", "content": _TRACE_JUDGE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": json.dumps(user_payload, ensure_ascii=False) + _TRACE_JUDGE_USER_OUTPUT_FOOTER,
        },
    ]

    token = _IN_TRACE_JUDGE.set(True)
    actual_cost_usd = 0.0
    call_attempted = False
    try:
        with cost_tracking_scope(per_call_cap, reuse_existing=False) as judge_tracker:
            meta1: dict[str, Any] = {}
            call_attempted = True
            try:
                raw1 = _invoke_judge_llm(fn, base_messages, max_tokens=max_tokens, meta_out=meta1)
            except Exception as err:
                actual_cost_usd = float(judge_tracker.cost_usd)
                log.warning(
                    "Trace judge LLM call failed for %s#%s: %s",
                    repository,
                    pr_number,
                    _sanitize_snippet(str(err)),
                )
                return {"ok": False, "error": f"judge_call_failed: {_sanitize_snippet(str(err), 120)}"}

            tracked_after_1 = float(judge_tracker.cost_usd)
            if tracked_after_1 > 0.0:
                actual_cost_usd = tracked_after_1
            else:
                actual_cost_usd += _fallback_call_cost_usd(model_name, base_messages, raw1, meta1)

            finish1 = str(meta1.get("finish_reason") or "unknown").strip().lower()
            truncated1 = finish1 in {"length", "max_tokens"}

            # Only accept a complete JSON object; never parse truncated finish_reason='length' unless strict complete JSON.
            parsed = parse_trace_judge_strict(raw1)
            if parsed is None and not truncated1:
                parsed = parse_trace_judge_tolerant(raw1)

            finish2 = ""
            raw2 = ""
            if parsed is None:
                log.warning(
                    "Trace judge reply requires retry for %s#%s (model=%s, finish_reason=%s, snippet=%r); retrying once",
                    repository,
                    pr_number,
                    model_name,
                    finish1,
                    _sanitize_snippet(raw1),
                )
                within_per_call_budget = (
                    (per_call_cap <= 0.0 or actual_cost_usd < per_call_cap)
                    and not getattr(judge_tracker, "budget_exceeded", False)
                )
                if within_per_call_budget:
                    reminder = _TRACE_JUDGE_TRUNCATED_RETRY_REMINDER if truncated1 else _TRACE_JUDGE_RETRY_REMINDER
                    retry_messages = [
                        *base_messages,
                        {"role": "assistant", "content": raw1[:800]},
                        {"role": "user", "content": reminder},
                    ]
                    meta2: dict[str, Any] = {}
                    try:
                        raw2 = _invoke_judge_llm(fn, retry_messages, max_tokens=max_tokens, meta_out=meta2)
                        tracked_after_2 = float(judge_tracker.cost_usd)
                        if tracked_after_2 > tracked_after_1:
                            actual_cost_usd = tracked_after_2
                        else:
                            actual_cost_usd += _fallback_call_cost_usd(model_name, retry_messages, raw2, meta2)
                        finish2 = str(meta2.get("finish_reason") or "unknown").strip().lower()
                        truncated2 = finish2 in {"length", "max_tokens"}
                        parsed = parse_trace_judge_strict(raw2)
                        if parsed is None and not truncated2:
                            parsed = parse_trace_judge_tolerant(raw2)
                    except Exception as err:
                        if float(judge_tracker.cost_usd) > actual_cost_usd:
                            actual_cost_usd = float(judge_tracker.cost_usd)
                        log.warning(
                            "Trace judge retry call failed for %s#%s: %s",
                            repository,
                            pr_number,
                            _sanitize_snippet(str(err)),
                        )

        if parsed is None:
            log.warning(
                "Trace judge returned unparseable verdict JSON after retry for %s#%s "
                "(model=%s, finish_reason1=%s, attempt1=%r, finish_reason2=%s, attempt2=%r)",
                repository,
                pr_number,
                model_name,
                finish1,
                _sanitize_snippet(raw1),
                finish2 or "not_run",
                _sanitize_snippet(raw2),
            )
            return {
                "ok": False,
                "error": "unparseable_trace_judge_json",
                "finish_reason1": finish1,
                "finish_reason2": finish2,
                "cost_usd": round(actual_cost_usd, 6),
            }

        comment_text = format_trace_judge_lens_comment(
            parsed,
            repository=repository,
            pr_number=pr_number,
        )
        lens_user = trace_judge_lens_user(repository=repository, pr_number=pr_number)
        lens_res = attach_trace_judge_feedback_to_lens(
            trace_id=trace_id,
            score=int(parsed["score"]),
            comment=comment_text,
            user=lens_user,
            lens_url=lens_url,
            admin_token=admin_token,
            opener=opener,
            max_404_retries=max_404_retries,
            retry_delay_seconds=retry_404_delay_seconds,
        )
        if not lens_res.get("attached") and lens_res.get("error") not in {"lens_not_configured", "missing_trace_id"}:
            log.warning(
                "Trace judge could not attach feedback to Lens for %s#%s (%s=%s): %s",
                repository,
                pr_number,
                lens_res.get("target_key"),
                lens_res.get("target_value"),
                lens_res.get("error"),
            )

        record = {
            "repository": str(repository or ""),
            "pr_number": int(pr_number),
            "mode": str(mode or "review"),
            "trace_id": str(trace_id or ""),
            "session_id": str(session_id or ""),
            "verdict_correct": bool(parsed["verdict_correct"]),
            "score": int(parsed["score"]),
            "issues": list(parsed["issues"]),
            "lesson_suggestion": str(parsed["lesson_suggestion"]),
            "comment": comment_text,
            "lens_attached": bool(lens_res.get("attached")),
            "lens_target_key": str(lens_res.get("target_key") or ""),
            "lens_target_value": str(lens_res.get("target_value") or ""),
            "lens_user": str(lens_res.get("user") or lens_user),
            "lens_error": str(lens_res.get("error") or ""),
            "cost_usd": round(actual_cost_usd, 6),
            "judged_at": iso(moment),
        }
        storage_key = store_trace_judge_result(store, record, now=moment)

        # Feed actionable judge findings into the dedicated judge signal queue with source="judge".
        signal_recorded = 0
        if (not parsed["verdict_correct"]) or parsed["issues"]:
            try:
                from aria.pr_review.lesson_distiller import record_judge_lesson_signal

                signal_recorded = record_judge_lesson_signal(
                    store,
                    repository=repository,
                    pr_number=pr_number,
                    trace_id=trace_id,
                    session_id=session_id,
                    verdict_correct=bool(parsed["verdict_correct"]),
                    score=int(parsed["score"]),
                    issues=parsed["issues"],
                    lesson_suggestion=str(parsed["lesson_suggestion"]),
                    file_paths=file_paths,
                    mode=mode,
                    now=moment,
                )
            except Exception as err:
                log.warning("Could not enqueue judge lesson signal for %s#%s: %s", repository, pr_number, err)

        log.info(
            "Trace judge finished for %s#%s (%s): verdict_correct=%s score=%d issues=%d lens_attached=%s signal_recorded=%d cost=$%.4f",
            repository,
            pr_number,
            mode,
            bool(parsed["verdict_correct"]),
            int(parsed["score"]),
            len(parsed["issues"]),
            bool(lens_res.get("attached")),
            signal_recorded,
            actual_cost_usd,
        )
        return {
            "ok": True,
            "skipped": False,
            "storage_key": storage_key,
            "signal_recorded": signal_recorded,
            **record,
        }
    finally:
        _settle_daily_spend(
            store,
            reserved_usd=reserved_amt,
            actual_usd=actual_cost_usd,
            count_call=call_attempted,
            now=moment,
        )
        _IN_TRACE_JUDGE.reset(token)


def launch_trace_judge_background(
    config,
    store,
    *,
    repository: str,
    pr_number: int,
    trace_id: str = "",
    session_id: str = "",
    mode: str = "review",
    pr_title: str = "",
    verdict: str = "",
    findings: Sequence[Mapping[str, Any]] = (),
    bullets: Sequence[str] = (),
    reply_text: str = "",
    files: Sequence[Mapping[str, Any]] = (),
    head_files: Mapping[str, str] | None = None,
    diff_context: str = "",
    post_to_discord: bool = True,
    review_dry_run: bool = False,
    complete_fn: Callable[..., Any] | None = None,
    opener: Callable[..., Any] | None = None,
    lens_url: str | None = None,
    admin_token: str | None = None,
    retry_404_delay_seconds: float = DEFAULT_TRACE_JUDGE_RETRY_404_BASE_SECONDS,
    max_404_retries: int = DEFAULT_TRACE_JUDGE_RETRY_404_MAX_RETRIES,
) -> threading.Thread | None:
    """Spawn a daemon thread to judge one completed production PR review or recheck.

    Returns the spawned ``threading.Thread`` or ``None`` if skipped. Never raises
    and never blocks the caller.
    """
    try:
        allowed, reason = should_run_trace_judge(
            post_to_discord=post_to_discord,
            review_dry_run=review_dry_run,
            mode=mode,
        )
        if not allowed:
            log.debug("Trace judge skipped for %s#%s (%s): %s", repository, pr_number, mode, reason)
            return None

        # Snapshot mutable structures before handing off to the background thread.
        files_copy = [dict(f) for f in (files or ()) if isinstance(f, Mapping)]
        head_files_copy = (
            {str(k): str(v) for k, v in head_files.items() if str(k) and str(v)}
            if isinstance(head_files, Mapping)
            else {}
        )
        findings_copy = [dict(f) for f in (findings or ()) if isinstance(f, Mapping)]
        bullets_copy = [str(b) for b in (bullets or ())]

        def _worker() -> None:
            try:
                evaluate_review_trace(
                    config,
                    store,
                    repository=repository,
                    pr_number=pr_number,
                    trace_id=trace_id,
                    session_id=session_id,
                    mode=mode,
                    pr_title=pr_title,
                    verdict=verdict,
                    findings=findings_copy,
                    bullets=bullets_copy,
                    reply_text=reply_text,
                    files=files_copy,
                    head_files=head_files_copy,
                    diff_context=diff_context,
                    complete_fn=complete_fn,
                    opener=opener,
                    lens_url=lens_url,
                    admin_token=admin_token,
                    retry_404_delay_seconds=retry_404_delay_seconds,
                    max_404_retries=max_404_retries,
                )
            except Exception as err:
                log.warning(
                    "Background trace judge failed for %s#%s (ignored): %s",
                    repository,
                    pr_number,
                    _sanitize_snippet(str(err)),
                )

        thread = threading.Thread(
            target=_worker,
            name=f"aria-trace-judge-{int(pr_number)}",
            daemon=True,
        )
        thread.start()
        return thread
    except Exception as err:
        log.warning("Could not launch trace judge for %s#%s (ignored): %s", repository, pr_number, err)
        return None
