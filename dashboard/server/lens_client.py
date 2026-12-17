"""Server-side LiteLLM Lens proxy client and PR review analytics aggregator.

Pure stdlib only so unit tests run offline with zero third-party packages.
All Lens credentials stay server-side and are redacted from any error messages.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import re
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

log = logging.getLogger(__name__)

DEFAULT_LENS_URL = "https://lens-f7cz.onrender.com"
DEFAULT_SERVICE_NAME = "aria-litellm-discord"
DEFAULT_AGENT_NAME = "aria-pr-review"
DEFAULT_DATASET_NAME = "aria-pr-review-cases"
DEFAULT_DATASET_ID = "3cf7148e-1b3c-4bb5-8e76-3c1d1addbacc"
DEFAULT_GITHUB_REPO = "BerriAI/litellm"
DEFAULT_HTTP_TIMEOUT_SECONDS = 15.0
DEFAULT_TRACE_COST_CACHE_TTL_SECONDS = 60.0
DEFAULT_TRACE_COST_RETRY_BACKOFF_SECONDS = 0.5
_TRACE_COST_CACHE_MAX_ENTRIES = 64
_TRACE_LIMIT_ERROR_DETAIL = "trace sql query failed or exceeded reader limits"
MAX_RANGE_DAYS = 366

_USER_AGENT = "aria-dashboard-server"
_SERVICE_NAME_RE = re.compile(r"^[A-Za-z0-9._:/-]{1,128}$")
_PR_HASH_RE = re.compile(r"#([1-9][0-9]*)\b")
_PR_WORD_RE = re.compile(r"(?i)\b(?:pr|pull\s+request)\s*#?([1-9][0-9]*)\b")
_GITHUB_PR_URL_RE = re.compile(
    r"[<\u2039]?https?://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/pull/([1-9][0-9]*)(?:[^\s)>\u203a]*)?[>\u203a]?"
)
_RAW_URL_RE = re.compile(r"[<\u2039]?https?://[^\s>\u203a]+[>\u203a]?")
_DISCORD_MENTION_RE = re.compile(r"[<\u2039](?:@[!&]?|#)\d+[>\u203a]")
_FB_CASE_ID_RE = re.compile(r"^fb-([1-9][0-9]*)-(pr_review|recheck|followup|planner)-([0-9a-f]{8,})$")
_UUID_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
_SOURCE_HEADER_RE = re.compile(r"^\s*\[source\s*:([^\]]*)\]\s*", re.IGNORECASE)
_FEEDBACK_HEADER_RE = re.compile(r"^\s*\[source\s*:\s*maintainer-feedback\b", re.IGNORECASE)
_SECRET_TOKEN_RE = re.compile(
    r"(?i)(?:bearer\s+[A-Za-z0-9._~+/=-]{8,}|sk-[A-Za-z0-9_-]{12,}|gh[pousr]_[A-Za-z0-9_]{16,})"
)
_POSITIVE_MARKERS = frozenset({"positive", "good", "approved", "approve", "reaction_positive", "thumbs_up", "✅"})
_NEGATIVE_MARKERS = frozenset({
    "negative",
    "correction",
    "rejected",
    "reject",
    "reaction_negative",
    "reaction_negative_reply",
    "discord_thread_correction",
    "github_correction",
    "thumbs_down",
    "❌",
})
_CORRECTION_TEXT_RE = re.compile(
    r"(?i)(?:\bfalse\s+positive\b|\bcorrection\s*:|\bdisagree\b|\bnot\s+a\s+(?:real\s+)?(?:bug|issue)\b|\bmissed\b|\boverlooked\b)"
)
_MODEL_DATE_SUFFIX_RE = re.compile(r"-(?:20\d{6}|20\d{2}-\d{2}-\d{2})$")
_EVAL_CHANNEL_TAG_RE = re.compile(r"(?i)(?:^|[\s,;\[\]\"'])channel:eval-")
_EVAL_THREAD_PR_RE = re.compile(r"(?i)^eval-([1-9][0-9]*)$")


class _NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        raise RuntimeError("Lens API redirects are disabled")


_DEFAULT_OPENER = build_opener(ProxyHandler({}), _NoRedirects()).open


class LensConfigError(ValueError):
    """Raised when required Lens configuration is missing or invalid."""


class LensQueryError(RuntimeError):
    """Raised when an upstream Lens API request fails."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _is_retryable_trace_limit_error(err: LensQueryError) -> bool:
    is_503 = err.status_code == 503 or "HTTP 503" in str(err)
    return is_503 and _TRACE_LIMIT_ERROR_DETAIL in str(err).lower()


class TraceCostCache:
    """Thread-safe TTL cache for trace-level cost/model ClickHouse query results."""

    def __init__(
        self,
        *,
        ttl_seconds: float = DEFAULT_TRACE_COST_CACHE_TTL_SECONDS,
        clock: Callable[[], float] | None = None,
        max_entries: int = _TRACE_COST_CACHE_MAX_ENTRIES,
    ) -> None:
        self.ttl_seconds = max(0.0, float(ttl_seconds))
        self._clock = clock or time.monotonic
        self._max_entries = max(1, int(max_entries))
        self._lock = threading.Lock()
        self._entries: dict[tuple[str, str, str, str], tuple[float, list[dict[str, object]]]] = {}

    def get(self, key: tuple[str, str, str, str]) -> list[dict[str, object]] | None:
        if self.ttl_seconds <= 0.0:
            return None
        now = self._clock()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            expires_at, rows = entry
            if now >= expires_at:
                self._entries.pop(key, None)
                return None
            return copy.deepcopy(rows)

    def set(self, key: tuple[str, str, str, str], rows: list[dict[str, object]]) -> None:
        if self.ttl_seconds <= 0.0:
            return
        now = self._clock()
        expires_at = now + self.ttl_seconds
        stored = copy.deepcopy(rows)
        with self._lock:
            expired_keys = [k for k, (exp, _) in self._entries.items() if now >= exp]
            for k in expired_keys:
                self._entries.pop(k, None)
            if key not in self._entries and len(self._entries) >= self._max_entries:
                oldest_key = min(self._entries, key=lambda k: self._entries[k][0])
                self._entries.pop(oldest_key, None)
            self._entries[key] = (expires_at, stored)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


@dataclass(frozen=True)
class LensSettings:
    lens_url: str
    admin_token: str
    service_name: str = DEFAULT_SERVICE_NAME
    agent_name: str = DEFAULT_AGENT_NAME
    dataset_id: str = DEFAULT_DATASET_ID
    dataset_name: str = DEFAULT_DATASET_NAME
    github_repository: str = DEFAULT_GITHUB_REPO
    timeout_seconds: float = DEFAULT_HTTP_TIMEOUT_SECONDS


def valid_lens_base_url(raw_url: str) -> str:
    """Validate and normalize ``LENS_URL`` (https, or localhost/127.0.0.1 for local dev)."""
    url = (raw_url or "").strip().rstrip("/")
    if not url:
        return ""
    parts = urlsplit(url)
    if parts.scheme == "https" and parts.hostname:
        return url
    if parts.scheme == "http" and parts.hostname in {"localhost", "127.0.0.1"}:
        return url
    return ""


def sanitize_error_text(text: str, *, secrets: tuple[str, ...] = ()) -> str:
    """Redact tokens and secret values before logging or returning an error message."""
    cleaned = _SECRET_TOKEN_RE.sub("[redacted]", str(text or ""))
    for secret in secrets:
        val = (secret or "").strip()
        if len(val) >= 6 and val in cleaned:
            cleaned = cleaned.replace(val, "[redacted]")
    for env_name in ("LENS_ADMIN_TOKEN", "DASHBOARD_PASSWORD", "DASHBOARD_SESSION_SECRET"):
        val = (os.environ.get(env_name) or "").strip()
        if len(val) >= 6 and val in cleaned:
            cleaned = cleaned.replace(val, "[redacted]")
    return " ".join(cleaned.split())[:300]


def load_lens_settings(env: Mapping[str, str] | None = None) -> LensSettings:
    """Load Lens settings from environment variables."""
    source = os.environ if env is None else env
    raw_url = (source.get("LENS_URL") or DEFAULT_LENS_URL).strip()
    base_url = valid_lens_base_url(raw_url)
    if not base_url:
        raise LensConfigError("LENS_URL must be a valid https:// URL (or http://localhost for local dev).")
    token = (source.get("LENS_ADMIN_TOKEN") or "").strip()
    if not token:
        raise LensConfigError("LENS_ADMIN_TOKEN is not configured on the server.")
    service_name = (
        source.get("LENS_SERVICE_NAME")
        or source.get("OTEL_SERVICE_NAME")
        or DEFAULT_SERVICE_NAME
    ).strip() or DEFAULT_SERVICE_NAME
    if not _SERVICE_NAME_RE.match(service_name):
        raise LensConfigError("LENS_SERVICE_NAME contains unsupported characters.")
    dataset_id = (source.get("LENS_REVIEW_DATASET_ID") or DEFAULT_DATASET_ID).strip()
    dataset_name = (source.get("LENS_REVIEW_DATASET_NAME") or DEFAULT_DATASET_NAME).strip()
    repo = (source.get("GITHUB_REPOSITORY") or DEFAULT_GITHUB_REPO).strip() or DEFAULT_GITHUB_REPO
    if "/" not in repo or any(ch.isspace() for ch in repo):
        repo = DEFAULT_GITHUB_REPO
    return LensSettings(
        lens_url=base_url,
        admin_token=token,
        service_name=service_name,
        agent_name=DEFAULT_AGENT_NAME,
        dataset_id=dataset_id,
        dataset_name=dataset_name,
        github_repository=repo,
    )


def resolve_date_range(
    start_str: str | None = None,
    end_str: str | None = None,
    *,
    today: date | None = None,
) -> tuple[date, date, str]:
    """Parse ``(start, end)`` dates, defaulting to month-to-date (UTC)."""
    ref_today = today or datetime.now(timezone.utc).date()
    if not start_str and not end_str:
        return ref_today.replace(day=1), ref_today, "mtd"

    try:
        end_date = date.fromisoformat(end_str.strip()) if end_str else ref_today
    except ValueError as err:
        raise ValueError("Invalid end date; expected YYYY-MM-DD.") from err

    try:
        start_date = (
            date.fromisoformat(start_str.strip())
            if start_str
            else end_date.replace(day=1)
        )
    except ValueError as err:
        raise ValueError("Invalid start date; expected YYYY-MM-DD.") from err

    if start_date > end_date:
        raise ValueError("Start date must be on or before end date.")
    if (end_date - start_date).days > MAX_RANGE_DAYS:
        raise ValueError(f"Date range cannot exceed {MAX_RANGE_DAYS} days.")

    preset = "custom"
    if end_date == ref_today:
        if start_date == ref_today.replace(day=1):
            preset = "mtd"
        elif start_date == ref_today - timedelta(days=6):
            preset = "7d"
        elif start_date == ref_today - timedelta(days=13):
            preset = "14d"
        elif start_date == ref_today - timedelta(days=29):
            preset = "30d"
    return start_date, end_date, preset


def _sql_literal(value: str) -> str:
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


def _window_bounds(start_date: date, end_date: date) -> tuple[str, str]:
    start_ts = f"{start_date.isoformat()} 00:00:00.000000000"
    end_exclusive = end_date + timedelta(days=1)
    end_ts = f"{end_exclusive.isoformat()} 00:00:00.000000000"
    return start_ts, end_ts


def build_daily_spend_sql(service_name: str, start_date: date, end_date: date) -> str:
    """ClickHouse SQL for service-wide daily ``gen_ai.cost.total_cost`` totals."""
    start_ts, end_ts = _window_bounds(start_date, end_date)
    svc = _sql_literal(service_name)
    return (
        "SELECT "
        "toString(toDate(Timestamp, 'UTC')) AS day, "
        "sum(toFloat64OrZero(SpanAttributes['gen_ai.cost.total_cost'])) AS spend_usd, "
        "countIf(toFloat64OrZero(SpanAttributes['gen_ai.cost.total_cost']) > 0) AS cost_spans "
        "FROM otel_traces "
        f"WHERE ServiceName = {svc} "
        f"AND Timestamp >= toDateTime64({_sql_literal(start_ts)}, 9, 'UTC') "
        f"AND Timestamp < toDateTime64({_sql_literal(end_ts)}, 9, 'UTC') "
        "GROUP BY day "
        "ORDER BY day ASC"
    )


def build_review_roots_sql(
    service_name: str,
    start_date: date,
    end_date: date,
    *,
    agent_name: str = DEFAULT_AGENT_NAME,
    limit: int = 1000,
) -> str:
    """ClickHouse SQL for ``aria-pr-review`` root spans in the selected window."""
    start_ts, end_ts = _window_bounds(start_date, end_date)
    svc = _sql_literal(service_name)
    agent = _sql_literal(agent_name)
    safe_limit = max(1, min(int(limit), 5000))
    return (
        "SELECT "
        "TraceId AS trace_id, "
        "SpanId AS span_id, "
        "toString(Timestamp) AS timestamp, "
        "Duration AS duration_ns, "
        "StatusCode AS status_code, "
        "StatusMessage AS status_message, "
        "Model AS model, "
        "SpanAttributes['pr.number'] AS pr_number, "
        "SpanAttributes['session.id'] AS session_id, "
        "SpanAttributes['agent.source.title'] AS source_title, "
        "SpanAttributes['metadata'] AS metadata, "
        "SpanAttributes['discord.thread_id'] AS discord_thread_id, "
        "SpanAttributes['discord.channel_id'] AS discord_channel_id, "
        "SpanAttributes['tag.tags'] AS tags, "
        "SpanAttributes['lens.original_trace_id'] AS original_trace_id, "
        "SpanAttributes['review.status'] AS review_status, "
        "SpanAttributes['review.verdict'] AS review_verdict, "
        "SpanAttributes['review.exhausted'] AS review_exhausted, "
        "SpanAttributes['llm.model_name'] AS llm_model_name, "
        "toFloat64OrZero(SpanAttributes['review.cost_usd']) AS review_cost_usd, "
        "toFloat64OrZero(SpanAttributes['gen_ai.cost.total_cost']) AS root_cost_usd "
        "FROM otel_traces "
        f"WHERE ServiceName = {svc} "
        f"AND SpanAttributes['agent.name'] = {agent} "
        f"AND Timestamp >= toDateTime64({_sql_literal(start_ts)}, 9, 'UTC') "
        f"AND Timestamp < toDateTime64({_sql_literal(end_ts)}, 9, 'UTC') "
        "ORDER BY Timestamp DESC "
        f"LIMIT {safe_limit}"
    )


def build_trace_costs_sql(service_name: str, start_date: date, end_date: date) -> str:
    """ClickHouse SQL for per-TraceId cost and model attribution."""
    start_ts, end_ts = _window_bounds(start_date, end_date)
    svc = _sql_literal(service_name)
    return (
        "SELECT "
        "TraceId AS trace_id, "
        "sum(toFloat64OrZero(SpanAttributes['gen_ai.cost.total_cost'])) AS trace_cost_usd, "
        "groupUniqArrayIf("
        "if(SpanAttributes['gen_ai.request.model'] != '', SpanAttributes['gen_ai.request.model'], "
        "if(SpanAttributes['llm.model_name'] != '', SpanAttributes['llm.model_name'], Model)), "
        "SpanAttributes['gen_ai.request.model'] != '' "
        "OR SpanAttributes['llm.model_name'] != '' "
        "OR Model != ''"
        ") AS models, "
        "countIf(toFloat64OrZero(SpanAttributes['gen_ai.cost.total_cost']) > 0) AS cost_spans "
        "FROM otel_traces "
        f"WHERE ServiceName = {svc} "
        f"AND Timestamp >= toDateTime64({_sql_literal(start_ts)}, 9, 'UTC') "
        f"AND Timestamp < toDateTime64({_sql_literal(end_ts)}, 9, 'UTC') "
        "AND ("
        "toFloat64OrZero(SpanAttributes['gen_ai.cost.total_cost']) > 0 "
        "OR SpanAttributes['gen_ai.request.model'] != '' "
        "OR SpanAttributes['llm.model_name'] != '' "
        "OR Model != ''"
        ") "
        "GROUP BY TraceId "
        "LIMIT 5000"
    )


def _extract_rows(payload: object) -> list[dict[str, object]]:
    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, dict)]
    if isinstance(payload, dict):
        for key in ("data", "rows", "results"):
            rows = payload.get(key)
            if isinstance(rows, list):
                return [row for row in rows if isinstance(row, dict)]
    return []


def _to_float(value: object, default: float = 0.0) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if parsed != parsed:  # NaN check
        return default
    return parsed


def _to_int(value: object, default: int = 0) -> int:
    if value is None or isinstance(value, bool):
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _normalize_model(raw: object) -> str:
    text = str(raw or "").strip()
    if not text:
        return ""
    if text.lower().startswith("litellm/"):
        text = text[len("litellm/"):].strip()
    if "/" in text:
        provider, rest = text.split("/", 1)
        rest = _MODEL_DATE_SUFFIX_RE.sub("", rest.strip())
        return f"{provider.strip().lower()}/{rest}" if provider.strip() and rest else text
    return _MODEL_DATE_SUFFIX_RE.sub("", text)


def _normalize_timestamp(raw: object) -> str:
    text = str(raw or "").strip()
    if not text:
        return ""
    if " " in text and "T" not in text:
        text = text.replace(" ", "T", 1)
    if "." in text:
        head, tail = text.split(".", 1)
        tz = "Z" if tail.endswith("Z") else ""
        text = f"{head}{tz}"
    if not text.endswith("Z") and "+" not in text[10:]:
        text = f"{text}Z"
    return text


def _extract_day(timestamp_iso: str) -> str:
    if len(timestamp_iso) >= 10 and timestamp_iso[4] == "-" and timestamp_iso[7] == "-":
        return timestamp_iso[:10]
    return ""


def _parse_metadata_dict(raw: object) -> dict[str, object] | None:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip().startswith("{"):
        try:
            parsed = json.loads(raw)
        except ValueError:
            return None
        return parsed if isinstance(parsed, dict) else None
    return None


def _is_eval_channel_value(value: object) -> bool:
    return isinstance(value, str) and value.strip().lower().startswith("eval-")


def _has_eval_channel_tag(raw_tags: object) -> bool:
    if isinstance(raw_tags, (list, tuple)):
        return any(str(tag or "").strip().lower().startswith("channel:eval-") for tag in raw_tags)
    if isinstance(raw_tags, str):
        text = raw_tags.strip()
        if not text:
            return False
        if text.startswith("["):
            try:
                parsed = json.loads(text)
            except ValueError:
                parsed = None
            if isinstance(parsed, list):
                return any(str(tag or "").strip().lower().startswith("channel:eval-") for tag in parsed)
        return _EVAL_CHANNEL_TAG_RE.search(text) is not None
    return False


def is_eval_run_span(row: Mapping[str, object]) -> bool:
    """Return True when a review root span came from an ``eval-*`` channel or lesson A/B replay."""
    for field in (
        "discord_thread_id",
        "discord.thread_id",
        "discord_channel_id",
        "discord.channel_id",
        "channel_id",
        "thread_id",
    ):
        if _is_eval_channel_value(row.get(field)):
            return True

    for tag_field in ("tags", "tag.tags"):
        if _has_eval_channel_tag(row.get(tag_field)):
            return True

    meta = _parse_metadata_dict(row.get("metadata"))
    if meta is not None:
        for key in ("channel_id", "thread_id", "channel"):
            if _is_eval_channel_value(meta.get(key)):
                return True
        if _has_eval_channel_tag(meta.get("tags")):
            return True

    session_id = str(row.get("session_id") or "").strip()
    if ":" in session_id:
        for segment in session_id.split(":")[1:]:
            cleaned = segment.strip().lower()
            if cleaned.startswith("eval-") and "/" not in cleaned:
                return True

    return False


def extract_pr_number_from_span(row: Mapping[str, object]) -> int | None:
    """Extract a positive GitHub PR number from review root span fields."""
    raw_pr = row.get("pr_number")
    if raw_pr is not None and str(raw_pr).strip().isdigit():
        num = int(str(raw_pr).strip())
        if num > 0:
            return num

    meta = _parse_metadata_dict(row.get("metadata"))
    if meta is not None:
        for key in ("pr_number", "number"):
            val = _to_int(meta.get(key), 0)
            if val > 0:
                return val
        pr_nums = meta.get("pr_numbers")
        if isinstance(pr_nums, list):
            for item in pr_nums:
                val = _to_int(item, 0)
                if val > 0:
                    return val

    for field in ("session_id", "source_title"):
        text = str(row.get(field) or "")
        match = _PR_HASH_RE.search(text) or _PR_WORD_RE.search(text)
        if match:
            num = int(match.group(1))
            if num > 0:
                return num

    for field in ("discord_thread_id", "discord.thread_id", "discord_channel_id", "discord.channel_id"):
        text = str(row.get(field) or "").strip()
        match = _EVAL_THREAD_PR_RE.match(text)
        if match:
            num = int(match.group(1))
            if num > 0:
                return num
    return None


def _is_error_span(row: Mapping[str, object]) -> bool:
    status_code = str(row.get("status_code") or "").strip().lower()
    if "error" in status_code or status_code == "2":
        return True
    review_status = str(row.get("review_status") or "").strip().lower()
    if review_status in {"error", "failed"}:
        return True
    exhausted = str(row.get("review_exhausted") or "").strip().lower()
    return exhausted == "error"


def _pr_url(repo: str, pr_number: int | None) -> str:
    if pr_number is None or pr_number <= 0:
        return ""
    return f"https://github.com/{repo}/pull/{pr_number}"


def _normalize_kind(raw: object) -> str:
    if not isinstance(raw, str):
        return "other"
    low = raw.strip().lower().replace("-", "_").replace(" ", "_")
    mapping = {
        "pr_review": "pr_review",
        "review": "pr_review",
        "aria_pr_review": "pr_review",
        "compose": "pr_review",
        "recheck": "recheck",
        "pr_recheck": "recheck",
        "aria_pr_recheck": "recheck",
        "re_review": "recheck",
        "followup": "followup",
        "follow_up": "followup",
        "thread_followup": "followup",
        "pr_review_followup": "followup",
        "planner": "planner",
        "plan": "planner",
        "pr_review_plan": "planner",
    }
    return mapping.get(low, "other")


def short_case_id(case_id: str) -> str:
    """Shorten long UUID or feedback hash IDs for compact display."""
    cid = str(case_id or "").strip()
    if not cid:
        return "case"
    if _UUID_RE.match(cid):
        return cid[:8]
    fb_match = _FB_CASE_ID_RE.match(cid)
    if fb_match:
        return f"fb-{fb_match.group(1)}-{fb_match.group(3)[:6]}"
    if len(cid) > 12:
        return cid[:10]
    return cid


def _try_parse_json_dict(raw: str) -> dict[str, object] | None:
    stripped = raw.strip()
    if not stripped.startswith("{"):
        return None
    try:
        parsed = json.loads(stripped)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _extract_messages_text(messages: object) -> str:
    if not isinstance(messages, list):
        return ""
    fallback = ""
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "").strip().lower()
        content = msg.get("content")
        if isinstance(content, list):
            parts = [
                str(block.get("text") or "").strip()
                for block in content
                if isinstance(block, dict) and block.get("text")
            ]
            text = "\n".join(p for p in parts if p).strip()
        else:
            text = str(content or "").strip()
        if not text:
            continue
        if role == "user":
            return text
        if not fallback and role != "system":
            fallback = text
    return fallback


def _extract_case_content(case: Mapping[str, object]) -> tuple[str, dict[str, object] | None]:
    """Return ``(text, structured_dict_or_none)`` across input/messages/request shapes."""
    structured: dict[str, object] | None = None
    text_parts: list[str] = []

    raw_input = case.get("input")
    if isinstance(raw_input, dict) and raw_input:
        structured = raw_input
        msg_text = _extract_messages_text(raw_input.get("messages"))
        if msg_text:
            text_parts.append(msg_text)
            parsed = _try_parse_json_dict(msg_text)
            if parsed is not None:
                structured = parsed
    elif isinstance(raw_input, str) and raw_input.strip():
        text_parts.append(raw_input.strip())
        parsed = _try_parse_json_dict(raw_input)
        if parsed is not None:
            structured = parsed

    if not text_parts:
        msg_text = _extract_messages_text(case.get("messages"))
        if not msg_text and isinstance(case.get("request"), dict):
            msg_text = _extract_messages_text(case["request"].get("messages"))
        if msg_text:
            text_parts.append(msg_text)
            if structured is None:
                parsed = _try_parse_json_dict(msg_text)
                if parsed is not None:
                    structured = parsed

    return "\n".join(text_parts).strip(), structured


def _infer_dataset_case_kind(case: Mapping[str, object]) -> str:
    for key in ("kind", "category", "type"):
        val = case.get(key)
        norm = _normalize_kind(val)
        if norm != "other":
            return norm
    case_id = str(case.get("id") or "")
    id_match = _FB_CASE_ID_RE.match(case_id)
    if id_match:
        return _normalize_kind(id_match.group(2))
    text, structured = _extract_case_content(case)
    if isinstance(structured, dict):
        norm = _normalize_kind(structured.get("kind") or structured.get("mode"))
        if norm != "other":
            return norm
        if "extracted_pr_numbers" in structured:
            return "planner"
        if "new_head_sha" in structured or "reviewed_sha" in structured or "raised_issues" in structured:
            return "recheck"
        if "thread_history" in structured and "user_message" in structured:
            return "followup"
        if "pr_number" in structured or "files" in structured:
            return "pr_review"
    low = text.lower()
    if "new commits" in low or "recheck" in low or "raised_issues" in low:
        return "recheck"
    if "follow-up" in low or "thread history" in low:
        return "followup"
    if "pr #" in low or "pull request" in low:
        return "pr_review"
    return "other"


def _extract_case_pr_number(case: Mapping[str, object]) -> int | None:
    case_id = str(case.get("id") or "")
    id_match = _FB_CASE_ID_RE.match(case_id)
    if id_match:
        return int(id_match.group(1))
    text, structured = _extract_case_content(case)
    if isinstance(structured, dict):
        for key in ("pr_number", "number"):
            val = _to_int(structured.get(key), 0)
            if val > 0:
                return val
        for key in ("thread_pr_numbers", "extracted_pr_numbers"):
            vals = structured.get(key)
            if isinstance(vals, list):
                for item in vals:
                    val = _to_int(item, 0)
                    if val > 0:
                        return val
    search_blob = text or (json.dumps(structured, default=str) if structured else "")
    match = (
        _GITHUB_PR_URL_RE.search(search_blob)
        or _PR_WORD_RE.search(search_blob)
        or _PR_HASH_RE.search(search_blob)
    )
    if match:
        num = int(match.group(1))
        if num > 0:
            return num
    return None


def _is_feedback_case(case: Mapping[str, object]) -> bool:
    case_id = str(case.get("id") or "")
    if case_id.startswith("fb-"):
        return True
    expected = str(case.get("expected") or "")
    return _FEEDBACK_HEADER_RE.match(expected) is not None


def _classify_feedback_polarity(case: Mapping[str, object], source_header: str, expected_body: str) -> str:
    """Return ``positive``, ``negative``, or ``unlabeled`` for a maintainer feedback case."""
    candidates: list[str] = []
    for key in ("polarity", "feedback", "rating", "label", "outcome", "source"):
        val = case.get(key)
        if isinstance(val, str) and val.strip():
            candidates.append(val.strip().lower())
    meta = case.get("metadata")
    if isinstance(meta, dict):
        for key in ("polarity", "feedback", "rating", "label", "outcome", "source", "verdict"):
            val = meta.get(key)
            if isinstance(val, str) and val.strip():
                candidates.append(val.strip().lower())
    if source_header:
        candidates.append(source_header.lower())

    for cand in candidates:
        tokens = set(re.split(r"[\s,|()/:-]+", cand)) | {cand}
        if tokens & _NEGATIVE_MARKERS:
            return "negative"
        if tokens & _POSITIVE_MARKERS:
            return "positive"

    if expected_body and _CORRECTION_TEXT_RE.search(expected_body):
        return "negative"
    return "unlabeled"


def _clean_case_text(
    text: str,
    *,
    pr_number: int | None = None,
    strip_leading_pr: bool = False,
) -> str:
    """Strip Discord mentions and raw URLs, rewriting GitHub PR URLs to ``PR #N``."""
    cleaned = sanitize_error_text(text)
    cleaned = _DISCORD_MENTION_RE.sub("", cleaned)
    cleaned = _GITHUB_PR_URL_RE.sub(lambda m: f"PR #{m.group(1)}", cleaned)
    cleaned = _RAW_URL_RE.sub("", cleaned)
    cleaned = " ".join(cleaned.split()).strip(" -:·—|,")
    if strip_leading_pr and pr_number is not None:
        lead_re = re.compile(rf"(?i)^(?:pr|pull\s+request)\s*#?{pr_number}\b\s*[:\-·—|]*\s*")
        stripped = lead_re.sub("", cleaned, count=1).strip()
        if stripped:
            cleaned = stripped
        elif lead_re.match(cleaned):
            cleaned = ""
    return cleaned


_TERMINAL_PUNCT = frozenset(".!?)\"`']}>\u2026")
_SOURCE_TRUNCATION_MIN_CHARS = 140


def _norm_compare(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _strip_trailing_unbalanced_openers(text: str) -> tuple[str, bool]:
    """Drop any trailing unclosed ``[`` or ``(`` fragment from ``text``."""
    openers = {"[": "]", "(": ")"}
    closers = {"]": "[", ")": "("}
    current = text
    stripped_any = False
    while True:
        stack: list[tuple[int, str]] = []
        for idx, ch in enumerate(current):
            if ch in openers:
                stack.append((idx, ch))
            elif ch in closers:
                want = closers[ch]
                for pos in range(len(stack) - 1, -1, -1):
                    if stack[pos][1] == want:
                        del stack[pos]
                        break
        if not stack:
            break
        cut_idx = stack[-1][0]
        head = current[:cut_idx].rstrip(" ,;:-")
        if not head:
            break
        current = head
        stripped_any = True
    return current, stripped_any


def _truncate_words(text: str, max_chars: int) -> str:
    """Truncate ``text`` at a word boundary and append ``…`` without exceeding ``max_chars``."""
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars <= 1:
        return "\u2026"
    # Reserve 1 char for the trailing ellipsis so the final length stays <= max_chars.
    limit = max_chars - 1
    prefix = cleaned[:limit]
    if len(cleaned) > limit and not cleaned[limit].isspace() and " " in prefix:
        prefix = prefix.rsplit(" ", 1)[0]
    prefix, _ = _strip_trailing_unbalanced_openers(prefix)
    trimmed = prefix.rstrip(" ,;:-")
    if not trimmed:
        trimmed = cleaned[:limit].rstrip()
    return f"{trimmed}\u2026"


def _format_expected_preview(text: str, max_chars: int = 280) -> str:
    """Format a dataset description, repairing mid-word source cutoffs with ``…``."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return ""
    if len(cleaned) > max_chars:
        return _truncate_words(cleaned, max_chars)

    cleaned, dropped_unbalanced = _strip_trailing_unbalanced_openers(cleaned)
    if dropped_unbalanced:
        return f"{cleaned.rstrip(' ,;:-')}\u2026"

    if len(cleaned) >= _SOURCE_TRUNCATION_MIN_CHARS and cleaned[-1] not in _TERMINAL_PUNCT:
        if " " in cleaned:
            prefix = cleaned.rsplit(" ", 1)[0]
            prefix, _ = _strip_trailing_unbalanced_openers(prefix)
            trimmed = prefix.rstrip(" ,;:-")
            if trimmed:
                return f"{trimmed}\u2026"
        return f"{cleaned}\u2026"

    return cleaned


def _case_summary(
    case: Mapping[str, object],
    pr_number: int | None,
    *,
    kind: str = "other",
) -> str:
    text, structured = _extract_case_content(case)
    summary = ""
    if isinstance(structured, dict):
        for key in ("title", "pr_title", "subject", "summary", "user_message", "message", "question", "prompt"):
            val = str(structured.get(key) or "").strip()
            if val:
                summary = val
                break
        if not summary:
            files = structured.get("files") or structured.get("changed_files")
            if isinstance(files, list) and files:
                first = files[0]
                first_path = (
                    first.get("filename") or first.get("path")
                    if isinstance(first, dict)
                    else str(first)
                )
                first_path = str(first_path or "").strip()
                if first_path:
                    extra = f" (+{len(files) - 1} more)" if len(files) > 1 else ""
                    summary = f"{first_path}{extra}"
    if not summary and text:
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line in {"{", "}", "[", "]"}:
                continue
            if line.startswith("{") and _try_parse_json_dict(text) is not None:
                continue
            summary = line
            break
    cleaned = _clean_case_text(summary, pr_number=pr_number, strip_leading_pr=True)
    if not cleaned:
        kind_labels = {
            "pr_review": "PR review case",
            "recheck": "Recheck case",
            "followup": "Follow-up case",
            "planner": "Planner case",
        }
        cleaned = kind_labels.get(kind, "Review case")
    return _truncate_words(cleaned, 140)


def summarize_dataset_payload(
    payload: Mapping[str, object],
    *,
    dataset_id: str = DEFAULT_DATASET_ID,
    dataset_name: str = DEFAULT_DATASET_NAME,
    github_repository: str = DEFAULT_GITHUB_REPO,
    recent_limit: int = 12,
) -> dict[str, object]:
    """Build structured feedback/dataset metrics from a Lens dataset JSON payload."""
    raw_cases = payload.get("cases")
    cases = [c for c in raw_cases if isinstance(c, dict)] if isinstance(raw_cases, list) else []

    kind_counts = {
        "pr_review": 0,
        "recheck": 0,
        "followup": 0,
        "planner": 0,
        "other": 0,
    }
    feedback_count = 0
    positive_count = 0
    negative_count = 0
    unlabeled_count = 0
    parsed_cases: list[dict[str, object]] = []

    for idx, case in enumerate(cases):
        kind = _infer_dataset_case_kind(case)
        kind_counts[kind] = kind_counts.get(kind, 0) + 1
        pr_number = _extract_case_pr_number(case)
        is_fb = _is_feedback_case(case)

        raw_expected = str(case.get("expected") or "")
        source_match = _SOURCE_HEADER_RE.match(raw_expected)
        source_header = source_match.group(1).strip() if source_match else ("maintainer-feedback" if is_fb else "seed")
        expected_body = raw_expected[source_match.end():].strip() if source_match else raw_expected.strip()
        expected_clean = _clean_case_text(expected_body)
        expected_preview = _format_expected_preview(expected_clean, 280)

        summary_text = _case_summary(case, pr_number, kind=kind)
        if expected_preview and _norm_compare(expected_preview) == _norm_compare(summary_text):
            expected_preview = ""

        polarity = "seed"
        if is_fb:
            feedback_count += 1
            polarity = _classify_feedback_polarity(case, source_header, expected_body)
            if polarity == "positive":
                positive_count += 1
            elif polarity == "negative":
                negative_count += 1
            else:
                unlabeled_count += 1

        case_id = str(case.get("id") or f"case-{idx + 1}")
        parsed_cases.append({
            "case_id": case_id,
            "short_id": short_case_id(case_id),
            "pr_number": pr_number,
            "pr_url": _pr_url(github_repository, pr_number),
            "kind": kind,
            "source": sanitize_error_text(source_header)[:80],
            "is_feedback": is_fb,
            "polarity": polarity,
            "summary": summary_text,
            "expected_preview": expected_preview,
        })

    labeled_total = positive_count + negative_count
    approval_rate = round((positive_count / labeled_total) * 100.0, 1) if labeled_total > 0 else None

    recent = list(reversed(parsed_cases[-max(1, int(recent_limit)):]))
    revision = payload.get("revision")
    rev_int = int(revision) if isinstance(revision, int) and not isinstance(revision, bool) else 0

    return {
        "available": True,
        "error": "",
        "dataset_id": str(payload.get("id") or dataset_id),
        "dataset_name": str(payload.get("name") or dataset_name),
        "revision": rev_int,
        "case_count": len(cases),
        "feedback_case_count": feedback_count,
        "seed_case_count": len(cases) - feedback_count,
        "positive_feedback_count": positive_count,
        "negative_feedback_count": negative_count,
        "unlabeled_feedback_count": unlabeled_count,
        "approval_rate_pct": approval_rate,
        "kind_counts": kind_counts,
        "recent_cases": recent,
    }


def unavailable_dataset_payload(
    error_message: str,
    *,
    dataset_id: str = DEFAULT_DATASET_ID,
    dataset_name: str = DEFAULT_DATASET_NAME,
) -> dict[str, object]:
    """Return a safe fallback dataset payload when Lens dataset fetch fails."""
    return {
        "available": False,
        "error": sanitize_error_text(error_message),
        "dataset_id": dataset_id,
        "dataset_name": dataset_name,
        "revision": 0,
        "case_count": 0,
        "feedback_case_count": 0,
        "seed_case_count": 0,
        "positive_feedback_count": 0,
        "negative_feedback_count": 0,
        "unlabeled_feedback_count": 0,
        "approval_rate_pct": None,
        "kind_counts": {
            "pr_review": 0,
            "recheck": 0,
            "followup": 0,
            "planner": 0,
            "other": 0,
        },
        "recent_cases": [],
    }


def aggregate_dashboard_data(
    *,
    daily_spend_rows: list[dict[str, object]],
    review_root_rows: list[dict[str, object]],
    trace_cost_rows: list[dict[str, object]],
    start_date: date,
    end_date: date,
    preset: str,
    service_name: str = DEFAULT_SERVICE_NAME,
    github_repository: str = DEFAULT_GITHUB_REPO,
    dataset_summary: dict[str, object] | None = None,
    recent_limit: int = 50,
) -> dict[str, object]:
    """Aggregate raw Lens ClickHouse rows into the dashboard JSON contract."""
    trace_info: dict[str, tuple[float, list[str]]] = {}
    for row in trace_cost_rows:
        tid = str(row.get("trace_id") or "").strip()
        if not tid:
            continue
        cost = max(0.0, _to_float(row.get("trace_cost_usd"), 0.0))
        raw_models = row.get("models")
        models: list[str] = []
        if isinstance(raw_models, list):
            for item in raw_models:
                norm = _normalize_model(item)
                if norm and norm not in models:
                    models.append(norm)
        elif isinstance(raw_models, str) and raw_models.strip():
            norm = _normalize_model(raw_models)
            if norm:
                models.append(norm)
        trace_info[tid] = (cost, models)

    daily_spend_map: dict[str, tuple[float, int]] = {}
    for row in daily_spend_rows:
        day_str = str(row.get("day") or "").strip()[:10]
        if not day_str:
            continue
        spend = max(0.0, _to_float(row.get("spend_usd"), 0.0))
        cost_spans = max(0, _to_int(row.get("cost_spans"), 0))
        prev_spend, prev_spans = daily_spend_map.get(day_str, (0.0, 0))
        daily_spend_map[day_str] = (prev_spend + spend, prev_spans + cost_spans)

    seen_spans: set[tuple[str, str]] = set()
    deduped_rows: list[dict[str, object]] = []
    for row in review_root_rows:
        tid = str(row.get("trace_id") or "").strip()
        sid = str(row.get("span_id") or "").strip()
        dedupe_key = (tid, sid)
        if tid and sid and dedupe_key in seen_spans:
            continue
        if tid and sid:
            seen_spans.add(dedupe_key)
        deduped_rows.append(row)

    # Pass 1: per-run own cost (`review.cost_usd`) and fallback span counts per TraceId.
    # Multiple eval/A-B runs of the same case share one Lens TraceId, so any trace-level
    # fallback cost must be allocated once across the spans sharing that TraceId rather
    # than multiplied by the run count.
    resolved_rows: list[tuple[dict[str, object], str, float, float]] = []
    review_cost_sum_by_tid: dict[str, float] = {}
    fallback_spans_by_tid: dict[str, int] = {}

    for row in deduped_rows:
        tid = str(row.get("trace_id") or "").strip()
        orig_tid = str(row.get("original_trace_id") or "").strip()
        effective_tid = tid if tid in trace_info else (orig_tid if orig_tid and orig_tid in trace_info else tid)
        review_cost = max(0.0, _to_float(row.get("review_cost_usd"), 0.0))
        root_cost = max(0.0, _to_float(row.get("root_cost_usd"), 0.0))
        resolved_rows.append((row, effective_tid, review_cost, root_cost))
        if effective_tid:
            if review_cost > 0.0:
                review_cost_sum_by_tid[effective_tid] = review_cost_sum_by_tid.get(effective_tid, 0.0) + review_cost
            else:
                fallback_spans_by_tid[effective_tid] = fallback_spans_by_tid.get(effective_tid, 0) + 1

    recent_reviews: list[dict[str, object]] = []
    daily_review_counts: dict[str, int] = {}
    daily_eval_counts: dict[str, int] = {}
    pr_buckets: dict[int, dict[str, object]] = {}
    eval_pr_buckets: dict[int, dict[str, object]] = {}
    unique_prs: set[int] = set()
    eval_unique_prs: set[int] = set()

    total_reviews = 0
    eval_run_count = 0
    error_count = 0
    duration_sum_ms = 0.0
    attributed_spend_raw = 0.0
    eval_spend_raw = 0.0

    for row, effective_tid, review_cost, root_cost in resolved_rows:
        tid = str(row.get("trace_id") or "").strip()
        timestamp = _normalize_timestamp(row.get("timestamp"))
        day_key = _extract_day(timestamp)
        duration_ns = max(0, _to_int(row.get("duration_ns"), 0))
        duration_ms = round(duration_ns / 1_000_000.0, 1)
        is_err = _is_error_span(row)
        pr_number = extract_pr_number_from_span(row)
        is_eval = is_eval_run_span(row)

        trace_cost, trace_models = trace_info.get(effective_tid, (0.0, []))
        if review_cost > 0.0:
            matched_cost = review_cost
        elif trace_cost > 0.0 and effective_tid:
            remaining_trace_cost = max(0.0, trace_cost - review_cost_sum_by_tid.get(effective_tid, 0.0))
            fallback_count = fallback_spans_by_tid.get(effective_tid, 1)
            matched_cost = remaining_trace_cost / fallback_count if fallback_count > 0 else 0.0
        else:
            matched_cost = root_cost
        cost_attributed = matched_cost > 0.0

        model = trace_models[0] if trace_models else _normalize_model(
            row.get("llm_model_name") or row.get("model")
        )

        if is_eval:
            eval_run_count += 1
            if day_key:
                daily_eval_counts[day_key] = daily_eval_counts.get(day_key, 0) + 1
            if cost_attributed:
                eval_spend_raw += matched_cost
            if pr_number is not None:
                eval_unique_prs.add(pr_number)
                ebucket = eval_pr_buckets.get(pr_number)
                if ebucket is None:
                    ebucket = {
                        "pr_number": pr_number,
                        "pr_url": _pr_url(github_repository, pr_number),
                        "eval_run_count": 0,
                        "attributed_cost_raw": 0.0,
                        "attributed_runs": 0,
                        "error_count": 0,
                        "models": [],
                        "last_run_at": timestamp,
                    }
                    eval_pr_buckets[pr_number] = ebucket
                ebucket["eval_run_count"] = int(ebucket["eval_run_count"]) + 1
                if cost_attributed:
                    ebucket["attributed_cost_raw"] = float(ebucket["attributed_cost_raw"]) + matched_cost
                    ebucket["attributed_runs"] = int(ebucket["attributed_runs"]) + 1
                if is_err:
                    ebucket["error_count"] = int(ebucket["error_count"]) + 1
                if model and model not in ebucket["models"]:
                    ebucket["models"].append(model)
                if timestamp and (not ebucket["last_run_at"] or timestamp > str(ebucket["last_run_at"])):
                    ebucket["last_run_at"] = timestamp
            continue

        total_reviews += 1
        if day_key:
            daily_review_counts[day_key] = daily_review_counts.get(day_key, 0) + 1
        duration_sum_ms += duration_ms
        if is_err:
            error_count += 1
        if pr_number is not None:
            unique_prs.add(pr_number)
        if cost_attributed:
            attributed_spend_raw += matched_cost

        verdict = str(row.get("review_verdict") or "").strip()
        if not verdict and is_err:
            verdict = "error"
        error_msg = sanitize_error_text(str(row.get("status_message") or "")) if is_err else ""

        review_entry = {
            "trace_id": tid,
            "pr_number": pr_number,
            "pr_url": _pr_url(github_repository, pr_number),
            "timestamp": timestamp,
            "cost_usd": round(matched_cost, 6) if cost_attributed else None,
            "cost_attributed": cost_attributed,
            "model": model,
            "duration_ms": duration_ms,
            "status": "error" if is_err else "ok",
            "verdict": verdict,
            "error_message": error_msg,
        }
        recent_reviews.append(review_entry)

        if pr_number is not None:
            bucket = pr_buckets.get(pr_number)
            if bucket is None:
                bucket = {
                    "pr_number": pr_number,
                    "pr_url": _pr_url(github_repository, pr_number),
                    "review_count": 0,
                    "attributed_cost_raw": 0.0,
                    "attributed_reviews": 0,
                    "error_count": 0,
                    "models": [],
                    "last_reviewed_at": timestamp,
                }
                pr_buckets[pr_number] = bucket
            bucket["review_count"] = int(bucket["review_count"]) + 1
            if cost_attributed:
                bucket["attributed_cost_raw"] = float(bucket["attributed_cost_raw"]) + matched_cost
                bucket["attributed_reviews"] = int(bucket["attributed_reviews"]) + 1
            if is_err:
                bucket["error_count"] = int(bucket["error_count"]) + 1
            if model and model not in bucket["models"]:
                bucket["models"].append(model)
            if timestamp and (not bucket["last_reviewed_at"] or timestamp > str(bucket["last_reviewed_at"])):
                bucket["last_reviewed_at"] = timestamp

    daily_spend: list[dict[str, object]] = []
    total_spend_usd = 0.0
    cursor = start_date
    while cursor <= end_date:
        day_str = cursor.isoformat()
        day_spend, cost_spans = daily_spend_map.get(day_str, (0.0, 0))
        total_spend_usd += day_spend
        daily_spend.append({
            "date": day_str,
            "spend_usd": round(day_spend, 6),
            "review_count": daily_review_counts.get(day_str, 0),
            "eval_run_count": daily_eval_counts.get(day_str, 0),
            "cost_spans": cost_spans,
        })
        cursor += timedelta(days=1)

    total_spend_usd = round(total_spend_usd, 6)
    attributed_spend_total = round(
        min(attributed_spend_raw, total_spend_usd) if total_spend_usd > 0 else attributed_spend_raw,
        6,
    )
    eval_spend_total = round(eval_spend_raw, 6)
    unattributed_spend_usd = round(
        max(0.0, total_spend_usd - attributed_spend_total - eval_spend_total),
        6,
    )

    success_count = max(0, total_reviews - error_count)
    error_rate_pct = round((error_count / total_reviews) * 100.0, 1) if total_reviews > 0 else 0.0
    success_rate_pct = round((success_count / total_reviews) * 100.0, 1) if total_reviews > 0 else 0.0
    real_spend_for_avg = max(0.0, total_spend_usd - eval_spend_total)
    avg_cost = round(real_spend_for_avg / total_reviews, 6) if total_reviews > 0 else 0.0
    avg_duration_ms = round(duration_sum_ms / total_reviews, 1) if total_reviews > 0 else 0.0

    finalized_eval_buckets: dict[int, dict[str, object]] = {}
    for pr_num, ebucket in eval_pr_buckets.items():
        ebucket["attributed_cost_usd"] = round(float(ebucket.pop("attributed_cost_raw")), 6)
        finalized_eval_buckets[pr_num] = ebucket

    finalized_pr_buckets: list[dict[str, object]] = []
    for pr_num, bucket in pr_buckets.items():
        bucket["attributed_cost_usd"] = round(float(bucket.pop("attributed_cost_raw")), 6)
        eval_info = finalized_eval_buckets.get(pr_num)
        bucket["eval_run_count"] = int(eval_info["eval_run_count"]) if eval_info is not None else 0
        bucket["eval_cost_usd"] = float(eval_info["attributed_cost_usd"]) if eval_info is not None else 0.0
        finalized_pr_buckets.append(bucket)

    cost_per_pr = sorted(
        finalized_pr_buckets,
        key=lambda item: (
            -float(item["attributed_cost_usd"]),
            -int(item["review_count"]),
            str(item["last_reviewed_at"]),
        ),
    )

    eval_cost_per_pr = sorted(
        finalized_eval_buckets.values(),
        key=lambda item: (
            -float(item["attributed_cost_usd"]),
            -int(item["eval_run_count"]),
            str(item["last_run_at"]),
        ),
    )

    recent_reviews.sort(key=lambda item: str(item["timestamp"]), reverse=True)

    return {
        "range": {
            "start": start_date.isoformat(),
            "end": end_date.isoformat(),
            "preset": preset,
        },
        "repository": github_repository,
        "service_name": service_name,
        "summary": {
            "total_spend_usd": total_spend_usd,
            "attributed_spend_usd": attributed_spend_total,
            "unattributed_spend_usd": unattributed_spend_usd,
            "review_count": total_reviews,
            "unique_prs_reviewed": len(unique_prs),
            "avg_cost_per_review_usd": avg_cost,
            "success_count": success_count,
            "error_count": error_count,
            "success_rate_pct": success_rate_pct,
            "error_rate_pct": error_rate_pct,
            "avg_duration_ms": avg_duration_ms,
            "eval_run_count": eval_run_count,
            "eval_spend_usd": eval_spend_total,
            "eval_unique_prs": len(eval_unique_prs),
        },
        "daily_spend": daily_spend,
        "cost_per_pr": cost_per_pr,
        "eval_cost_per_pr": eval_cost_per_pr,
        "recent_reviews": recent_reviews[: max(1, int(recent_limit))],
        "dataset": dataset_summary or unavailable_dataset_payload("Dataset not requested."),
    }


class LensClient:
    """Server-side HTTP proxy client for LiteLLM Lens."""

    def __init__(
        self,
        settings: LensSettings,
        *,
        opener: Callable[..., object] | None = None,
        trace_cost_cache: TraceCostCache | None = None,
        trace_cost_cache_ttl_seconds: float = DEFAULT_TRACE_COST_CACHE_TTL_SECONDS,
        trace_cost_retry_backoff_seconds: float = DEFAULT_TRACE_COST_RETRY_BACKOFF_SECONDS,
        clock: Callable[[], float] | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        self.settings = settings
        self._opener = opener or _DEFAULT_OPENER
        self._sleep = sleep or time.sleep
        self._trace_cost_retry_backoff_seconds = max(0.0, float(trace_cost_retry_backoff_seconds))
        self._trace_cost_cache = (
            trace_cost_cache
            if trace_cost_cache is not None
            else TraceCostCache(ttl_seconds=trace_cost_cache_ttl_seconds, clock=clock)
        )

    def _request_json(self, method: str, path: str, *, body: dict | None = None) -> object:
        url = f"{self.settings.lens_url}{path}"
        headers = {
            "Authorization": f"Bearer {self.settings.admin_token}",
            "Accept": "application/json",
            "User-Agent": _USER_AGENT,
        }
        data: bytes | None = None
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = Request(url, data=data, method=method, headers=headers)
        try:
            with self._opener(req, timeout=self.settings.timeout_seconds) as resp:
                raw_bytes = resp.read()
        except HTTPError as err:
            detail = ""
            try:
                detail = err.read(400).decode("utf-8", errors="replace")
            except OSError:
                detail = ""
            safe_detail = sanitize_error_text(detail, secrets=(self.settings.admin_token,))
            raise LensQueryError(
                f"Lens returned HTTP {err.code}" + (f": {safe_detail}" if safe_detail else ""),
                status_code=err.code,
            ) from err
        except (URLError, TimeoutError, OSError, RuntimeError) as err:
            safe_msg = sanitize_error_text(str(err), secrets=(self.settings.admin_token,))
            raise LensQueryError(f"Lens request failed: {safe_msg}") from err

        text = (
            raw_bytes.decode("utf-8", errors="replace")
            if isinstance(raw_bytes, (bytes, bytearray))
            else str(raw_bytes)
        )
        if not text.strip():
            return {}
        try:
            return json.loads(text)
        except ValueError as err:
            raise LensQueryError("Lens returned invalid JSON.") from err

    def query_traces(self, sql: str) -> list[dict[str, object]]:
        """Execute a read-only ClickHouse SQL query via ``POST /v1/traces/query``."""
        payload = self._request_json("POST", "/v1/traces/query", body={"sql": sql})
        return _extract_rows(payload)

    def query_trace_costs(self, start_date: date, end_date: date) -> list[dict[str, object]]:
        """Fetch per-TraceId cost/model rows with a 60s TTL cache and single retry on ClickHouse 503 limits."""
        cache_key = (
            self.settings.lens_url,
            self.settings.service_name,
            start_date.isoformat(),
            end_date.isoformat(),
        )
        cached = self._trace_cost_cache.get(cache_key)
        if cached is not None:
            return cached

        sql = build_trace_costs_sql(self.settings.service_name, start_date, end_date)
        try:
            rows = self.query_traces(sql)
        except LensQueryError as err:
            if not _is_retryable_trace_limit_error(err):
                raise
            log.warning(
                "Lens trace cost query hit HTTP 503 reader limits; retrying once after %.2fs",
                self._trace_cost_retry_backoff_seconds,
            )
            if self._trace_cost_retry_backoff_seconds > 0.0:
                self._sleep(self._trace_cost_retry_backoff_seconds)
            rows = self.query_traces(sql)

        self._trace_cost_cache.set(cache_key, rows)
        return copy.deepcopy(rows)

    def fetch_dataset(self) -> dict[str, object]:
        """Fetch and summarize the ``aria-pr-review-cases`` dataset from Lens."""
        ds_id = self.settings.dataset_id
        ds_name = self.settings.dataset_name
        payload: object | None = None

        if ds_id:
            try:
                payload = self._request_json("GET", f"/lens/admin/datasets/{quote(ds_id, safe='')}")
            except LensQueryError as err:
                if "HTTP 404" in str(err) and ds_name:
                    payload = None
                else:
                    raise

        if payload is None and ds_name:
            summaries = self._request_json("GET", "/lens/admin/datasets")
            if not isinstance(summaries, list):
                raise LensQueryError("Lens dataset list returned an unexpected payload.")
            matched_id = ""
            for entry in summaries:
                if isinstance(entry, dict) and str(entry.get("name") or "").strip() == ds_name:
                    matched_id = str(entry.get("id") or "").strip()
                    break
            if not matched_id:
                raise LensQueryError(f"Lens dataset {ds_name!r} was not found.")
            payload = self._request_json("GET", f"/lens/admin/datasets/{quote(matched_id, safe='')}")

        if not isinstance(payload, dict) or not isinstance(payload.get("cases"), list):
            raise LensQueryError("Lens dataset response is missing a cases list.")

        return summarize_dataset_payload(
            payload,
            dataset_id=ds_id,
            dataset_name=ds_name,
            github_repository=self.settings.github_repository,
        )

    def fetch_dashboard(
        self,
        start_date: date,
        end_date: date,
        *,
        preset: str = "mtd",
    ) -> dict[str, object]:
        """Fetch trace analytics and dataset stats for the selected date range."""
        daily_rows = self.query_traces(
            build_daily_spend_sql(self.settings.service_name, start_date, end_date)
        )
        review_rows = self.query_traces(
            build_review_roots_sql(
                self.settings.service_name,
                start_date,
                end_date,
                agent_name=self.settings.agent_name,
            )
        )
        trace_cost_rows = self.query_trace_costs(start_date, end_date)

        try:
            dataset_summary = self.fetch_dataset()
        except LensQueryError as err:
            log.warning("Lens dataset fetch failed; returning trace metrics without dataset (%s)", err)
            dataset_summary = unavailable_dataset_payload(
                str(err),
                dataset_id=self.settings.dataset_id,
                dataset_name=self.settings.dataset_name,
            )

        return aggregate_dashboard_data(
            daily_spend_rows=daily_rows,
            review_root_rows=review_rows,
            trace_cost_rows=trace_cost_rows,
            start_date=start_date,
            end_date=end_date,
            preset=preset,
            service_name=self.settings.service_name,
            github_repository=self.settings.github_repository,
            dataset_summary=dataset_summary,
        )
