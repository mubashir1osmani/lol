"""Friday summary of community pull requests merged since the previous Friday post."""

import base64
import gc
import json
import logging
import os
import re
import tempfile
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

from aria.core.api import (
    GITHUB_API,
    TransientAPIError,
    fetch_guild_channels,
    fetch_recent_messages,
    github_get_json,
    github_graphql,
    post_message,
)
from aria.core.api import fetch_recent_messages as _real_fetch_recent_messages
from aria.core.api import github_get_json as _real_github_get_json
from aria.core.config import is_discord_id
from aria.engagement import contributors as _contributors_mod
from aria.engagement import links_backfill as _links_backfill_mod
from aria.engagement.coauthors import (
    DEFAULT_BASE_BRANCH,
    expand_rows_with_coauthors_with_status,
    extract_base_ref,
    is_bot_or_automation_login,
    is_excluded_base_branch,
)
from aria.engagement.matcher import MatchDetail, MatchDiagnostics, match_community_contributors_with_diagnostics
from aria.engagement.roles import DEFAULT_ROLE_NAMES, ROLE_KEYS, MergedPull, earned_role_keys
from aria.core.routing import FAST_MODEL
from aria.core.schedule import UTC, iso, parse_time
from aria.pr_review.reviews import discord_safe, redact_secrets

_real_run_links_backfill = _links_backfill_mod.run_links_backfill
_real_search_guild_messages = _links_backfill_mod.search_guild_messages
_real_backfill_contributors = _contributors_mod.backfill_contributors_from_history

_WEEKDAYS = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}
_WEEKDAY_NAMES = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")

WEEKLY_CHUNK_LIMIT = 1900
SUPPRESS_EMBEDS_FLAG = 1 << 2  # Discord message flag: SUPPRESS_EMBEDS (4)
WEEKLY_HEADER = "thank you to this week's contributors 🙏"
_WEEKLY_HEADER_PREFIX = "thank you to this week's contributors"
DEFAULT_WEEKLY_CHANNEL_NAME = "announcements"
_POSTABLE_CHANNEL_TYPES = frozenset({0, 5})  # GUILD_TEXT, GUILD_ANNOUNCEMENT
WEEKLY_LOOKBACK_MAX_DAYS = 14
WEEKLY_ZERO_MATCH_RETRY_SECONDS = 900.0
WEEKLY_BUILD_DEADLINE_SECONDS: float | None = None
WEEKLY_CONTRIBUTOR_REFRESH_TIMEOUT_SECONDS = 90.0

COMMUNITY_AUTHOR_ASSOCIATIONS = frozenset({"CONTRIBUTOR", "FIRST_TIME_CONTRIBUTOR"})
EXCLUDED_AUTHOR_ASSOCIATIONS = frozenset({"MEMBER", "OWNER", "COLLABORATOR"})

ORG_MEMBERS_CACHE_TTL_SECONDS = 3600.0
_org_cache_lock = threading.Lock()
_org_members_cache: dict[str, tuple[frozenset[str], float]] = {}

_weekly_post_lock = threading.Lock()
_weekly_state_lock = threading.Lock()
_weekly_retry_after: dict[tuple[str, str], float] = {}
_weekly_last_skip_log: dict[tuple[str, str], str] = {}
_weekly_repost_attempted: set[tuple[str, str]] = set()

_MENTION_ID = re.compile(r"<@([1-9][0-9]{0,19})>")
_LEADING_BRACKET_TAG = re.compile(r"^\s*\[[^\]]{1,40}\]\s*")
_TICKET_PREFIX = re.compile(r"^\s*(?:[A-Z]{2,12}-[0-9]+|GH-[0-9]+|#[0-9]+)\s*[:\-–—]?\s*", re.IGNORECASE)
_CONVENTIONAL_PREFIX = re.compile(
    r"^\s*(feat|feature|fix|bugfix|bug|chore|docs|doc|refactor|perf|test|tests|ci|build|style|revert)"
    r"(?:\(([^)]{1,40})\))?\s*!?\s*:\s*",
    re.IGNORECASE,
)
_TRAILING_REF = re.compile(
    r"(?:\s*\((?:(?:fix(?:es)?|close[sd]?|resolve[sd]?)\s+)?#[0-9]+\)|\s*\[#[0-9]+\]|\s+(?:fix(?:es)?|close[sd]?|resolve[sd]?)\s+#[0-9]+)+\s*$",
    re.IGNORECASE,
)
_INLINE_TICKET = re.compile(r"\b[A-Z]{2,12}-[0-9]+\b")
_DISALLOWED_MENTIONS = re.compile(r"<@[!&]?[0-9]+>|@(?:everyone|here)", re.IGNORECASE)
_MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")

_LEADING_VERBS = frozenset({
    "add", "allow", "avoid", "bump", "cache", "check", "clean", "cleanup", "close",
    "convert", "correct", "create", "default", "defer", "delete", "disable", "drop",
    "emit", "enable", "enforce", "ensure", "expose", "extract", "fall", "fallback",
    "fetch", "filter", "fix", "format", "forward", "guard", "handle", "ignore",
    "implement", "improve", "include", "init", "initialize", "inject", "keep",
    "limit", "load", "log", "make", "map", "merge", "migrate", "move", "normalize",
    "parse", "pass", "persist", "populate", "preserve", "prevent", "prune", "raise",
    "read", "record", "reduce", "refactor", "register", "reject", "relay", "release",
    "remove", "rename", "render", "replace", "report", "require", "reset", "resolve",
    "respect", "restore", "retry", "return", "rewrite", "route", "run", "sanitize",
    "save", "send", "set", "show", "simplify", "skip", "sort", "split", "stop",
    "stream", "strip", "support", "switch", "sync", "tag", "track", "trim", "unify",
    "update", "upgrade", "use", "validate", "verify", "wire", "wrap", "write", "bill",
})
_TRAILING_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "if", "in",
    "instead", "into", "is", "not", "of", "on", "or", "that", "the", "to", "via",
    "when", "where", "which", "while", "with", "without",
})
_LLM_API_KEY_ENVS = (
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "OPENROUTER_API_KEY",
    "LITELLM_API_KEY",
    "GEMINI_API_KEY",
    "AZURE_API_KEY",
    "AWS_ACCESS_KEY_ID",
    "VERTEXAI_PROJECT",
)


@dataclass(frozen=True)
class WeeklyReport:
    chunks: list[str]
    matched_count: int
    skipped_count: int
    since: datetime
    rate_limited: bool = False
    match_details: tuple[MatchDetail, ...] = ()
    issues_url: str = ""
    diagnostics: MatchDiagnostics | None = None
    contributor_count: int | None = None
    role_callouts: tuple[tuple[str, tuple[str, ...]], ...] = ()

    @property
    def total_contributors(self) -> int:
        if self.contributor_count is not None:
            return self.contributor_count
        return self.matched_count + self.skipped_count


def reset_org_members_cache() -> None:
    """Test helper."""
    with _org_cache_lock:
        _org_members_cache.clear()


class WeeklyFetchError(RuntimeError):
    """GitHub search failed while building the weekly merge summary."""

    def __init__(self, message: str, *, rate_limited: bool = False, retry_after: float | None = None):
        super().__init__(message)
        self.rate_limited = rate_limited
        self.retry_after = retry_after


def parse_weekday(value: str) -> int:
    key = (value or "friday").strip().lower()
    if key not in _WEEKDAYS:
        raise ValueError("MERGED_POST_WEEKDAY must be a weekday name")
    return _WEEKDAYS[key]


def _channel_type_int(channel) -> int | None:
    raw = channel.get("type") if isinstance(channel, dict) else getattr(channel, "type", None)
    val = getattr(raw, "value", raw)
    return val if isinstance(val, int) and not isinstance(val, bool) else None


def _channel_name_matches(channel, target_name: str) -> str | None:
    name = channel.get("name") if isinstance(channel, dict) else getattr(channel, "name", None)
    if not isinstance(name, str) or name.strip().lower() != target_name:
        return None
    ctype = _channel_type_int(channel)
    if ctype is not None and ctype not in _POSTABLE_CHANNEL_TYPES:
        return None
    cid = channel.get("id") if isinstance(channel, dict) else getattr(channel, "id", None)
    cid_str = str(cid) if cid is not None else ""
    return cid_str if is_discord_id(cid_str) else None


def resolve_weekly_channel_id(
    config,
    *,
    guild=None,
    channels_fetcher=None,
    channel_name: str = DEFAULT_WEEKLY_CHANNEL_NAME,
) -> str | None:
    """Resolve the weekly post channel.

    Uses ANNOUNCEMENTS_CHANNEL_ID standalone when set; otherwise falls back to
    the guild text/announcement channel named 'announcements' (cache, then REST).
    """
    announcements_id = str(getattr(config, "announcements_channel_id", "") or "").strip()
    if is_discord_id(announcements_id):
        return announcements_id

    target = (channel_name or DEFAULT_WEEKLY_CHANNEL_NAME).strip().lower()
    if guild is not None:
        for attr in ("text_channels", "channels"):
            for channel in getattr(guild, attr, ()) or ():
                found = _channel_name_matches(channel, target)
                if found:
                    return found

    guild_id = getattr(config, "discord_guild_id", None) or (str(getattr(guild, "id", "")) if guild is not None else "")
    token = getattr(config, "discord_token", None) or ""
    if is_discord_id(str(guild_id)) and token:
        fetcher = channels_fetcher or fetch_guild_channels
        try:
            for channel in fetcher(str(guild_id), token) or ():
                found = _channel_name_matches(channel, target)
                if found:
                    return found
        except Exception as error:
            logging.warning("Could not resolve #%s via guild channels REST lookup: %s", target, error)
    return None


def weekly_lookback_since(
    store,
    repository: str,
    moment: datetime,
    *,
    exclude_week_key: str | None = None,
) -> datetime:
    """Cover the week since the previous Friday post, defaulting to 7 days."""
    default_since = moment - timedelta(days=7)
    if store is None or not repository or not hasattr(store, "last_merged_week"):
        return default_since
    skip_key = exclude_week_key or week_key(moment)
    try:
        try:
            last = store.last_merged_week(repository, exclude_week_key=skip_key)
        except TypeError:
            last = store.last_merged_week(repository)
    except Exception:
        return default_since
    if not last or not isinstance(last.get("posted_at"), str):
        return default_since
    if skip_key and last.get("week_key") == skip_key:
        return default_since
    try:
        previous = parse_time(last["posted_at"])
    except Exception:
        return default_since
    elapsed = moment - previous
    if timedelta(hours=1) <= elapsed <= timedelta(days=WEEKLY_LOOKBACK_MAX_DAYS):
        return previous
    return default_since


def week_key(moment: datetime) -> str:
    year, week, _day = moment.isocalendar()
    return f"{year}-W{week:02d}"


def scheduled_week_moment(target_week: str, weekday: int, hhmm: str, timezone: str) -> datetime:
    """Return the UTC timestamp of the scheduled weekly post for ISO week ``YYYY-WNN``."""
    match = re.fullmatch(r"([0-9]{4})-W([0-9]{2})", (target_week or "").strip().upper())
    if not match:
        raise ValueError(f"Invalid ISO week key: {target_week!r}")
    iso_year = int(match.group(1))
    iso_week = int(match.group(2))
    hour, minute = (int(part) for part in hhmm.split(":", 1))
    local_day = date.fromisocalendar(iso_year, iso_week, weekday + 1)
    local_dt = datetime(local_day.year, local_day.month, local_day.day, hour, minute, tzinfo=ZoneInfo(timezone))
    return local_dt.astimezone(UTC)


def weekly_repost_window(config, store, target_week: str, moment: datetime) -> tuple[datetime, datetime]:
    """Compute the [since, until] window for a forced repost of ``target_week``.

    Matches the exact window a normal scheduled post for ``target_week`` would cover:
    - ``until``: ``min(moment, target_week's scheduled post timestamp)`` so late or
      post-rollover reposts do not absorb merges from after the scheduled cutoff.
    - ``since``: the immediately preceding ISO week's ``posted_at`` if recorded and within
      ``[1h, WEEKLY_LOOKBACK_MAX_DAYS]`` of ``until``; otherwise the immediately preceding
      week's scheduled post timestamp (never falling back to a 2-week-old row).
    """
    tz = ZoneInfo(config.merged_timezone)
    hour, minute = (int(part) for part in config.merged_time.split(":", 1))
    target_scheduled = scheduled_week_moment(
        target_week,
        config.merged_weekday,
        config.merged_time,
        config.merged_timezone,
    )
    prev_local_day = target_scheduled.astimezone(tz).date() - timedelta(days=7)
    prev_scheduled = datetime(
        prev_local_day.year,
        prev_local_day.month,
        prev_local_day.day,
        hour,
        minute,
        tzinfo=tz,
    ).astimezone(UTC)
    prev_key = week_key(prev_scheduled.astimezone(tz))
    window_until = min(moment.astimezone(UTC), target_scheduled)

    prev_info = _merged_week_info(store, config.github_repository, prev_key) if store is not None else None
    if prev_info and isinstance(prev_info.get("posted_at"), str):
        try:
            previous = parse_time(prev_info["posted_at"])
        except Exception:
            previous = None
        if previous is not None:
            elapsed = window_until - previous
            if timedelta(hours=1) <= elapsed <= timedelta(days=WEEKLY_LOOKBACK_MAX_DAYS):
                return previous, window_until
    return prev_scheduled, window_until


def weekly_is_due(now: datetime, weekday: int, hhmm: str, timezone: str, last_key: str | None) -> bool:
    local = now.astimezone(ZoneInfo(timezone))
    if local.weekday() != weekday:
        return False
    hour, minute = (int(part) for part in hhmm.split(":", 1))
    if (local.hour, local.minute) < (hour, minute):
        return False
    return week_key(local) != (last_key or "")


def _bot_login(login: str, user_type: str) -> bool:
    if (user_type or "").lower() == "bot":
        return True
    if not (login or "").strip():
        return False
    return is_bot_or_automation_login(login, user_type)


def _org_staff_login(login: str, org: str | None) -> bool:
    """BerriAI staff accounts often keep org membership private and use -berri handles."""
    if not org or org.lower() != "berriai":
        return False
    from aria.engagement.identity_graph import is_staff_login

    return is_staff_login(login)


def fetch_org_public_members(
    org: str,
    token: str | None,
    *,
    ttl_seconds: float = ORG_MEMBERS_CACHE_TTL_SECONDS,
    clock=time.monotonic,
) -> frozenset[str]:
    """Lowercased logins of public GitHub org members, cached with a TTL."""
    key = (org or "").strip().lower()
    if not key:
        return frozenset()
    now = clock()
    with _org_cache_lock:
        cached = _org_members_cache.get(key)
        if cached is not None and now < cached[1]:
            return cached[0]
    members: set[str] = set()
    page = 1
    try:
        while page <= 5:
            payload = github_get_json(
                f"{GITHUB_API}/orgs/{org}/public_members?per_page=100&page={page}",
                token,
                pace=False,
            )
            if not isinstance(payload, list) or not payload:
                break
            for item in payload:
                login = item.get("login") if isinstance(item, dict) else None
                if isinstance(login, str) and login:
                    members.add(login.lower())
            if len(payload) < 100:
                break
            page += 1
    except Exception as error:
        logging.warning("Could not fetch public members for org %s: %s", org, error)
        return frozenset()
    result = frozenset(members)
    with _org_cache_lock:
        _org_members_cache[key] = (result, now + ttl_seconds)
    return result


def good_first_issue_url(repository: str, _token: str | None = None) -> str:
    repo = (repository or "BerriAI/litellm").strip()
    return f"https://github.com/{repo}/issues"


def weekly_footer(issues_url: str) -> str:
    return f"want to be on next week's list? grab a good first issue: <{issues_url}>"


def clean_pr_title(title: str, *, number: int | None = None, max_words: int = 9) -> str:
    """Deterministic lowercase ~8-word plain-English cleanup of a PR title."""
    text = (title or "").strip()
    text = _MARKDOWN_LINK.sub(r"\1", text)
    text = _DISALLOWED_MENTIONS.sub("", text)
    text = text.replace("<", "").replace(">", "")
    text = _TRAILING_REF.sub("", text).strip()

    # Strip leading [TAG] / ticket IDs and conventional-commit prefixes.
    for _ in range(3):
        prev = text
        text = _LEADING_BRACKET_TAG.sub("", text).strip()
        text = _TICKET_PREFIX.sub("", text).strip()
        if text == prev:
            break

    prefix_kind = ""
    prefix_scope = ""
    match = _CONVENTIONAL_PREFIX.match(text)
    if match:
        prefix_kind = (match.group(1) or "").lower()
        prefix_scope = (match.group(2) or "").strip().lower()
        text = text[match.end():].strip()
        text = _TICKET_PREFIX.sub("", text).strip()

    text = _INLINE_TICKET.sub("", text)
    text = text.replace("`", "").replace('"', "").strip()
    text = re.sub(r"\s+", " ", text).strip(" -–—:;.,!?")
    lowered = text.lower()

    # If a fix(...) title has a noun phrase without a verb, keep "fix" (and scope if omitted).
    if lowered and prefix_kind in {"fix", "bug", "bugfix"}:
        first_word = re.sub(r"[^a-z]+", "", lowered.split()[0])
        if first_word and first_word not in _LEADING_VERBS:
            if prefix_scope and prefix_scope not in lowered and re.fullmatch(r"[a-z0-9._-]{2,20}", prefix_scope):
                lowered = f"fix {prefix_scope} {lowered}"
            else:
                lowered = f"fix {lowered}"

    words = lowered.split()
    if len(words) > max_words:
        words = words[:max_words]
        while len(words) > 3 and words[-1].rstrip(",;:") in _TRAILING_STOPWORDS:
            words.pop()
    result = " ".join(words).rstrip(" ,;:.!?-–—")
    if not result:
        return f"pr #{number}" if number else "update"
    return result


def _sanitize_summary(text: str, fallback: str) -> str:
    cleaned = (text or "").strip().strip("\"'")
    cleaned = _MARKDOWN_LINK.sub(r"\1", cleaned)
    cleaned = _DISALLOWED_MENTIONS.sub("", cleaned)
    cleaned = cleaned.replace("<", "").replace(">", "").replace("\n", " ")
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -–—:;.,!?").lower()
    words = cleaned.split()
    if not words or len(words) > 14:
        return fallback
    return " ".join(words).rstrip(" ,;:.!?-–—") or fallback


def _has_llm_credentials() -> bool:
    return any(os.environ.get(name, "").strip() for name in _LLM_API_KEY_ENVS)


_WEEKLY_SUMMARY_TOOL_NAME = "submit_pr_summaries"

_WEEKLY_SUMMARY_INSTRUCTIONS = (
    "Rewrite each pull request title as a casual, lowercase plain-English summary "
    "of roughly 6 to 8 words. Drop conventional-commit prefixes (like fix(...): or feat:) "
    "and ticket/issue IDs. No trailing punctuation, no links, no mentions. "
    "Call submit_pr_summaries with a JSON object mapping each PR number string to its summary."
)

_WEEKLY_SUMMARY_TOOLS: list[dict] = [
    {
        "type": "function",
        "name": _WEEKLY_SUMMARY_TOOL_NAME,
        "description": "Submit the structured mapping of PR number string to casual plain-English summary.",
        "parameters": {
            "type": "object",
            "properties": {
                "summaries": {
                    "type": "object",
                    "description": "Object mapping each PR number string to its short lowercase plain-English summary.",
                    "additionalProperties": {"type": "string"},
                },
            },
            "required": ["summaries"],
            "additionalProperties": False,
        },
    }
]


def summarize_pr_titles(
    config,
    groups: list[dict],
    *,
    summarizer=None,
    deadline: float | None = None,
    previous_response_id: str | None = None,
    previous_call_id: str | None = None,
) -> dict[int, str]:
    """Rewrite matched PR titles into short lowercase plain-English summaries (~8 words).

    Uses one batched Responses API call (``litellm.responses``) with structured tool output,
    optionally chained via ``previous_response_id`` within the same run, falling back to
    deterministic cleanup cleanly when offline, past deadline, or on any model error.
    """
    pulls_by_num: dict[int, str] = {}
    for group in groups:
        for pull in group.get("pulls", ()):
            num = pull.get("number")
            if isinstance(num, int) and num not in pulls_by_num:
                pulls_by_num[num] = pull.get("title") or f"#{num}"

    fallbacks = {num: clean_pr_title(title, number=num) for num, title in pulls_by_num.items()}
    if not pulls_by_num:
        return fallbacks

    if summarizer is None and not _has_llm_credentials():
        return fallbacks

    if deadline is not None:
        remaining = deadline - time.monotonic()
        if remaining <= 3.0:
            logging.info("PR title summarization skipped (deadline reached); using deterministic cleanup")
            return fallbacks
        llm_timeout = min(20.0, max(3.0, remaining))
    else:
        llm_timeout = 30.0

    model = (
        getattr(config, "review_classifier_model", None)
        or getattr(config, "fast_model", None)
        or FAST_MODEL
    )
    items_payload = {str(num): title for num, title in pulls_by_num.items()}
    user_json = json.dumps(items_payload)
    messages = [
        {"role": "system", "content": _WEEKLY_SUMMARY_INSTRUCTIONS},
        {"role": "user", "content": user_json},
    ]
    from contextlib import nullcontext
    from aria.core.tracing import (
        AGENT_ENGAGEMENT,
        OPENINFERENCE_SPAN_KIND_CHAIN,
        agent_span,
        build_trace_metadata,
        child_span,
        current_agent_name,
        current_session_id,
        engagement_source_url,
        make_run_session_id,
    )

    repo = getattr(config, "github_repository", "") or "repo"
    session_id = current_session_id() or make_run_session_id(f"{AGENT_ENGAGEMENT}:weekly_summary:{len(pulls_by_num)}prs")
    outer_cm = (
        agent_span(
            AGENT_ENGAGEMENT,
            session_id=session_id,
            input_value=items_payload,
            attributes={"weekly.pr_count": len(pulls_by_num), "engagement.repository": repo},
            source_type="discord",
            source_url=engagement_source_url(config),
            source_title="Weekly contributor summary",
            metadata={"task": "weekly_summary", "repository": repo, "pr_count": len(pulls_by_num)},
            tags=["task:weekly_summary", f"repo:{repo}"],
        )
        if current_agent_name() is None
        else nullcontext()
    )
    with outer_cm as outer_span:
        with child_span(
            "weekly_summary",
            kind=OPENINFERENCE_SPAN_KIND_CHAIN,
            input_value=items_payload,
            attributes={"weekly.pr_count": len(pulls_by_num)},
        ) as span:
            try:
                if summarizer is not None:
                    raw = summarizer(model, messages)
                    start = raw.find("{") if isinstance(raw, str) else -1
                    end = raw.rfind("}") if isinstance(raw, str) else -1
                    parsed = json.loads(raw[start: end + 1]) if isinstance(raw, str) and start >= 0 and end >= start else {}
                else:
                    from aria.pr_review.review_llm import run_responses_pipeline

                    metadata = build_trace_metadata(
                        AGENT_ENGAGEMENT,
                        session_id=session_id,
                    )
                    decision_dict, raw_text, resp_id, _call_id = run_responses_pipeline(
                        model,
                        instructions=_WEEKLY_SUMMARY_INSTRUCTIONS,
                        user_input=user_json,
                        tools=_WEEKLY_SUMMARY_TOOLS,
                        decision_tool_name=_WEEKLY_SUMMARY_TOOL_NAME,
                        previous_response_id=previous_response_id,
                        previous_call_id=previous_call_id,
                        timeout=llm_timeout,
                        metadata=metadata,
                        max_lookup_rounds=0,
                    )
                    if resp_id:
                        span.set_attribute("weekly.response_id", resp_id)
                    if isinstance(decision_dict, dict):
                        inner = decision_dict.get("summaries")
                        parsed = inner if isinstance(inner, dict) else decision_dict
                    else:
                        start = raw_text.find("{") if isinstance(raw_text, str) else -1
                        end = raw_text.rfind("}") if isinstance(raw_text, str) else -1
                        parsed = json.loads(raw_text[start: end + 1]) if isinstance(raw_text, str) and start >= 0 and end >= start else {}
            except Exception as error:
                logging.warning("PR title summarization fallback to deterministic cleanup: %s", error)
                fallback_out = {"fallback": True, "pr_count": len(fallbacks)}
                span.set_output(fallback_out)
                if outer_span is not None:
                    outer_span.set_output(fallback_out)
                return fallbacks

            if not isinstance(parsed, dict):
                fallback_out = {"fallback": True, "pr_count": len(fallbacks)}
                span.set_output(fallback_out)
                if outer_span is not None:
                    outer_span.set_output(fallback_out)
                return fallbacks
            summaries = dict(fallbacks)
            for num, fallback in fallbacks.items():
                candidate = parsed.get(str(num))
                if isinstance(candidate, str) and candidate.strip():
                    summaries[num] = _sanitize_summary(candidate, fallback)
            out_map = {str(k): v for k, v in summaries.items()}
            span.set_output(out_map)
            if outer_span is not None:
                outer_span.set_output(out_map)
            return summaries


def community_groups(
    items: list[dict],
    maintainers: tuple[str, ...],
    links: dict[int, str],
    *,
    org_members: frozenset[str] | set[str] = frozenset(),
    org: str | None = "BerriAI",
    require_discord: bool = False,
    default_branch: str | None = DEFAULT_BASE_BRANCH,
) -> list[dict]:
    """Group merged PRs by external community contributors only.

    Excludes bots, MAINTAINER_GITHUB_LOGINS, GitHub org public members,
    BerriAI staff handles, backport/non-default base branches, and PRs whose
    author_association is not CONTRIBUTOR or FIRST_TIME_CONTRIBUTOR (such as
    MEMBER/OWNER/COLLABORATOR). Rows marked ``is_coauthor`` skip the
    author_association check so a community co-author can be credited when the
    PR author is excluded. Co-authors who are themselves maintainers, org
    members, staff, or bots are still dropped.
    """
    skip = {login.lower() for login in maintainers} | {login.lower() for login in org_members}
    grouped: dict[str, dict] = {}
    for item in items:
        if is_excluded_base_branch(extract_base_ref(item), default_branch=default_branch):
            continue
        login = item.get("login") or ""
        if (
            not login
            or login.lower() in skip
            or _bot_login(login, item.get("type") or "")
            or _org_staff_login(login, org)
        ):
            continue
        is_coauthor = bool(item.get("is_coauthor"))
        association = (item.get("author_association") or "").strip().upper()
        if not is_coauthor and association not in COMMUNITY_AUTHOR_ASSOCIATIONS:
            continue
        user_id = item.get("user_id")
        discord_id = links.get(user_id)
        if require_discord and not (discord_id and is_discord_id(str(discord_id))):
            continue
        login_key = login.strip().casefold()
        bucket = grouped.setdefault(login_key, {
            "login": login.strip(),
            "user_id": user_id if isinstance(user_id, int) else None,
            "discord_id": str(discord_id) if discord_id and is_discord_id(str(discord_id)) else None,
            "first_time": False,
            "pulls": [],
        })
        if bucket["user_id"] is None and isinstance(user_id, int):
            bucket["user_id"] = user_id
        if bucket["discord_id"] is None and discord_id and is_discord_id(str(discord_id)):
            bucket["discord_id"] = str(discord_id)
        if not is_coauthor and (association == "FIRST_TIME_CONTRIBUTOR" or item.get("first_time")):
            bucket["first_time"] = True
        pull_number = item["number"]
        if any(pull.get("number") == pull_number for pull in bucket["pulls"]):
            continue
        raw_labels = item.get("labels") or ()
        labels = tuple(
            lbl["name"].strip()
            if isinstance(lbl, dict) and isinstance(lbl.get("name"), str)
            else str(lbl).strip()
            for lbl in raw_labels
            if (isinstance(lbl, dict) and isinstance(lbl.get("name"), str) and lbl["name"].strip())
            or (isinstance(lbl, str) and lbl.strip())
        )
        raw_files = item.get("files") or ()
        files = tuple(str(path).strip() for path in raw_files if isinstance(path, str) and path.strip())
        bucket["pulls"].append({
            "number": pull_number,
            "title": item.get("title") or f"#{pull_number}",
            "url": item.get("url") or "",
            "author_association": association,
            "is_coauthor": is_coauthor,
            "merged_at": item.get("merged_at") or item.get("closed_at") or "",
            "labels": labels,
            "files": files,
        })
    return sorted(grouped.values(), key=lambda group: (-len(group["pulls"]), group["login"].lower()))


def _utf16_len(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


def chunk_mention_user_ids(chunk: str) -> list[str]:
    """Unique Discord user IDs tagged in a chunk, for explicit allowed_mentions.users."""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in _MENTION_ID.finditer(chunk or ""):
        uid = match.group(1)
        if uid not in seen and len(ordered) < 100:
            seen.add(uid)
            ordered.append(uid)
    return ordered


def _contributor_label(group: dict) -> str:
    discord_id = group.get("discord_id")
    if discord_id and is_discord_id(str(discord_id)):
        return f"<@{discord_id}>"
    return ""


def _pull_entry(pull: dict, summaries: dict[int, str] | None = None) -> str:
    number = pull.get("number")
    summary = (
        summaries.get(number)
        if summaries and isinstance(number, int) and number in summaries
        else pull.get("summary") or clean_pr_title(pull.get("title") or "", number=number if isinstance(number, int) else None)
    )
    summary = discord_safe(redact_secrets(str(summary or "")))
    url = pull.get("url") or ""
    return f"{summary} (<{url}>)" if url else summary


def _clean_role_name(raw: object) -> str:
    text = discord_safe(redact_secrets(str(raw or "")))
    text = re.sub(r"[\x00-\x1f\x7f]+", " ", text)
    text = text.replace("<", "").replace(">", "")
    return re.sub(r"\s+", " ", text).strip()


def format_role_callout(role_names: Sequence[str]) -> str:
    """Format newly earned role names into a compact inline callout (e.g. 'new Contributor & OSS Champion')."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in role_names or ():
        name = _clean_role_name(raw)
        key = name.casefold()
        if not name or key in seen:
            continue
        seen.add(key)
        cleaned.append(name)
    if not cleaned:
        return ""
    if len(cleaned) == 1:
        joined = cleaned[0]
    elif len(cleaned) == 2:
        joined = f"{cleaned[0]} & {cleaned[1]}"
    else:
        joined = f"{', '.join(cleaned[:-1])} & {cleaned[-1]}"
    return f"new {joined}"


def _contributor_lines(
    group: dict,
    *,
    summaries: dict[int, str] | None = None,
    limit: int = WEEKLY_CHUNK_LIMIT,
    first_line_limit: int | None = None,
) -> list[str]:
    """Render one line per contributor, splitting only if a single line exceeds ``limit``."""
    label = _contributor_label(group)
    if not label:
        raise ValueError("Weekly contributor lines require a resolved Discord user ID")
    badge = " 🎉" if group.get("first_time") else ""
    role_callout = format_role_callout(group.get("new_roles") or ())
    role_tag = f" ({role_callout})" if role_callout else ""
    prefix = f"{label}{badge}{role_tag} - "
    entries = [_pull_entry(pull, summaries) for pull in group.get("pulls", ())]
    if not entries:
        return []
    head_limit = first_line_limit if first_line_limit is not None else limit
    full_line = prefix + ", ".join(entries)
    if _utf16_len(full_line) <= head_limit:
        return [full_line]

    # Only wrap across lines when a single contributor's PR list exceeds Discord's limit.
    lines: list[str] = []
    current = prefix + entries[0]
    active_limit = head_limit
    for entry in entries[1:]:
        candidate = f"{current}, {entry}"
        if _utf16_len(candidate) <= active_limit:
            current = candidate
        else:
            lines.append(current)
            current = f"{label} - {entry}"
            active_limit = limit
    lines.append(current)
    return lines


def _default_issues_url(repository: str = "BerriAI/litellm") -> str:
    return f"https://github.com/{repository}/issues"


def render_weekly(
    groups: list[dict],
    *,
    since: datetime,
    summaries: dict[int, str] | None = None,
    issues_url: str | None = None,
) -> str:
    return "\n\n".join(
        weekly_chunks(
            groups,
            since=since,
            summaries=summaries,
            issues_url=issues_url,
            limit=100_000,
        )
    )


def weekly_chunks(
    groups: list[dict],
    *,
    since: datetime,
    limit: int = WEEKLY_CHUNK_LIMIT,
    max_chunks: int | None = None,
    note: str = "",
    summaries: dict[int, str] | None = None,
    issues_url: str | None = None,
) -> list[str]:
    """Render the weekly thank-you post, crediting only Discord-matched members."""
    start = since.date().isoformat()
    credited = [
        group
        for group in groups
        if _contributor_label(group) and group.get("pulls")
    ]
    if not credited:
        empty = f"no discord-matched community pull requests merged since {start}."
        if note:
            empty = f"{empty}\n\n{note}"
        return [empty[:limit]]

    first_line_budget = max(200, limit - _utf16_len(WEEKLY_HEADER) - 2)
    rendered_lines: list[str] = []
    for idx, group in enumerate(credited):
        rendered_lines.extend(
            _contributor_lines(
                group,
                summaries=summaries,
                limit=limit,
                first_line_limit=first_line_budget if idx == 0 else limit,
            )
        )

    chunks: list[str] = []
    current = WEEKLY_HEADER
    current_mentions: set[str] = set()
    first_in_chunk = True

    for line in rendered_lines:
        line_mentions = {match.group(1) for match in _MENTION_ID.finditer(line)}
        sep = "\n\n" if (not chunks and first_in_chunk) else "\n"
        candidate = f"{current}{sep}{line}" if current else line
        if (
            _utf16_len(candidate) <= limit
            and len(current_mentions | line_mentions) <= 100
        ):
            current = candidate
            current_mentions |= line_mentions
            first_in_chunk = False
            continue
        if current:
            chunks.append(current)
        if max_chunks is not None and len(chunks) >= max_chunks:
            current = ""
            current_mentions = set()
            break
        current = line
        current_mentions = set(line_mentions)
        first_in_chunk = False

    if current:
        chunks.append(current)

    footer_parts = [weekly_footer(issues_url or _default_issues_url())]
    if note:
        footer_parts.append(note)
    footer = "\n".join(footer_parts)

    if chunks and _utf16_len(chunks[-1] + "\n\n" + footer) <= limit:
        chunks[-1] = chunks[-1] + "\n\n" + footer
    elif max_chunks is None or len(chunks) < max_chunks:
        chunks.append(footer[:limit])
    return chunks


def _is_rate_limit_error(error: Exception) -> bool:
    if isinstance(error, TransientAPIError):
        return True
    text = str(error)
    return "HTTP 403" in text or "HTTP 429" in text or "rate limit" in text.lower()


def _github_get(
    url: str,
    token: str | None,
    *,
    pace: bool = False,
    attempts: int = 2,
    timeout: float = 15.0,
    max_retry_delay: float = 5.0,
):
    if github_get_json is _real_github_get_json:
        return github_get_json(
            url,
            token,
            pace=pace,
            attempts=attempts,
            timeout=timeout,
            max_retry_delay=max_retry_delay,
        )
    return github_get_json(url, token, pace=pace)


def _iter_utc_dates(since: datetime, until: datetime) -> list[str]:
    """Inclusive list of UTC YYYY-MM-DD date strings covering [since, until]."""
    start_day = since.astimezone(UTC).date()
    end_day = until.astimezone(UTC).date()
    if end_day < start_day:
        return [start_day.isoformat()]
    days: list[str] = []
    cursor = start_day
    while cursor <= end_day:
        days.append(cursor.isoformat())
        cursor += timedelta(days=1)
    return days


def _item_outside_window(item: dict, since: datetime, until: datetime) -> bool:
    """Return True only when an item carries a parseable merged/closed timestamp outside [since, until]."""
    pr_meta = item.get("pull_request") if isinstance(item.get("pull_request"), dict) else {}
    raw_ts = pr_meta.get("merged_at") or item.get("closed_at")
    if not isinstance(raw_ts, str) or not raw_ts.strip():
        return False
    try:
        ts = parse_time(raw_ts)
    except Exception:
        return False
    return ts < since.astimezone(UTC) or ts > until.astimezone(UTC)


def _search_merged_pages(
    repository: str,
    since: datetime,
    token: str | None,
    *,
    until: datetime | None = None,
    pace: bool = False,
    max_pages: int = 10,
    deadline: float | None = None,
    base_branch: str | None = DEFAULT_BASE_BRANCH,
) -> tuple[list[dict], bool]:
    """Fetch merged PRs targeting ``base_branch`` across per-day ``merged:D..D`` windows, paged up to ``max_pages`` (cap 10)."""
    end_moment = until if until is not None else datetime.now(UTC)
    page_cap = max(1, min(int(max_pages), 10))
    clean_base = (base_branch or "").strip()
    base_clause = f" base:{clean_base}" if clean_base else ""
    found: list[dict] = []
    seen_numbers: set[int] = set()
    rate_limited = False
    stop_all = False

    for day_str in _iter_utc_dates(since, end_moment):
        if stop_all:
            break
        day_count = 0
        day_warned = False
        page = 1
        while page <= page_cap:
            if deadline is not None and found and time.monotonic() >= deadline:
                logging.warning(
                    "Weekly report search deadline reached on %s page %d; returning %d rows",
                    day_str,
                    page,
                    len(found),
                )
                stop_all = True
                break
            params = urlencode({
                "q": f"repo:{repository} is:pr is:merged{base_clause} merged:{day_str}..{day_str}",
                "sort": "updated",
                "order": "desc",
                "per_page": 100,
                "page": page,
            })
            try:
                payload = _github_get(
                    f"{GITHUB_API}/search/issues?{params}",
                    token,
                    pace=pace,
                    attempts=3 if deadline is None else 2,
                    timeout=15.0,
                    max_retry_delay=65.0 if deadline is None else 5.0,
                )
            except Exception as error:
                if _is_rate_limit_error(error):
                    retry_after = getattr(error, "retry_after", None)
                    if found:
                        logging.warning(
                            "GitHub search rate limit hit on %s page %d; returning %d rows",
                            day_str,
                            page,
                            len(found),
                        )
                        rate_limited = True
                        stop_all = True
                        break
                    raise WeeklyFetchError(str(error), rate_limited=True, retry_after=retry_after) from error
                raise WeeklyFetchError(str(error)) from error
            total_count = payload.get("total_count") if isinstance(payload, dict) else None
            if not day_warned and isinstance(total_count, int) and total_count >= 1000:
                logging.warning(
                    "GitHub merged PR search window %s..%s for %s hit %d results (>=1000 GitHub search cap)",
                    day_str,
                    day_str,
                    repository,
                    total_count,
                )
                day_warned = True
            items = payload.get("items") if isinstance(payload, dict) else None
            payload = None
            if not isinstance(items, list):
                break
            page_item_count = len(items)
            day_count += page_item_count
            for item in items:
                if not isinstance(item, dict):
                    continue
                if _item_outside_window(item, since, end_moment):
                    continue
                base_ref = extract_base_ref(item)
                if is_excluded_base_branch(base_ref, default_branch=clean_base or DEFAULT_BASE_BRANCH):
                    continue
                user = item.get("user") if isinstance(item.get("user"), dict) else {}
                number = item.get("number")
                if not isinstance(number, int) or number in seen_numbers:
                    continue
                seen_numbers.add(number)
                pr_meta = item.get("pull_request") if isinstance(item.get("pull_request"), dict) else {}
                raw_labels = item.get("labels") if isinstance(item.get("labels"), list) else []
                label_names: list[str] = []
                for lbl in raw_labels:
                    if isinstance(lbl, dict) and isinstance(lbl.get("name"), str) and lbl["name"].strip():
                        label_names.append(lbl["name"].strip())
                    elif isinstance(lbl, str) and lbl.strip():
                        label_names.append(lbl.strip())
                row = {
                    "number": number,
                    "title": item.get("title") if isinstance(item.get("title"), str) else "",
                    "url": item.get("html_url") if isinstance(item.get("html_url"), str)
                    else f"https://github.com/{repository}/pull/{number}",
                    "login": user.get("login") if isinstance(user.get("login"), str) else "",
                    "type": user.get("type") if isinstance(user.get("type"), str) else "",
                    "user_id": user.get("id") if isinstance(user.get("id"), int) else None,
                    "author_association": item.get("author_association")
                    if isinstance(item.get("author_association"), str) else "",
                    "closed_at": item.get("closed_at") if isinstance(item.get("closed_at"), str) else "",
                    "merged_at": pr_meta.get("merged_at") if isinstance(pr_meta.get("merged_at"), str) else "",
                    "labels": tuple(label_names),
                }
                if base_ref:
                    row["base_ref"] = base_ref
                found.append(row)
            items = None
            if page_item_count < 100:
                break
            if page == page_cap and not day_warned and day_count >= 1000:
                logging.warning(
                    "GitHub merged PR search window %s..%s for %s reached %d results (10-page / 1000-row cap)",
                    day_str,
                    day_str,
                    repository,
                    day_count,
                )
                day_warned = True
            page += 1
    return found, rate_limited


def fetch_merged_community(
    repository: str,
    since: datetime,
    token: str | None,
    *,
    until: datetime | None = None,
    pace: bool = False,
    max_pages: int = 10,
    base_branch: str | None = DEFAULT_BASE_BRANCH,
) -> list[dict]:
    """Merged pull requests targeting ``base_branch`` in ``[since, until]`` across per-day search windows."""
    rows, _rate_limited = _search_merged_pages(
        repository, since, token, until=until, pace=pace, max_pages=max_pages, base_branch=base_branch,
    )
    return rows


def _mark_first_time_contributors(
    matched: list[dict],
    repository: str,
    token: str | None,
    *,
    deadline: float | None = None,
    base_branch: str | None = DEFAULT_BASE_BRANCH,
) -> list[dict]:
    """Detect first-time contributors whose author_association flipped to CONTRIBUTOR after merge.

    GitHub changes ``FIRST_TIME_CONTRIBUTOR`` to ``CONTRIBUTOR`` once a PR merges, so
    for each matched contributor not already flagged we check whether all of their
    merged PRs in ``repository`` landed in this week's batch (``total_count <= len(pulls)``).
    """
    if not matched or not repository:
        return matched
    clean_base = (base_branch or "").strip()
    base_clause = f" base:{clean_base}" if clean_base else ""
    updated: list[dict] = []
    rate_limited = False
    for group in matched:
        if group.get("first_time") or rate_limited:
            updated.append(group)
            continue
        if deadline is not None and time.monotonic() >= deadline:
            logging.info("First-time contributor badge check stopped at deadline; keeping remaining groups as-is")
            rate_limited = True
            updated.append(group)
            continue
        login = group.get("login") or ""
        if not login or not re.fullmatch(r"[A-Za-z0-9-]+", login):
            updated.append(group)
            continue
        authored_count = sum(1 for pull in group.get("pulls", ()) if not pull.get("is_coauthor"))
        if authored_count <= 0:
            updated.append(group)
            continue
        first_time = False
        lifetime_total: int | None = None
        try:
            params = urlencode({
                "q": f"repo:{repository} is:pr is:merged{base_clause} author:{login}",
                "per_page": 1,
            })
            req_timeout = min(8.0, max(2.0, deadline - time.monotonic())) if deadline is not None else 10.0
            payload = _github_get(
                f"{GITHUB_API}/search/issues?{params}",
                token,
                pace=False,
                attempts=3 if deadline is None else 1,
                timeout=req_timeout,
                max_retry_delay=65.0 if deadline is None else 0.0,
            )
            total = payload.get("total_count") if isinstance(payload, dict) else None
            if isinstance(total, int) and total > 0:
                lifetime_total = total
                if total <= authored_count:
                    first_time = True
        except Exception as error:
            if _is_rate_limit_error(error):
                rate_limited = True
            logging.info("Could not check prior merged PR count for %s: %s", login, error)
        if first_time or lifetime_total is not None:
            patched = dict(group)
            if first_time:
                patched["first_time"] = True
            if lifetime_total is not None:
                patched["lifetime_merged_count"] = lifetime_total
            updated.append(patched)
        else:
            updated.append(group)
    return updated


_BACKFILLED_GRANT_MARKERS = frozenset({"rehydrated", "already_held"})


def _parse_optional_utc(raw: object) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        return parse_time(raw)
    except Exception:
        return None


def _role_display_name(config, role_key: str, grant_name: str | None = None) -> str:
    role_names = getattr(config, "role_names", None)
    if isinstance(role_names, dict):
        configured = str(role_names.get(role_key) or "").strip()
        if configured:
            return configured
    if grant_name and grant_name.strip():
        return grant_name.strip()
    return DEFAULT_ROLE_NAMES.get(role_key, role_key)


def _extract_live_role_keys(config, discord_role_ids: Sequence[str] | None) -> set[str]:
    role_ids_cfg = getattr(config, "role_ids", None)
    if discord_role_ids is None or not isinstance(role_ids_cfg, dict) or not role_ids_cfg:
        return set()
    held = {str(rid).strip() for rid in discord_role_ids if str(rid).strip()}
    live_keys: set[str] = set()
    for role_key in ROLE_KEYS:
        configured_id = str(role_ids_cfg.get(role_key) or "").strip()
        if configured_id and configured_id in held:
            live_keys.add(role_key)
    return live_keys


def _uncounted_week_prs(group: dict, cached_at: datetime | None, *, authored_only: bool = True) -> int:
    if cached_at is None:
        return 0
    count = 0
    for pull in group.get("pulls") or ():
        if authored_only and pull.get("is_coauthor"):
            continue
        merged_dt = _parse_optional_utc(pull.get("merged_at") or pull.get("closed_at"))
        if merged_dt is not None and merged_dt > cached_at:
            count += 1
    return count


def _resolve_contributor_new_roles(
    group: dict,
    config,
    store,
    *,
    window_since: datetime,
    window_until: datetime,
    target_week_key: str | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return ``(role_keys, role_names)`` newly earned this week for one Discord-matched contributor.

    Combines:
    1. Roles granted during ``[window_since, window_until]`` in ``role_grants`` (ignoring boot
       rehydration / already-held backfills and roles already announced in earlier weekly posts).
    2. Roles the contributor now qualifies for (from stored PR history, ``contributors`` metrics,
       role snapshots, and this week's merged PRs) that they do not already hold on Discord or
       in prior ``role_grants`` / earlier weekly callouts — so both the Friday post (which runs
       before Friday's daily role sync) and ``/merged-this-week`` previews stay accurate.
    """
    discord_id = str(group.get("discord_id") or "").strip()
    if not is_discord_id(discord_id):
        return (), ()

    since_utc = window_since.astimezone(UTC)
    until_utc = window_until.astimezone(UTC)
    repository = str(getattr(config, "github_repository", "") or "").strip()
    role_ids_cfg = getattr(config, "role_ids", None)
    role_ids_map = role_ids_cfg if isinstance(role_ids_cfg, dict) else {}
    roles_enabled = bool(getattr(config, "contributor_roles_enabled", False)) or bool(role_ids_map)

    previously_announced: set[str] = set()
    if store is not None and repository and hasattr(store, "weekly_announced_role_keys"):
        try:
            previously_announced = set(
                store.weekly_announced_role_keys(
                    repository,
                    discord_id,
                    exclude_week_key=target_week_key,
                )
            )
        except Exception as error:
            logging.warning("Could not read weekly_role_callouts for discord_id=%s: %s", discord_id, error)

    window_grant_keys: set[str] = set()
    window_grant_names: dict[str, str] = {}
    prior_grant_keys: set[str] = set()
    if store is not None and hasattr(store, "grants_for_discord"):
        try:
            grants = store.grants_for_discord(discord_id) or []
        except Exception as error:
            logging.warning("Could not read role_grants for discord_id=%s: %s", discord_id, error)
            grants = []
        for grant in grants:
            rkey = str(grant.get("role_key") or "").strip()
            if rkey not in ROLE_KEYS:
                continue
            announced_marker = str(grant.get("announced_at") or "").strip().lower()
            if announced_marker in _BACKFILLED_GRANT_MARKERS:
                prior_grant_keys.add(rkey)
                continue
            granted_dt = _parse_optional_utc(grant.get("granted_at"))
            if granted_dt is not None and since_utc <= granted_dt <= until_utc:
                window_grant_keys.add(rkey)
                gname = str(grant.get("role_name") or "").strip()
                if gname:
                    window_grant_names[rkey] = gname
            elif granted_dt is None or granted_dt < since_utc:
                prior_grant_keys.add(rkey)

    new_keys: set[str] = set(window_grant_keys - previously_announced)

    if roles_enabled:
        raw_member_roles = group.get("discord_role_ids")
        member_role_ids: tuple[str, ...] | None = (
            tuple(str(r) for r in raw_member_roles if str(r).strip())
            if isinstance(raw_member_roles, (list, tuple, set, frozenset))
            else None
        )
        live_role_keys = _extract_live_role_keys(config, member_role_ids)

        login = str(group.get("login") or "").strip()
        user_id = group.get("user_id")
        stored_models: list[MergedPull] = []
        if store is not None and repository:
            stored_rows: list[dict] = []
            try:
                if isinstance(user_id, int) and user_id > 0 and hasattr(store, "pulls_for_author"):
                    stored_rows = store.pulls_for_author(repository, user_id, github_login=login or None) or []
                elif login and hasattr(store, "pulls_for_author_login"):
                    stored_rows = store.pulls_for_author_login(repository, login) or []
            except Exception as error:
                logging.warning("Could not read stored pulls for %s: %s", login or discord_id, error)
                stored_rows = []
            for row in stored_rows:
                try:
                    num = int(row["number"])
                    merged_dt = parse_time(str(row["merged_at"]))
                except Exception:
                    continue
                labels = tuple(str(lbl) for lbl in (row.get("labels") or ()) if str(lbl).strip())
                files = tuple(str(path) for path in (row.get("files") or ()) if str(path).strip())
                stored_models.append(MergedPull(number=num, merged_at=merged_dt, labels=labels, files=files))

        week_models: list[MergedPull] = []
        for pull in group.get("pulls") or ():
            num = pull.get("number")
            if isinstance(num, bool) or not isinstance(num, int):
                continue
            merged_dt = _parse_optional_utc(pull.get("merged_at") or pull.get("closed_at")) or until_utc
            labels = tuple(str(lbl) for lbl in (pull.get("labels") or ()) if str(lbl).strip())
            files = tuple(str(path) for path in (pull.get("files") or ()) if str(path).strip())
            week_models.append(MergedPull(number=num, merged_at=merged_dt, labels=labels, files=files))

        all_models = stored_models + week_models
        lifetime_merged = len({m.number for m in all_models})

        group_lifetime = group.get("lifetime_merged_count")
        if isinstance(group_lifetime, int) and not isinstance(group_lifetime, bool) and group_lifetime > 0:
            lifetime_merged = max(lifetime_merged, group_lifetime)

        qualifying_keys: set[str] = set()
        if store is not None and repository and login:
            if hasattr(store, "get_author_merged_count"):
                try:
                    count_row = store.get_author_merged_count(repository, login)
                except Exception as error:
                    logging.warning("Could not read author_merged_counts for %s: %s", login, error)
                    count_row = None
                if isinstance(count_row, dict) and isinstance(count_row.get("total_count"), int):
                    fetched_dt = _parse_optional_utc(count_row.get("fetched_at"))
                    lifetime_merged = max(
                        lifetime_merged,
                        int(count_row["total_count"]) + _uncounted_week_prs(group, fetched_dt, authored_only=True),
                    )

            if hasattr(store, "get_contributor_role_snapshot"):
                try:
                    snap = store.get_contributor_role_snapshot(repository, login)
                except Exception as error:
                    logging.warning("Could not read contributor_role_snapshot for %s: %s", login, error)
                    snap = None
                if isinstance(snap, dict):
                    snap_updated = _parse_optional_utc(snap.get("updated_at"))
                    snap_total = int(snap.get("total_prs") or 0) + _uncounted_week_prs(
                        group, snap_updated, authored_only=False
                    )
                    lifetime_merged = max(lifetime_merged, snap_total)
                    for rk in snap.get("roles") or ():
                        rk_clean = str(rk or "").strip()
                        if rk_clean in ROLE_KEYS:
                            qualifying_keys.add(rk_clean)

        if store is not None and repository and hasattr(store, "get_contributor_metrics"):
            contrib = None
            try:
                if hasattr(store, "get_contributor_by_discord"):
                    contrib = store.get_contributor_by_discord(discord_id)
                if contrib is None and login and hasattr(store, "get_contributor_by_github_login"):
                    contrib = store.get_contributor_by_github_login(login)
            except Exception as error:
                logging.warning("Could not look up contributor row for %s: %s", login or discord_id, error)
                contrib = None
            ckey = str(contrib.get("contributor_key") or "").strip() if isinstance(contrib, dict) else ""
            if ckey:
                try:
                    metrics = store.get_contributor_metrics(ckey, repository)
                except Exception as error:
                    logging.warning("Could not read contributor_metrics for %s: %s", ckey, error)
                    metrics = None
                if isinstance(metrics, dict):
                    refreshed_dt = _parse_optional_utc(metrics.get("refreshed_at"))
                    metrics_total = int(metrics.get("merged_prs") or 0) + _uncounted_week_prs(
                        group, refreshed_dt, authored_only=True
                    )
                    lifetime_merged = max(lifetime_merged, metrics_total)
                    for rk in metrics.get("earned_roles") or ():
                        rk_clean = str(rk or "").strip()
                        if rk_clean in ROLE_KEYS:
                            qualifying_keys.add(rk_clean)

        for rk in earned_role_keys(all_models, lifetime_merged_count=lifetime_merged):
            qualifying_keys.add(rk)

        prior_earned: set[str] | None = None
        for rk in qualifying_keys:
            if rk in new_keys or rk in prior_grant_keys or rk in previously_announced or rk in live_role_keys:
                continue
            has_live_check = bool(str(role_ids_map.get(rk) or "").strip()) and member_role_ids is not None
            if has_live_check:
                new_keys.add(rk)
                continue
            if rk == "contributor" and group.get("first_time"):
                new_keys.add(rk)
                continue
            if stored_models:
                if prior_earned is None:
                    prior_models = [m for m in stored_models if m.merged_at < since_utc]
                    prior_earned = set(earned_role_keys(prior_models))
                if rk not in prior_earned:
                    new_keys.add(rk)

    ordered_keys = tuple(rk for rk in ROLE_KEYS if rk in new_keys)
    ordered_names = tuple(_role_display_name(config, rk, window_grant_names.get(rk)) for rk in ordered_keys)
    return ordered_keys, ordered_names


def _attach_weekly_role_callouts(
    matched: list[dict],
    config,
    store,
    *,
    window_since: datetime,
    window_until: datetime,
    target_week_key: str | None = None,
) -> tuple[list[dict], tuple[tuple[str, tuple[str, ...]], ...]]:
    """Attach newly earned ``new_roles`` / ``new_role_keys`` onto each matched contributor group."""
    if not matched:
        return matched, ()
    updated: list[dict] = []
    callouts: list[tuple[str, tuple[str, ...]]] = []
    for group in matched:
        role_keys, role_names = _resolve_contributor_new_roles(
            group,
            config,
            store,
            window_since=window_since,
            window_until=window_until,
            target_week_key=target_week_key,
        )
        if role_keys:
            discord_id = str(group.get("discord_id") or "").strip()
            if is_discord_id(discord_id):
                callouts.append((discord_id, role_keys))
            updated.append({
                **group,
                "new_role_keys": role_keys,
                "new_roles": role_names,
            })
        else:
            updated.append(group)
    return updated, tuple(callouts)


def build_weekly_report(
    config,
    store,
    now: datetime | None = None,
    *,
    since: datetime | None = None,
    until: datetime | None = None,
    target_week_key: str | None = None,
    guild=None,
    loop=None,
    pace: bool = False,
    max_chunks: int | None = None,
    limit: int = WEEKLY_CHUNK_LIMIT,
    members=None,
    llm_complete=None,
    graphql_caller=None,
    jev_transport=None,
    haiku_complete=None,
    title_summarizer=None,
    rest_fetcher=None,
    rest_searcher=None,
    deadline_seconds: float | None = WEEKLY_BUILD_DEADLINE_SECONDS,
) -> WeeklyReport:
    t_start = time.monotonic()
    deadline = (t_start + deadline_seconds) if deadline_seconds is not None else None
    moment = now or datetime.now(UTC)
    window_until = until if until is not None else moment
    window_since = since if since is not None else weekly_lookback_since(store, config.github_repository, moment)
    token = config.github_token or getattr(config, "github_actor_token", None)
    org = config.github_repository.split("/", 1)[0] if "/" in config.github_repository else ""
    org_members = fetch_org_public_members(org, token) if org else frozenset()
    t_fetch = time.monotonic()
    rows, rate_limited = _search_merged_pages(
        config.github_repository,
        window_since,
        token,
        until=window_until,
        pace=pace,
        deadline=(deadline - 45.0) if deadline is not None else None,
    )
    merged_pr_count = len(rows)
    if not rate_limited:
        coauthor_graphql_caller = (
            graphql_caller
            if graphql_caller is not None
            else (github_graphql if github_get_json is _real_github_get_json and token else None)
        )
        rows, coauthor_rate_limited = expand_rows_with_coauthors_with_status(
            rows,
            config.github_repository,
            token,
            getter=lambda url, tok, **_kw: _github_get(
                url,
                tok,
                attempts=3 if deadline is None else 2,
                max_retry_delay=65.0 if deadline is None else 5.0,
            ),
            graphql_caller=coauthor_graphql_caller,
            maintainers=config.maintainer_logins,
            org_members=org_members,
            org=org,
            deadline=(deadline - 25.0) if deadline is not None else None,
            staff_login=_org_staff_login,
            community_associations=COMMUNITY_AUTHOR_ASSOCIATIONS,
        )
        if coauthor_rate_limited:
            rate_limited = True
    coauthor_credits = max(0, len(rows) - merged_pr_count)
    raw_groups = community_groups(
        rows,
        config.maintainer_logins,
        {},
        org_members=org_members,
        org=org,
    )
    rows.clear()
    if merged_pr_count >= 100:
        gc.collect()
    logging.info(
        "Weekly report: fetched %d merged PRs (+%d co-author credits) across %d community authors in %.2fs "
        "(window=%s..%s, rate_limited=%s)",
        merged_pr_count,
        coauthor_credits,
        len(raw_groups),
        time.monotonic() - t_fetch,
        iso(window_since),
        iso(window_until),
        rate_limited,
    )
    t_match = time.monotonic()
    matched, skipped, details, diagnostics = match_community_contributors_with_diagnostics(
        raw_groups,
        config,
        store,
        guild=guild,
        loop=loop,
        now=moment,
        members=members,
        github_getter=github_get_json,
        graphql_caller=graphql_caller,
        llm_complete=llm_complete,
        jev_transport=jev_transport,
        haiku_complete=haiku_complete,
        rest_fetcher=rest_fetcher,
        rest_searcher=rest_searcher,
        deadline=deadline,
        org_members=org_members,
    )
    if matched and not rate_limited:
        matched = _mark_first_time_contributors(
            matched,
            config.github_repository,
            token,
            deadline=(deadline - 10.0) if deadline is not None else None,
        )
    resolved_week_key = (target_week_key or "").strip().upper() or None
    if resolved_week_key is None:
        tz_name = getattr(config, "merged_timezone", None)
        try:
            tz_obj = ZoneInfo(tz_name) if isinstance(tz_name, str) and tz_name.strip() else UTC
        except Exception:
            tz_obj = UTC
        resolved_week_key = week_key(window_until.astimezone(tz_obj))
    role_callouts: tuple[tuple[str, tuple[str, ...]], ...] = ()
    if matched:
        matched, role_callouts = _attach_weekly_role_callouts(
            matched,
            config,
            store,
            window_since=window_since,
            window_until=window_until,
            target_week_key=resolved_week_key,
        )
    logging.info(
        "Weekly merge summary: %d contributors matched in Discord, %d unmatched skipped "
        "(matched=%d/%d, role_callouts=%d, elapsed=%.2fs, members=%d, source=%s, llm=%s)",
        len(matched),
        skipped,
        len(matched),
        len(raw_groups),
        len(role_callouts),
        time.monotonic() - t_match,
        diagnostics.member_count,
        diagnostics.members_source,
        diagnostics.llm_source,
    )
    summaries = (
        summarize_pr_titles(
            config,
            matched,
            summarizer=title_summarizer,
            deadline=deadline,
            previous_response_id=diagnostics.last_response_id,
            previous_call_id=diagnostics.last_response_call_id,
        )
        if matched
        else {}
    )
    issues_url = good_first_issue_url(config.github_repository, token) if matched else ""
    note = ""
    if rate_limited:
        note = "(stopped early because of github search rate limits; set GITHUB_TOKEN for higher limits.)"
    chunks = weekly_chunks(
        matched,
        since=window_since,
        limit=limit,
        max_chunks=max_chunks,
        note=note,
        summaries=summaries,
        issues_url=issues_url,
    )
    logging.info(
        "Weekly report: built %d chunks (%d discord-matched of %d community contributors) in %.2fs total",
        len(chunks),
        len(matched),
        len(raw_groups),
        time.monotonic() - t_start,
    )
    return WeeklyReport(
        chunks=chunks,
        matched_count=len(matched),
        skipped_count=skipped,
        since=window_since,
        rate_limited=rate_limited,
        match_details=tuple(details),
        issues_url=issues_url,
        diagnostics=diagnostics,
        contributor_count=len(raw_groups),
        role_callouts=role_callouts,
    )


def build_weekly(config, store, now: datetime | None = None, *, guild=None, loop=None) -> str:
    report = build_weekly_report(config, store, now, guild=guild, loop=loop, pace=False)
    return "\n\n".join(report.chunks)


def build_weekly_chunks(
    config,
    store,
    now: datetime | None = None,
    *,
    guild=None,
    loop=None,
    pace: bool = False,
    max_chunks: int | None = None,
    limit: int = WEEKLY_CHUNK_LIMIT,
) -> list[str]:
    report = build_weekly_report(
        config,
        store,
        now,
        guild=guild,
        loop=loop,
        pace=pace,
        max_chunks=max_chunks,
        limit=limit,
    )
    return report.chunks


def reset_weekly_scheduler_state() -> None:
    """Clear in-memory weekly retry backoff and skip-log deduplication (for tests)."""
    with _weekly_state_lock:
        _weekly_retry_after.clear()
        _weekly_last_skip_log.clear()
        _weekly_repost_attempted.clear()


def _weekday_name(weekday: int) -> str:
    return _WEEKDAY_NAMES[weekday] if 0 <= weekday <= 6 else str(weekday)


def _merged_week_info(store, repository: str, key: str) -> dict | None:
    if store is None:
        return None
    if hasattr(store, "merged_week_info"):
        return store.merged_week_info(repository, key)
    if store.merged_week_posted(repository, key):
        return {"week_key": key, "posted_at": None, "via": "scheduler"}
    return None


def _bot_user_id_from_token(token: str | None) -> str | None:
    """Decode the bot's own Discord user ID from a standard 3-segment Discord bot token."""
    raw = (token or "").strip()
    parts = raw.split(".")
    if len(parts) != 3 or not parts[0]:
        return None
    segment = parts[0]
    padded = segment + "=" * (-len(segment) % 4)
    try:
        decoded = base64.b64decode(padded, validate=False).decode("ascii", errors="strict").strip()
    except Exception:
        return None
    return decoded if is_discord_id(decoded) else None


def _resolve_bot_user_id(config, guild=None) -> str | None:
    me = getattr(guild, "me", None) if guild is not None else None
    me_id = getattr(me, "id", None) if me is not None else None
    if me_id is not None and is_discord_id(str(me_id)):
        return str(me_id)
    app_id = getattr(config, "discord_application_id", None)
    if app_id and is_discord_id(str(app_id)):
        return str(app_id)
    return _bot_user_id_from_token(getattr(config, "discord_token", None))


def _is_weekly_summary_message(
    message: object,
    target_week_key: str,
    timezone_name: str,
    *,
    bot_user_id: str | None = None,
) -> str | None:
    """Return UTC ISO timestamp if ``message`` is our bot's weekly summary for ``target_week_key``."""
    if not isinstance(message, dict) or message.get("webhook_id"):
        return None
    author = message.get("author")
    if not isinstance(author, dict) or author.get("bot") is not True:
        return None
    if bot_user_id and str(author.get("id") or "") != bot_user_id:
        return None
    content = str(message.get("content") or "")
    first_line = ""
    for line in content.splitlines():
        cleaned = line.strip().lstrip("*#> ").strip()
        if cleaned:
            first_line = cleaned.lower()
            break
    if not first_line.startswith(_WEEKLY_HEADER_PREFIX):
        return None
    raw_ts = message.get("timestamp")
    if not isinstance(raw_ts, str) or not raw_ts.strip():
        return None
    try:
        parsed = parse_time(raw_ts)
        local = parsed.astimezone(ZoneInfo(timezone_name))
    except Exception:
        return None
    if week_key(local) != target_week_key:
        return None
    return iso(parsed)


def reconcile_weekly_from_channel(
    config,
    store,
    now: datetime | None = None,
    *,
    guild=None,
    channels_fetcher=None,
    messages_fetcher=None,
    limit: int = 50,
) -> dict | None:
    """Self-heal ``merged_weeks`` by scanning recent #announcements history for this week's bot post.

    Returns the existing or newly healed ``{"week_key", "posted_at", "via"}`` row if the
    current ISO week has already been posted publicly, else ``None``.
    """
    if store is None or not config.merged_weekly_enabled:
        return None
    moment = now or datetime.now(UTC)
    local = moment.astimezone(ZoneInfo(config.merged_timezone))
    key = week_key(local)
    repo = config.github_repository

    existing = _merged_week_info(store, repo, key)
    if existing is not None:
        return existing

    channel = resolve_weekly_channel_id(config, guild=guild, channels_fetcher=channels_fetcher)
    if not channel or not getattr(config, "discord_token", None):
        return None

    try:
        if messages_fetcher is not None:
            messages = messages_fetcher(channel, config.discord_token, limit=limit)
        elif fetch_recent_messages is _real_fetch_recent_messages:
            messages = fetch_recent_messages(
                channel,
                config.discord_token,
                limit=limit,
                timeout=10.0,
                attempts=1,
                max_retry_delay=2.0,
            )
        else:
            messages = fetch_recent_messages(channel, config.discord_token, limit=limit)
    except Exception as error:
        logging.warning(
            "Could not scan channel %s history for existing %s weekly summary: %s",
            channel,
            key,
            error,
        )
        return None

    bot_user_id = _resolve_bot_user_id(config, guild=guild)
    for message in messages or ():
        found_ts = _is_weekly_summary_message(
            message,
            key,
            config.merged_timezone,
            bot_user_id=bot_user_id,
        )
        if found_ts is None:
            continue
        store.mark_merged_week(repo, key, found_ts, via="channel_self_heal")
        msg_id = str(message.get("id") or "unknown")
        logging.info(
            "Self-healed merged_weeks for %s %s from existing bot message %s in channel %s (posted_at=%s)",
            repo,
            key,
            msg_id,
            channel,
            found_ts,
        )
        return _merged_week_info(store, repo, key) or {
            "week_key": key,
            "posted_at": found_ts,
            "via": "channel_self_heal",
        }
    return None


def log_weekly_boot_status(
    config,
    store,
    now: datetime | None = None,
    *,
    guild=None,
    channels_fetcher=None,
    messages_fetcher=None,
) -> dict | None:
    """Reconcile #announcements history on boot and log clear weekly scheduler status."""
    info = reconcile_weekly_from_channel(
        config,
        store,
        now,
        guild=guild,
        channels_fetcher=channels_fetcher,
        messages_fetcher=messages_fetcher,
    )
    if info is not None:
        logging.info(
            "Weekly merge summary %s already posted at %s via %s; skipping",
            info["week_key"],
            info.get("posted_at") or "unknown time",
            info.get("via") or "scheduler",
        )
    logging.info("Weekly contributor summary: %s", weekly_schedule_status(config, store, now))
    target_week = (getattr(config, "weekly_repost_once", None) or "").strip().upper()
    if target_week and store is not None:
        marker = weekly_repost_marker_path(config, store, target_week)
        if marker.exists():
            logging.info(
                "Weekly one-shot repost WEEKLY_REPOST_ONCE=%s already completed (marker: %s)",
                target_week,
                marker,
            )
        else:
            logging.info(
                "Weekly one-shot repost WEEKLY_REPOST_ONCE=%s is armed and pending (marker: %s)",
                target_week,
                marker,
            )
    return info


def _store_db_label(store) -> str:
    raw = getattr(store, "path", None)
    if not raw:
        return "<unknown>"
    if raw == ":memory:":
        return ":memory:"
    try:
        return str(Path(raw).resolve())
    except OSError:
        return str(raw)


def _log_weekly_skip(repository: str, scope_key: str, reason_code: str, message: str, *args) -> None:
    """Emit one INFO log per (repo, scope, reason) transition so 60s ticks stay readable."""
    cache_key = (repository.lower(), scope_key)
    with _weekly_state_lock:
        if _weekly_last_skip_log.get(cache_key) == reason_code:
            return
        _weekly_last_skip_log[cache_key] = reason_code
    logging.info(message, *args)


def _clear_weekly_skip(repository: str, scope_key: str) -> None:
    with _weekly_state_lock:
        _weekly_last_skip_log.pop((repository.lower(), scope_key), None)


def weekly_schedule_status(config, store, now: datetime | None = None) -> str:
    """Human-readable one-line status of the weekly scheduler and its SQLite state."""
    moment = now or datetime.now(UTC)
    local = moment.astimezone(ZoneInfo(config.merged_timezone))
    key = week_key(local)
    dest = (config.announcements_channel_id or "").strip() or f"#{DEFAULT_WEEKLY_CHANNEL_NAME}"
    day_label = _weekday_name(config.merged_weekday)
    info = _merged_week_info(store, config.github_repository, key) if store is not None else None
    if not config.merged_weekly_enabled:
        state = "disabled"
    elif info is not None:
        posted_at = info.get("posted_at") or "unknown time"
        via = info.get("via") or "scheduler"
        state = f"already posted at {posted_at} via {via}"
    elif weekly_is_due(moment, config.merged_weekday, config.merged_time, config.merged_timezone, None):
        state = "due now (will catch up)"
    else:
        state = f"waiting for {day_label} {config.merged_time} {config.merged_timezone}"
    return (
        f"{day_label} {config.merged_time} {config.merged_timezone}, "
        f"destination {dest}, now={local.strftime('%Y-%m-%d %H:%M %Z')}, "
        f"week={key}, status={state}, db={_store_db_label(store)}"
    )


def _weekly_repost_data_dir(config, store) -> Path:
    raw_store_path = getattr(store, "path", None) if store is not None else None
    if isinstance(raw_store_path, str) and raw_store_path.strip() and raw_store_path.strip() != ":memory:":
        return Path(raw_store_path).parent
    raw_cfg_path = getattr(config, "roles_db_path", None)
    if isinstance(raw_cfg_path, str) and raw_cfg_path.strip() and raw_cfg_path.strip() != ":memory:":
        return Path(raw_cfg_path).parent
    return Path(".data")


def weekly_repost_marker_path(config, store, target_week: str) -> Path:
    """Return the persistent marker path under the SQLite data directory for ``target_week``."""
    repo = getattr(config, "github_repository", "") or "repo"
    safe_repo = re.sub(r"[^A-Za-z0-9._-]+", "_", repo.strip().lower()).strip("_") or "repo"
    safe_week = re.sub(r"[^A-Za-z0-9-]+", "_", (target_week or "").strip().upper()).strip("_") or "week"
    return _weekly_repost_data_dir(config, store) / f"weekly_repost_once_{safe_repo}_{safe_week}.done"


def _write_repost_marker(marker_path: Path, payload: dict[str, object]) -> None:
    marker_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=marker_path.parent,
            prefix=f".{marker_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(payload, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, marker_path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def should_run_weekly_repost_once(config, store) -> bool:
    """True when ``WEEKLY_REPOST_ONCE`` is set and its persistent disk marker does not exist."""
    target_week = (getattr(config, "weekly_repost_once", None) or "").strip().upper()
    if not target_week or store is None:
        return False
    return not weekly_repost_marker_path(config, store, target_week).exists()


def _refresh_contributors_for_weekly(
    config,
    store,
    *,
    guild=None,
    loop=None,
    timeout_seconds: float = WEEKLY_CONTRIBUTOR_REFRESH_TIMEOUT_SECONDS,
) -> dict | None:
    """Best-effort bounded links + contributor-history refresh before building the weekly report."""
    from aria.engagement.github_crawl import run_contributor_mapping_refresh

    try:
        return run_contributor_mapping_refresh(
            config,
            store,
            deadline_seconds=timeout_seconds,
            persist_crawl_state=False,
            guild=guild,
            loop=loop,
            reason="weekly_pre_post",
        )
    except Exception as error:
        logging.warning(
            "Weekly pre-post contributor refresh failed (continuing with weekly report): %s",
            error,
            exc_info=True,
        )
        return None


_real_refresh_contributors_for_weekly = _refresh_contributors_for_weekly


def _post_weekly_locked(
    config,
    store,
    now: datetime | None = None,
    *,
    post=None,
    guild=None,
    loop=None,
    channels_fetcher=None,
    messages_fetcher=None,
    force: bool = False,
    via: str | None = None,
    clock=time.monotonic,
    week_key_override: str | None = None,
    defer_on_incomplete: bool = False,
    posted_state: dict[str, bool] | None = None,
    since_override: datetime | None = None,
    until_override: datetime | None = None,
    replace_merged_week: bool = False,
) -> str | None:
    moment = now or datetime.now(UTC)
    local = moment.astimezone(ZoneInfo(config.merged_timezone))
    key = week_key_override or week_key(local)
    day_scope = local.date().isoformat()
    repo = config.github_repository
    day_label = _weekday_name(config.merged_weekday)

    if not force:
        posted_info = _merged_week_info(store, repo, key)
        if posted_info is not None:
            posted_at = posted_info.get("posted_at") or "unknown time"
            posted_via = posted_info.get("via") or "scheduler"
            _log_weekly_skip(
                repo,
                key,
                "already_posted",
                "Weekly merge summary %s already posted at %s via %s; skipping",
                key,
                posted_at,
                posted_via,
            )
            return None
        if local.weekday() != config.merged_weekday:
            _log_weekly_skip(
                repo,
                day_scope,
                f"wrong_weekday:{local.weekday()}",
                "Weekly merge summary skipped for %s: today is %s (scheduled for %s %s %s)",
                key,
                _weekday_name(local.weekday()),
                day_label,
                config.merged_time,
                config.merged_timezone,
            )
            return None
        hour, minute = (int(part) for part in config.merged_time.split(":", 1))
        if (local.hour, local.minute) < (hour, minute):
            _log_weekly_skip(
                repo,
                day_scope,
                "before_time",
                "Weekly merge summary waiting for %s: local time %s is before %s %s %s",
                key,
                local.strftime("%H:%M %Z"),
                day_label,
                config.merged_time,
                config.merged_timezone,
            )
            return None
        # Double-check with weekly_is_due as single source of truth.
        if not weekly_is_due(
            moment, config.merged_weekday, config.merged_time, config.merged_timezone, None,
        ):
            return None
        # Before catching up, check #announcements channel history for an existing
        # bot post from this ISO week (self-heals SQLite across ephemeral deploys).
        should_scan_channel = (
            messages_fetcher is not None
            or post is None
            or fetch_recent_messages is not _real_fetch_recent_messages
        )
        if should_scan_channel:
            healed = reconcile_weekly_from_channel(
                config,
                store,
                moment,
                guild=guild,
                channels_fetcher=channels_fetcher,
                messages_fetcher=messages_fetcher,
            )
            if healed is not None:
                _log_weekly_skip(
                    repo,
                    key,
                    "already_posted",
                    "Weekly merge summary %s already posted at %s via %s; skipping",
                    key,
                    healed.get("posted_at") or "unknown time",
                    healed.get("via") or "channel_self_heal",
                )
                return None
        retry_key = (repo.lower(), key)
        with _weekly_state_lock:
            retry_deadline = _weekly_retry_after.get(retry_key, 0.0)
        if clock() < retry_deadline:
            remaining = int(max(1.0, retry_deadline - clock()))
            _log_weekly_skip(
                repo,
                key,
                "zero_match_backoff",
                "Weekly merge summary for %s deferred after 0-match run; retrying in ~%ds",
                key,
                remaining,
            )
            return None

    channel = resolve_weekly_channel_id(config, guild=guild, channels_fetcher=channels_fetcher)
    if not channel:
        logging.warning(
            "Weekly merge summary skipped for %s: no destination channel configured or #%s found",
            key,
            DEFAULT_WEEKLY_CHANNEL_NAME,
        )
        return None

    _clear_weekly_skip(repo, day_scope)
    _clear_weekly_skip(repo, key)
    logging.info(
        "Weekly merge summary %s for %s (local=%s, channel=%s); building report",
        "forced" if force else "due",
        key,
        local.strftime("%Y-%m-%d %H:%M %Z"),
        channel,
    )
    should_refresh_contributors = (
        store is not None
        and (
            post is None
            or _refresh_contributors_for_weekly is not _real_refresh_contributors_for_weekly
            or _links_backfill_mod.run_links_backfill is not _real_run_links_backfill
            or _links_backfill_mod.search_guild_messages is not _real_search_guild_messages
            or _contributors_mod.backfill_contributors_from_history is not _real_backfill_contributors
        )
    )
    if should_refresh_contributors:
        try:
            _refresh_contributors_for_weekly(
                config,
                store,
                guild=guild,
                loop=loop,
                timeout_seconds=WEEKLY_CONTRIBUTOR_REFRESH_TIMEOUT_SECONDS,
            )
        except Exception as error:
            logging.warning(
                "Weekly pre-post contributor refresh raised unexpectedly (continuing with weekly report): %s",
                error,
                exc_info=True,
            )
    from contextlib import nullcontext
    from aria.core.tracing import (
        AGENT_ENGAGEMENT,
        agent_span,
        current_agent_name,
        engagement_source_url,
        make_run_session_id,
    )

    eng_cm = (
        agent_span(
            AGENT_ENGAGEMENT,
            session_id=make_run_session_id(f"{AGENT_ENGAGEMENT}:weekly:{repo}:{key}"),
            input_value={"task": "weekly_summary", "repository": repo, "week_key": key, "force": force},
            attributes={"engagement.task": "weekly_summary", "engagement.repository": repo},
            source_type="discord",
            source_url=engagement_source_url(config, channel_id=channel),
            source_title="Weekly contributor summary",
            metadata={"task": "weekly_summary", "repository": repo, "week_key": key, "channel_id": str(channel or "")},
            tags=["task:weekly_summary", f"repo:{repo}"] + ([f"channel:{channel}"] if channel else []),
        )
        if current_agent_name() is None
        else nullcontext()
    )
    try:
        with eng_cm as eng_span:
            build_kwargs: dict[str, object] = {
                "guild": guild,
                "loop": loop,
                "pace": False,
                "deadline_seconds": None,
            }
            if since_override is not None:
                build_kwargs["since"] = since_override
            if until_override is not None:
                build_kwargs["until"] = until_override
            if week_key_override is not None:
                build_kwargs["target_week_key"] = week_key_override
            report = build_weekly_report(
                config,
                store,
                moment,
                **build_kwargs,
            )
            if eng_span is not None:
                eng_span.set_output({
                    "contributors": report.total_contributors,
                    "matched_count": report.matched_count,
                    "skipped": report.skipped_count,
                    "rate_limited": report.rate_limited,
                })
    except WeeklyFetchError as error:
        if error.rate_limited:
            wait_note = (
                f" (retry_after={error.retry_after:.0f}s)"
                if isinstance(error.retry_after, (int, float))
                else ""
            )
            logging.warning(
                "Weekly merge summary for %s deferred due to GitHub rate limit%s; will retry automatically: %s",
                key,
                wait_note,
                error,
            )
            return None
        logging.exception("Weekly merge summary GitHub fetch failed for %s", key)
        raise
    except Exception:
        logging.exception("Weekly merge summary report build failed for %s", key)
        raise

    if report.rate_limited and (not force or defer_on_incomplete):
        logging.warning(
            "Weekly merge summary for %s deferred due to GitHub rate limit during report build "
            "(%d contributors seen so far; week left unmarked in SQLite; will retry automatically)",
            key,
            report.total_contributors,
        )
        return None

    if report.matched_count == 0:
        diag = report.diagnostics.summary_line() if report.diagnostics is not None else ""
        if not force:
            with _weekly_state_lock:
                _weekly_retry_after[(repo.lower(), key)] = clock() + WEEKLY_ZERO_MATCH_RETRY_SECONDS
        if (
            report.total_contributors > 0
            and report.diagnostics is not None
            and report.diagnostics.member_count == 0
        ):
            logging.warning(
                "Weekly merge summary deferred for %s: Discord guild member list unavailable %s "
                "(week left unmarked in SQLite; will retry in %ds)",
                key,
                diag,
                int(WEEKLY_ZERO_MATCH_RETRY_SECONDS),
            )
        else:
            logging.warning(
                "Weekly merge summary skipped for %s: 0 discord-matched contributors "
                "(%d total community contributors) %s "
                "(week left unmarked in SQLite; will retry in %ds)",
                key,
                report.total_contributors,
                diag,
                int(WEEKLY_ZERO_MATCH_RETRY_SECONDS),
            )
        return None

    with _weekly_state_lock:
        _weekly_retry_after.pop((repo.lower(), key), None)

    sender = post or post_message
    mark_via = via or ("cli" if force else "scheduler")
    recorded = False
    try:
        for chunk in report.chunks:
            users = chunk_mention_user_ids(chunk)
            sender(channel, config.discord_token, {
                "content": chunk,
                "flags": SUPPRESS_EMBEDS_FLAG,
                "allowed_mentions": {"parse": [], "users": users},
            })
            if not recorded:
                recorded = True
                if posted_state is not None:
                    posted_state["sent"] = True
                try:
                    marked = store.mark_merged_week(
                        repo,
                        key,
                        iso(moment),
                        via=mark_via,
                        replace=replace_merged_week,
                    )
                except TypeError:
                    marked = store.mark_merged_week(repo, key, iso(moment), via=mark_via)
                if not marked:
                    logging.info("Weekly merge summary for %s was already recorded in SQLite", key)
    except Exception:
        logging.exception("Weekly merge summary failed while posting to channel %s for %s", channel, key)
        raise
    if store is not None and report.role_callouts and hasattr(store, "record_weekly_role_callouts"):
        callout_pairs = [
            (discord_id, role_key)
            for discord_id, role_keys in report.role_callouts
            for role_key in role_keys
        ]
        if callout_pairs:
            try:
                store.record_weekly_role_callouts(repo, key, callout_pairs, iso(moment))
            except Exception as error:
                logging.warning("Could not persist weekly role callouts for %s: %s", key, error)
    if store is not None and hasattr(store, "save_confirmed_match"):
        for detail in report.match_details:
            try:
                existing_match = store.get_confirmed_match(detail.github_login) if hasattr(store, "get_confirmed_match") else None
                if existing_match is None or (detail.github_user_id and not existing_match.get("github_user_id")):
                    clean_method = detail.method.removeprefix("sqlite:") or "weekly_summary"
                    store.save_confirmed_match(
                        detail.github_login,
                        detail.discord_id,
                        method=clean_method,
                        confidence=detail.confidence,
                        matched_at=iso(moment),
                        github_user_id=detail.github_user_id,
                    )
            except Exception as error:
                logging.warning("Could not persist weekly match for %s: %s", detail.github_login, error)
    logging.info(
        "Posted weekly merge summary for %s to channel %s via %s (%d contributors, %d discord-matched, %d chunks)",
        key,
        channel,
        mark_via,
        report.total_contributors,
        report.matched_count,
        len(report.chunks),
    )
    repost_target = (getattr(config, "weekly_repost_once", None) or "").strip().upper()
    if repost_target and repost_target == key and store is not None:
        marker = weekly_repost_marker_path(config, store, repost_target)
        if not marker.exists():
            try:
                _write_repost_marker(
                    marker,
                    {
                        "repository": repo,
                        "week_key": key,
                        "posted_at": iso(moment),
                        "via": mark_via,
                    },
                )
            except OSError:
                logging.exception("Could not write weekly repost marker %s after posting %s", marker, key)
    return "\n\n".join(report.chunks)


def post_weekly_if_due(
    config,
    store,
    now: datetime | None = None,
    *,
    post=None,
    guild=None,
    loop=None,
    channels_fetcher=None,
    messages_fetcher=None,
    force: bool = False,
    via: str | None = None,
    clock=time.monotonic,
) -> str | None:
    """Post this week's summary once on the configured weekday at or after the configured time.

    Safe across restarts and concurrent scheduler ticks:
    - Protected by a process-wide lock so gateway and fallback watchdogs cannot double-post.
    - Before the scheduled time (or on other weekdays): logs a clear INFO skip reason once and returns None.
    - At or after the scheduled time on the target weekday: checks both SQLite ``merged_weeks`` and
      recent #announcements channel history (self-healing SQLite if a bot post already exists), and
      catches up only when neither has a record for that ISO week.
    - Never marks ``merged_weeks`` when 0 contributors matched or when an error occurs, so transient
      blips cannot silently poison the rest of the week.
    """
    if not force and not config.merged_weekly_enabled:
        return None
    if not _weekly_post_lock.acquire(blocking=False):
        logging.info("Weekly merge summary check skipped: another weekly post run is already in progress")
        return None
    try:
        return _post_weekly_locked(
            config,
            store,
            now,
            post=post,
            guild=guild,
            loop=loop,
            channels_fetcher=channels_fetcher,
            messages_fetcher=messages_fetcher,
            force=force,
            via=via,
            clock=clock,
        )
    finally:
        _weekly_post_lock.release()


def run_weekly_repost_once(
    config,
    store,
    now: datetime | None = None,
    *,
    post=None,
    guild=None,
    loop=None,
    channels_fetcher=None,
    clock=time.monotonic,
    once_per_boot: bool = False,
) -> str | None:
    """Force-post ``WEEKLY_REPOST_ONCE`` once per persistent disk marker using its exact scheduled window.

    Holds ``_weekly_post_lock`` across the build, post, and marker write so the normal weekly
    scheduler cannot race in between. Leaves any existing ``merged_weeks`` row untouched until
    the first chunk posts to Discord (atomically upserting it then), so even a mid-build OOM
    kill (``SIGKILL``) cannot leave the week unmarked for the scheduler or lose retryability.
    """
    target_week = (getattr(config, "weekly_repost_once", None) or "").strip().upper()
    if not target_week or store is None:
        return None
    repo = config.github_repository
    marker = weekly_repost_marker_path(config, store, target_week)
    if marker.exists():
        _log_weekly_skip(
            repo,
            f"repost_once:{target_week}",
            "marker_exists",
            "Weekly one-shot repost for %s already completed (marker exists at %s); skipping",
            target_week,
            marker,
        )
        return None

    attempt_key = (repo.lower(), target_week)
    if once_per_boot:
        with _weekly_state_lock:
            if attempt_key in _weekly_repost_attempted:
                return None
            _weekly_repost_attempted.add(attempt_key)

    if not _weekly_post_lock.acquire(blocking=False):
        logging.info(
            "Weekly one-shot repost for %s skipped: another weekly post run is already in progress",
            target_week,
        )
        if once_per_boot:
            with _weekly_state_lock:
                _weekly_repost_attempted.discard(attempt_key)
        return None

    posted_state = {"sent": False}
    try:
        if marker.exists():
            _log_weekly_skip(
                repo,
                f"repost_once:{target_week}",
                "marker_exists",
                "Weekly one-shot repost for %s already completed (marker exists at %s); skipping",
                target_week,
                marker,
            )
            return None

        moment = now or datetime.now(UTC)
        repost_since, repost_until = weekly_repost_window(config, store, target_week, moment)
        logging.info(
            "Starting one-shot weekly repost for %s (WEEKLY_REPOST_ONCE=%s, window=%s..%s, marker=%s)",
            target_week,
            target_week,
            iso(repost_since),
            iso(repost_until),
            marker,
        )

        result = _post_weekly_locked(
            config,
            store,
            moment,
            post=post,
            guild=guild,
            loop=loop,
            channels_fetcher=channels_fetcher,
            force=True,
            via="repost_once",
            clock=clock,
            week_key_override=target_week,
            defer_on_incomplete=True,
            posted_state=posted_state,
            since_override=repost_since,
            until_override=repost_until,
            replace_merged_week=True,
        )
        if result is None:
            logging.warning(
                "Weekly one-shot repost for %s did not post; marker %s not written so a later restart can retry",
                target_week,
                marker,
            )
            return None

        if not marker.exists():
            _write_repost_marker(
                marker,
                {
                    "repository": repo,
                    "week_key": target_week,
                    "posted_at": iso(moment),
                    "via": "repost_once",
                },
            )
        logging.info(
            "Weekly one-shot repost for %s succeeded; marker recorded at %s",
            target_week,
            marker,
        )
        return result
    except Exception:
        logging.warning(
            "Weekly one-shot repost for %s failed; marker %s not written so a later restart can retry",
            target_week,
            marker,
        )
        raise
    finally:
        _weekly_post_lock.release()
