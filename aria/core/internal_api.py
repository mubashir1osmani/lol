"""Internal HTTP API served by the worker for the Aria dashboard and Lens evals.

Binds to ``0.0.0.0`` on ``INTERNAL_API_PORT`` (default ``10000``) when
``INTERNAL_API_TOKEN`` or ``ARIA_EVAL_TOKEN`` is configured. Runs on the
worker's shared persistent asyncio loop, using ``aiohttp.web`` when installed
(reusing discord.py/litellm dependencies) and falling back to a stdlib
``asyncio`` HTTP/1.1 server so offline tests run with zero third-party packages.

Every request requires ``Authorization: Bearer <token>``.
``INTERNAL_API_TOKEN`` authorizes all ``/internal/*`` endpoints;
``ARIA_EVAL_TOKEN`` (when set) additionally authorizes ``POST /internal/eval``.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
import hmac
import json
import logging
import re
import threading
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from http import HTTPStatus
from typing import Any
from urllib.parse import parse_qs, urlsplit

from aria.core.async_loop import get_shared_loop
from aria.core.config import Config, is_discord_id
from aria.core.insights import (
    DEFAULT_INSIGHTS_GUILD_ID,
    build_insights_snapshot,
    parse_insights_days,
    target_guild_id,
)
from aria.core.store import (
    Store,
    TODO_CARD_NOTES_MAX_CHARS,
    normalize_claim_name,
    normalize_optional_claim_name,
    normalize_todo_notes,
    normalize_todo_stage,
)
from aria.core.tracing import (
    agent_span,
    capture_trace_id,
    detached_trace_context,
    discord_source_url,
)
from aria.pr_review.reviews import discord_safe, redact_secrets

log = logging.getLogger(__name__)

DEFAULT_INTERNAL_API_HOST = "0.0.0.0"
DEFAULT_INTERNAL_API_PORT = 10000
MAX_BODY_BYTES = 8_192
MAX_EVAL_BODY_BYTES = 262_144
MAX_HEADER_BYTES = 16_384
MAX_REQUEST_LINE_BYTES = 2_048
MAX_HEADER_COUNT = 64
READ_TIMEOUT_SECONDS = 10.0

MAX_QUEUE_ITEMS = 500
MAX_CLAIM_ITEMS = 500
MAX_LOGIN_MAP_ENTRIES = 2_000
MAX_PR_NUMBER = 10_000_000
MAX_EVAL_PR_NUMBERS = 5
MAX_IDEMPOTENCY_KEY_CHARS = 256
_EVAL_PATH = "/internal/eval"

_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_LOGIN_RE = re.compile(r"^[A-Za-z0-9-]+$")
_POSITIVE_INT_RE = re.compile(r"^[1-9][0-9]*$")
_PLAIN_PR_INPUT_RE = re.compile(r"^\s*PR\s+#([1-9][0-9]*)(?:\s*[:\n]|$)")
_SECURITY_HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
}


class _InflightEval:
    __slots__ = ("event", "response", "error")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.response: dict[str, Any] | None = None
        self.error: BaseException | None = None


_EVAL_INFLIGHT_LOCK = threading.Lock()
_ACTIVE_EVAL_REQUESTS = 0
_LAST_EVAL_REQUEST_AT: datetime | None = None
_LAST_EVAL_BY_STORE: dict[str, datetime] = {}
_LAST_EVAL_STATE_KEY = "last_internal_eval_at"
DEFAULT_EVAL_QUIET_WINDOW_MINUTES = 30.0


def _store_eval_key(store: Store | None) -> str:
    if store is None:
        return ""
    return str(getattr(store, "path", "") or id(store))


def is_eval_in_progress() -> bool:
    """True while any ``POST /internal/eval`` request is actively running."""
    with _EVAL_INFLIGHT_LOCK:
        return _ACTIVE_EVAL_REQUESTS > 0


def record_eval_activity(moment: datetime | None = None, *, store: Store | None = None) -> None:
    """Record that an external ``/internal/eval`` request is active or just completed."""
    global _LAST_EVAL_REQUEST_AT
    ts = moment or datetime.now(timezone.utc)
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    ts = ts.astimezone(timezone.utc)
    store_key = _store_eval_key(store)
    with _EVAL_INFLIGHT_LOCK:
        if _LAST_EVAL_REQUEST_AT is None or ts > _LAST_EVAL_REQUEST_AT:
            _LAST_EVAL_REQUEST_AT = ts
        if store_key:
            prev = _LAST_EVAL_BY_STORE.get(store_key)
            if prev is None or ts > prev:
                _LAST_EVAL_BY_STORE[store_key] = ts
    if store is not None:
        try:
            iso_ts = ts.isoformat()
            store.set_feedback_state(_LAST_EVAL_STATE_KEY, iso_ts, iso_ts)
        except Exception:
            pass


def eval_quiet_window_remaining_seconds(
    *,
    quiet_minutes: float = DEFAULT_EVAL_QUIET_WINDOW_MINUTES,
    now: datetime | None = None,
    store: Store | None = None,
) -> float:
    """Seconds remaining in the post-eval quiet window (0.0 when safe to launch scheduled A/B)."""
    window_s = max(0.0, float(quiet_minutes) * 60.0)
    moment = now or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    moment = moment.astimezone(timezone.utc)
    store_key = _store_eval_key(store)

    with _EVAL_INFLIGHT_LOCK:
        if _ACTIVE_EVAL_REQUESTS > 0:
            return max(1.0, window_s)
        last_at = _LAST_EVAL_BY_STORE.get(store_key) if store_key else _LAST_EVAL_REQUEST_AT

    if store is not None:
        try:
            raw = store.get_feedback_state(_LAST_EVAL_STATE_KEY)
            if raw:
                persisted = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
                if persisted.tzinfo is None:
                    persisted = persisted.replace(tzinfo=timezone.utc)
                persisted = persisted.astimezone(timezone.utc)
                if last_at is None or persisted > last_at:
                    last_at = persisted
        except Exception:
            pass

    if last_at is None or window_s <= 0.0:
        return 0.0
    elapsed = (moment - last_at).total_seconds()
    if elapsed < 0.0:
        return 0.0
    return max(0.0, window_s - elapsed)


def is_eval_active_or_recent(
    *,
    quiet_minutes: float = DEFAULT_EVAL_QUIET_WINDOW_MINUTES,
    now: datetime | None = None,
    store: Store | None = None,
) -> bool:
    """True if an external ``/internal/eval`` request is active OR completed within ``quiet_minutes``."""
    return eval_quiet_window_remaining_seconds(quiet_minutes=quiet_minutes, now=now, store=store) > 0.0


def reset_eval_activity_for_tests() -> None:
    """Reset module-level eval activity tracking between isolated unit tests."""
    global _ACTIVE_EVAL_REQUESTS, _LAST_EVAL_REQUEST_AT
    with _EVAL_INFLIGHT_LOCK:
        _ACTIVE_EVAL_REQUESTS = 0
        _LAST_EVAL_REQUEST_AT = None
        _LAST_EVAL_BY_STORE.clear()
_EVAL_INFLIGHT: dict[tuple[int, str], _InflightEval] = {}


def verify_bearer_token(authorization: str | None, expected_token: str) -> bool:
    """Return True only for an exact ``Authorization: Bearer <token>`` match."""
    if not expected_token or any(ch.isspace() for ch in expected_token):
        return False
    if not isinstance(authorization, str) or not authorization.startswith("Bearer "):
        return False
    provided = authorization[7:]
    if not provided or any(ch.isspace() for ch in provided):
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected_token.encode("utf-8"))


def verify_internal_auth(
    authorization: str | None,
    *,
    path: str,
    internal_token: str | None,
    eval_token: str | None = None,
) -> bool:
    """Authorize a request against ``INTERNAL_API_TOKEN`` (all paths) or ``ARIA_EVAL_TOKEN`` (``/internal/eval``)."""
    if internal_token and verify_bearer_token(authorization, internal_token):
        return True
    if path == _EVAL_PATH and eval_token and verify_bearer_token(authorization, eval_token):
        return True
    return False


def _max_body_bytes_for_path(path: str) -> int:
    return MAX_EVAL_BODY_BYTES if path == _EVAL_PATH else MAX_BODY_BYTES


def _clean_text(raw: object, *, limit: int) -> str:
    text = discord_safe(redact_secrets(str(raw or "")))
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > limit:
        return text[: limit - 3].rstrip() + "..."
    return text


def _clean_notes(raw: object, *, limit: int = TODO_CARD_NOTES_MAX_CHARS) -> str:
    text = str(raw or "").replace("\r\n", "\n").replace("\r", "\n")
    text = discord_safe(redact_secrets(text))
    text = "".join(ch for ch in text if ch == "\n" or ord(ch) >= 32)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) > limit:
        return text[: limit - 3].rstrip() + "..."
    return text


def _valid_login(raw: object) -> str:
    text = str(raw or "").strip()
    if not text or text.endswith("[bot]") or not _LOGIN_RE.fullmatch(text):
        return ""
    return text


def _validate_repository(raw: object, *, default: str) -> str:
    repo = str(raw if raw is not None else default).strip()
    if not repo:
        repo = default
    if len(repo) > 120 or not _REPO_RE.fullmatch(repo):
        raise ValueError("Invalid repository")
    return repo


def _parse_pr_number(raw: object) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError("Pull request number must be a positive integer")
    if raw <= 0 or raw > MAX_PR_NUMBER:
        raise ValueError("Pull request number out of range")
    return raw


def _parse_pr_number_segment(segment: str) -> int:
    if not _POSITIVE_INT_RE.fullmatch(segment):
        raise ValueError("Pull request number must be a positive integer")
    number = int(segment)
    if number > MAX_PR_NUMBER:
        raise ValueError("Pull request number out of range")
    return number


def _parse_limit(raw: str | None, *, default: int, maximum: int) -> int:
    if raw is None or not raw.strip():
        return default
    text = raw.strip()
    if not _POSITIVE_INT_RE.fullmatch(text):
        raise ValueError(f"limit must be an integer between 1 and {maximum}")
    value = int(text)
    if value > maximum:
        raise ValueError(f"limit must be an integer between 1 and {maximum}")
    return value


def _parse_claimed_at(raw: object, *, now_fn: Callable[[], datetime]) -> str:
    if raw is None or str(raw).strip() == "":
        moment = now_fn()
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        return moment.astimezone(timezone.utc).isoformat()
    if not isinstance(raw, str):
        raise ValueError("claimed_at must be an ISO-8601 timestamp")
    text = raw.strip()
    if len(text) > 40:
        raise ValueError("claimed_at must be an ISO-8601 timestamp")
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as err:
        raise ValueError("claimed_at must be an ISO-8601 timestamp") from err
    if parsed.tzinfo is None:
        raise ValueError("claimed_at must include a timezone")
    return text


def _single_query_param(query: Mapping[str, list[str]], name: str) -> str | None:
    values = query.get(name)
    if not values:
        return None
    if len(values) > 1:
        raise ValueError(f"Duplicate query parameter: {name}")
    return values[0]


def _truthy_query_flag(query: Mapping[str, list[str]], name: str) -> bool:
    raw = _single_query_param(query, name)
    if raw is None:
        return False
    return raw.strip().lower() in {"1", "true", "yes"}


def _better_match(current: Mapping[str, Any] | None, candidate: Mapping[str, Any]) -> Mapping[str, Any]:
    if current is None:
        return candidate
    current_conf = float(current.get("confidence") or 0)
    candidate_conf = float(candidate.get("confidence") or 0)
    if candidate_conf > current_conf:
        return candidate
    if candidate_conf < current_conf:
        return current
    if str(candidate.get("matched_at") or "") > str(current.get("matched_at") or ""):
        return candidate
    return current


def _earliest_poster(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return min(rows, key=lambda row: (str(row.get("ts") or ""), str(row.get("message_id") or "")))


def _latest_ts(rows: list[dict[str, Any]]) -> str:
    return max(str(row.get("ts") or "") for row in rows)


def _first_channel_poster(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    for row in sorted(rows, key=lambda r: (str(r.get("ts") or ""), str(r.get("message_id") or ""))):
        if is_discord_id(str(row.get("channel_id") or "")) and is_discord_id(str(row.get("message_id") or "")):
            return row
    return None


def _clean_todo_card_payload(card: Mapping[str, Any], repository: str) -> dict[str, Any]:
    claimed_by = _clean_text(card.get("claimed_by"), limit=40)
    return {
        "repository": str(card.get("repository") or repository.lower()),
        "number": int(card["number"]),
        "stage": str(card.get("stage") or ""),
        "claimed_by": claimed_by,
        "claimed_at": str(card.get("claimed_at") or "") if claimed_by else "",
        "maintainer": _clean_text(card.get("maintainer"), limit=40),
        "notes": _clean_notes(card.get("notes"), limit=TODO_CARD_NOTES_MAX_CHARS),
        "source": str(card.get("source") or ""),
        "added_at": str(card.get("added_at") or ""),
        "updated_at": str(card.get("updated_at") or ""),
    }


def _apply_todo_card_update(
    store: Store,
    repo: str,
    number: int,
    payload: Mapping[str, Any],
    *,
    now_fn: Callable[[], datetime],
    default_source: str | None = None,
    default_stage_if_missing: str | None = None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if "stage" in payload and payload.get("stage") is not None:
        kwargs["stage"] = normalize_todo_stage(payload.get("stage"), allow_empty=True)
    elif default_stage_if_missing is not None:
        existing = store.get_pr_todo_card(repo, number)
        if not existing or not str(existing.get("stage") or ""):
            kwargs["stage"] = normalize_todo_stage(default_stage_if_missing)
    if "claimed_by" in payload:
        kwargs["claimed_by"] = normalize_optional_claim_name(payload.get("claimed_by"), field_name="Assignee")
    if "maintainer" in payload:
        kwargs["maintainer"] = normalize_optional_claim_name(payload.get("maintainer"), field_name="Maintainer")
    if "notes" in payload:
        kwargs["notes"] = _clean_notes(normalize_todo_notes(payload.get("notes")))
    if default_source is not None:
        kwargs["source"] = default_source
    elif "source" in payload and payload.get("source") is not None:
        kwargs["source"] = str(payload.get("source") or "").strip().lower()
    updated_at = _parse_claimed_at(payload.get("updated_at"), now_fn=now_fn)
    card = store.upsert_pr_todo_card(repo, number, updated_at=updated_at, **kwargs)
    return _clean_todo_card_payload(card, repo)


def build_pr_queue_snapshot(
    store: Store,
    repository: str,
    *,
    limit: int | None = MAX_QUEUE_ITEMS,
    guild_id: str | None = None,
) -> dict[str, Any]:
    """Read the PR queue data needed by the dashboard Todo Kanban board from ``store``."""
    repo = _validate_repository(repository, default=repository)
    eff_guild_id = str(guild_id or "").strip()
    if not is_discord_id(eff_guild_id):
        eff_guild_id = ""
    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in store.all_pr_link_posters(repo):
        number = int(row["pr_number"])
        grouped.setdefault(number, []).append(row)

    claims = {int(row["number"]): row for row in store.pr_claims(repo)}
    cards = {int(row["number"]): row for row in store.pr_todo_cards(repo)}
    review_threads = {int(row["number"]): row for row in store.all_review_threads(repo)}
    all_links = store.all_links()
    link_by_discord = {str(row["discord_id"]): row for row in all_links}
    link_by_login = {str(row["github_login"]).lower(): row for row in all_links}

    match_by_discord: dict[str, Mapping[str, Any]] = {}
    match_by_login: dict[str, Mapping[str, Any]] = {}
    for row in store.all_confirmed_matches():
        discord_id = str(row.get("discord_id") or "")
        if is_discord_id(discord_id):
            match_by_discord[discord_id] = _better_match(match_by_discord.get(discord_id), row)
        login = str(row.get("github_login") or "").lower()
        if login:
            match_by_login[login] = row

    ordered_entries: list[tuple[str, int, dict[str, Any] | None, str, list[dict[str, Any]]]] = []
    seen_numbers: set[int] = set()
    for number, rows in grouped.items():
        seen_numbers.add(number)
        poster = _earliest_poster(rows)
        shared_at = str(poster.get("ts") or "")
        ordered_entries.append((shared_at, number, poster, _latest_ts(rows), rows))
    for number, card in cards.items():
        if number in seen_numbers:
            continue
        if str(card.get("source") or "") != "manual" and not str(card.get("added_at") or ""):
            continue
        added_at = str(card.get("added_at") or card.get("updated_at") or "")
        ordered_entries.append((added_at, number, None, str(card.get("updated_at") or added_at), []))
    ordered_entries.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)

    truncated = False
    if limit is not None and len(ordered_entries) > limit:
        ordered_entries = ordered_entries[:limit]
        truncated = True

    items: list[dict[str, Any]] = []
    for shared_at, number, poster, latest_shared_at, poster_rows in ordered_entries:
        poster_id = str(poster.get("discord_id") or "") if poster else ""
        if not is_discord_id(poster_id):
            poster_id = ""
        merged = store.get_pull(repo, number)
        merged_login = _valid_login(merged.get("github_login")) if merged else ""
        merged_title = _clean_text(merged.get("title"), limit=180) if merged else ""

        linked_login = ""
        if poster_id:
            linked = link_by_discord.get(poster_id)
            if linked:
                linked_login = _valid_login(linked.get("github_login"))
            if not linked_login:
                matched = match_by_discord.get(poster_id)
                if matched:
                    linked_login = _valid_login(matched.get("github_login"))

        claim = claims.get(number)
        claimed_by = _clean_text(claim.get("claimed_by"), limit=40) if claim else ""
        claimed_at = str(claim.get("claimed_at") or "") if claim and claimed_by else ""

        card = cards.get(number)
        card_stage = str(card.get("stage") or "") if card else ""
        maintainer = _clean_text(card.get("maintainer"), limit=40) if card else ""
        notes = _clean_notes(card.get("notes"), limit=TODO_CARD_NOTES_MAX_CHARS) if card else ""
        card_source = "discord" if poster is not None else "manual"
        updated_at = str(card.get("updated_at") or "") if card else ""

        rt = review_threads.get(number)
        thread_id = str(rt.get("thread_id") or "") if rt and is_discord_id(str(rt.get("thread_id") or "")) else ""
        channel_poster = _first_channel_poster(poster_rows)
        discord_channel_id = ""
        discord_message_id = ""
        if channel_poster is not None:
            discord_channel_id = str(channel_poster.get("channel_id") or "")
            discord_message_id = str(channel_poster.get("message_id") or "")
        elif rt is not None and is_discord_id(str(rt.get("channel_id") or "")):
            discord_channel_id = str(rt.get("channel_id") or "")
            raw_mid = str(rt.get("message_id") or "")
            discord_message_id = raw_mid if is_discord_id(raw_mid) else ""

        discord_url = ""
        if eff_guild_id:
            if thread_id:
                discord_url = discord_source_url(eff_guild_id, thread_id)
            elif discord_channel_id:
                discord_url = discord_source_url(eff_guild_id, discord_channel_id, discord_message_id or None)

        items.append({
            "pr_number": number,
            "poster_discord_id": poster_id,
            "shared_at": shared_at,
            "latest_shared_at": latest_shared_at,
            "merged": merged is not None,
            "merged_title": merged_title,
            "merged_login": merged_login,
            "linked_login": linked_login,
            "claimed_by": claimed_by,
            "claimed_at": claimed_at,
            "stage": card_stage,
            "maintainer": maintainer,
            "notes": notes,
            "card_source": card_source,
            "updated_at": updated_at,
            "discord_channel_id": discord_channel_id,
            "discord_message_id": discord_message_id,
            "discord_thread_id": thread_id,
            "discord_url": discord_url,
        })

    login_discord_map: dict[str, str] = {}
    for login_key, row in link_by_login.items():
        if len(login_discord_map) >= MAX_LOGIN_MAP_ENTRIES:
            break
        did = str(row.get("discord_id") or "")
        if login_key and is_discord_id(did):
            login_discord_map[login_key] = did
    for login_key, row in match_by_login.items():
        if len(login_discord_map) >= MAX_LOGIN_MAP_ENTRIES:
            break
        if login_key in login_discord_map:
            continue
        did = str(row.get("discord_id") or "")
        if login_key and is_discord_id(did):
            login_discord_map[login_key] = did

    return {
        "repository": repo,
        "source": "pr_link_posters",
        "guild_id": eff_guild_id,
        "truncated": truncated,
        "items": items,
        "login_discord_map": login_discord_map,
    }


def _read_claims_payload(store: Store, repository: str, *, limit: int) -> dict[str, Any]:
    rows = store.pr_claims(repository)
    truncated = len(rows) > limit
    claims: list[dict[str, Any]] = []
    for row in rows[:limit]:
        claimed_by = _clean_text(row.get("claimed_by"), limit=40)
        if not claimed_by:
            continue
        claims.append({
            "repository": str(row.get("repository") or repository.lower()),
            "number": int(row["number"]),
            "claimed_by": claimed_by,
            "claimed_at": str(row.get("claimed_at") or ""),
        })
    return {
        "repository": repository,
        "truncated": truncated,
        "claims": claims,
    }


def _parse_json_object(body: bytes) -> dict[str, Any]:
    if not body:
        raise ValueError("Expected JSON body")
    try:
        decoded = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as err:
        raise ValueError("Invalid JSON body") from err
    if not isinstance(decoded, dict):
        raise ValueError("Expected JSON object")
    return decoded


def _parse_eval_pr_int(raw: object) -> int:
    if isinstance(raw, bool):
        raise ValueError("Pull request number must be a positive integer")
    if isinstance(raw, int):
        return _parse_pr_number(raw)
    if isinstance(raw, str) and _POSITIVE_INT_RE.fullmatch(raw.strip()):
        return _parse_pr_number(int(raw.strip()))
    raise ValueError("Pull request number must be a positive integer")


def _extract_eval_pr_numbers(obj: Mapping[str, Any]) -> list[int]:
    numbers: list[int] = []
    seen: set[int] = set()

    def _add(val: object) -> None:
        num = _parse_eval_pr_int(val)
        if num not in seen:
            seen.add(num)
            numbers.append(num)

    raw_list = obj.get("pr_numbers")
    if raw_list is not None:
        if not isinstance(raw_list, list):
            raise ValueError("pr_numbers must be a list of positive integers")
        for item in raw_list:
            _add(item)
    if obj.get("pr_number") is not None:
        _add(obj.get("pr_number"))
    if not numbers:
        for list_key in ("extracted_pr_numbers", "thread_pr_numbers"):
            candidate = obj.get(list_key)
            if isinstance(candidate, list) and candidate:
                for item in candidate:
                    _add(item)
                if numbers:
                    break
    if len(numbers) > MAX_EVAL_PR_NUMBERS:
        raise ValueError(f"At most {MAX_EVAL_PR_NUMBERS} PR numbers are supported per eval request")
    return numbers


def _clean_idempotency_value(raw: object, *, field_name: str) -> str:
    if raw is None:
        return ""
    if not isinstance(raw, str):
        raise ValueError(f"{field_name} must be a string")
    text = raw.strip()
    if len(text) > MAX_IDEMPOTENCY_KEY_CHARS:
        raise ValueError(f"{field_name} exceeds {MAX_IDEMPOTENCY_KEY_CHARS} characters")
    if any(ord(ch) < 32 for ch in text):
        raise ValueError(f"{field_name} contains control characters")
    return text


def _extract_system_and_user_from_messages(messages: list[Any]) -> tuple[str, Any]:
    system_hint = ""
    for item in messages:
        if isinstance(item, dict) and str(item.get("role") or "").lower() == "system":
            raw_content = item.get("content")
            if isinstance(raw_content, str) and raw_content.strip():
                system_hint = raw_content.strip()
                break
    for item in reversed(messages):
        if isinstance(item, dict) and str(item.get("role") or "").lower() == "user":
            return system_hint, item.get("content")
    for item in reversed(messages):
        if isinstance(item, dict) and item.get("content") is not None:
            return system_hint, item.get("content")
    raise ValueError("input is required")


def _extract_text_field(structured: Mapping[str, Any], keys: tuple[str, ...], *, limit: int = 4000) -> str:
    for key in keys:
        val = structured.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()[:limit]
    return ""


def _parse_int_list_soft(raw: object) -> list[int]:
    if not isinstance(raw, list):
        return []
    out: list[int] = []
    for item in raw:
        try:
            num = _parse_pr_number(int(item) if isinstance(item, str) and item.strip().isdigit() else item)
        except ValueError:
            continue
        if num not in out:
            out.append(num)
    return out


def _normalize_eval_kind(raw: object) -> str:
    text = str(raw or "").strip().lower()
    if text in {"planner", "plan"}:
        return "planner"
    if text in {"recheck", "recheck_step"}:
        return "recheck_step"
    if text in {"thread", "thread_followup"}:
        return "thread_followup"
    if text in {"discord", "discord_message"}:
        return "discord_message"
    if text in {"support", "qa"}:
        return "support"
    if text in {"review", "pr_review"}:
        return "pr_review"
    return ""


def _extract_embedded_json_object(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    decoder = json.JSONDecoder()
    idx = text.find("{")
    while idx >= 0:
        try:
            obj, _end = decoder.raw_decode(text, idx)
        except json.JSONDecodeError:
            idx = text.find("{", idx + 1)
            continue
        if isinstance(obj, dict):
            return obj
        idx = text.find("{", idx + 1)
    return None


def _build_planner_spec(
    structured: Mapping[str, Any] | None,
    plain_text: str,
    *,
    default_repository: str,
) -> dict[str, Any]:
    data: dict[str, Any] = dict(structured) if isinstance(structured, Mapping) else {}
    if not data and plain_text:
        parsed = _extract_embedded_json_object(plain_text)
        if isinstance(parsed, dict):
            data = parsed
    repo = _validate_repository(data.get("repository"), default=default_repository)
    message = _extract_text_field(data, ("message", "content", "text")) or plain_text[:4000]
    history = _extract_text_field(data, ("thread_history", "history"))
    thread_prs = _parse_int_list_soft(data.get("thread_pr_numbers"))
    extracted_prs = _parse_int_list_soft(data.get("extracted_pr_numbers"))
    return {
        "mode": "planner",
        "repository": repo,
        "message": message,
        "thread_pr_numbers": thread_prs,
        "extracted_pr_numbers": extracted_prs,
        "thread_history": history,
    }


def _build_recheck_spec(
    structured: Mapping[str, Any] | None,
    plain_text: str,
    *,
    default_repository: str,
) -> dict[str, Any]:
    data: dict[str, Any] = dict(structured) if isinstance(structured, Mapping) else {}
    if not data and plain_text:
        parsed = _extract_embedded_json_object(plain_text)
        if isinstance(parsed, dict):
            data = parsed
    repo = _validate_repository(data.get("repository"), default=default_repository)
    pr_numbers = _extract_eval_pr_numbers(data) if data else []
    pr_number = pr_numbers[0] if pr_numbers else 0
    base_sha = str(data.get("reviewed_sha") or data.get("base_sha") or "").strip()[:64]
    head_sha = str(data.get("new_head_sha") or data.get("head_sha") or "").strip()[:64]
    raw_issues = data.get("raised_issues")
    raised_issues = [dict(i) for i in raw_issues if isinstance(i, dict)] if isinstance(raw_issues, list) else []
    raw_diff = data.get("diff")
    diff: dict[str, Any] | str = dict(raw_diff) if isinstance(raw_diff, dict) else str(raw_diff or "")
    spec: dict[str, Any] = {
        "mode": "recheck_step",
        "repository": repo,
        "pr_number": pr_number,
        "base_sha": base_sha,
        "head_sha": head_sha,
        "raised_issues": raised_issues,
        "raised_issue_count": int(data.get("raised_issue_count") or len(raised_issues)),
        "diff": diff,
    }
    raw_bot_reviews = data.get("bot_reviews")
    if isinstance(raw_bot_reviews, list):
        spec["bot_reviews"] = [dict(r) for r in raw_bot_reviews if isinstance(r, dict)]
    return spec


def _normalize_active_lesson_ids(raw: object) -> list[str] | None:
    if raw is None or not isinstance(raw, (list, tuple)):
        return None
    out: list[str] = []
    for item in raw:
        clean = str(item or "").strip()[:80]
        if clean and clean not in out:
            out.append(clean)
    return out


def _attach_active_lesson_ids(spec: dict[str, Any], raw: object) -> dict[str, Any]:
    lesson_ids = _normalize_active_lesson_ids(raw)
    if lesson_ids is not None and "active_lesson_ids" not in spec:
        spec["active_lesson_ids"] = lesson_ids
    return spec


def parse_eval_input(
    raw_input: object,
    *,
    default_repository: str,
    _system_hint: str = "",
) -> dict[str, Any]:
    """Parse a Lens eval ``input`` field into a typed eval spec."""
    spec = _parse_eval_input_inner(
        raw_input,
        default_repository=default_repository,
        _system_hint=_system_hint,
    )
    if isinstance(raw_input, dict) and "active_lesson_ids" in raw_input:
        _attach_active_lesson_ids(spec, raw_input.get("active_lesson_ids"))
    elif isinstance(raw_input, str) and raw_input.strip().startswith("{"):
        try:
            decoded = json.loads(raw_input)
        except json.JSONDecodeError:
            decoded = None
        if isinstance(decoded, dict) and "active_lesson_ids" in decoded:
            _attach_active_lesson_ids(spec, decoded.get("active_lesson_ids"))
    return spec


def _parse_eval_input_inner(
    raw_input: object,
    *,
    default_repository: str,
    _system_hint: str = "",
) -> dict[str, Any]:
    """Internal implementation of ``parse_eval_input``."""
    if raw_input is None:
        raise ValueError("input is required")

    if isinstance(raw_input, list):
        system_hint, user_payload = _extract_system_and_user_from_messages(raw_input)
        return parse_eval_input(
            user_payload,
            default_repository=default_repository,
            _system_hint=system_hint or _system_hint,
        )

    structured: dict[str, Any] | None = None
    plain_text = ""

    if isinstance(raw_input, dict):
        structured = dict(raw_input)
    elif isinstance(raw_input, str):
        stripped = raw_input.strip()
        if not stripped:
            raise ValueError("input is required")
        if stripped.startswith(("{", "[")):
            try:
                decoded = json.loads(stripped)
            except json.JSONDecodeError:
                decoded = None
            if isinstance(decoded, dict):
                structured = decoded
            elif isinstance(decoded, list):
                return parse_eval_input(
                    decoded,
                    default_repository=default_repository,
                    _system_hint=_system_hint,
                )
        if structured is None:
            plain_text = stripped
    else:
        raise ValueError("input must be a non-empty string or JSON object")

    hint_stripped = (_system_hint or "").lstrip()
    hint_kind = ""
    if hint_stripped.startswith("You parse one Discord message"):
        hint_kind = "planner"
    elif hint_stripped.startswith("You check whether new commits"):
        hint_kind = "recheck_step"

    explicit_kind = ""
    if structured is not None:
        explicit_kind = _normalize_eval_kind(structured.get("kind") or structured.get("step"))

    resolved_kind = explicit_kind or hint_kind
    if resolved_kind == "planner":
        return _build_planner_spec(structured, plain_text, default_repository=default_repository)
    if resolved_kind == "recheck_step":
        return _build_recheck_spec(structured, plain_text, default_repository=default_repository)

    if structured is not None:
        # H1: Planner-shaped JSON (message + extracted_pr_numbers/thread_pr_numbers, no content)
        # routes directly to planner before PR-number extraction can misroute it to pr_review.
        if (
            resolved_kind == ""
            and "message" in structured
            and ("extracted_pr_numbers" in structured or "thread_pr_numbers" in structured)
            and not structured.get("content")
        ):
            return _build_planner_spec(structured, plain_text, default_repository=default_repository)

        pr_numbers = _extract_eval_pr_numbers(structured)
        if (
            resolved_kind != "pr_review"
            and pr_numbers
            and (structured.get("base_sha") or structured.get("reviewed_sha"))
            and (structured.get("head_sha") or structured.get("new_head_sha"))
            and ("raised_issues" in structured or "raised_issue_count" in structured)
        ):
            return _build_recheck_spec(structured, plain_text, default_repository=default_repository)

        content = _extract_text_field(structured, ("content", "message", "text"))
        history = _extract_text_field(structured, ("thread_history", "history"))
        raw_asks = structured.get("specific_asks")
        asks: list[str] = []
        if isinstance(raw_asks, list):
            asks = [str(a).strip()[:200] for a in raw_asks if isinstance(a, str) and a.strip()][:5]
        raw_thread = str(structured.get("thread_id") or "").strip()
        pinned_head_sha = str(structured.get("head_sha") or "").strip()[:64]

        is_recheck_review = str(structured.get("source") or "").strip().lower() == "recheck"
        if resolved_kind == "thread_followup" or (
            resolved_kind == ""
            and not is_recheck_review
            and pr_numbers
            and bool(raw_thread)
            and bool(content)
        ):
            if not pr_numbers:
                raise ValueError("thread_followup input must include pr_number or pr_numbers")
            repo = _validate_repository(structured.get("repository"), default=default_repository)
            thread_id = raw_thread if raw_thread and len(raw_thread) <= 64 else f"eval-{pr_numbers[0]}"
            spec: dict[str, Any] = {
                "mode": "thread_followup",
                "repository": repo,
                "pr_numbers": pr_numbers,
                "content": content,
                "thread_history": history,
                "thread_id": thread_id,
                "specific_asks": asks,
            }
            if pinned_head_sha:
                spec["head_sha"] = pinned_head_sha
            if isinstance(structured.get("author"), dict):
                spec["author"] = dict(structured["author"])
            if isinstance(structured.get("mentions"), list):
                spec["mentions"] = [dict(m) for m in structured["mentions"] if isinstance(m, dict)]
            if structured.get("bot_user_id"):
                spec["bot_user_id"] = str(structured["bot_user_id"]).strip()[:64]
            if structured.get("message_id"):
                spec["message_id"] = str(structured["message_id"]).strip()[:64]
            return spec

        if pr_numbers and resolved_kind in {"", "pr_review"}:
            repo = _validate_repository(structured.get("repository"), default=default_repository)
            thread_id = raw_thread if raw_thread and len(raw_thread) <= 64 else f"eval-{pr_numbers[0]}"
            spec = {
                "mode": "pr_review",
                "repository": repo,
                "pr_numbers": pr_numbers,
                "content": content,
                "thread_history": history,
                "thread_id": thread_id,
                "specific_asks": asks,
            }
            if pinned_head_sha:
                spec["head_sha"] = pinned_head_sha
            return spec

        raw_channel = str(structured.get("channel_id") or "").strip()[:64]
        raw_message_id = str(structured.get("message_id") or "").strip()[:64]
        has_question_key = isinstance(structured.get("question"), str) and bool(structured["question"].strip())
        if resolved_kind == "discord_message" or (
            resolved_kind == ""
            and raw_channel
            and not pr_numbers
            and (bool(raw_message_id) or (bool(content) and not has_question_key))
        ):
            msg_text = content or _extract_text_field(structured, ("question",))
            if not msg_text:
                raise ValueError("discord_message input requires non-empty content")
            spec = {
                "mode": "discord_message",
                "repository": _validate_repository(structured.get("repository"), default=default_repository),
                "channel_id": raw_channel or "eval-channel",
                "message_id": raw_message_id or "eval-discord-msg",
                "content": msg_text,
                "thread_id": raw_thread[:64] if raw_thread else "",
            }
            if isinstance(structured.get("author"), dict):
                spec["author"] = dict(structured["author"])
            if isinstance(structured.get("mentions"), list):
                spec["mentions"] = [dict(m) for m in structured["mentions"] if isinstance(m, dict)]
            if structured.get("bot_user_id"):
                spec["bot_user_id"] = str(structured["bot_user_id"]).strip()[:64]
            if structured.get("guild_id"):
                spec["guild_id"] = str(structured["guild_id"]).strip()[:64]
            return spec

        question = _extract_text_field(structured, ("question", "content", "message", "text"))
        if not question:
            raise ValueError("input must include pr_number, pr_numbers, or a non-empty question/content")
        channel_id = raw_channel or "eval-support"
        tier = str(structured.get("tier") or "").strip()[:32]
        return {
            "mode": "support",
            "question": question,
            "channel_id": channel_id,
            "tier": tier,
        }

    # H2: Check for an embedded JSON object inside prose-wrapped plain text (e.g. recheck or planner prompts).
    embedded = _extract_embedded_json_object(plain_text)
    if isinstance(embedded, dict):
        emb_kind = _normalize_eval_kind(embedded.get("kind") or embedded.get("step"))
        if emb_kind == "recheck_step" or (
            "raised_issues" in embedded
            and any(k in embedded for k in ("new_head_sha", "head_sha", "reviewed_sha", "base_sha"))
        ):
            return _build_recheck_spec(embedded, plain_text, default_repository=default_repository)
        if emb_kind == "planner" or (
            "message" in embedded
            and ("extracted_pr_numbers" in embedded or "thread_pr_numbers" in embedded)
            and not embedded.get("content")
        ):
            return _build_planner_spec(embedded, plain_text, default_repository=default_repository)
        if emb_kind:
            return parse_eval_input(embedded, default_repository=default_repository, _system_hint=_system_hint)

    plain_pr = _PLAIN_PR_INPUT_RE.match(plain_text)
    if plain_pr:
        pr_num = _parse_pr_number(int(plain_pr.group(1)))
        repo = _validate_repository(None, default=default_repository)
        return {
            "mode": "pr_review",
            "repository": repo,
            "pr_numbers": [pr_num],
            "content": plain_text[:4000],
            "thread_history": "",
            "thread_id": f"eval-{pr_num}",
            "specific_asks": [],
        }

    return {
        "mode": "support",
        "question": plain_text[:4000],
        "channel_id": "eval-support",
        "tier": "",
    }


def _eval_fallback_config(default_repository: str) -> Config:
    return Config(
        discord_token="eval-disabled-discord-token",
        contributions_channel_id="111111111111111111",
        announcements_channel_id="222222222222222222",
        github_repository=default_repository,
        review_dry_run=True,
        e2e_sandbox_enabled=False,
        review_maintainer_role_id=None,
        github_actor_token=None,
    )


def _combined_eval_verdict(outcomes: list[Any]) -> str:
    from aria.pr_review.reviews import (
        VERDICT_BELOW_STANDARDS,
        VERDICT_LOOKS_GOOD,
        VERDICT_NEEDS_WORK,
    )

    reviewed = [o for o in outcomes if getattr(o, "status", "") == "reviewed"]
    if not reviewed:
        return "error"
    verdicts = [str(getattr(o, "verdict", "") or "").strip().lower() for o in reviewed]
    if any(v == VERDICT_BELOW_STANDARDS for v in verdicts):
        return VERDICT_BELOW_STANDARDS
    if any(v == VERDICT_NEEDS_WORK for v in verdicts):
        return VERDICT_NEEDS_WORK
    if all(v == VERDICT_LOOKS_GOOD for v in verdicts) and len(reviewed) == len(outcomes):
        return VERDICT_LOOKS_GOOD
    return next((v for v in verdicts if v), VERDICT_NEEDS_WORK)


def _combined_eval_code_verdict(outcomes: list[Any]) -> str:
    from aria.pr_review.reviews import (
        VERDICT_BELOW_STANDARDS,
        VERDICT_LOOKS_GOOD,
        VERDICT_NEEDS_WORK,
    )

    reviewed = [o for o in outcomes if getattr(o, "status", "") == "reviewed"]
    if not reviewed:
        return "error"
    verdicts: list[str] = []
    for o in reviewed:
        reply = getattr(o, "reply", None)
        cv = ""
        if isinstance(reply, dict):
            cv = str(reply.get("code_verdict") or "").strip().lower()
        verdicts.append(cv or str(getattr(o, "verdict", "") or "").strip().lower())
    if any(v == VERDICT_BELOW_STANDARDS for v in verdicts):
        return VERDICT_BELOW_STANDARDS
    if any(v == VERDICT_NEEDS_WORK for v in verdicts):
        return VERDICT_NEEDS_WORK
    if all(v == VERDICT_LOOKS_GOOD for v in verdicts) and len(reviewed) == len(outcomes):
        return VERDICT_LOOKS_GOOD
    return next((v for v in verdicts if v), VERDICT_NEEDS_WORK)


def _combined_eval_status_notes(outcomes: list[Any]) -> list[str]:
    notes: list[str] = []
    seen: set[str] = set()
    for o in outcomes:
        reply = getattr(o, "reply", None)
        if not isinstance(reply, dict):
            continue
        for raw in reply.get("status_notes") or ():
            clean = str(raw or "").strip()
            if clean and clean.lower() not in seen:
                seen.add(clean.lower())
                notes.append(clean)
    return notes


def _normalize_eval_findings(outcomes: list[Any]) -> list[dict[str, Any]]:
    """Extract uniform {path, line, severity, text} findings across reviewed outcomes for H3."""
    normalized: list[dict[str, Any]] = []
    for outcome in outcomes:
        raw_findings = list(getattr(outcome, "findings", ()) or ())
        reply = getattr(outcome, "reply", None)
        reply_findings = list(reply.get("findings") or ()) if isinstance(reply, dict) else []
        source = raw_findings or reply_findings
        for idx, item in enumerate(source):
            if not isinstance(item, dict):
                continue
            reply_match = reply_findings[idx] if idx < len(reply_findings) and isinstance(reply_findings[idx], dict) else {}
            text = str(item.get("text") or reply_match.get("text") or item.get("reason") or "").strip()
            path = str(item.get("path") or reply_match.get("path") or "").strip()
            line_raw = item.get("line") if item.get("line") is not None else reply_match.get("line")
            line = int(line_raw) if isinstance(line_raw, int) and line_raw > 0 else None
            severity = str(item.get("severity") or reply_match.get("severity") or "").strip()
            kind = str(item.get("kind") or reply_match.get("kind") or "").strip()
            failure_mode = str(item.get("failure_mode") or reply_match.get("failure_mode") or "").strip()
            entry: dict[str, Any] = {
                "path": path,
                "line": line,
                "severity": severity,
                "text": text,
            }
            if kind:
                entry["kind"] = kind
            if failure_mode:
                entry["failure_mode"] = failure_mode
            normalized.append(entry)
    return normalized


def _build_eval_store(
    live_store: Store | None,
    *,
    active_lesson_ids: list[str] | tuple[str, ...] | None = None,
) -> Store:
    """Create an ephemeral in-memory store seeded with active lessons (+ requested A/B candidates)."""
    eval_store = Store(":memory:")
    if live_store is None:
        return eval_store

    copied_ids: set[str] = set()
    try:
        active_rows = live_store.list_lessons(status="active", limit=200)
    except Exception:
        active_rows = []
    for row in active_rows:
        if not isinstance(row, dict):
            continue
        lid = str(row.get("id") or "").strip()
        if not lid or lid in copied_ids:
            continue
        try:
            eval_store.create_lesson(
                lesson_id=lid,
                scope=str(row.get("scope") or "review"),
                rule=str(row.get("rule") or ""),
                evidence=list(row.get("evidence") or ()),
                source_pr=str(row.get("source_pr") or ""),
                path_glob=str(row.get("path_glob") or ""),
                status="active",
                created_at=str(row.get("promoted_at") or row.get("created_at") or ""),
                version=int(row.get("version") or 1),
            )
            copied_ids.add(lid)
        except Exception:
            continue

    for raw_id in active_lesson_ids or ():
        lid = str(raw_id or "").strip()
        if not lid or lid in copied_ids:
            continue
        try:
            row = live_store.get_lesson(lid)
        except Exception:
            row = None
        if not isinstance(row, dict) or str(row.get("status") or "") != "candidate":
            continue
        try:
            eval_store.create_lesson(
                lesson_id=lid,
                scope=str(row.get("scope") or "review"),
                rule=str(row.get("rule") or ""),
                evidence=list(row.get("evidence") or ()),
                source_pr=str(row.get("source_pr") or ""),
                path_glob=str(row.get("path_glob") or ""),
                status="active",
                created_at=str(row.get("created_at") or ""),
                version=int(row.get("version") or 1),
            )
            copied_ids.add(lid)
        except Exception:
            continue

    return eval_store


class _EvalSupportStoreOverlay:
    """Read-only proxy giving support evals access to live KB rows plus A/B overlay lessons."""

    def __init__(self, live_store: Store, lessons_store: Store) -> None:
        self._live = live_store
        self._lessons = lessons_store

    def list_lessons(self, *args: Any, **kwargs: Any) -> list[dict]:
        return self._lessons.list_lessons(*args, **kwargs)

    def get_lesson(self, *args: Any, **kwargs: Any) -> dict | None:
        return self._lessons.get_lesson(*args, **kwargs)

    def count_live_lessons(self) -> int:
        return self._lessons.count_live_lessons()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._live, name)


def _run_eval_pr_review(
    *,
    repository: str,
    pr_numbers: list[int],
    content: str,
    history: str,
    thread_id: str,
    specific_asks: tuple[str, ...],
    base_cfg: Config,
    head_sha: str | None = None,
    route_plan: dict[str, Any] | None = None,
    live_store: Store | None = None,
    active_lesson_ids: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    from aria.pr_review.citations import render_verdict_reply
    from aria.pr_review.review_agent import run_review_session
    from aria.pr_review.review_planner import (
        PRReviewOutcome,
        ReviewPlan,
        compose_consolidated_review,
    )

    if not pr_numbers:
        raise ValueError("pr_numbers must not be empty")

    eval_cfg = replace(
        base_cfg,
        github_repository=repository,
        review_dry_run=True,
        e2e_sandbox_enabled=False,
        review_maintainer_role_id=None,
        github_actor_token=None,
        eval_ignore_live_gate=True,
    )

    outcomes: list[PRReviewOutcome] = []
    total_cost_usd = 0.0
    checked_files: list[str] = []
    risk_plans: list[dict[str, Any]] = []
    any_incomplete = False
    eval_store = _build_eval_store(live_store, active_lesson_ids=active_lesson_ids)
    try:
        for number in pr_numbers:
            try:
                session_kwargs: dict[str, Any] = {
                    "mode": "review",
                    "history": history,
                    "post_to_discord": False,
                    "specific_asks": specific_asks,
                    "total_prs_in_plan": len(pr_numbers),
                }
                if head_sha:
                    session_kwargs["head_sha"] = head_sha
                result = run_review_session(
                    eval_cfg,
                    eval_store,
                    number,
                    thread_id,
                    **session_kwargs,
                )
            except Exception as err:
                log.warning("Eval PR review failed for %s#%s: %s", repository, number, err)
                outcomes.append(
                    PRReviewOutcome(
                        number=number,
                        status="error",
                        error_detail=str(err) or "reviewer hit an error",
                        thread_id=thread_id,
                    )
                )
                continue

            total_cost_usd += float(getattr(result, "cost_usd", 0.0) or 0.0)
            reply_obj = getattr(result, "reply", None)
            for path in list(getattr(result, "checked", ()) or ()) + (
                list(reply_obj.get("checked") or ()) if isinstance(reply_obj, dict) else []
            ):
                clean_p = str(path or "").strip()
                if clean_p and clean_p not in checked_files:
                    checked_files.append(clean_p)
            result_plan = getattr(result, "plan", None)
            if isinstance(result_plan, dict) and result_plan:
                risk_plans.append(result_plan)
            if (
                bool(getattr(result, "incomplete", False))
                or str(getattr(result, "verdict", "") or "").strip().lower() == "incomplete"
                or (isinstance(reply_obj, dict) and bool(reply_obj.get("review_incomplete")))
            ):
                any_incomplete = True

            verdict_posted = bool(getattr(result, "verdict_posted", False))
            exhausted = getattr(result, "exhausted", None)
            if not verdict_posted and exhausted:
                outcomes.append(
                    PRReviewOutcome(
                        number=number,
                        status="error",
                        title=str(getattr(result, "pr_title", "") or ""),
                        error_detail=str(getattr(result, "text", "") or f"review exhausted ({exhausted})"),
                        head_sha=str(getattr(result, "head_sha", "") or ""),
                        model_used=str(getattr(result, "model_used", "") or ""),
                        fallback_used=bool(getattr(result, "fallback_used", False)),
                        escalated=bool(getattr(result, "escalated", False)),
                        thread_id=thread_id,
                    )
                )
            else:
                outcomes.append(
                    PRReviewOutcome(
                        number=number,
                        status="reviewed",
                        title=str(getattr(result, "pr_title", "") or ""),
                        verdict=str(getattr(result, "verdict", "") or ""),
                        ready=bool(getattr(result, "ready", False)),
                        bullets=tuple(getattr(result, "bullets", ()) or ()),
                        findings=list(getattr(result, "findings", ()) or ()),
                        head_sha=str(getattr(result, "head_sha", "") or ""),
                        author_id=getattr(result, "author_id", None),
                        model_used=str(getattr(result, "model_used", "") or ""),
                        fallback_used=bool(getattr(result, "fallback_used", False)),
                        escalated=bool(getattr(result, "escalated", False)),
                        thread_id=thread_id,
                        snapshot=getattr(result, "snapshot", None),
                        files=list(getattr(result, "files", ()) or ()),
                        reply=reply_obj if isinstance(reply_obj, dict) else None,
                    )
                )

        plan = ReviewPlan(
            intent="review",
            pr_numbers=tuple(pr_numbers),
            specific_asks=specific_asks,
            should_act=True,
            reason="eval",
            model_id="eval",
            source="eval",
            raw_text=content,
        )
        composed = compose_consolidated_review(eval_cfg, plan, outcomes, store=eval_store)
    finally:
        eval_store.close()

    reply_text = (composed.text or "").strip()
    if not reply_text and len(outcomes) == 1 and outcomes[0].reply:
        reply_text = render_verdict_reply(outcomes[0].reply).strip()
    reply_text = discord_safe(redact_secrets(reply_text)).strip()

    combined_verdict = _combined_eval_verdict(outcomes)
    if any_incomplete and (
        combined_verdict == "looks good"
        or all(
            str(getattr(o, "verdict", "") or "").strip().lower() == "incomplete"
            for o in outcomes
            if o.status == "reviewed"
        )
    ):
        verdict = "incomplete"
    else:
        verdict = combined_verdict
    combined_code_verdict = _combined_eval_code_verdict(outcomes)
    code_verdict = (
        "incomplete"
        if (verdict == "incomplete" or (any_incomplete and combined_code_verdict == "looks good"))
        else combined_code_verdict
    )
    status_notes = _combined_eval_status_notes(outcomes)
    all_ready = bool(outcomes) and not any_incomplete and all(o.status == "reviewed" and o.ready for o in outcomes)
    if not reply_text:
        reply_text = f"{verdict}." if verdict else "review did not produce a reply."

    findings_out = _normalize_eval_findings(outcomes)
    plan_payload: dict[str, Any] = dict(route_plan) if isinstance(route_plan, dict) else plan.to_dict()
    if risk_plans:
        plan_payload["risk_map"] = risk_plans[0] if len(risk_plans) == 1 else risk_plans
    cost_rounded = round(total_cost_usd, 6)

    output_obj: dict[str, Any] = {
        "verdict": verdict,
        "code_verdict": code_verdict,
        "status_notes": status_notes,
        "reply": reply_text,
        "ready": all_ready,
        "repository": repository,
        "pr_numbers": pr_numbers,
        "cost_usd": cost_rounded,
        "findings": findings_out,
        "checked": checked_files,
        "plan": plan_payload,
        "incomplete": any_incomplete,
    }
    if len(outcomes) > 1:
        output_obj["outcomes"] = [
            {
                "pr_number": o.number,
                "status": o.status,
                "verdict": o.verdict,
                "ready": bool(o.ready),
            }
            for o in outcomes
        ]
    output_str = json.dumps(output_obj, ensure_ascii=False)
    return {
        "output": output_str,
        "mode": "pr_review",
        "verdict": verdict,
        "code_verdict": code_verdict,
        "status_notes": status_notes,
        "reply": reply_text,
        "ready": all_ready,
        "repository": repository,
        "pr_numbers": pr_numbers,
        "cost_usd": cost_rounded,
        "findings": findings_out,
        "checked": checked_files,
        "plan": plan_payload,
        "incomplete": any_incomplete,
    }


def _run_eval_support(
    *,
    question: str,
    channel_id: str,
    tier: str,
    base_cfg: Config,
    store: Store,
    active_lesson_ids: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    from aria.support.support_agent import answer_support_question

    if not question:
        raise ValueError("input is required")
    eval_cfg = replace(base_cfg, review_dry_run=True)
    route_info: dict[str, Any] = {
        "target": "aria-support",
        "intent": "support_question",
        "reason": "support_question",
        "source": "eval",
    }
    if tier:
        route_info["tier"] = tier

    lessons_overlay = (
        _build_eval_store(store, active_lesson_ids=active_lesson_ids)
        if active_lesson_ids is not None
        else None
    )
    effective_store: Any = (
        _EvalSupportStoreOverlay(store, lessons_overlay)
        if lessons_overlay is not None
        else store
    )
    try:
        outcome = answer_support_question(
            eval_cfg,
            channel_id,
            question,
            store=effective_store,
            poster=lambda _ch, _text: "",
            bypass_cooldown=True,
            message_id=None,
            route_info=route_info,
        )
    finally:
        if lessons_overlay is not None:
            lessons_overlay.close()
    reply_text = discord_safe(redact_secrets(outcome.reply or "")).strip()
    if reply_text:
        output_str = reply_text
    else:
        output_str = json.dumps(
            {
                "action": outcome.action,
                "reason": outcome.reason or "silent",
                "reply": "",
            },
            ensure_ascii=False,
        )
    return {
        "output": output_str,
        "mode": "support",
        "action": outcome.action,
        "reason": outcome.reason,
        "reply": reply_text,
        "citations": list(outcome.citations),
    }


def _build_eval_discord_message(
    parsed_input: Mapping[str, Any],
    *,
    channel_id: str,
    default_message_id: str,
    default_guild_id: str = "1",
) -> dict[str, Any]:
    raw_author = parsed_input.get("author")
    author = dict(raw_author) if isinstance(raw_author, dict) else {"id": "eval-user", "bot": False}
    author.setdefault("id", "eval-user")
    author.setdefault("bot", False)
    message: dict[str, Any] = {
        "id": str(parsed_input.get("message_id") or default_message_id),
        "channel_id": channel_id,
        "content": str(parsed_input.get("content") or ""),
        "author": author,
        "guild_id": str(parsed_input.get("guild_id") or default_guild_id or "1"),
    }
    if isinstance(parsed_input.get("mentions"), list):
        message["mentions"] = list(parsed_input["mentions"])
    if parsed_input.get("bot_user_id"):
        message["bot_user_id"] = str(parsed_input["bot_user_id"])
    return message


def run_eval_request(
    parsed_input: Mapping[str, Any],
    *,
    config: Config | None,
    store: Store,
    default_repository: str,
    jev_transport: Any = None,
    plan_complete_fn: Any = None,
    recheck_complete_fn: Any = None,
) -> dict[str, Any]:
    """Execute one side-effect-free eval request through Aria's real pipeline."""
    mode = str(parsed_input.get("mode") or "")
    base_cfg = config if config is not None else _eval_fallback_config(default_repository)
    active_lesson_ids = _normalize_active_lesson_ids(parsed_input.get("active_lesson_ids"))

    if mode == "pr_review":
        pr_numbers = [int(n) for n in (parsed_input.get("pr_numbers") or ())]
        return _run_eval_pr_review(
            repository=str(parsed_input.get("repository") or default_repository),
            pr_numbers=pr_numbers,
            content=str(parsed_input.get("content") or ""),
            history=str(parsed_input.get("thread_history") or ""),
            thread_id=str(parsed_input.get("thread_id") or (f"eval-{pr_numbers[0]}" if pr_numbers else "eval-0")),
            specific_asks=tuple(str(a) for a in (parsed_input.get("specific_asks") or ()) if str(a).strip()),
            base_cfg=base_cfg,
            head_sha=str(parsed_input.get("head_sha") or "").strip() or None,
            live_store=store,
            active_lesson_ids=active_lesson_ids,
        )

    if mode == "planner":
        from aria.pr_review.review_planner import plan_review_request

        repository = str(parsed_input.get("repository") or default_repository)
        message_text = str(parsed_input.get("message") or "")
        thread_pr_numbers = [int(n) for n in (parsed_input.get("thread_pr_numbers") or ())]
        thread_history = str(parsed_input.get("thread_history") or "")
        eval_cfg = replace(base_cfg, github_repository=repository, review_dry_run=True)
        eval_store = _build_eval_store(store, active_lesson_ids=active_lesson_ids)
        try:
            with agent_span(
                "eval_planner",
                input_value={"repository": repository, "message": message_text[:800]},
                attributes={"eval.mode": "planner"},
            ):
                plan = plan_review_request(
                    eval_cfg,
                    {"content": message_text},
                    thread_pr_numbers=thread_pr_numbers,
                    thread_history=thread_history,
                    complete_fn=plan_complete_fn,
                    store=eval_store,
                )
        finally:
            eval_store.close()
        plan_obj = {
            "intent": plan.intent,
            "pr_numbers": list(plan.pr_numbers),
            "specific_asks": list(plan.specific_asks),
            "reason": plan.reason,
        }
        return {
            "output": json.dumps(plan_obj, ensure_ascii=False),
            "mode": "planner",
            "plan": plan_obj,
        }

    if mode == "recheck_step":
        from aria.core.api import fetch_commit_compare, fetch_pull_files_detail, resolve_commit_sha
        from aria.pr_review.review_recheck import build_recheck_diff_context, evaluate_recheck_llm

        repository = str(parsed_input.get("repository") or default_repository)
        pr_number = int(parsed_input.get("pr_number") or 0)
        base_sha = str(parsed_input.get("base_sha") or "")
        head_sha = str(parsed_input.get("head_sha") or "")
        raised_issues = [dict(i) for i in (parsed_input.get("raised_issues") or ()) if isinstance(i, dict)]
        raised_issue_count = int(parsed_input.get("raised_issue_count") or 0)
        raw_bot_reviews = parsed_input.get("bot_reviews")
        bot_reviews = (
            [dict(r) for r in raw_bot_reviews if isinstance(r, dict)]
            if isinstance(raw_bot_reviews, list)
            else None
        )
        eval_cfg = replace(base_cfg, github_repository=repository, review_dry_run=True)

        with agent_span(
            "eval_recheck_step",
            input_value={
                "repository": repository,
                "pr_number": pr_number,
                "base_sha": base_sha[:7],
                "head_sha": head_sha[:7],
                "raised_issue_count": max(len(raised_issues), raised_issue_count),
            },
            attributes={"eval.mode": "recheck_step"},
        ):
            if not raised_issues:
                if raised_issue_count > 0:
                    needs_obj = {
                        "error": "needs_input",
                        "detail": "raised_issue_count>0 but no raised_issues provided",
                    }
                    return {
                        "output": json.dumps(needs_obj, ensure_ascii=False),
                        "mode": "recheck_step",
                        **needs_obj,
                    }
                empty_obj = {"items": [], "reason": "no_raised_issues"}
                return {
                    "output": json.dumps(empty_obj, ensure_ascii=False),
                    "mode": "recheck_step",
                    "items": [],
                    "reason": "no_raised_issues",
                }
            raw_diff = parsed_input.get("diff")
            diff_context: dict[str, Any]
            if isinstance(raw_diff, dict) and raw_diff:
                diff_context = raw_diff
            elif isinstance(raw_diff, str) and raw_diff.strip():
                diff_context = {"hunks": [{"path": "", "hunks": raw_diff}]}
            else:
                compare_payload = None
                fallback_files = None
                resolved_base = base_sha
                resolved_head = head_sha
                if base_sha and head_sha:
                    try:
                        if len(base_sha) < 40:
                            resolved_base = resolve_commit_sha(
                                repository,
                                base_sha,
                                eval_cfg.github_token,
                                pr_number=pr_number,
                            )
                        if len(head_sha) < 40:
                            resolved_head = resolve_commit_sha(
                                repository,
                                head_sha,
                                eval_cfg.github_token,
                                pr_number=pr_number,
                            )
                        compare_payload = fetch_commit_compare(
                            repository,
                            resolved_base,
                            resolved_head,
                            eval_cfg.github_token,
                        )
                    except Exception as err:
                        log.warning("Eval recheck compare failed for %s#%s: %s", repository, pr_number, err)
                if compare_payload is None and pr_number > 0:
                    try:
                        fallback_files = fetch_pull_files_detail(repository, pr_number, eval_cfg.github_token)
                    except Exception as err:
                        log.warning("Eval recheck files fetch failed for %s#%s: %s", repository, pr_number, err)
                diff_context = build_recheck_diff_context(
                    compare_payload,
                    fallback_files=fallback_files,
                    raised_issues=raised_issues,
                )

            eval_store = _build_eval_store(store, active_lesson_ids=active_lesson_ids)
            try:
                recheck_out = evaluate_recheck_llm(
                    eval_cfg,
                    repository=repository,
                    number=pr_number,
                    base_sha=base_sha,
                    head_sha=head_sha,
                    raised_issues=raised_issues,
                    diff_context=diff_context,
                    complete=recheck_complete_fn,
                    store=eval_store,
                    bot_reviews=bot_reviews,
                )
            finally:
                eval_store.close()
            raw_items = (recheck_out or {}).get("items") or []

            def _fmt_recheck_item(item: dict) -> dict[str, Any]:
                return {
                    "id": item.get("id"),
                    "status": str(item.get("status") or ""),
                    "note": str(item.get("note") or ""),
                }

            items = [_fmt_recheck_item(item) for item in raw_items if isinstance(item, dict)]
            resolved_items = [item for item in items if item["status"] == "resolved"]
            remaining_items = [item for item in items if item["status"] != "resolved"]
            out_obj = {
                "items": items,
                "resolved_count": len(resolved_items),
                "remaining_count": len(remaining_items),
            }
            return {
                "output": json.dumps(out_obj, ensure_ascii=False),
                "mode": "recheck_step",
                "items": items,
                "resolved": resolved_items,
                "remaining": remaining_items,
                "resolved_count": len(resolved_items),
                "remaining_count": len(remaining_items),
            }

    if mode == "thread_followup":
        from aria.pr_review.review_job import decide_thread_action
        from aria.pr_review.review_planner import plan_review_request

        repository = str(parsed_input.get("repository") or default_repository)
        pr_numbers = [int(n) for n in (parsed_input.get("pr_numbers") or ())]
        thread_id = str(parsed_input.get("thread_id") or (f"eval-{pr_numbers[0]}" if pr_numbers else "eval-thread"))
        content = str(parsed_input.get("content") or "")
        history = str(parsed_input.get("thread_history") or "")
        eval_cfg = replace(
            base_cfg,
            github_repository=repository,
            review_dry_run=True,
            e2e_sandbox_enabled=False,
            review_maintainer_role_id=None,
            github_actor_token=None,
            eval_ignore_live_gate=True,
        )
        message = _build_eval_discord_message(
            parsed_input,
            channel_id=thread_id,
            default_message_id=f"eval-thread-{thread_id}",
            default_guild_id=base_cfg.discord_guild_id or "1",
        )
        plan_store = _build_eval_store(store, active_lesson_ids=active_lesson_ids)
        try:
            plan = plan_review_request(
                eval_cfg,
                message,
                thread_pr_numbers=pr_numbers,
                thread_history=history,
                complete_fn=plan_complete_fn,
                store=plan_store,
            )
        finally:
            plan_store.close()
        decision = decide_thread_action(eval_cfg, message, pr_numbers, plan)
        if decision.action == "silent":
            with agent_span(
                "eval_thread_followup",
                input_value={"thread_id": thread_id, "pr_numbers": pr_numbers, "content": content[:400]},
                attributes={"eval.mode": "thread_followup", "eval.action": "silent"},
            ):
                silent_obj = {
                    "thread_id": thread_id,
                    "pr_numbers": pr_numbers,
                    "action": "silent",
                    "reason": decision.reason,
                }
                return {
                    "output": json.dumps(silent_obj, ensure_ascii=False),
                    "mode": "thread_followup",
                    "action": "silent",
                    "reason": decision.reason,
                    "thread_id": thread_id,
                    "pr_numbers": pr_numbers,
                    "plan": plan.to_dict(),
                }
        target_nums = list(decision.target_nums) or pr_numbers
        asks = tuple(str(a) for a in (plan.specific_asks or parsed_input.get("specific_asks") or ()) if str(a).strip())
        res = _run_eval_pr_review(
            repository=repository,
            pr_numbers=target_nums,
            content=content,
            history=history,
            thread_id=thread_id,
            specific_asks=asks,
            base_cfg=eval_cfg,
            head_sha=str(parsed_input.get("head_sha") or "").strip() or None,
            route_plan=plan.to_dict(),
            live_store=store,
            active_lesson_ids=active_lesson_ids,
        )
        return res

    if mode == "discord_message":
        from aria.core.message_router import ROUTE_PR_REVIEW, ROUTE_SUPPORT, classify_route
        from aria.pr_review.review_planner import plan_review_request

        repository = str(parsed_input.get("repository") or default_repository)
        channel_id = str(parsed_input.get("channel_id") or "eval-channel")
        content = str(parsed_input.get("content") or "")
        thread_id = str(parsed_input.get("thread_id") or "")
        eval_cfg = replace(
            base_cfg,
            github_repository=repository,
            pr_review_enabled=True,
            review_channel_ids=tuple(dict.fromkeys((*base_cfg.review_channel_ids, channel_id))),
            review_dry_run=True,
            e2e_sandbox_enabled=False,
            review_maintainer_role_id=None,
            github_actor_token=None,
            eval_ignore_live_gate=True,
        )
        message = _build_eval_discord_message(
            parsed_input,
            channel_id=channel_id,
            default_message_id="eval-discord-msg",
            default_guild_id=base_cfg.discord_guild_id or "1",
        )
        eval_store = _build_eval_store(store, active_lesson_ids=active_lesson_ids)
        try:
            decision = classify_route(
                eval_cfg,
                channel_id,
                message,
                store=eval_store,
                jev_transport=jev_transport,
            )
            route_dict = decision.to_trace_dict()

            if decision.target == ROUTE_PR_REVIEW:
                plan = plan_review_request(eval_cfg, message, complete_fn=plan_complete_fn, store=eval_store)
                if plan.should_act and plan.pr_numbers:
                    res = _run_eval_pr_review(
                        repository=repository,
                        pr_numbers=list(plan.pr_numbers),
                        content=content,
                        history="",
                        thread_id=thread_id or f"eval-{plan.pr_numbers[0]}",
                        specific_asks=tuple(plan.specific_asks),
                        base_cfg=eval_cfg,
                        route_plan=plan.to_dict(),
                        live_store=store,
                        active_lesson_ids=active_lesson_ids,
                    )
                    res["route"] = route_dict
                    return res
                with agent_span(
                    "eval_discord_message",
                    input_value={"channel_id": channel_id, "content": content[:400]},
                    attributes={"eval.mode": "discord_message", "eval.action": "silent"},
                ):
                    silent_obj = {"action": "silent", "reason": plan.reason or "no_pr_numbers"}
                    return {
                        "output": json.dumps(silent_obj, ensure_ascii=False),
                        "mode": "discord_message",
                        "action": "silent",
                        "reason": plan.reason or "no_pr_numbers",
                        "route": route_dict,
                        "plan": plan.to_dict(),
                    }
        finally:
            eval_store.close()

        if decision.target == ROUTE_SUPPORT:
            res = _run_eval_support(
                question=content,
                channel_id=channel_id,
                tier="",
                base_cfg=eval_cfg,
                store=store,
                active_lesson_ids=active_lesson_ids,
            )
            res["route"] = route_dict
            return res

        with agent_span(
            "eval_discord_message",
            input_value={"channel_id": channel_id, "content": content[:400]},
            attributes={"eval.mode": "discord_message", "eval.action": "silent"},
        ):
            silent_obj = {"action": "silent", "reason": decision.reason or "none"}
            return {
                "output": json.dumps(silent_obj, ensure_ascii=False),
                "mode": "discord_message",
                "action": "silent",
                "reason": decision.reason or "none",
                "route": route_dict,
            }

    if mode == "support":
        return _run_eval_support(
            question=str(parsed_input.get("question") or "").strip(),
            channel_id=str(parsed_input.get("channel_id") or "eval-support"),
            tier=str(parsed_input.get("tier") or "").strip(),
            base_cfg=base_cfg,
            store=store,
            active_lesson_ids=active_lesson_ids,
        )

    raise ValueError(f"Unsupported eval mode: {mode}")


def _handle_eval_request(
    store: Store,
    default_repository: str,
    body: bytes,
    *,
    idempotency_key: str | None,
    now_fn: Callable[[], datetime],
    config: Config | None,
    eval_runner: Callable[[dict[str, Any]], dict[str, Any]] | None,
) -> tuple[int, dict[str, Any]]:
    payload = _parse_json_object(body)
    clean_idem = _clean_idempotency_value(idempotency_key, field_name="Idempotency-Key")
    clean_req_id = _clean_idempotency_value(payload.get("request_id"), field_name="request_id")
    parsed_input = parse_eval_input(payload.get("input"), default_repository=default_repository)
    if "active_lesson_ids" in payload:
        top_lesson_ids = _normalize_active_lesson_ids(payload.get("active_lesson_ids"))
        if top_lesson_ids is not None:
            parsed_input = dict(parsed_input)
            parsed_input["active_lesson_ids"] = top_lesson_ids

    dedupe_keys: list[str] = []
    for candidate in (clean_idem, clean_req_id):
        if candidate and candidate not in dedupe_keys:
            dedupe_keys.append(candidate)

    store_scope = id(store)
    inflight: _InflightEval | None = None
    owned = False

    if dedupe_keys:
        with _EVAL_INFLIGHT_LOCK:
            for key in dedupe_keys:
                cached = store.get_eval_response(key)
                if cached is not None and isinstance(cached.get("output"), str) and cached["output"].strip():
                    return 200, dict(cached)
            for key in dedupe_keys:
                existing = _EVAL_INFLIGHT.get((store_scope, key))
                if existing is not None:
                    inflight = existing
                    break
            if inflight is None:
                inflight = _InflightEval()
                owned = True
                for key in dedupe_keys:
                    _EVAL_INFLIGHT[(store_scope, key)] = inflight

        if not owned and inflight is not None:
            inflight.event.wait(timeout=300.0)
            if inflight.response is not None:
                return 200, dict(inflight.response)
            for key in dedupe_keys:
                cached = store.get_eval_response(key)
                if cached is not None and isinstance(cached.get("output"), str) and cached["output"].strip():
                    return 200, dict(cached)
            return 500, {"error": "eval request failed"}

    # Lens evals ALWAYS take priority over lesson A/B: never refuse /internal/eval
    # because an A/B is active; instead record eval activity and ask A/B to yield cleanly.
    global _ACTIVE_EVAL_REQUESTS
    with _EVAL_INFLIGHT_LOCK:
        _ACTIVE_EVAL_REQUESTS += 1
    record_eval_activity(now_fn(), store=store)
    try:
        from aria.pr_review.lesson_ab_job import is_lesson_ab_in_progress, request_ab_yield

        if is_lesson_ab_in_progress():
            request_ab_yield()
    except Exception:
        pass
    try:
        import uuid

        from aria.pr_review.review_examples import eval_few_shot_scope

        with eval_few_shot_scope(True), detached_trace_context(), capture_trace_id(fresh=True) as captured_traces:
            if eval_runner is not None:
                result = eval_runner(parsed_input)
            else:
                result = run_eval_request(
                    parsed_input,
                    config=config,
                    store=store,
                    default_repository=default_repository,
                )
        if not isinstance(result, dict):
            raise RuntimeError("Eval runner returned non-object response")
        raw_output = result.get("output")
        if not isinstance(raw_output, str) or not raw_output.strip():
            raise RuntimeError("Eval runner returned empty output")
        response = dict(result)
        response["output"] = discord_safe(redact_secrets(raw_output)).strip()
        if not response["output"]:
            raise RuntimeError("Eval runner returned empty sanitized output")
        if clean_req_id and "request_id" not in response:
            response["request_id"] = clean_req_id
        # H5: Never reuse a stale ambient trace_id across requests; always attach a fresh per-request ID.
        trace_id = captured_traces[-1] if captured_traces else uuid.uuid4().hex
        if trace_id and "trace_id" not in response:
            response["trace_id"] = trace_id

        if dedupe_keys:
            moment = now_fn()
            if moment.tzinfo is None:
                moment = moment.replace(tzinfo=timezone.utc)
            created_at = moment.astimezone(timezone.utc).isoformat()
            for key in dedupe_keys:
                store.save_eval_response(key, response, created_at)
            if inflight is not None:
                inflight.response = response
        return 200, response
    except Exception as err:
        if inflight is not None and owned:
            inflight.error = err
        raise
    finally:
        record_eval_activity(now_fn(), store=store)
        with _EVAL_INFLIGHT_LOCK:
            _ACTIVE_EVAL_REQUESTS = max(0, _ACTIVE_EVAL_REQUESTS - 1)
            if owned and inflight is not None:
                for key in dedupe_keys:
                    if _EVAL_INFLIGHT.get((store_scope, key)) is inflight:
                        _EVAL_INFLIGHT.pop((store_scope, key), None)
        if owned and inflight is not None:
            inflight.event.set()


def dispatch_internal_request(
    store: Store,
    default_repository: str,
    expected_token: str | None,
    *,
    method: str,
    target: str,
    authorization: str | None,
    body: bytes = b"",
    now: Callable[[], datetime] | None = None,
    default_guild_id: str | None = None,
    default_members_intent: bool = False,
    channel_resolver: Callable[[str, str], str | None] | None = None,
    eval_token: str | None = None,
    idempotency_key: str | None = None,
    config: Config | None = None,
    eval_runner: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Authenticate, validate, and execute one internal API request."""
    verb = (method or "").upper()
    parts = urlsplit(target or "/")
    path = parts.path or "/"
    query = parse_qs(parts.query, keep_blank_values=True)
    now_fn = now or (lambda: datetime.now(timezone.utc))

    if not verify_internal_auth(
        authorization,
        path=path,
        internal_token=expected_token,
        eval_token=eval_token,
    ):
        return 401, {"error": "unauthorized"}

    if len(body) > _max_body_bytes_for_path(path):
        return 413, {"error": "payload too large"}

    try:
        if path == _EVAL_PATH:
            if verb != "POST":
                return 405, {"error": "method not allowed"}
            return _handle_eval_request(
                store,
                default_repository,
                body,
                idempotency_key=idempotency_key,
                now_fn=now_fn,
                config=config,
                eval_runner=eval_runner,
            )
        if path == "/internal/lessons/status":
            if verb != "GET":
                return 405, {"error": "method not allowed"}
            from aria.pr_review.lesson_distiller import lesson_loop_status

            status_snap = lesson_loop_status(store)
            status_snap["eval_in_progress"] = is_eval_in_progress()
            return 200, status_snap

        if path == "/internal/insights":
            if verb != "GET":
                return 405, {"error": "method not allowed"}
            days = parse_insights_days(_single_query_param(query, "days"))
            raw_gid = _single_query_param(query, "guild_id")
            if raw_gid is not None and raw_gid.strip():
                gid = raw_gid.strip()
                if not is_discord_id(gid):
                    raise ValueError("guild_id must be a Discord guild ID")
            else:
                gid = default_guild_id or DEFAULT_INSIGHTS_GUILD_ID
            return 200, build_insights_snapshot(
                store,
                guild_id=gid,
                days=days,
                now=now_fn(),
                default_members_intent=default_members_intent,
                channel_resolver=channel_resolver,
            )

        if path == "/internal/contributors":
            if verb != "GET":
                return 405, {"error": "method not allowed"}
            from aria.engagement.contributors import build_contributors_snapshot

            repo = _validate_repository(
                _single_query_param(query, "repo"),
                default=default_repository,
            )
            return 200, build_contributors_snapshot(
                store,
                repository=repo,
                view=_single_query_param(query, "view") or "all",
                tier=_single_query_param(query, "tier") or "",
                source=_single_query_param(query, "source") or "",
                link=_single_query_param(query, "link") or "",
                role=_single_query_param(query, "role") or "",
                query=_single_query_param(query, "q") or "",
                sort_by=_single_query_param(query, "sort") or "merged_prs",
                order=_single_query_param(query, "order") or "desc",
                limit=_single_query_param(query, "limit"),
                offset=_single_query_param(query, "offset"),
                page=_single_query_param(query, "page"),
                page_size=_single_query_param(query, "page_size"),
            )

        if path == "/internal/contributors/prs":
            if verb != "GET":
                return 405, {"error": "method not allowed"}
            from aria.engagement.contributors import build_contributor_prs_payload

            repo = _validate_repository(
                _single_query_param(query, "repo"),
                default=default_repository,
            )
            ckey = (_single_query_param(query, "key") or "").strip()
            if not ckey:
                raise ValueError("key query parameter is required")
            limit = _parse_limit(
                _single_query_param(query, "limit"),
                default=10,
                maximum=100,
            )
            raw_offset = (_single_query_param(query, "offset") or "0").strip()
            try:
                offset = max(0, int(raw_offset))
            except ValueError as err:
                raise ValueError("offset must be a non-negative integer") from err
            return 200, build_contributor_prs_payload(
                store,
                repository=repo,
                contributor_key=ckey,
                limit=limit,
                offset=offset,
            )

        if path == "/internal/contributors/monthly-top":
            if verb != "GET":
                return 405, {"error": "method not allowed"}
            from aria.engagement.card import (
                build_monthly_card_data,
                monthly_card_data_to_dict,
                parse_card_limit,
            )

            repo = _validate_repository(
                _single_query_param(query, "repo"),
                default=default_repository,
            )
            month_param = _single_query_param(query, "month")
            limit = parse_card_limit(_single_query_param(query, "n") or _single_query_param(query, "limit"))
            role_names = config.role_names if config is not None else None
            card_data = build_monthly_card_data(
                store,
                repository=repo,
                month=month_param,
                limit=limit,
                role_names=role_names,
                now=now_fn(),
            )
            return 200, monthly_card_data_to_dict(card_data)

        if path == "/internal/contributors/lookup":
            if verb != "GET":
                return 405, {"error": "method not allowed"}
            from aria.engagement.contributors import _default_metrics, _sanitize_evidence_list

            repo = _validate_repository(
                _single_query_param(query, "repo"),
                default=default_repository,
            )
            q_val = (_single_query_param(query, "q") or "").strip()
            if not q_val:
                raise ValueError("q query parameter is required")
            row = store.lookup_contributor(q_val)
            if row is None:
                return 404, {"error": "contributor not found"}
            metrics = store.get_contributor_metrics(row["contributor_key"], repo) or _default_metrics(repo)
            candidates = (
                store.list_contributor_candidates(discord_user_id=row["discord_user_id"], limit=20)
                if row.get("discord_user_id")
                else []
            )
            return 200, {
                "repository": repo,
                "contributor": {
                    **row,
                    "github_url": f"https://github.com/{row['github_login']}" if row.get("github_login") else "",
                    "evidence": _sanitize_evidence_list(row.get("evidence")),
                    "metrics": metrics,
                },
                "candidates": candidates,
            }

        if path == "/internal/roles/export":
            if verb != "GET":
                return 405, {"error": "method not allowed"}
            from aria.engagement.roles_sync import (
                VALID_EXPORT_ROLE_FILTERS,
                export_contributor_roles_csv,
            )

            repo = _validate_repository(
                _single_query_param(query, "repo"),
                default=default_repository,
            )
            raw_role = (_single_query_param(query, "role") or "oss_champion").strip().lower()
            if raw_role not in VALID_EXPORT_ROLE_FILTERS:
                raise ValueError(f"role must be one of {sorted(VALID_EXPORT_ROLE_FILTERS)}")
            csv_text, summary, rows = export_contributor_roles_csv(store, repo, role_key=raw_role)
            champ = summary["by_role"].get("oss_champion", {"total": 0, "in_discord": 0})
            return 200, {
                "repository": repo,
                "role_filter": raw_role,
                "count": len(rows),
                "champions": int(champ["total"]),
                "in_discord": int(champ["in_discord"]),
                "summary": summary,
                "windows_done": store.backfill_windows_done_count(repo),
                "rows": rows,
                "csv": csv_text,
            }

        if path == "/internal/verified-members":
            if verb == "GET":
                q_val = (_single_query_param(query, "q") or "").strip()[:120]
                limit = _parse_limit(
                    _single_query_param(query, "limit"),
                    default=500,
                    maximum=10000,
                )
                raw_offset = (_single_query_param(query, "offset") or "0").strip()
                try:
                    offset = max(0, int(raw_offset))
                except ValueError as err:
                    raise ValueError("offset must be a non-negative integer") from err
                summary = store.verified_members_summary()
                filtered_total = (
                    store.count_verified_members(query=q_val) if q_val else summary["total"]
                )
                members = store.list_verified_members(
                    query=q_val,
                    limit=limit,
                    offset=offset,
                )
                return 200, {
                    "total": summary["total"],
                    "filtered_total": filtered_total,
                    "summary": summary,
                    "limit": limit,
                    "offset": offset,
                    "has_more": (offset + len(members)) < filtered_total,
                    "members": members,
                }
            if verb in {"PUT", "POST"}:
                payload = _parse_json_object(body)
                if "access_token" in payload or "refresh_token" in payload:
                    raise ValueError("OAuth tokens must never be sent or persisted")
                now_moment = now_fn()
                if now_moment.tzinfo is None:
                    now_moment = now_moment.replace(tzinfo=timezone.utc)
                now_iso = now_moment.astimezone(timezone.utc).isoformat()
                guild_id = str(
                    payload.get("guild_id")
                    or (config.discord_guild_id if config is not None else "")
                    or default_guild_id
                    or ""
                ).strip()
                raw_role_assigned_at = payload.get("role_assigned_at")
                role_assigned_at = (
                    str(raw_role_assigned_at).strip()
                    if isinstance(raw_role_assigned_at, str) and raw_role_assigned_at.strip()
                    else None
                )
                member = store.upsert_verified_member(
                    str(payload.get("discord_user_id") or "").strip(),
                    discord_username=str(payload.get("discord_username") or ""),
                    discord_global_name=str(payload.get("discord_global_name") or ""),
                    email=str(payload.get("email") or ""),
                    email_verified=bool(payload.get("email_verified")),
                    guild_id=guild_id,
                    role_assigned_at=role_assigned_at,
                    verified_at=str(payload.get("verified_at") or "").strip() or now_iso,
                    updated_at=str(payload.get("updated_at") or "").strip() or now_iso,
                    session_id=str(payload.get("session_id") or "").strip() or None,
                )
                result_payload: dict[str, Any] = {"member": member}
                if payload.get("assign_role") is True:
                    from aria.integrations.discord_verify import assign_verified_role

                    role_id = str(
                        payload.get("role_id")
                        or (config.discord_verified_role_id if config is not None else "")
                        or ""
                    ).strip()
                    raw_unverified_role_id = str(
                        payload.get("unverified_role_id")
                        or (config.discord_unverified_role_id if config is not None else "")
                        or ""
                    ).strip()
                    if raw_unverified_role_id and not is_discord_id(raw_unverified_role_id):
                        raise ValueError("Invalid Discord unverified role ID")
                    unverified_role_id = (
                        raw_unverified_role_id
                        if raw_unverified_role_id and raw_unverified_role_id != role_id
                        else None
                    )
                    bot_token = config.discord_token if config is not None else ""
                    if not bot_token or not is_discord_id(guild_id) or not is_discord_id(role_id):
                        result_payload["role_assignment"] = {
                            "status": "error",
                            "http_status": 503,
                            "detail": "Worker Discord role assignment is not configured.",
                        }
                    else:
                        assign_kwargs: dict[str, Any] = {}
                        if unverified_role_id:
                            assign_kwargs["unverified_role_id"] = unverified_role_id
                        role_res = assign_verified_role(
                            guild_id,
                            member["discord_user_id"],
                            role_id,
                            bot_token,
                            **assign_kwargs,
                        )
                        if role_res.get("status") == "assigned":
                            updated = store.mark_verified_member_role_assigned(
                                member["discord_user_id"],
                                now_iso,
                            )
                            if updated is not None:
                                result_payload["member"] = updated
                        result_payload["role_assignment"] = role_res
                return 200, result_payload
            return 405, {"error": "method not allowed"}

        if path.startswith("/internal/verified-members/"):
            segment = path[len("/internal/verified-members/") :]
            if not segment or "/" in segment:
                return 404, {"error": "not found"}
            if verb != "GET":
                return 405, {"error": "method not allowed"}
            if not is_discord_id(segment):
                raise ValueError("Invalid Discord user ID")
            member = store.get_verified_member(segment)
            if member is None:
                return 404, {"error": "verified member not found"}
            return 200, {"member": member}

        if path == "/internal/verification-events":
            if verb != "POST":
                return 405, {"error": "method not allowed"}
            payload = _parse_json_object(body)
            forbidden = {
                "access_token",
                "refresh_token",
                "code",
                "token",
                "ip",
                "client_ip",
                "remote_addr",
                "user_agent",
                "email",
            }
            if any(key in payload for key in forbidden):
                raise ValueError("Sensitive OAuth or PII fields must not be sent in verification events")
            now_moment = now_fn()
            if now_moment.tzinfo is None:
                now_moment = now_moment.replace(tzinfo=timezone.utc)
            now_iso = now_moment.astimezone(timezone.utc).isoformat()
            guild_id = str(
                payload.get("guild_id")
                or (config.discord_guild_id if config is not None else "")
                or default_guild_id
                or ""
            ).strip()
            event = store.record_verification_funnel_event(
                str(payload.get("event_type") or ""),
                guild_id=guild_id,
                detail=str(payload.get("detail") or ""),
                created_at=str(payload.get("created_at") or "").strip() or now_iso,
                session_id=str(payload.get("session_id") or "").strip(),
                discord_user_id=str(payload.get("discord_user_id") or "").strip(),
            )
            return 200, {"event": event}

        if path == "/internal/verification-metrics":
            if verb != "GET":
                return 405, {"error": "method not allowed"}
            from aria.integrations.discord_verify import (
                build_verification_metrics_snapshot,
                parse_verification_metrics_days,
            )

            parsed_days = parse_verification_metrics_days(_single_query_param(query, "days"))
            raw_gid = (_single_query_param(query, "guild_id") or "").strip()
            gid = (
                raw_gid
                or (config.discord_guild_id if config is not None else "")
                or default_guild_id
                or ""
            ).strip()
            return 200, build_verification_metrics_snapshot(
                store,
                guild_id=gid,
                days=parsed_days,
                now=now_fn(),
                default_members_intent=bool(config.discord_members_intent) if config is not None else False,
            )

        if path == "/internal/pr-queue":
            if verb != "GET":
                return 405, {"error": "method not allowed"}
            repo = _validate_repository(
                _single_query_param(query, "repo"),
                default=default_repository,
            )
            limit = _parse_limit(
                _single_query_param(query, "limit"),
                default=MAX_QUEUE_ITEMS,
                maximum=MAX_QUEUE_ITEMS,
            )
            return 200, build_pr_queue_snapshot(
                store,
                repo,
                limit=limit,
                guild_id=default_guild_id,
            )

        if path == "/internal/todo/cards":
            if verb != "POST":
                return 405, {"error": "method not allowed"}
            payload = _parse_json_object(body)
            number = _parse_pr_number(payload.get("number"))
            repo = _validate_repository(payload.get("repo"), default=default_repository)
            card = _apply_todo_card_update(
                store,
                repo,
                number,
                payload,
                now_fn=now_fn,
                default_source="manual",
                default_stage_if_missing="to_test",
            )
            result: dict[str, Any] = {"card": card}
            if _truthy_query_flag(query, "include_queue"):
                result["queue"] = build_pr_queue_snapshot(
                    store,
                    repo,
                    limit=MAX_QUEUE_ITEMS,
                    guild_id=default_guild_id,
                )
            return 200, result

        if path.startswith("/internal/todo/cards/"):
            segment = path[len("/internal/todo/cards/") :]
            if not segment or "/" in segment:
                return 404, {"error": "not found"}
            if verb != "PUT":
                return 405, {"error": "method not allowed"}
            number = _parse_pr_number_segment(segment)
            payload = _parse_json_object(body)
            if "number" in payload and payload.get("number") is not None:
                body_number = _parse_pr_number(payload.get("number"))
                if body_number != number:
                    raise ValueError("Pull request number in body does not match URL")
            repo = _validate_repository(
                payload.get("repo") or _single_query_param(query, "repo"),
                default=default_repository,
            )
            card = _apply_todo_card_update(
                store,
                repo,
                number,
                payload,
                now_fn=now_fn,
            )
            result = {"card": card}
            if _truthy_query_flag(query, "include_queue"):
                result["queue"] = build_pr_queue_snapshot(
                    store,
                    repo,
                    limit=MAX_QUEUE_ITEMS,
                    guild_id=default_guild_id,
                )
            return 200, result

        if path == "/internal/claims":
            if verb == "GET":
                repo = _validate_repository(
                    _single_query_param(query, "repo"),
                    default=default_repository,
                )
                limit = _parse_limit(
                    _single_query_param(query, "limit"),
                    default=MAX_CLAIM_ITEMS,
                    maximum=MAX_CLAIM_ITEMS,
                )
                return 200, _read_claims_payload(store, repo, limit=limit)
            if verb == "POST":
                payload = _parse_json_object(body)
                number = _parse_pr_number(payload.get("number"))
                repo = _validate_repository(payload.get("repo"), default=default_repository)
                claimed_by = normalize_claim_name(payload.get("claimed_by"))
                claimed_at = _parse_claimed_at(payload.get("claimed_at"), now_fn=now_fn)
                store.claim_pr(repo, number, claimed_by, claimed_at)
                return 200, {
                    "claim": {
                        "repository": repo.lower(),
                        "number": number,
                        "claimed_by": claimed_by,
                        "claimed_at": claimed_at,
                    }
                }
            return 405, {"error": "method not allowed"}

        if path.startswith("/internal/claims/"):
            segment = path[len("/internal/claims/") :]
            if not segment or "/" in segment:
                return 404, {"error": "not found"}
            if verb not in {"PUT", "DELETE"}:
                return 405, {"error": "method not allowed"}
            number = _parse_pr_number_segment(segment)
            if verb == "PUT":
                payload = _parse_json_object(body)
                if "number" in payload and payload.get("number") is not None:
                    body_number = _parse_pr_number(payload.get("number"))
                    if body_number != number:
                        raise ValueError("Pull request number in body does not match URL")
                repo = _validate_repository(
                    payload.get("repo") or _single_query_param(query, "repo"),
                    default=default_repository,
                )
                claimed_by = normalize_claim_name(payload.get("claimed_by"))
                claimed_at = _parse_claimed_at(payload.get("claimed_at"), now_fn=now_fn)
                store.claim_pr(repo, number, claimed_by, claimed_at)
                result = {
                    "claim": {
                        "repository": repo.lower(),
                        "number": number,
                        "claimed_by": claimed_by,
                        "claimed_at": claimed_at,
                    }
                }
                if _truthy_query_flag(query, "include_queue"):
                    result["queue"] = build_pr_queue_snapshot(
                        store,
                        repo,
                        limit=MAX_QUEUE_ITEMS,
                        guild_id=default_guild_id,
                    )
                return 200, result
            repo = _validate_repository(
                _single_query_param(query, "repo"),
                default=default_repository,
            )
            released = store.release_pr_claim(repo, number)
            result = {
                "repository": repo.lower(),
                "number": number,
                "released": bool(released),
            }
            if _truthy_query_flag(query, "include_queue"):
                result["queue"] = build_pr_queue_snapshot(
                    store,
                    repo,
                    limit=MAX_QUEUE_ITEMS,
                    guild_id=default_guild_id,
                )
            return 200, result
    except ValueError as err:
        return 400, {"error": str(err)}

    return 404, {"error": "not found"}


def _encode_json_body(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")


def _status_phrase(status: int) -> str:
    try:
        return HTTPStatus(status).phrase
    except ValueError:
        return "Error"


def _format_http_response(status: int, payload: Mapping[str, Any]) -> bytes:
    body = _encode_json_body(payload)
    lines = [
        f"HTTP/1.1 {status} {_status_phrase(status)}",
        "Content-Type: application/json",
        f"Content-Length: {len(body)}",
        "Cache-Control: no-store",
        "X-Content-Type-Options: nosniff",
        "Connection: close",
        "",
        "",
    ]
    return "\r\n".join(lines).encode("ascii") + body


async def _handle_asyncio_connection(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    *,
    store: Store,
    default_repository: str,
    expected_token: str | None,
    eval_token: str | None = None,
    config: Config | None = None,
    eval_runner: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    default_guild_id: str | None = None,
    default_members_intent: bool = False,
    channel_resolver_getter: Callable[[], Callable[[str, str], str | None] | None] | None = None,
) -> None:
    try:
        try:
            raw_line = await asyncio.wait_for(
                reader.readuntil(b"\r\n"),
                timeout=READ_TIMEOUT_SECONDS,
            )
        except (TimeoutError, asyncio.IncompleteReadError, ConnectionError):
            return
        except asyncio.LimitOverrunError:
            writer.write(_format_http_response(414, {"error": "request line too long"}))
            await writer.drain()
            return

        if len(raw_line) > MAX_REQUEST_LINE_BYTES:
            writer.write(_format_http_response(414, {"error": "request line too long"}))
            await writer.drain()
            return

        try:
            request_line = raw_line.decode("latin-1").rstrip("\r\n")
            method, target, version = request_line.split(" ", 2)
        except ValueError:
            writer.write(_format_http_response(400, {"error": "malformed request line"}))
            await writer.drain()
            return
        if not version.startswith("HTTP/1."):
            writer.write(_format_http_response(400, {"error": "unsupported HTTP version"}))
            await writer.drain()
            return

        headers: dict[str, str] = {}
        header_bytes = 0
        header_count = 0
        while True:
            try:
                line = await asyncio.wait_for(
                    reader.readuntil(b"\r\n"),
                    timeout=READ_TIMEOUT_SECONDS,
                )
            except (TimeoutError, asyncio.IncompleteReadError, ConnectionError):
                return
            except asyncio.LimitOverrunError:
                writer.write(_format_http_response(431, {"error": "headers too large"}))
                await writer.drain()
                return
            header_bytes += len(line)
            if header_bytes > MAX_HEADER_BYTES:
                writer.write(_format_http_response(431, {"error": "headers too large"}))
                await writer.drain()
                return
            if line == b"\r\n":
                break
            header_count += 1
            if header_count > MAX_HEADER_COUNT:
                writer.write(_format_http_response(431, {"error": "too many headers"}))
                await writer.drain()
                return
            decoded = line.decode("latin-1").rstrip("\r\n")
            if ":" not in decoded:
                writer.write(_format_http_response(400, {"error": "malformed header"}))
                await writer.drain()
                return
            name, value = decoded.split(":", 1)
            headers[name.strip().lower()] = value.strip()

        req_path = urlsplit(target or "/").path or "/"
        auth_header = headers.get("authorization")
        if not verify_internal_auth(
            auth_header,
            path=req_path,
            internal_token=expected_token,
            eval_token=eval_token,
        ):
            writer.write(_format_http_response(401, {"error": "unauthorized"}))
            await writer.drain()
            return

        if "transfer-encoding" in headers:
            writer.write(_format_http_response(411, {"error": "chunked encoding unsupported"}))
            await writer.drain()
            return

        max_body = _max_body_bytes_for_path(req_path)
        body = b""
        raw_cl = headers.get("content-length")
        if raw_cl is not None:
            try:
                content_length = int(raw_cl)
            except ValueError:
                writer.write(_format_http_response(400, {"error": "invalid Content-Length"}))
                await writer.drain()
                return
            if content_length < 0:
                writer.write(_format_http_response(400, {"error": "invalid Content-Length"}))
                await writer.drain()
                return
            if content_length > max_body:
                writer.write(_format_http_response(413, {"error": "payload too large"}))
                await writer.drain()
                return
            if content_length > 0:
                try:
                    body = await asyncio.wait_for(
                        reader.readexactly(content_length),
                        timeout=READ_TIMEOUT_SECONDS,
                    )
                except (TimeoutError, asyncio.IncompleteReadError, ConnectionError):
                    return

        try:
            resolver = channel_resolver_getter() if channel_resolver_getter is not None else None
            status, payload = await asyncio.to_thread(
                dispatch_internal_request,
                store,
                default_repository,
                expected_token,
                method=method,
                target=target,
                authorization=auth_header,
                body=body,
                default_guild_id=default_guild_id,
                default_members_intent=default_members_intent,
                channel_resolver=resolver,
                eval_token=eval_token,
                idempotency_key=headers.get("idempotency-key"),
                config=config,
                eval_runner=eval_runner,
            )
        except Exception:
            log.exception("Internal API request failed")
            status, payload = 500, {"error": "internal error"}

        writer.write(_format_http_response(status, payload))
        await writer.drain()
    finally:
        try:
            writer.close()
            await writer.wait_closed()
        except Exception:
            pass


def _build_aiohttp_app(
    store: Store,
    default_repository: str,
    expected_token: str | None,
    *,
    eval_token: str | None = None,
    config: Config | None = None,
    eval_runner: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    default_guild_id: str | None = None,
    default_members_intent: bool = False,
    channel_resolver_getter: Callable[[], Callable[[str, str], str | None] | None] | None = None,
) -> Any:
    from aiohttp import web

    async def handle_any(request: Any) -> Any:
        req_path = urlsplit(request.raw_path or "/").path or "/"
        auth_header = request.headers.get("Authorization")
        if not verify_internal_auth(
            auth_header,
            path=req_path,
            internal_token=expected_token,
            eval_token=eval_token,
        ):
            return web.Response(
                status=401,
                body=_encode_json_body({"error": "unauthorized"}),
                content_type="application/json",
                headers=_SECURITY_HEADERS,
            )
        max_body = _max_body_bytes_for_path(req_path)
        raw_cl = request.headers.get("Content-Length")
        if raw_cl is not None:
            try:
                cl_value = int(raw_cl)
            except ValueError:
                return web.Response(
                    status=400,
                    body=_encode_json_body({"error": "invalid Content-Length"}),
                    content_type="application/json",
                    headers=_SECURITY_HEADERS,
                )
            if cl_value < 0:
                return web.Response(
                    status=400,
                    body=_encode_json_body({"error": "invalid Content-Length"}),
                    content_type="application/json",
                    headers=_SECURITY_HEADERS,
                )
            if cl_value > max_body:
                return web.Response(
                    status=413,
                    body=_encode_json_body({"error": "payload too large"}),
                    content_type="application/json",
                    headers=_SECURITY_HEADERS,
                )
        try:
            body = await request.read()
        except web.HTTPRequestEntityTooLarge:
            return web.Response(
                status=413,
                body=_encode_json_body({"error": "payload too large"}),
                content_type="application/json",
                headers=_SECURITY_HEADERS,
            )
        if len(body) > max_body:
            return web.Response(
                status=413,
                body=_encode_json_body({"error": "payload too large"}),
                content_type="application/json",
                headers=_SECURITY_HEADERS,
            )
        try:
            resolver = channel_resolver_getter() if channel_resolver_getter is not None else None
            status, payload = await asyncio.to_thread(
                dispatch_internal_request,
                store,
                default_repository,
                expected_token,
                method=request.method,
                target=request.raw_path,
                authorization=auth_header,
                body=body,
                default_guild_id=default_guild_id,
                default_members_intent=default_members_intent,
                channel_resolver=resolver,
                eval_token=eval_token,
                idempotency_key=request.headers.get("Idempotency-Key"),
                config=config,
                eval_runner=eval_runner,
            )
        except Exception:
            log.exception("Internal API request failed")
            status, payload = 500, {"error": "internal error"}
        return web.Response(
            status=status,
            body=_encode_json_body(payload),
            content_type="application/json",
            headers=_SECURITY_HEADERS,
        )

    app = web.Application(client_max_size=max(MAX_BODY_BYTES, MAX_EVAL_BODY_BYTES))
    app.router.add_route("*", "/{tail:.*}", handle_any)
    return app


@dataclass
class InternalAPIServer:
    """Running internal HTTP API server bound to the worker's asyncio loop."""

    host: str
    port: int
    backend: str
    loop: asyncio.AbstractEventLoop
    store: Store
    _owns_store: bool
    _stop_coro: Callable[[], Any]
    _channel_resolver_holder: list[Callable[[str, str], str | None] | None] | None = None
    _stopped: bool = False

    def set_channel_resolver(self, resolver: Callable[[str, str], str | None] | None) -> None:
        if self._channel_resolver_holder is not None:
            self._channel_resolver_holder[0] = resolver

    def stop(self, *, timeout: float = 5.0) -> None:
        if self._stopped:
            return
        self._stopped = True
        try:
            if self.loop.is_running():
                future = asyncio.run_coroutine_threadsafe(self._stop_coro(), self.loop)
                future.result(timeout=timeout)
        except Exception:
            log.warning("Internal API server shutdown timed out or failed", exc_info=True)
        finally:
            if self._owns_store:
                self.store.close()


def _aiohttp_available() -> bool:
    try:
        import aiohttp.web  # noqa: F401

        return True
    except ImportError:
        return False


def start_internal_api_server(
    config: Config,
    store: Store | None = None,
    *,
    host: str = DEFAULT_INTERNAL_API_HOST,
    port: int | None = None,
    loop: asyncio.AbstractEventLoop | None = None,
    prefer_aiohttp: bool = True,
    channel_resolver: Callable[[str, str], str | None] | None = None,
    eval_runner: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> InternalAPIServer:
    """Start the internal HTTP API on the worker's asyncio loop."""
    token = (config.internal_api_token or "").strip() or None
    eval_token = (getattr(config, "aria_eval_token", None) or "").strip() or None
    if not token and not eval_token:
        raise ValueError("INTERNAL_API_TOKEN or ARIA_EVAL_TOKEN must be set to start the internal API")

    bind_port = config.internal_api_port if port is None else int(port)
    target_loop = loop or get_shared_loop()
    owns_store = store is None
    active_store = store if store is not None else Store(config.roles_db_path)
    default_guild_id = target_guild_id(config)
    default_members_intent = bool(config.discord_members_intent)
    resolver_holder: list[Callable[[str, str], str | None] | None] = [channel_resolver]

    use_aiohttp = bool(prefer_aiohttp and _aiohttp_available())

    async def _start_aiohttp() -> tuple[int, Callable[[], Any]]:
        from aiohttp import web

        app = _build_aiohttp_app(
            active_store,
            config.github_repository,
            token,
            eval_token=eval_token,
            config=config,
            eval_runner=eval_runner,
            default_guild_id=default_guild_id,
            default_members_intent=default_members_intent,
            channel_resolver_getter=lambda: resolver_holder[0],
        )
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        try:
            site = web.TCPSite(runner, host=host, port=bind_port, reuse_address=True)
            await site.start()
        except Exception:
            await runner.cleanup()
            raise
        actual_port = bind_port
        inner = getattr(site, "_server", None)
        sockets = getattr(inner, "sockets", None) or ()
        if sockets:
            actual_port = int(sockets[0].getsockname()[1])

        async def _cleanup() -> None:
            await runner.cleanup()

        return actual_port, _cleanup

    async def _start_asyncio() -> tuple[int, Callable[[], Any]]:
        async def _on_connect(
            reader: asyncio.StreamReader,
            writer: asyncio.StreamWriter,
        ) -> None:
            await _handle_asyncio_connection(
                reader,
                writer,
                store=active_store,
                default_repository=config.github_repository,
                expected_token=token,
                eval_token=eval_token,
                config=config,
                eval_runner=eval_runner,
                default_guild_id=default_guild_id,
                default_members_intent=default_members_intent,
                channel_resolver_getter=lambda: resolver_holder[0],
            )

        server = await asyncio.start_server(
            _on_connect,
            host=host,
            port=bind_port,
            reuse_address=True,
            limit=MAX_HEADER_BYTES,
        )
        actual_port = bind_port
        if server.sockets:
            actual_port = int(server.sockets[0].getsockname()[1])

        async def _cleanup() -> None:
            server.close()
            await server.wait_closed()

        return actual_port, _cleanup

    try:
        starter = _start_aiohttp() if use_aiohttp else _start_asyncio()
        future = asyncio.run_coroutine_threadsafe(starter, target_loop)
        actual_port, stop_coro = future.result(timeout=10.0)
    except Exception:
        if owns_store:
            active_store.close()
        raise

    backend = "aiohttp" if use_aiohttp else "asyncio"
    log.info(
        "Internal API server listening on %s:%s (backend=%s)",
        host,
        actual_port,
        backend,
    )
    return InternalAPIServer(
        host=host,
        port=actual_port,
        backend=backend,
        loop=target_loop,
        store=active_store,
        _owns_store=owns_store,
        _stop_coro=stop_coro,
        _channel_resolver_holder=resolver_holder,
    )


def start_internal_api_if_configured(
    config: Config,
    store: Store | None = None,
) -> InternalAPIServer | None:
    """Start the internal API server when ``INTERNAL_API_TOKEN`` or ``ARIA_EVAL_TOKEN`` is set."""
    if not config.internal_api_token and not getattr(config, "aria_eval_token", None):
        return None
    try:
        return start_internal_api_server(config, store=store)
    except OSError as err:
        log.error("Internal API server failed to start on 0.0.0.0:%s: %s", config.internal_api_port, err)
        return None


def stop_internal_api_server(server: InternalAPIServer) -> None:
    """Stop a running internal API server cleanly."""
    server.stop()
