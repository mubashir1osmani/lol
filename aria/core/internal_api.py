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
from aria.core.store import Store, normalize_claim_name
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


def build_pr_queue_snapshot(
    store: Store,
    repository: str,
    *,
    limit: int | None = MAX_QUEUE_ITEMS,
) -> dict[str, Any]:
    """Read the PR queue data needed by the dashboard Todo tab from ``store``."""
    repo = _validate_repository(repository, default=repository)
    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in store.all_pr_link_posters(repo):
        number = int(row["pr_number"])
        grouped.setdefault(number, []).append(row)

    claims = {int(row["number"]): row for row in store.pr_claims(repo)}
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

    ordered_entries: list[tuple[str, int, dict[str, Any], str]] = []
    for number, rows in grouped.items():
        poster = _earliest_poster(rows)
        shared_at = str(poster.get("ts") or "")
        ordered_entries.append((shared_at, number, poster, _latest_ts(rows)))
    ordered_entries.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)

    truncated = False
    if limit is not None and len(ordered_entries) > limit:
        ordered_entries = ordered_entries[:limit]
        truncated = True

    items: list[dict[str, Any]] = []
    for shared_at, number, poster, latest_shared_at in ordered_entries:
        poster_id = str(poster.get("discord_id") or "")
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


def parse_eval_input(raw_input: object, *, default_repository: str) -> dict[str, Any]:
    """Parse a Lens eval ``input`` field into either a ``pr_review`` or ``support`` spec."""
    if raw_input is None:
        raise ValueError("input is required")

    if isinstance(raw_input, list):
        # OpenAI-style messages list fallback: pick the last user message content.
        for item in reversed(raw_input):
            if isinstance(item, dict) and str(item.get("role") or "").lower() == "user":
                return parse_eval_input(item.get("content"), default_repository=default_repository)
        for item in reversed(raw_input):
            if isinstance(item, dict) and item.get("content") is not None:
                return parse_eval_input(item.get("content"), default_repository=default_repository)
        raise ValueError("input is required")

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
                return parse_eval_input(decoded, default_repository=default_repository)
        if structured is None:
            plain_text = stripped
    else:
        raise ValueError("input must be a non-empty string or JSON object")

    if structured is not None:
        pr_numbers = _extract_eval_pr_numbers(structured)
        if pr_numbers:
            repo = _validate_repository(structured.get("repository"), default=default_repository)
            content = ""
            for key in ("content", "message", "text"):
                val = structured.get(key)
                if isinstance(val, str) and val.strip():
                    content = val.strip()[:4000]
                    break
            history = ""
            for key in ("thread_history", "history"):
                val = structured.get(key)
                if isinstance(val, str) and val.strip():
                    history = val.strip()[:4000]
                    break
            raw_asks = structured.get("specific_asks")
            asks: list[str] = []
            if isinstance(raw_asks, list):
                asks = [str(a).strip()[:200] for a in raw_asks if isinstance(a, str) and a.strip()][:5]
            raw_thread = str(structured.get("thread_id") or "").strip()
            thread_id = raw_thread if raw_thread and len(raw_thread) <= 64 else f"eval-{pr_numbers[0]}"
            return {
                "mode": "pr_review",
                "repository": repo,
                "pr_numbers": pr_numbers,
                "content": content,
                "thread_history": history,
                "thread_id": thread_id,
                "specific_asks": asks,
            }

        question = ""
        for key in ("question", "content", "message", "text"):
            val = structured.get(key)
            if isinstance(val, str) and val.strip():
                question = val.strip()[:4000]
                break
        if not question:
            raise ValueError("input must include pr_number, pr_numbers, or a non-empty question/content")
        channel_id = str(structured.get("channel_id") or "eval-support").strip()[:64] or "eval-support"
        tier = str(structured.get("tier") or "").strip()[:32]
        return {
            "mode": "support",
            "question": question,
            "channel_id": channel_id,
            "tier": tier,
        }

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


def run_eval_request(
    parsed_input: Mapping[str, Any],
    *,
    config: Config | None,
    store: Store,
    default_repository: str,
) -> dict[str, Any]:
    """Execute one side-effect-free PR review or support eval through Aria's real pipeline."""
    mode = str(parsed_input.get("mode") or "")
    base_cfg = config if config is not None else _eval_fallback_config(default_repository)

    if mode == "pr_review":
        from aria.pr_review.citations import render_verdict_reply
        from aria.pr_review.review_agent import run_review_session
        from aria.pr_review.review_planner import (
            PRReviewOutcome,
            ReviewPlan,
            compose_consolidated_review,
        )

        repository = str(parsed_input.get("repository") or default_repository)
        pr_numbers = [int(n) for n in (parsed_input.get("pr_numbers") or ())]
        if not pr_numbers:
            raise ValueError("pr_numbers must not be empty")
        content = str(parsed_input.get("content") or "")
        history = str(parsed_input.get("thread_history") or "")
        thread_id = str(parsed_input.get("thread_id") or f"eval-{pr_numbers[0]}")
        specific_asks = tuple(str(a) for a in (parsed_input.get("specific_asks") or ()) if str(a).strip())

        eval_cfg = replace(
            base_cfg,
            github_repository=repository,
            review_dry_run=True,
            e2e_sandbox_enabled=False,
            review_maintainer_role_id=None,
            github_actor_token=None,
        )

        outcomes: list[PRReviewOutcome] = []
        eval_store = Store(":memory:")
        try:
            for number in pr_numbers:
                try:
                    result = run_review_session(
                        eval_cfg,
                        eval_store,
                        number,
                        thread_id,
                        mode="review",
                        history=history,
                        post_to_discord=False,
                        specific_asks=specific_asks,
                        total_prs_in_plan=len(pr_numbers),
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
                            reply=getattr(result, "reply", None)
                            if isinstance(getattr(result, "reply", None), dict)
                            else None,
                        )
                    )
        finally:
            eval_store.close()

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
        composed = compose_consolidated_review(eval_cfg, plan, outcomes)
        reply_text = (composed.text or "").strip()
        if not reply_text and len(outcomes) == 1 and outcomes[0].reply:
            reply_text = render_verdict_reply(outcomes[0].reply).strip()
        reply_text = discord_safe(redact_secrets(reply_text)).strip()

        verdict = _combined_eval_verdict(outcomes)
        all_ready = bool(outcomes) and all(o.status == "reviewed" and o.ready for o in outcomes)
        if not reply_text:
            reply_text = f"{verdict}." if verdict else "review did not produce a reply."

        output_obj: dict[str, Any] = {
            "verdict": verdict,
            "reply": reply_text,
            "ready": all_ready,
            "repository": repository,
            "pr_numbers": pr_numbers,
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
            "reply": reply_text,
            "ready": all_ready,
            "repository": repository,
            "pr_numbers": pr_numbers,
        }

    if mode == "support":
        from aria.support.support_agent import answer_support_question

        question = str(parsed_input.get("question") or "").strip()
        if not question:
            raise ValueError("input is required")
        channel_id = str(parsed_input.get("channel_id") or "eval-support")
        tier = str(parsed_input.get("tier") or "").strip()
        eval_cfg = replace(base_cfg, review_dry_run=True)
        route_info: dict[str, Any] = {
            "target": "aria-support",
            "intent": "support_question",
            "reason": "support_question",
            "source": "eval",
        }
        if tier:
            route_info["tier"] = tier

        outcome = answer_support_question(
            eval_cfg,
            channel_id,
            question,
            store=store,
            poster=lambda _ch, _text: "",
            bypass_cooldown=True,
            message_id=None,
            route_info=route_info,
        )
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

    try:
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
        if owned and inflight is not None:
            with _EVAL_INFLIGHT_LOCK:
                for key in dedupe_keys:
                    if _EVAL_INFLIGHT.get((store_scope, key)) is inflight:
                        _EVAL_INFLIGHT.pop((store_scope, key), None)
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
            return 200, build_pr_queue_snapshot(store, repo, limit=limit)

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
                return 200, {
                    "claim": {
                        "repository": repo.lower(),
                        "number": number,
                        "claimed_by": claimed_by,
                        "claimed_at": claimed_at,
                    }
                }
            repo = _validate_repository(
                _single_query_param(query, "repo"),
                default=default_repository,
            )
            released = store.release_pr_claim(repo, number)
            return 200, {
                "repository": repo.lower(),
                "number": number,
                "released": bool(released),
            }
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
