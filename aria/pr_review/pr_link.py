"""On-demand Discord PR linking when explicitly requested by a user.

Supports both direct mentions (e.g. ``@Aria link #59495``, ``@Aria link PR 59495``)
and the ``/link-pr`` slash command. Strictly on-demand: never sends proactive
notifications or DMs, keeps GitHub strictly read-only, and sanitizes all output
with ``discord_safe`` and ``redact_secrets``.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from datetime import datetime
from typing import Any
from urllib.parse import urlsplit

from aria.core import api as _api
from aria.core.config import Config, is_discord_id
from aria.core.schedule import UTC, iso
from aria.core.store import Store
from aria.pr_review.reviews import (
    asks_for_review,
    discord_safe,
    mentions_bot_in_text,
    redact_secrets,
    wants_recheck,
)

MAX_LINK_PRS = 5
_MAX_PR_NUMBER = 10_000_000

_CODE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_DISCORD_TOKEN_RE = re.compile(r"<(?:@!?|@&|#|a?:[A-Za-z0-9_]+:)[0-9]{1,22}>")
_URL_RE = re.compile(r"https?://[^\s<>`\"']+", re.IGNORECASE)
_URL_TRAILING_PUNCT = ".,;!?:)]}'\"`*_~"

_REVIEW_INTENT_RE = re.compile(r"(?i)\b(?:review|re-?review|recheck|re-?check|pre-?review)\b")
_LINK_VERB_RE = re.compile(
    r"(?i)(?:"
    r"\blink(?:ing)?\b"
    r"|\b(?:drop|share|post|send|fetch|grab|get|give\s+me|show)\s+(?:the\s+|a\s+)?(?:pr\s+|pull\s+request\s+)?links?\b"
    r"|\b(?:add|put|track)\b.{0,48}\b(?:to\s+(?:the\s+)?(?:todo|board|handoff|queue))\b"
    r")"
)
_ACCOUNT_LINK_RE = re.compile(
    r"(?i)\blink\s+(?:my|your|our|a)?\s*(?:github|discord)(?:\s+account)?\b"
)
_PULL_SHORTHAND_RE = re.compile(
    r"(?i)(?<![<A-Za-z0-9_/.\\-])pull/([1-9][0-9]{0,7})(?:/(?:files|commits|checks))?(?![A-Za-z0-9_/-]|\.[A-Za-z0-9_])"
)
_BARE_PR_RE = re.compile(
    r"(?i)(?<![<A-Za-z0-9_/#])(?:#|\b(?:prs?|pull(?:\s+requests?)?)\s*#?\s*)([1-9][0-9]{0,7})\b"
)
_AFTER_LINK_NUM_RE = re.compile(
    r"(?i)\blink\s+(?:the\s+)?(?:(?:prs?|pull(?:\s+requests?)?)\s*)?#?([1-9][0-9]{0,7})\b"
)
_PLAIN_INT_RE = re.compile(r"^[1-9][0-9]{0,7}$")


def _strip_code(text: str) -> str:
    return _INLINE_CODE_RE.sub(" ", _CODE_FENCE_RE.sub(" ", text or ""))


def _repo_patterns(repository: str) -> list[re.Pattern[str]]:
    owner, _, name = repository.partition("/")
    if not owner or not name:
        return []
    o, n = re.escape(owner), re.escape(name)
    return [
        re.compile(
            rf"(?i)(?<![A-Za-z0-9_/.\\@-])(?:www\.)?github\.com/{o}/{n}/pull/([1-9][0-9]{{0,7}})"
            r"(?:/(?:files|commits|checks))?(?![A-Za-z0-9_/-]|\.[A-Za-z0-9_])"
        ),
        re.compile(
            rf"(?i)(?<![A-Za-z0-9_/.\\-])(?:{o}/)?{n}/pull/([1-9][0-9]{{0,7}})"
            r"(?:/(?:files|commits|checks))?(?![A-Za-z0-9_/-]|\.[A-Za-z0-9_])"
        ),
        re.compile(rf"(?i)(?<![A-Za-z0-9_/.\\-])(?:{o}/)?{n}#([1-9][0-9]{{0,7}})\b"),
    ]


def _extract_from_text(
    text: str,
    repository: str,
    *,
    allow_plain_int: bool = False,
    allow_after_link_int: bool = False,
) -> list[int]:
    raw = str(text or "").strip()
    if not raw:
        return []
    if allow_plain_int and _PLAIN_INT_RE.fullmatch(raw):
        num = int(raw)
        return [num] if 1 <= num <= _MAX_PR_NUMBER else []

    cleaned_input = _DISCORD_TOKEN_RE.sub(" ", _strip_code(raw))
    hits: list[tuple[int, int]] = []
    mask_chars = list(cleaned_input)

    for match in _URL_RE.finditer(cleaned_input):
        cleaned_url = match.group(0).rstrip(_URL_TRAILING_PUNCT)
        end = match.start() + len(cleaned_url)
        for idx in range(match.start(), end):
            mask_chars[idx] = " "
        try:
            parsed = urlsplit(cleaned_url)
        except ValueError:
            continue
        host = (parsed.hostname or "").lower()
        if parsed.scheme not in {"http", "https"} or host not in {"github.com", "www.github.com"}:
            continue
        if parsed.username or parsed.password:
            continue
        path_match = re.fullmatch(r"/([^/]+/[^/]+)/pull/([1-9][0-9]{0,7})(?:/.*)?", parsed.path)
        if path_match and path_match.group(1).lower() == repository.lower():
            num = int(path_match.group(2))
            if 1 <= num <= _MAX_PR_NUMBER:
                hits.append((match.start(), num))

    masked = "".join(mask_chars)
    for pattern in _repo_patterns(repository):
        for match in pattern.finditer(masked):
            num = int(match.group(1))
            if 1 <= num <= _MAX_PR_NUMBER:
                hits.append((match.start(), num))
    for pattern in (_PULL_SHORTHAND_RE, _BARE_PR_RE):
        for match in pattern.finditer(masked):
            num = int(match.group(1))
            if 1 <= num <= _MAX_PR_NUMBER:
                hits.append((match.start(), num))
    if allow_after_link_int:
        for match in _AFTER_LINK_NUM_RE.finditer(masked):
            num = int(match.group(1))
            if 1 <= num <= _MAX_PR_NUMBER:
                hits.append((match.start(), num))

    hits.sort(key=lambda item: item[0])
    out: list[int] = []
    for _pos, num in hits:
        if num not in out:
            out.append(num)
            if len(out) >= MAX_LINK_PRS:
                break
    return out


def extract_pr_numbers_for_link(
    message_or_text: dict | str,
    repository: str,
    *,
    allow_plain_int: bool = False,
) -> list[int]:
    """Extract ordered unique PR numbers from a Discord message dict or raw input string."""
    if isinstance(message_or_text, str):
        return _extract_from_text(
            message_or_text,
            repository,
            allow_plain_int=allow_plain_int,
            allow_after_link_int=True,
        )

    if not isinstance(message_or_text, dict):
        return []
    parts = [str(message_or_text.get("content") or "")]
    for embed in message_or_text.get("embeds") or ():
        if isinstance(embed, dict):
            for key in ("url", "title", "description"):
                if embed.get(key):
                    parts.append(str(embed[key]))
    nums = _extract_from_text(
        "\n".join(parts),
        repository,
        allow_plain_int=allow_plain_int,
        allow_after_link_int=True,
    )
    if nums:
        return nums

    referenced = message_or_text.get("referenced_message")
    if isinstance(referenced, dict):
        ref_parts = [str(referenced.get("content") or "")]
        for embed in referenced.get("embeds") or ():
            if isinstance(embed, dict):
                for key in ("url", "title", "description"):
                    if embed.get(key):
                        ref_parts.append(str(embed[key]))
        return _extract_from_text(
            "\n".join(ref_parts),
            repository,
            allow_plain_int=False,
            allow_after_link_int=False,
        )
    return []


def is_pr_link_request(config: Config, message: dict) -> bool:
    """True only when a non-bot user explicitly asks Aria in a guild message to link PR(s)."""
    if not isinstance(message, dict):
        return False
    author = message.get("author") or {}
    if author.get("bot") or message.get("webhook_id"):
        return False
    if (
        message.get("channel_type") == 1
        or message.get("is_dm")
        or ("guild_id" in message and not str(message.get("guild_id") or "").strip())
    ):
        return False
    if not mentions_bot_in_text(config, message):
        return False

    content = str(message.get("content") or "")
    cleaned = _DISCORD_TOKEN_RE.sub(" ", _strip_code(content)).strip()
    if not cleaned:
        return False

    if asks_for_review(cleaned) or wants_recheck(cleaned) or _REVIEW_INTENT_RE.search(cleaned):
        return False
    if not _LINK_VERB_RE.search(cleaned):
        return False

    numbers = extract_pr_numbers_for_link(message, config.github_repository)
    if not numbers:
        return False
    if _ACCOUNT_LINK_RE.search(cleaned) and not numbers:
        return False
    return True


def _is_not_found_error(error: Exception) -> bool:
    cause = getattr(error, "__cause__", None)
    for err in (error, cause):
        if getattr(err, "code", None) in {404, 410}:
            return True
    text = str(error)
    return "HTTP 404" in text or "HTTP 410" in text


def _pr_state_label(payload: dict[str, Any]) -> str:
    if payload.get("merged"):
        return "merged"
    if payload.get("draft"):
        return "draft"
    state = str(payload.get("state") or "").strip().lower()
    if state in {"open", "closed"}:
        return state
    return ""


def fetch_pr_link_info(
    repository: str,
    number: int,
    token: str | None,
    *,
    pr_fetcher: Callable[[str, int, str | None], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Read-only GitHub PR lookup for formatting a Discord link reply."""
    url = f"https://github.com/{repository}/pull/{number}"
    fetcher = pr_fetcher or _api.fetch_pull_request
    try:
        payload = fetcher(repository, number, token)
    except Exception as err:
        if _is_not_found_error(err):
            return {"number": number, "url": url, "status": "not_found", "title": "", "state": ""}
        logging.warning("PR link metadata lookup failed for %s#%s: %s", repository, number, err)
        return {"number": number, "url": url, "status": "error", "title": "", "state": ""}
    if not isinstance(payload, dict):
        return {"number": number, "url": url, "status": "error", "title": "", "state": ""}
    raw_title = discord_safe(redact_secrets(str(payload.get("title") or "")))
    title = " ".join(raw_title.split()).strip()
    if len(title) > 140:
        title = title[:137].rstrip() + "..."
    return {
        "number": number,
        "url": url,
        "status": "found",
        "title": title,
        "state": _pr_state_label(payload),
    }


def format_pr_link_reply(repository: str, results: list[dict[str, Any]]) -> str:
    """Format sanitized clickable Discord PR link line(s)."""
    lines: list[str] = []
    for item in results:
        number = int(item["number"])
        url = str(item["url"])
        status = str(item.get("status") or "")
        if status == "not_found":
            lines.append(f"Couldn't find PR #{number} in {repository}.")
            continue
        state = str(item.get("state") or "")
        title = str(item.get("title") or "")
        header = f"PR #{number}"
        if state:
            header += f" ({state})"
        if title:
            header += f" - {title}"
        lines.append(f"{header}\n{url}")
    reply = "\n".join(lines).strip()
    return discord_safe(redact_secrets(reply))


def resolve_and_record_pr_links(
    config: Config,
    store: Store | None,
    numbers: list[int],
    *,
    discord_id: str,
    message_id: str = "",
    channel_id: str = "",
    message_text: str = "",
    source: str = "discord_link_request",
    pr_fetcher: Callable[[str, int, str | None], dict[str, Any]] | None = None,
    now: datetime | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Fetch PR metadata, record valid PRs for the Todo board, and return the formatted reply."""
    repo = config.github_repository
    moment = now or datetime.now(UTC)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    ts_iso = iso(moment)

    results: list[dict[str, Any]] = []
    for number in numbers[:MAX_LINK_PRS]:
        info = fetch_pr_link_info(repo, number, config.github_token, pr_fetcher=pr_fetcher)
        results.append(info)
        if store is None or info["status"] == "not_found":
            continue
        recorded_link = False
        if is_discord_id(discord_id) and is_discord_id(message_id):
            recorded_link = store.record_pr_link_poster(
                repo,
                number,
                discord_id,
                message_id,
                ts_iso,
                message_text=(message_text or "")[:500],
                source=source,
                channel_id=channel_id if is_discord_id(channel_id) else "",
            )
            # Even if the exact (repo, pr, message_id) already existed, it is on the board.
            if not recorded_link and store.has_pr_link_poster_message(repo, number, message_id):
                recorded_link = True
        if not recorded_link:
            try:
                store.upsert_pr_todo_card(
                    repo,
                    number,
                    source="manual",
                    updated_at=ts_iso,
                )
            except Exception:
                logging.warning("Could not persist PR #%s to Todo board", number, exc_info=True)

    return format_pr_link_reply(repo, results), results


def handle_pr_link_request(
    config: Config,
    store: Store | None,
    message: dict,
    *,
    pr_fetcher: Callable[[str, int, str | None], dict[str, Any]] | None = None,
    message_poster: Callable[..., dict[str, Any]] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Handle an explicit ``@Aria link #N`` Discord mention in a channel or thread."""
    channel_id = str(message.get("channel_id") or "").strip()
    message_id = str(message.get("id") or "").strip()
    author_id = str((message.get("author") or {}).get("id") or "").strip()
    if not channel_id:
        return {"status": "ignored", "reason": "missing_channel"}

    if store is not None and is_discord_id(message_id):
        try:
            if store.has_support_reply(message_id):
                return {"status": "ignored", "reason": "already_replied"}
        except Exception:
            logging.warning("Could not check reply dedupe for PR link message %s", message_id)

    numbers = extract_pr_numbers_for_link(message, config.github_repository)
    if not numbers:
        return {"status": "ignored", "reason": "no_pr_numbers"}

    moment = now or datetime.now(UTC)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    ts_iso = iso(moment)

    reply_text, results = resolve_and_record_pr_links(
        config,
        store,
        numbers,
        discord_id=author_id,
        message_id=message_id,
        channel_id=channel_id,
        message_text=str(message.get("content") or ""),
        source="discord_link_request",
        pr_fetcher=pr_fetcher,
        now=moment,
    )
    if not reply_text:
        return {"status": "ignored", "reason": "empty_reply"}

    poster = message_poster or _api.post_message
    msg_payload: dict[str, Any] = {
        "content": reply_text,
        "allowed_mentions": {"parse": []},
    }
    if is_discord_id(message_id):
        msg_payload["message_reference"] = {
            "message_id": message_id,
            "fail_if_not_exists": False,
        }
    receipt = poster(channel_id, config.discord_token, msg_payload)
    posted_id = str(receipt.get("id") or "") if isinstance(receipt, dict) else ""

    if store is not None and is_discord_id(message_id):
        try:
            store.record_support_reply(
                message_id,
                channel_id,
                action="pr_link",
                posted_message_id=posted_id,
                replied_at=ts_iso,
            )
        except Exception:
            logging.warning("Could not record PR link reply dedupe for message %s", message_id)

    return {
        "status": "replied",
        "numbers": numbers,
        "results": results,
        "content": reply_text,
        "posted_message_id": posted_id,
    }
