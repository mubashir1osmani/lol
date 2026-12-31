"""Discord OAuth2 member verification bot-side helpers and admin slash commands.

Pure stdlib only so offline tests run with zero third-party packages.
Never posts or modifies roles automatically on startup; all actions are opt-in
via admin-only slash commands or explicit authenticated internal API calls.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import re
import statistics
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any
from urllib.error import HTTPError

from aria.core.api import (
    TransientAPIError,
    add_member_role,
    fetch_guild_members,
    post_message,
    remove_member_role,
)
from aria.core.config import Config, is_discord_id
from aria.core.insights import target_guild_id
from aria.core.schedule import parse_time
from aria.core.store import Store
from aria.pr_review.reviews import redact_secrets

_PERM_ADMINISTRATOR = 1 << 3
_PERM_MANAGE_GUILD = 1 << 5
_ADMIN_PERMISSION_MASK = _PERM_ADMINISTRATOR | _PERM_MANAGE_GUILD

VERIFY_PANEL_SLASH_COMMANDS: list[dict[str, Any]] = [
    {
        "name": "post-verify-panel",
        "description": "Post the member verification embed and Verify button in this channel",
        "type": 1,
        "dm_permission": False,
        "default_member_permissions": str(_PERM_ADMINISTRATOR),
    },
]

GRANDFATHER_SLASH_COMMANDS: list[dict[str, Any]] = [
    {
        "name": "grandfather-verified-role",
        "description": "Inspect or grant the Verified role to existing server members",
        "type": 1,
        "dm_permission": False,
        "default_member_permissions": str(_PERM_ADMINISTRATOR),
        "options": [
            {
                "type": 5,
                "name": "dry_run",
                "description": "Preview counts without assigning roles (defaults to true)",
                "required": False,
            },
        ],
    },
]

DEFAULT_GRANDFATHER_PACE_SECONDS = 0.35


def is_server_admin(payload: dict[str, Any]) -> bool:
    """True when the invoker has Administrator or Manage Server permissions."""
    member = payload.get("member") or {}
    raw = member.get("permissions")
    if raw is None:
        return False
    if hasattr(raw, "value"):
        raw = raw.value
    try:
        bits = int(raw)
    except (TypeError, ValueError):
        return False
    return bool(bits & _ADMIN_PERMISSION_MASK)


def verify_slash_commands(config: Config) -> list[dict[str, Any]]:
    """Return opt-in member verification slash commands configured for this guild."""
    commands: list[dict[str, Any]] = []
    if config.discord_verify_panel_enabled:
        commands.extend(VERIFY_PANEL_SLASH_COMMANDS)
    if config.discord_grandfather_enabled:
        commands.extend(GRANDFATHER_SLASH_COMMANDS)
    return commands


_EMOJI_NAME_RE = re.compile(r"^[\w]{1,32}$")
_VERIFY_PANEL_EMOJI_KEYWORDS: tuple[tuple[str, ...], ...] = (
    ("litellm",),
    ("berri",),
    ("train",),
    ("aria",),
    ("verify", "verified"),
)


@dataclass(frozen=True)
class GuildEmoji:
    """Normalized custom guild emoji suitable for button components."""

    name: str
    id: str
    animated: bool = False

    def __str__(self) -> str:
        prefix = "a" if self.animated else ""
        return f"<{prefix}:{self.name}:{self.id}>"

    def to_component_emoji(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "animated": self.animated}


def _emoji_priority(name: str) -> int:
    lower = name.casefold()
    for rank, keywords in enumerate(_VERIFY_PANEL_EMOJI_KEYWORDS):
        if any(keyword in lower for keyword in keywords):
            return rank
    return len(_VERIFY_PANEL_EMOJI_KEYWORDS)


def _extract_guild_emojis(raw_emojis: Iterable[Any] | None) -> list[GuildEmoji]:
    found: list[GuildEmoji] = []
    seen_ids: set[str] = set()
    for item in raw_emojis or ():
        if isinstance(item, GuildEmoji):
            name, emoji_id, animated, available = item.name, item.id, item.animated, True
        elif isinstance(item, dict):
            available = item.get("available", True) is not False
            name = item.get("name")
            emoji_id = item.get("id")
            animated = bool(item.get("animated", False))
        else:
            available = getattr(item, "available", True) is not False
            name = getattr(item, "name", None)
            emoji_id = getattr(item, "id", None)
            animated = bool(getattr(item, "animated", False))
        if not available:
            continue
        if not isinstance(name, str) or not _EMOJI_NAME_RE.fullmatch(name):
            continue
        if emoji_id is None:
            continue
        eid = str(emoji_id)
        if not is_discord_id(eid) or eid in seen_ids:
            continue
        seen_ids.add(eid)
        found.append(GuildEmoji(name=name, id=eid, animated=animated))
    return found


def select_verify_panel_emojis(
    guild: Any = None,
    *,
    emojis: Iterable[Any] | None = None,
    limit: int = 3,
) -> list[GuildEmoji]:
    """Select up to ``limit`` custom emojis, prioritizing LiteLLM server emojis."""
    if limit <= 0:
        return []
    source = emojis if emojis is not None else (getattr(guild, "emojis", ()) if guild is not None else ())
    normalized = _extract_guild_emojis(source)
    ranked = sorted(
        enumerate(normalized),
        key=lambda pair: (_emoji_priority(pair[1].name), pair[0]),
    )
    return [emoji for _idx, emoji in ranked[:limit]]


def _resolve_guild_emojis(guild: Any, *, loop: Any = None) -> list[Any]:
    """Return custom emojis from ``guild.emojis``, lazily fetching when the cache is empty."""
    if guild is None:
        return []
    direct = list(getattr(guild, "emojis", ()) or ())
    if direct:
        return direct
    fetch_fn = getattr(guild, "fetch_emojis", None)
    if not callable(fetch_fn):
        return []
    try:
        if loop is not None and loop.is_running():
            async def _run() -> Any:
                result = fetch_fn()
                if inspect.isawaitable(result):
                    return await result
                return result

            return list(asyncio.run_coroutine_threadsafe(_run(), loop).result(timeout=10) or ())
        result = fetch_fn()
        if inspect.isawaitable(result):
            return list(asyncio.run(result) or ())
        return list(result or ())
    except Exception as err:
        logging.warning("Could not fetch emojis for verify panel: %s", redact_secrets(str(err)))
        return []


def build_verify_panel_message(
    verify_url: str,
    *,
    guild: Any = None,
    emojis: Iterable[Any] | None = None,
) -> dict[str, Any]:
    """Build the `#verify` embed + Link Button payload (zero mentions)."""
    url = (verify_url or "").strip()
    if not url or not url.startswith(("https://", "http://localhost", "http://127.0.0.1")):
        raise ValueError("verify_url must be an https URL")

    selected = select_verify_panel_emojis(guild, emojis=emojis, limit=1)
    title = "Verify to join the LiteLLM Discord"
    description = (
        "Welcome to the LiteLLM community! Click **Verify** below to complete a quick "
        "one-step verification and unlock the rest of the server."
    )

    button: dict[str, Any] = {
        "type": 2,
        "style": 5,
        "label": "Verify",
        "url": url,
    }
    if selected and _emoji_priority(selected[0].name) < len(_VERIFY_PANEL_EMOJI_KEYWORDS):
        button["emoji"] = selected[0].to_component_emoji()

    return {
        "embeds": [
            {
                "title": title,
                "description": description,
                "color": 0x2563EB,
            }
        ],
        "components": [
            {
                "type": 1,
                "components": [button],
            }
        ],
        "allowed_mentions": {"parse": []},
    }


def post_verify_panel(
    config: Config,
    channel_id: str,
    *,
    guild: Any = None,
    loop: Any = None,
    post_message_fn: Callable[[str, str, dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Post the verification panel embed + link button into ``channel_id``."""
    if not is_discord_id(channel_id):
        raise ValueError("Invalid Discord channel ID")
    if not config.discord_verify_url:
        raise ValueError("Verification URL is not configured")
    resolved_emojis = _resolve_guild_emojis(guild, loop=loop) if guild is not None else None
    payload = build_verify_panel_message(
        config.discord_verify_url,
        guild=guild,
        emojis=resolved_emojis,
    )
    sender = post_message_fn or post_message
    return sender(channel_id, config.discord_token, payload)


def _is_http_404(err: BaseException) -> bool:
    if isinstance(err, HTTPError) and err.code == 404:
        return True
    cause = getattr(err, "__cause__", None)
    if isinstance(cause, HTTPError) and cause.code == 404:
        return True
    return "HTTP 404" in str(err)


def _extract_http_code(err: BaseException, *, default: int = 502) -> int:
    if isinstance(err, HTTPError):
        return int(err.code)
    cause = getattr(err, "__cause__", None)
    if isinstance(cause, HTTPError):
        return int(cause.code)
    msg = str(err)
    match = re.search(r"HTTP (\d{3})", msg)
    if match:
        return int(match.group(1))
    return default


def _extract_member_role_ids(member: Any) -> set[str]:
    """Return normalized role ID strings from a discord.Member-like object or dict."""
    raw_roles = (
        member.get("roles")
        if isinstance(member, dict)
        else getattr(member, "roles", None)
    )
    role_ids: set[str] = set()
    for role in raw_roles or ():
        if role is None:
            continue
        if isinstance(role, dict):
            rid = role.get("id")
        elif hasattr(role, "id"):
            rid = getattr(role, "id", None)
        else:
            rid = role
        if rid is not None:
            text = str(rid).strip()
            if text:
                role_ids.add(text)
    return role_ids


def assign_unverified_role_on_join(
    config: Config,
    member: Any,
    *,
    add_role_fn: Callable[[str, str, str, str], None] | None = None,
) -> dict[str, Any]:
    """Assign ``DISCORD_UNVERIFIED_ROLE_ID`` to a joining non-bot member when configured.

    No-op whenever ``DISCORD_UNVERIFIED_ROLE_ID`` is unset/empty, the member is
    a bot, belongs to a different guild, already has ``Verified``, or already
    has ``Unverified``. Never raises on Discord API errors.
    """
    unverified_role_id = (config.discord_unverified_role_id or "").strip()
    if not unverified_role_id:
        return {"status": "disabled"}
    guild_id = (config.discord_guild_id or "").strip()
    if not is_discord_id(guild_id):
        return {"status": "skipped", "reason": "no_guild"}
    if not is_discord_id(unverified_role_id):
        return {"status": "skipped", "reason": "invalid_role"}
    verified_role_id = (config.discord_verified_role_id or "").strip()
    if verified_role_id and unverified_role_id == verified_role_id:
        return {"status": "skipped", "reason": "same_as_verified_role"}
    if member is None:
        return {"status": "skipped", "reason": "no_member"}

    guild = member.get("guild") if isinstance(member, dict) else getattr(member, "guild", None)
    member_guild_id = str(
        (guild.get("id") if isinstance(guild, dict) else getattr(guild, "id", None)) or ""
    ).strip()
    if not member_guild_id or member_guild_id != guild_id:
        return {"status": "skipped", "reason": "wrong_guild"}

    is_bot = bool(member.get("bot")) if isinstance(member, dict) else bool(getattr(member, "bot", False))
    if is_bot:
        return {"status": "skipped", "reason": "bot"}

    user_id = str(
        (member.get("id") if isinstance(member, dict) else getattr(member, "id", None)) or ""
    ).strip()
    if not is_discord_id(user_id):
        return {"status": "skipped", "reason": "invalid_user"}

    role_ids = _extract_member_role_ids(member)
    if verified_role_id and verified_role_id in role_ids:
        return {"status": "skipped", "reason": "already_verified"}
    if unverified_role_id in role_ids:
        return {"status": "skipped", "reason": "already_unverified"}

    if not config.discord_token:
        return {"status": "skipped", "reason": "no_token"}

    assigner = add_role_fn or add_member_role
    try:
        assigner(guild_id, user_id, unverified_role_id, config.discord_token)
        logging.info(
            "Assigned Unverified role %s to joining member %s in guild %s",
            unverified_role_id,
            user_id,
            guild_id,
        )
        return {"status": "assigned", "http_status": 204, "detail": ""}
    except TransientAPIError as err:
        detail = redact_secrets(str(err))
        logging.warning(
            "Transient Discord error assigning Unverified role %s to user %s in guild %s: %s",
            unverified_role_id,
            user_id,
            guild_id,
            detail,
        )
        return {"status": "error", "http_status": 503, "detail": detail[:200]}
    except Exception as err:
        msg = redact_secrets(str(err))
        if _is_http_404(err):
            logging.info(
                "User %s left guild %s before Unverified role %s could be assigned (404)",
                user_id,
                guild_id,
                unverified_role_id,
            )
            return {"status": "not_in_guild", "http_status": 404, "detail": ""}
        code = _extract_http_code(err)
        logging.warning(
            "Failed to assign Unverified role %s to user %s in guild %s (HTTP %s): %s",
            unverified_role_id,
            user_id,
            guild_id,
            code,
            msg,
        )
        return {"status": "error", "http_status": code, "detail": msg[:200]}


def remove_unverified_role(
    guild_id: str,
    user_id: str,
    unverified_role_id: str | None,
    token: str,
    *,
    remove_role_fn: Callable[[str, str, str, str], None] | None = None,
) -> dict[str, Any]:
    """Best-effort removal of ``DISCORD_UNVERIFIED_ROLE_ID`` via bot REST API.

    Gracefully ignores 404 / role-not-present and logs any 403 or other Discord
    error without raising so verification never fails on cleanup.
    """
    role_id = (unverified_role_id or "").strip()
    if not role_id:
        return {"status": "skipped", "http_status": 0, "detail": ""}
    if not (is_discord_id(guild_id) and is_discord_id(user_id) and is_discord_id(role_id)):
        raise ValueError("Invalid Discord guild, user, or role ID")
    if not token:
        raise ValueError("DISCORD_BOT_TOKEN is required to remove roles")

    remover = remove_role_fn or remove_member_role
    try:
        remover(guild_id, user_id, role_id, token)
        return {"status": "removed", "http_status": 204, "detail": ""}
    except TransientAPIError as err:
        detail = redact_secrets(str(err))
        logging.warning(
            "Transient Discord error removing Unverified role %s from user %s in guild %s: %s",
            role_id,
            user_id,
            guild_id,
            detail,
        )
        return {"status": "error", "http_status": 503, "detail": detail[:200]}
    except Exception as err:
        msg = redact_secrets(str(err))
        if _is_http_404(err):
            logging.info(
                "Unverified role %s or user %s not present in guild %s during removal (404); ignoring",
                role_id,
                user_id,
                guild_id,
            )
            return {"status": "not_present", "http_status": 404, "detail": ""}
        code = _extract_http_code(err)
        logging.warning(
            "Failed to remove Unverified role %s from user %s in guild %s (HTTP %s): %s",
            role_id,
            user_id,
            guild_id,
            code,
            msg,
        )
        return {"status": "error", "http_status": code, "detail": msg[:200]}


def assign_verified_role(
    guild_id: str,
    user_id: str,
    role_id: str,
    token: str,
    *,
    unverified_role_id: str | None = None,
    add_role_fn: Callable[[str, str, str, str], None] | None = None,
    remove_role_fn: Callable[[str, str, str, str], None] | None = None,
) -> dict[str, Any]:
    """Assign the configured Verified role via bot REST API with structured error handling.

    When ``unverified_role_id`` is configured (and distinct from ``role_id``),
    also removes ``unverified_role_id`` best-effort after granting ``Verified``.
    """
    if not (is_discord_id(guild_id) and is_discord_id(user_id) and is_discord_id(role_id)):
        raise ValueError("Invalid Discord guild, user, or role ID")
    if not token:
        raise ValueError("DISCORD_BOT_TOKEN is required to assign roles")
    assigner = add_role_fn or add_member_role
    try:
        assigner(guild_id, user_id, role_id, token)
    except TransientAPIError as err:
        detail = redact_secrets(str(err))
        logging.warning(
            "Transient Discord error assigning Verified role to user %s in guild %s: %s",
            user_id,
            guild_id,
            detail,
        )
        return {"status": "error", "http_status": 503, "detail": detail[:200]}
    except RuntimeError as err:
        cause = getattr(err, "__cause__", None)
        http_code = cause.code if isinstance(cause, HTTPError) else None
        msg = redact_secrets(str(err))
        if http_code == 404 or "HTTP 404" in msg:
            logging.info(
                "User %s is not in guild %s yet when assigning Verified role (404)",
                user_id,
                guild_id,
            )
            return {
                "status": "not_in_guild",
                "http_status": 404,
                "detail": "Member is not in the Discord server yet.",
            }
        code = http_code or (403 if "HTTP 403" in msg else 502)
        logging.warning(
            "Failed to assign Verified role to user %s in guild %s (HTTP %s): %s",
            user_id,
            guild_id,
            code,
            msg,
        )
        return {"status": "error", "http_status": code, "detail": msg[:200]}

    result: dict[str, Any] = {"status": "assigned", "http_status": 204, "detail": ""}
    clean_unverified = (unverified_role_id or "").strip()
    if clean_unverified and is_discord_id(clean_unverified) and clean_unverified != role_id:
        result["unverified_role_removal"] = remove_unverified_role(
            guild_id,
            user_id,
            clean_unverified,
            token,
            remove_role_fn=remove_role_fn,
        )
    return result


def grandfather_verified_role(
    config: Config,
    *,
    dry_run: bool = True,
    fetch_members_fn: Callable[[str, str], list[dict[str, Any]]] | None = None,
    add_role_fn: Callable[[str, str, str, str], None] | None = None,
    remove_role_fn: Callable[[str, str, str, str], None] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    pace_seconds: float = DEFAULT_GRANDFATHER_PACE_SECONDS,
) -> dict[str, Any]:
    """Inspect or grant the Verified role to existing non-bot guild members."""
    guild_id = config.discord_guild_id or ""
    role_id = config.discord_verified_role_id or ""
    if not is_discord_id(guild_id):
        raise ValueError("DISCORD_GUILD_ID is not configured")
    if not is_discord_id(role_id):
        raise ValueError("DISCORD_VERIFIED_ROLE_ID is not configured")

    raw_unverified = (config.discord_unverified_role_id or "").strip()
    unverified_role_id = (
        raw_unverified
        if is_discord_id(raw_unverified) and raw_unverified != role_id
        else ""
    )

    fetcher = fetch_members_fn or fetch_guild_members
    assigner = add_role_fn or add_member_role
    remover = remove_role_fn or remove_member_role
    sleeper = sleep_fn or time.sleep
    pace = max(0.0, float(pace_seconds))

    members = fetcher(guild_id, config.discord_token)
    scanned = 0
    bots_skipped = 0
    already_verified = 0
    eligible_members: list[tuple[str, bool]] = []

    for member in members:
        if not isinstance(member, dict):
            continue
        user = member.get("user") if isinstance(member.get("user"), dict) else {}
        uid = str(user.get("id") or "").strip()
        if not is_discord_id(uid):
            continue
        scanned += 1
        if user.get("bot"):
            bots_skipped += 1
            continue
        raw_roles = member.get("roles") or []
        role_set = {str(r) for r in raw_roles if r is not None}
        if role_id in role_set:
            already_verified += 1
            continue
        has_unverified = bool(unverified_role_id and unverified_role_id in role_set)
        eligible_members.append((uid, has_unverified))

    granted = 0
    failed = 0
    not_found = 0
    unverified_removed = 0
    unverified_remove_failed = 0

    if not dry_run:
        for idx, (uid, has_unverified) in enumerate(eligible_members):
            if idx > 0 and pace > 0:
                sleeper(pace)
            granted_this = False
            try:
                assigner(guild_id, uid, role_id, config.discord_token)
                granted += 1
                granted_this = True
            except TransientAPIError as err:
                wait = err.retry_after if err.retry_after is not None else max(1.0, pace * 2)
                sleeper(min(max(0.1, float(wait)), 15.0))
                try:
                    assigner(guild_id, uid, role_id, config.discord_token)
                    granted += 1
                    granted_this = True
                except Exception as retry_err:
                    logging.warning(
                        "Grandfather Verified role retry failed for user %s: %s",
                        uid,
                        redact_secrets(str(retry_err)),
                    )
                    failed += 1
            except RuntimeError as err:
                cause = getattr(err, "__cause__", None)
                msg = redact_secrets(str(err))
                if (isinstance(cause, HTTPError) and cause.code == 404) or "HTTP 404" in msg:
                    not_found += 1
                else:
                    logging.warning(
                        "Grandfather Verified role failed for user %s: %s",
                        uid,
                        msg,
                    )
                    failed += 1

            if granted_this and has_unverified and unverified_role_id:
                if pace > 0:
                    sleeper(pace)
                try:
                    remover(guild_id, uid, unverified_role_id, config.discord_token)
                    unverified_removed += 1
                except TransientAPIError as err:
                    wait = err.retry_after if err.retry_after is not None else max(1.0, pace * 2)
                    sleeper(min(max(0.1, float(wait)), 15.0))
                    try:
                        remover(guild_id, uid, unverified_role_id, config.discord_token)
                        unverified_removed += 1
                    except Exception as retry_err:
                        if not _is_http_404(retry_err):
                            logging.warning(
                                "Grandfather Unverified role removal retry failed for user %s: %s",
                                uid,
                                redact_secrets(str(retry_err)),
                            )
                            unverified_remove_failed += 1
                except Exception as err:
                    if not _is_http_404(err):
                        logging.warning(
                            "Grandfather Unverified role removal failed for user %s: %s",
                            uid,
                            redact_secrets(str(err)),
                        )
                        unverified_remove_failed += 1

    return {
        "dry_run": bool(dry_run),
        "guild_id": guild_id,
        "role_id": role_id,
        "scanned": scanned,
        "bots_skipped": bots_skipped,
        "already_verified": already_verified,
        "eligible": len(eligible_members),
        "granted": granted,
        "not_found": not_found,
        "failed": failed,
        "unverified_removed": unverified_removed,
        "unverified_remove_failed": unverified_remove_failed,
    }


def format_grandfather_summary(result: dict[str, Any]) -> str:
    """Format a concise ephemeral summary reply for `/grandfather-verified-role`."""
    scanned = int(result.get("scanned", 0))
    bots = int(result.get("bots_skipped", 0))
    already = int(result.get("already_verified", 0))
    eligible = int(result.get("eligible", 0))
    if result.get("dry_run", True):
        return (
            f"Grandfather dry run complete.\n"
            f"- Members scanned: {scanned} (bots skipped: {bots})\n"
            f"- Already have Verified role: {already}\n"
            f"- Eligible to grant Verified role: {eligible}\n"
            f"No roles were modified. Run `/grandfather-verified-role dry_run:False` to apply."
        )
    granted = int(result.get("granted", 0))
    not_found = int(result.get("not_found", 0))
    failed = int(result.get("failed", 0))
    unverified_removed = int(result.get("unverified_removed", 0))
    unverified_remove_failed = int(result.get("unverified_remove_failed", 0))
    lines = [
        "Grandfather Verified role complete.",
        f"- Members scanned: {scanned} (bots skipped: {bots})",
        f"- Already had Verified role: {already}",
        f"- Granted Verified role: {granted}/{eligible}",
    ]
    if unverified_removed:
        lines.append(f"- Removed Unverified role: {unverified_removed}")
    if unverified_remove_failed:
        lines.append(f"- Failed to remove Unverified role: {unverified_remove_failed}")
    if not_found:
        lines.append(f"- Left server during run (404): {not_found}")
    if failed:
        lines.append(f"- Failed (check bot role position / Manage Roles permission): {failed}")
    return "\n".join(lines)


DEFAULT_VERIFICATION_METRICS_DAYS = 30
MIN_VERIFICATION_METRICS_DAYS = 1
MAX_VERIFICATION_METRICS_DAYS = 365
_POSITIVE_INT_RE = re.compile(r"^[1-9][0-9]*$")


def parse_verification_metrics_days(
    raw: str | int | None,
    *,
    default: int | None = DEFAULT_VERIFICATION_METRICS_DAYS,
) -> int | None:
    """Parse ``days`` filter for verification funnel metrics (``1..365`` or ``'all'``)."""
    if raw is None:
        return default
    if isinstance(raw, bool):
        raise ValueError(
            f"days must be 'all' or an integer between {MIN_VERIFICATION_METRICS_DAYS} and {MAX_VERIFICATION_METRICS_DAYS}"
        )
    if isinstance(raw, int):
        value = raw
    else:
        text = str(raw).strip().lower()
        if not text:
            return default
        if text == "all":
            return None
        if not _POSITIVE_INT_RE.fullmatch(text):
            raise ValueError(
                f"days must be 'all' or an integer between {MIN_VERIFICATION_METRICS_DAYS} and {MAX_VERIFICATION_METRICS_DAYS}"
            )
        value = int(text)
    if not MIN_VERIFICATION_METRICS_DAYS <= value <= MAX_VERIFICATION_METRICS_DAYS:
        raise ValueError(
            f"days must be 'all' or an integer between {MIN_VERIFICATION_METRICS_DAYS} and {MAX_VERIFICATION_METRICS_DAYS}"
        )
    return value


def _utc_moment(now: datetime | None = None) -> datetime:
    moment = now or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _safe_parse_utc(raw: str | None) -> datetime | None:
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        return parse_time(text)
    except ValueError:
        try:
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)


def record_verification_join_event(
    config: Config,
    store: Store | None,
    member: Any,
    *,
    unverified_result: Mapping[str, Any] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Record a human guild member join for verification funnel tracking."""
    if store is None or member is None:
        return {"recorded": False, "reason": "no_store_or_member"}
    is_bot = bool(member.get("bot")) if isinstance(member, dict) else bool(getattr(member, "bot", False))
    if is_bot:
        return {"recorded": False, "reason": "bot"}

    guild = member.get("guild") if isinstance(member, dict) else getattr(member, "guild", None)
    member_guild_id = str(
        (guild.get("id") if isinstance(guild, dict) else getattr(guild, "id", None)) or ""
    ).strip()
    expected_guild_id = target_guild_id(config)
    if not member_guild_id or member_guild_id != expected_guild_id:
        return {"recorded": False, "reason": "wrong_guild"}

    user_id = str(
        (member.get("id") if isinstance(member, dict) else getattr(member, "id", None)) or ""
    ).strip()
    if not is_discord_id(user_id):
        return {"recorded": False, "reason": "invalid_user"}

    role_ids = _extract_member_role_ids(member)
    verified_role_id = (config.discord_verified_role_id or "").strip()
    unverified_role_id = (config.discord_unverified_role_id or "").strip()

    res_status = str((unverified_result or {}).get("status") or "")
    res_reason = str((unverified_result or {}).get("reason") or "")
    already_verified = bool(
        (verified_role_id and verified_role_id in role_ids) or res_reason == "already_verified"
    )
    unverified_assigned = bool(
        res_status == "assigned"
        or res_reason == "already_unverified"
        or (unverified_role_id and unverified_role_id in role_ids)
    )
    return store.record_verification_member_join(
        expected_guild_id,
        user_id,
        unverified_assigned=unverified_assigned,
        already_verified=already_verified,
        joined_at=_utc_moment(now),
    )


def record_verification_leave_event(
    config: Config,
    store: Store | None,
    *,
    guild_id: str | int | None,
    user: Any | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Record a tracked unverified joiner leaving the guild before verifying."""
    if store is None or guild_id is None or user is None:
        return {"recorded": False, "reason": "missing_context"}
    is_bot = bool(user.get("bot")) if isinstance(user, dict) else bool(getattr(user, "bot", False))
    if is_bot:
        return {"recorded": False, "reason": "bot"}
    expected_guild_id = target_guild_id(config)
    if str(guild_id).strip() != expected_guild_id:
        return {"recorded": False, "reason": "wrong_guild"}
    user_id = str(
        (user.get("id") if isinstance(user, dict) else getattr(user, "id", None)) or ""
    ).strip()
    if not is_discord_id(user_id):
        return {"recorded": False, "reason": "invalid_user"}
    return store.record_verification_member_leave(
        expected_guild_id,
        user_id,
        left_at=_utc_moment(now),
    )


def _empty_day_bucket(day_str: str) -> dict[str, Any]:
    return {
        "date": day_str,
        "joined": 0,
        "verify_started": 0,
        "verified": 0,
        "left_before_verifying": 0,
        "still_unverified": 0,
        "verify_denied": 0,
        "verify_error": 0,
        "verified_outside_cohort": 0,
    }


def _safe_rate(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    clamped = max(0, min(numerator, denominator))
    return round(float(clamped) / float(denominator), 4)


def _members_intent_status(store: Store, *, default: bool) -> bool:
    raw = store.get_insights_meta("members_intent")
    if raw is None:
        return bool(default)
    lowered = raw.strip().lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    return bool(default)


def build_verification_metrics_snapshot(
    store: Store,
    *,
    guild_id: str | None = None,
    days: int | str | None = DEFAULT_VERIFICATION_METRICS_DAYS,
    now: datetime | None = None,
    default_members_intent: bool = False,
) -> dict[str, Any]:
    """Compute cohort-based Discord verification funnel counts, rates, median time-to-verify, and daily series.

    Every tracked member who joined in the window is counted once on their UTC
    cohort join date (``last_joined_at``) and partitioned into exactly one
    outcome: ``verified``, ``left_before_verifying``, or ``still_unverified``.
    Verified members who are outside the tracked join cohort (joined before
    tracking started or before the selected window) are reported separately and
    never mixed into cohort conversion rates.
    """
    parsed_days = (
        None
        if days is None
        else parse_verification_metrics_days(days, default=DEFAULT_VERIFICATION_METRICS_DAYS)
    )
    gid = str(guild_id or "").strip()
    if gid and not is_discord_id(gid):
        raise ValueError("Invalid Discord guild ID")

    moment = _utc_moment(now)
    end_day = moment.date()
    start_day: date | None = None
    sql_start: str | None = None
    sql_end: str | None = None
    by_day_map: dict[str, dict[str, Any]] = {}

    if parsed_days is not None:
        start_day = end_day - timedelta(days=parsed_days - 1)
        # Pad SQL scan by 1 day on each side so non-UTC offsets still bucket into exact UTC dates.
        sql_start = f"{(start_day - timedelta(days=1)).isoformat()}T00:00:00+00:00"
        sql_end = f"{(end_day + timedelta(days=2)).isoformat()}T00:00:00+00:00"
        for offset in range(parsed_days):
            day_str = (start_day + timedelta(days=offset)).isoformat()
            by_day_map[day_str] = _empty_day_bucket(day_str)

    cohort_rows = store.verification_join_cohort_rows(
        guild_id=gid,
        start_iso=sql_start,
        end_iso=sql_end,
    )
    events = store.verification_funnel_events_list(
        guild_id=gid,
        start_iso=sql_start,
        end_iso=sql_end,
    )
    verified_rows = store.verified_members_timestamps(
        guild_id=gid,
        start_iso=sql_start,
        end_iso=sql_end,
    )

    # 1. Build unique join cohort for the selected window (1 row per member).
    cohort_members: dict[str, dict[str, Any]] = {}
    for row in cohort_rows:
        uid = str(row.get("discord_user_id") or "").strip()
        if not uid:
            continue
        join_dt = _safe_parse_utc(str(row.get("last_joined_at") or ""))
        if join_dt is None:
            continue
        join_day = join_dt.date()
        if start_day is not None and (join_day < start_day or join_day > end_day):
            continue

        member_v_raw = str(row.get("member_verified_at") or "").strip()
        state_v_raw = str(row.get("state_verified_at") or "").strip()
        verified_raw = member_v_raw or state_v_raw
        v_dt = _safe_parse_utc(verified_raw) if verified_raw else None
        status = str(row.get("status") or "unverified").strip()
        is_verified = bool(verified_raw) or status == "verified"

        prev = cohort_members.get(uid)
        if prev is not None and prev["join_dt"] >= join_dt:
            if is_verified and not prev["is_verified"]:
                prev["is_verified"] = True
                prev["verified_dt"] = v_dt
            continue

        cohort_members[uid] = {
            "join_dt": join_dt,
            "join_day": join_day.isoformat(),
            "first_joined_at": str(row.get("first_joined_at") or ""),
            "last_joined_at": str(row.get("last_joined_at") or ""),
            "is_verified": is_verified,
            "verified_dt": v_dt,
            "status": status,
        }

    for info in cohort_members.values():
        day_str = info["join_day"]
        bucket = by_day_map.setdefault(day_str, _empty_day_bucket(day_str))
        bucket["joined"] += 1
        if info["is_verified"]:
            info["outcome"] = "verified"
            bucket["verified"] += 1
        elif info["status"] == "left_unverified":
            info["outcome"] = "left_before_verifying"
            bucket["left_before_verifying"] += 1
        else:
            info["outcome"] = "still_unverified"
            bucket["still_unverified"] += 1

    # 2. Separate verified members in window who are NOT in this tracked join cohort.
    outside_verified_by_uid: dict[str, datetime] = {}
    for row in verified_rows:
        uid = str(row.get("discord_user_id") or "").strip()
        if not uid or uid in cohort_members:
            continue
        v_dt = _safe_parse_utc(row.get("verified_at"))
        if v_dt is None:
            continue
        v_day = v_dt.date()
        if start_day is not None and (v_day < start_day or v_day > end_day):
            continue
        prev_v = outside_verified_by_uid.get(uid)
        if prev_v is None or v_dt < prev_v:
            outside_verified_by_uid[uid] = v_dt

    tracked_outside = store.verification_tracked_user_ids(
        list(outside_verified_by_uid.keys()),
        guild_id=gid,
    )
    verified_from_earlier_cohort = sum(
        1 for uid in outside_verified_by_uid if uid in tracked_outside
    )
    verified_before_tracking = len(outside_verified_by_uid) - verified_from_earlier_cohort
    verified_outside_cohort = len(outside_verified_by_uid)

    for v_dt in outside_verified_by_uid.values():
        v_day_str = v_dt.date().isoformat()
        bucket = by_day_map.setdefault(v_day_str, _empty_day_bucket(v_day_str))
        bucket["verified_outside_cohort"] += 1

    # 3. Classify OAuth click / decline / error events, deduplicating repeat clicks per user/session.
    cohort_recorded_click_users: set[str] = set()
    outside_recorded_click_users: set[str] = set()
    seen_anon_click_sessions: set[str] = set()
    anon_clicks_by_day: dict[str, int] = {}

    seen_denied_keys: set[str] = set()
    seen_error_keys: set[str] = set()
    verify_denied = 0
    verify_error = 0

    for ev in events:
        ev_dt = _safe_parse_utc(str(ev.get("created_at") or ""))
        if ev_dt is None:
            continue
        ev_day = ev_dt.date()
        if start_day is not None and (ev_day < start_day or ev_day > end_day):
            continue
        day_str = ev_day.isoformat()
        ev_type = str(ev.get("event_type") or "")
        ev_uid = str(ev.get("discord_user_id") or "").strip()
        ev_sid = str(ev.get("session_id") or "").strip()

        if ev_type == "verify_started":
            if ev_uid:
                if ev_uid in cohort_members:
                    cohort_recorded_click_users.add(ev_uid)
                else:
                    outside_recorded_click_users.add(ev_uid)
            else:
                if ev_sid:
                    if ev_sid in seen_anon_click_sessions:
                        continue
                    seen_anon_click_sessions.add(ev_sid)
                anon_clicks_by_day[day_str] = anon_clicks_by_day.get(day_str, 0) + 1
        elif ev_type == "verify_denied":
            dedupe_key = f"u:{ev_uid}" if ev_uid else (f"s:{ev_sid}" if ev_sid else "")
            if dedupe_key:
                if dedupe_key in seen_denied_keys:
                    continue
                seen_denied_keys.add(dedupe_key)
            verify_denied += 1
            bucket = by_day_map.setdefault(day_str, _empty_day_bucket(day_str))
            bucket["verify_denied"] += 1
        elif ev_type == "verify_error":
            dedupe_key = f"u:{ev_uid}" if ev_uid else (f"s:{ev_sid}" if ev_sid else "")
            if dedupe_key:
                if dedupe_key in seen_error_keys:
                    continue
                seen_error_keys.add(dedupe_key)
            verify_error += 1
            bucket = by_day_map.setdefault(day_str, _empty_day_bucket(day_str))
            bucket["verify_error"] += 1

    # 4. Reconcile cohort clicks so verified <= verify_started <= joined on every day and overall.
    untracked_clicks = 0
    unlinked_verifications_by_day: dict[str, int] = {}

    for uid, info in cohort_members.items():
        bucket = by_day_map[info["join_day"]]
        has_recorded_click = uid in cohort_recorded_click_users
        if info["outcome"] == "verified":
            # Verification implies a click even when click tracking missed it.
            bucket["verify_started"] += 1
            if not has_recorded_click:
                untracked_clicks += 1
                v_dt = info["verified_dt"]
                v_day_str = v_dt.date().isoformat() if v_dt is not None else info["join_day"]
                unlinked_verifications_by_day[v_day_str] = (
                    unlinked_verifications_by_day.get(v_day_str, 0) + 1
                )
        elif has_recorded_click:
            bucket["verify_started"] += 1

    for uid, v_dt in outside_verified_by_uid.items():
        if uid not in outside_recorded_click_users:
            v_day_str = v_dt.date().isoformat()
            unlinked_verifications_by_day[v_day_str] = (
                unlinked_verifications_by_day.get(v_day_str, 0) + 1
            )

    # Attribute excess anonymous clicks (beyond unlinked verifications) into available
    # unverified cohort capacity on the same day or most recent prior cohort day in window.
    unattributed_clicks = 0
    cohort_days_asc = sorted(by_day_map.keys())
    all_click_days_asc = sorted(set(cohort_days_asc) | set(anon_clicks_by_day.keys()))
    for click_day in all_click_days_asc:
        anon_count = anon_clicks_by_day.get(click_day, 0)
        unlinked_count = unlinked_verifications_by_day.get(click_day, 0)
        excess = max(0, anon_count - unlinked_count)
        if excess <= 0:
            continue
        eligible_days = [d for d in cohort_days_asc if d <= click_day]
        for target_day in reversed(eligible_days):
            if excess <= 0:
                break
            bucket = by_day_map[target_day]
            capacity = max(0, bucket["joined"] - bucket["verify_started"])
            if capacity <= 0:
                continue
            allocated = min(excess, capacity)
            bucket["verify_started"] += allocated
            excess -= allocated
        if excess > 0:
            unattributed_clicks += excess

    # 5. Aggregate cohort summary directly from daily cohort buckets.
    joined = sum(b["joined"] for b in by_day_map.values())
    verify_started = sum(b["verify_started"] for b in by_day_map.values())
    verified_count = sum(b["verified"] for b in by_day_map.values())
    left_before_verifying = sum(b["left_before_verifying"] for b in by_day_map.values())
    still_unverified = sum(b["still_unverified"] for b in by_day_map.values())

    # 6. Median time-to-verify over verified cohort members.
    verified_cohort_pairs = [
        (uid, info)
        for uid, info in cohort_members.items()
        if info["outcome"] == "verified" and info["verified_dt"] is not None
    ]
    deltas: list[float] = []
    if verified_cohort_pairs:
        join_map = store.verification_join_timestamps_for_users(
            [uid for uid, _info in verified_cohort_pairs],
            guild_id=gid,
        )
        for uid, info in verified_cohort_pairs:
            v_dt = info["verified_dt"]
            raw_joins = list(join_map.get(uid, ()))
            for fallback_ts in (info["first_joined_at"], info["last_joined_at"]):
                if fallback_ts:
                    raw_joins.append(fallback_ts)
            candidates: list[datetime] = []
            for raw_j in raw_joins:
                j_dt = _safe_parse_utc(raw_j)
                if j_dt is not None and j_dt <= v_dt:
                    candidates.append(j_dt)
            if candidates:
                latest_join = max(candidates)
                deltas.append((v_dt - latest_join).total_seconds())

    median_ttv = round(float(statistics.median(deltas)), 1) if deltas else None

    by_day = [by_day_map[key] for key in sorted(by_day_map.keys(), reverse=True)]
    if start_day is not None:
        resolved_start = start_day.isoformat()
        resolved_end = end_day.isoformat()
    elif by_day:
        resolved_start = by_day[-1]["date"]
        resolved_end = by_day[0]["date"]
    else:
        resolved_start = ""
        resolved_end = ""

    return {
        "available": True,
        "detail": "",
        "guild_id": gid,
        "days": parsed_days,
        "window": f"{parsed_days}d" if parsed_days is not None else "all",
        "start_date": resolved_start,
        "end_date": resolved_end,
        "members_intent": _members_intent_status(store, default=default_members_intent),
        "summary": {
            "joined": joined,
            "verify_started": verify_started,
            "verify_denied": verify_denied,
            "verify_error": verify_error,
            "verified": verified_count,
            "left_before_verifying": left_before_verifying,
            "still_unverified": still_unverified,
            "verified_outside_cohort": verified_outside_cohort,
            "verified_before_tracking": verified_before_tracking,
            "verified_from_earlier_cohort": verified_from_earlier_cohort,
            "untracked_clicks": untracked_clicks,
            "unattributed_clicks": unattributed_clicks,
        },
        "derived": {
            "join_to_verify_rate": _safe_rate(verified_count, joined),
            "click_to_verify_rate": _safe_rate(verified_count, verify_started),
            "bounce_rate": _safe_rate(left_before_verifying, joined),
            "median_time_to_verify_seconds": median_ttv,
        },
        "by_day": by_day,
    }
