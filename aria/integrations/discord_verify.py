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
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any
from urllib.error import HTTPError

from aria.core.api import (
    TransientAPIError,
    add_member_role,
    fetch_guild_members,
    post_message,
)
from aria.core.config import Config, is_discord_id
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
_FALLBACK_VERIFY_UNICODE_EMOJI = "\U0001f685"


@dataclass(frozen=True)
class GuildEmoji:
    """Normalized custom guild emoji suitable for embeds and button components."""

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

    selected = select_verify_panel_emojis(guild, emojis=emojis, limit=3)
    base_description = (
        "Welcome to the LiteLLM community! Click **Verify** below to complete a quick "
        "one-step verification and unlock the rest of the server."
    )
    if selected:
        title = f"{selected[0]} Verify to join the LiteLLM Discord"
        if len(selected) >= 3:
            description = f"{selected[1]} {base_description} {selected[2]}"
        elif len(selected) == 2:
            description = f"{base_description} {selected[1]}"
        else:
            description = base_description
    else:
        title = f"{_FALLBACK_VERIFY_UNICODE_EMOJI} Verify to join the LiteLLM Discord"
        description = base_description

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


def assign_verified_role(
    guild_id: str,
    user_id: str,
    role_id: str,
    token: str,
    *,
    add_role_fn: Callable[[str, str, str, str], None] | None = None,
) -> dict[str, Any]:
    """Assign the configured Verified role via bot REST API with structured error handling."""
    if not (is_discord_id(guild_id) and is_discord_id(user_id) and is_discord_id(role_id)):
        raise ValueError("Invalid Discord guild, user, or role ID")
    if not token:
        raise ValueError("DISCORD_BOT_TOKEN is required to assign roles")
    assigner = add_role_fn or add_member_role
    try:
        assigner(guild_id, user_id, role_id, token)
        return {"status": "assigned", "http_status": 204, "detail": ""}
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


def grandfather_verified_role(
    config: Config,
    *,
    dry_run: bool = True,
    fetch_members_fn: Callable[[str, str], list[dict[str, Any]]] | None = None,
    add_role_fn: Callable[[str, str, str, str], None] | None = None,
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

    fetcher = fetch_members_fn or fetch_guild_members
    assigner = add_role_fn or add_member_role
    sleeper = sleep_fn or time.sleep
    pace = max(0.0, float(pace_seconds))

    members = fetcher(guild_id, config.discord_token)
    scanned = 0
    bots_skipped = 0
    already_verified = 0
    eligible_ids: list[str] = []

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
        eligible_ids.append(uid)

    granted = 0
    failed = 0
    not_found = 0

    if not dry_run:
        for idx, uid in enumerate(eligible_ids):
            if idx > 0 and pace > 0:
                sleeper(pace)
            try:
                assigner(guild_id, uid, role_id, config.discord_token)
                granted += 1
            except TransientAPIError as err:
                wait = err.retry_after if err.retry_after is not None else max(1.0, pace * 2)
                sleeper(min(max(0.1, float(wait)), 15.0))
                try:
                    assigner(guild_id, uid, role_id, config.discord_token)
                    granted += 1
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

    return {
        "dry_run": bool(dry_run),
        "guild_id": guild_id,
        "role_id": role_id,
        "scanned": scanned,
        "bots_skipped": bots_skipped,
        "already_verified": already_verified,
        "eligible": len(eligible_ids),
        "granted": granted,
        "not_found": not_found,
        "failed": failed,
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
    lines = [
        "Grandfather Verified role complete.",
        f"- Members scanned: {scanned} (bots skipped: {bots})",
        f"- Already had Verified role: {already}",
        f"- Granted Verified role: {granted}/{eligible}",
    ]
    if not_found:
        lines.append(f"- Left server during run (404): {not_found}")
    if failed:
        lines.append(f"- Failed (check bot role position / Manage Roles permission): {failed}")
    return "\n".join(lines)
