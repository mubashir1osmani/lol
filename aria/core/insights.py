"""Discord server insights aggregation from gateway events.

Discord's official Server Insights API is unavailable to bots, so Aria computes
daily UTC metrics directly from gateway events (counts and hashed member IDs
only — message content is never read or stored).
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Callable, Mapping
from datetime import date, datetime, timedelta, timezone
from typing import Any

from aria.core.config import Config, is_discord_id
from aria.core.store import Store
from aria.pr_review.reviews import discord_safe, redact_secrets

log = logging.getLogger(__name__)

DEFAULT_INSIGHTS_GUILD_ID = "1123360753068540065"
DEFAULT_INSIGHTS_DAYS = 30
MIN_INSIGHTS_DAYS = 1
MAX_INSIGHTS_DAYS = 90
TOP_CHANNELS_LIMIT = 10

_THREAD_CHANNEL_TYPES = {10, 11, 12}
_POSITIVE_INT_RE = re.compile(r"^[1-9][0-9]*$")


def target_guild_id(config: Config | None) -> str:
    """Return the Discord guild ID to track, respecting existing config."""
    if config is not None and config.discord_guild_id and is_discord_id(config.discord_guild_id):
        return config.discord_guild_id
    return DEFAULT_INSIGHTS_GUILD_ID


def parse_insights_days(raw: str | int | None, *, default: int = DEFAULT_INSIGHTS_DAYS) -> int:
    """Parse and validate a ``days`` query parameter (1..90, default 30)."""
    if raw is None:
        return default
    if isinstance(raw, bool):
        raise ValueError(f"days must be an integer between {MIN_INSIGHTS_DAYS} and {MAX_INSIGHTS_DAYS}")
    if isinstance(raw, int):
        value = raw
    else:
        text = str(raw).strip()
        if not text:
            return default
        if not _POSITIVE_INT_RE.fullmatch(text):
            raise ValueError(f"days must be an integer between {MIN_INSIGHTS_DAYS} and {MAX_INSIGHTS_DAYS}")
        value = int(text)
    if not MIN_INSIGHTS_DAYS <= value <= MAX_INSIGHTS_DAYS:
        raise ValueError(f"days must be an integer between {MIN_INSIGHTS_DAYS} and {MAX_INSIGHTS_DAYS}")
    return value


def sanitize_insights_text(raw: object, *, limit: int = 80) -> str:
    """Strip pings, mentions, secrets, and control chars from untrusted Discord text."""
    text = discord_safe(redact_secrets(str(raw or "")))
    text = re.sub(r"[\x00-\x1f\x7f]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > limit:
        return text[: limit - 3].rstrip() + "..."
    return text


def sanitize_channel_name(raw: object, *, fallback_id: str = "") -> str:
    """Return a safe display name for a Discord channel (without leading #)."""
    cleaned = sanitize_insights_text(raw, limit=80).lstrip("#").strip()
    if cleaned:
        return cleaned
    if fallback_id:
        return f"channel-{fallback_id}"
    return "unknown"


def hash_member_id(guild_id: str, user_id: str) -> str:
    """One-way SHA-256 digest for counting unique active members without storing raw IDs."""
    material = f"aria-insights:{guild_id}:{user_id}".encode()
    return hashlib.sha256(material).hexdigest()[:32]


def _utc_now(now: datetime | None = None) -> datetime:
    moment = now or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def utc_day_str(moment: datetime | None = None) -> str:
    return _utc_now(moment).date().isoformat()


def utc_iso_str(moment: datetime | None = None) -> str:
    return _utc_now(moment).isoformat(timespec="seconds")


def _channel_type_int(channel: Any) -> int | None:
    raw = getattr(channel, "type", None)
    value = getattr(raw, "value", raw)
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _guild_member_count(guild: Any | None) -> int | None:
    if guild is None:
        return None
    for attr in ("member_count", "approximate_member_count"):
        raw = getattr(guild, attr, None)
        if not isinstance(raw, bool) and isinstance(raw, int) and raw >= 0:
            return raw
    return None


def _resolve_message_channel(message: Any) -> tuple[str, str]:
    """Return ``(channel_id, sanitized_channel_name)``; attribute threads to parent channel when known."""
    channel = getattr(message, "channel", None)
    ctype = _channel_type_int(channel)
    if ctype in _THREAD_CHANNEL_TYPES and channel is not None:
        parent = getattr(channel, "parent", None)
        parent_id = getattr(parent, "id", None) if parent is not None else getattr(channel, "parent_id", None)
        if parent_id:
            cid = str(parent_id)
            parent_name = getattr(parent, "name", None) if parent is not None else None
            if parent_name:
                return cid, sanitize_channel_name(parent_name, fallback_id=cid)
            return cid, ""
    channel_id = (
        getattr(channel, "id", None)
        if channel is not None and getattr(channel, "id", None) is not None
        else getattr(message, "channel_id", None)
    )
    cid = str(channel_id or "").strip()
    if not cid:
        return "", ""
    raw_name = getattr(channel, "name", None) if channel is not None else None
    name = sanitize_channel_name(raw_name, fallback_id=cid) if raw_name else ""
    return cid, name


def record_gateway_ready(
    config: Config,
    store: Store | None,
    *,
    guild: Any | None,
    members_intent: bool,
    guild_messages_intent: bool = True,
    guilds_intent: bool = True,
    now: datetime | None = None,
) -> None:
    """Persist runtime intent status, log warnings for missing intents, and snapshot guild state."""
    gid = target_guild_id(config)
    if not members_intent:
        log.warning(
            "Discord Insights: members intent is not enabled (DISCORD_MEMBERS_INTENT=false); "
            "member joins and leaves will show as unavailable. Enable Server Members Intent "
            "in the Discord Developer Portal and set DISCORD_MEMBERS_INTENT=true to collect them."
        )
    if not guild_messages_intent:
        log.warning(
            "Discord Insights: guild_messages intent is not enabled; "
            "messages, active members, and top channels will show as unavailable."
        )
    if not guilds_intent:
        log.warning(
            "Discord Insights: guilds intent is not enabled; "
            "member count snapshots and channel names will show as unavailable."
        )
    if store is None:
        return

    ts = utc_iso_str(now)
    store.set_insights_meta("guild_id", gid, ts)
    store.set_insights_meta("members_intent", "true" if members_intent else "false", ts)
    store.set_insights_meta("guild_messages_intent", "true" if guild_messages_intent else "false", ts)
    store.set_insights_meta("guilds_intent", "true" if guilds_intent else "false", ts)

    if guild is None or str(getattr(guild, "id", "")) != gid:
        return

    guild_name = sanitize_insights_text(getattr(guild, "name", ""), limit=80)
    if guild_name:
        store.set_insights_meta("guild_name", guild_name, ts)

    record_member_count_snapshot(store, gid, guild, now=now)

    channel_pairs: list[tuple[str, str]] = []
    for channel in getattr(guild, "channels", ()) or ():
        cid = str(getattr(channel, "id", "") or "").strip()
        raw_name = getattr(channel, "name", None)
        if cid and raw_name:
            channel_pairs.append((cid, sanitize_channel_name(raw_name, fallback_id=cid)))
    if channel_pairs:
        store.upsert_insights_channels(gid, channel_pairs, updated_at=ts)


def record_member_count_snapshot(
    store: Store | None,
    guild_id: str,
    guild: Any | None,
    *,
    now: datetime | None = None,
) -> int | None:
    """Record the guild's current total member count snapshot for today's UTC day."""
    if store is None or not guild_id:
        return None
    count = _guild_member_count(guild)
    if count is None:
        return None
    moment = _utc_now(now)
    store.record_insights_member_count(
        guild_id,
        moment.date().isoformat(),
        count,
        updated_at=moment.isoformat(timespec="seconds"),
    )
    return count


def record_message_event(
    config: Config,
    store: Store | None,
    message: Any,
    *,
    now: datetime | None = None,
) -> bool:
    """Record aggregated message count and hashed active member for a human guild message.

    Message content is never read or stored.
    """
    if store is None or message is None:
        return False
    guild = getattr(message, "guild", None)
    if guild is None:
        return False
    gid = target_guild_id(config)
    if str(getattr(guild, "id", "")) != gid:
        return False
    if getattr(message, "webhook_id", None):
        return False
    author = getattr(message, "author", None)
    if author is None or getattr(author, "bot", False):
        return False
    author_id = str(getattr(author, "id", "") or "").strip()
    if not author_id:
        return False

    channel_id, channel_name = _resolve_message_channel(message)
    if not channel_id:
        return False

    created_at = getattr(message, "created_at", None)
    event_moment = _utc_now(created_at if isinstance(created_at, datetime) else now)
    updated_at = utc_iso_str(now)
    member_hash = hash_member_id(gid, author_id)
    member_count = _guild_member_count(guild)
    store.record_insights_message(
        gid,
        event_moment.date().isoformat(),
        channel_id,
        channel_name,
        member_hash,
        updated_at=updated_at,
        member_count=member_count,
    )
    return True


def record_member_join_event(
    config: Config,
    store: Store | None,
    member: Any,
    *,
    now: datetime | None = None,
) -> bool:
    """Record a non-bot guild member join and refresh today's member count snapshot."""
    if store is None or member is None:
        return False
    if getattr(member, "bot", False):
        return False
    guild = getattr(member, "guild", None)
    if guild is None:
        return False
    gid = target_guild_id(config)
    if str(getattr(guild, "id", "")) != gid:
        return False
    moment = _utc_now(now)
    store.record_insights_join(
        gid,
        moment.date().isoformat(),
        updated_at=moment.isoformat(timespec="seconds"),
        member_count=_guild_member_count(guild),
    )
    return True


def record_member_remove_event(
    config: Config,
    store: Store | None,
    *,
    guild_id: str | int | None,
    user: Any | None = None,
    member_count: int | None = None,
    now: datetime | None = None,
) -> bool:
    """Record a non-bot guild member leave and optionally refresh today's member count snapshot."""
    if store is None or guild_id is None:
        return False
    if user is not None and getattr(user, "bot", False):
        return False
    gid = target_guild_id(config)
    if str(guild_id) != gid:
        return False
    moment = _utc_now(now)
    store.record_insights_leave(
        gid,
        moment.date().isoformat(),
        updated_at=moment.isoformat(timespec="seconds"),
        member_count=member_count,
    )
    return True


def record_channel_update_event(
    config: Config,
    store: Store | None,
    channel: Any,
    *,
    now: datetime | None = None,
) -> bool:
    """Persist updated channel name when a channel is created or renamed."""
    if store is None or channel is None:
        return False
    guild = getattr(channel, "guild", None)
    if guild is None:
        return False
    gid = target_guild_id(config)
    if str(getattr(guild, "id", "")) != gid:
        return False
    cid = str(getattr(channel, "id", "") or "").strip()
    raw_name = getattr(channel, "name", None)
    if not cid or not raw_name:
        return False
    store.upsert_insights_channels(
        gid,
        [(cid, sanitize_channel_name(raw_name, fallback_id=cid))],
        updated_at=utc_iso_str(now),
    )
    return True


def _meta_bool(store: Store, key: str, default: bool) -> bool:
    raw = store.get_insights_meta(key)
    if raw is None:
        return default
    lowered = raw.strip().lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    return default


def _resolve_intents(
    store: Store,
    *,
    intents: Mapping[str, bool] | None,
    default_members_intent: bool,
) -> dict[str, bool]:
    if intents is not None:
        return {
            "guilds": bool(intents.get("guilds", True)),
            "guild_messages": bool(intents.get("guild_messages", True)),
            "members": bool(intents.get("members", default_members_intent)),
        }
    return {
        "guilds": _meta_bool(store, "guilds_intent", True),
        "guild_messages": _meta_bool(store, "guild_messages_intent", True),
        "members": _meta_bool(store, "members_intent", default_members_intent),
    }


def _date_series(end_day: date, days: int) -> list[str]:
    start = end_day - timedelta(days=days - 1)
    return [(start + timedelta(days=offset)).isoformat() for offset in range(days)]


def build_insights_snapshot(
    store: Store,
    *,
    guild_id: str | None = None,
    days: int = DEFAULT_INSIGHTS_DAYS,
    now: datetime | None = None,
    intents: Mapping[str, bool] | None = None,
    default_members_intent: bool = False,
    channel_resolver: Callable[[str, str], str | None] | None = None,
) -> dict[str, Any]:
    """Assemble the daily series, totals, top channels, and intent status for ``days`` UTC days."""
    parsed_days = parse_insights_days(days)
    gid = str(guild_id or "").strip()
    if not gid or not is_discord_id(gid):
        gid = DEFAULT_INSIGHTS_GUILD_ID

    end_day = _utc_now(now).date()
    date_keys = _date_series(end_day, parsed_days)
    start_day_str = date_keys[0]
    end_day_str = date_keys[-1]

    resolved_intents = _resolve_intents(
        store,
        intents=intents,
        default_members_intent=default_members_intent,
    )
    guilds_ok = resolved_intents["guilds"]
    messages_ok = resolved_intents["guild_messages"]
    members_ok = resolved_intents["members"]

    metrics = {
        "member_count": "available" if guilds_ok else "unavailable",
        "member_joins": "available" if members_ok else "unavailable",
        "member_leaves": "available" if members_ok else "unavailable",
        "messages": "available" if messages_ok else "unavailable",
        "active_members": "available" if messages_ok else "unavailable",
        "top_channels": "available" if messages_ok else "unavailable",
    }

    warnings: list[str] = []
    if not members_ok:
        warnings.append(
            "Member joins and leaves are unavailable because DISCORD_MEMBERS_INTENT is disabled "
            "(enable Server Members Intent in Discord Developer Portal and set DISCORD_MEMBERS_INTENT=true)."
        )
    if not messages_ok:
        warnings.append(
            "Message counts, active members, and top channels are unavailable because the guild_messages intent is disabled."
        )
    if not guilds_ok:
        warnings.append(
            "Member count snapshots are unavailable because the guilds intent is disabled."
        )

    daily_map = {
        str(row["day"]): row
        for row in store.insights_daily_rows(gid, start_day_str, end_day_str)
    }
    active_by_day = (
        store.insights_active_member_counts_by_day(gid, start_day_str, end_day_str)
        if messages_ok
        else {}
    )

    daily: list[dict[str, Any]] = []
    member_counts_in_window: list[int] = []
    total_joins = 0
    total_leaves = 0
    total_messages = 0
    active_sum = 0
    peak_active = 0

    for day_key in date_keys:
        row = daily_map.get(day_key)
        raw_count = row["member_count"] if row is not None else None
        member_count = int(raw_count) if (guilds_ok and raw_count is not None) else None
        if member_count is not None:
            member_counts_in_window.append(member_count)

        joins: int | None
        leaves: int | None
        if members_ok:
            joins = int(row["joins"]) if row is not None else 0
            leaves = int(row["leaves"]) if row is not None else 0
            total_joins += joins
            total_leaves += leaves
        else:
            joins = None
            leaves = None

        messages: int | None
        active_members: int | None
        if messages_ok:
            messages = int(row["messages"]) if row is not None else 0
            active_members = int(active_by_day.get(day_key, 0))
            total_messages += messages
            active_sum += active_members
            if active_members > peak_active:
                peak_active = active_members
        else:
            messages = None
            active_members = None

        daily.append({
            "date": day_key,
            "member_count": member_count,
            "joins": joins,
            "leaves": leaves,
            "messages": messages,
            "active_members": active_members,
        })

    latest_member_count: int | None = None
    member_count_change: int | None = None
    if guilds_ok:
        if member_counts_in_window:
            latest_member_count = member_counts_in_window[-1]
            if len(member_counts_in_window) >= 2:
                member_count_change = member_counts_in_window[-1] - member_counts_in_window[0]
        else:
            latest_member_count = store.insights_latest_member_count(gid, end_day_str)

    unique_active_members: int | None = None
    avg_daily_active: float | None = None
    peak_daily_active: int | None = None
    avg_daily_messages: float | None = None
    if messages_ok:
        unique_active_members = store.insights_unique_active_members(gid, start_day_str, end_day_str)
        avg_daily_active = round(active_sum / float(parsed_days), 1)
        peak_daily_active = peak_active
        avg_daily_messages = round(total_messages / float(parsed_days), 1)

    top_channels: list[dict[str, Any]] = []
    if messages_ok:
        for ch_row in store.insights_top_channels(
            gid,
            start_day_str,
            end_day_str,
            limit=TOP_CHANNELS_LIMIT,
        ):
            cid = str(ch_row["channel_id"])
            live_name: str | None = None
            if channel_resolver is not None:
                try:
                    live_name = channel_resolver(gid, cid)
                except Exception:
                    log.debug("Channel name resolver failed for %s/%s", gid, cid, exc_info=True)
            resolved_name = sanitize_channel_name(
                live_name or ch_row.get("channel_name"),
                fallback_id=cid,
            )
            ch_messages = int(ch_row["messages"])
            share_pct = round((ch_messages * 100.0) / total_messages, 1) if total_messages > 0 else 0.0
            top_channels.append({
                "channel_id": cid,
                "channel_name": resolved_name,
                "messages": ch_messages,
                "share_pct": share_pct,
            })

    guild_name = sanitize_insights_text(store.get_insights_meta("guild_name") or "", limit=80)
    if not guild_name:
        guild_name = f"Guild {gid}"

    return {
        "available": True,
        "guild_id": gid,
        "guild_name": guild_name,
        "days": parsed_days,
        "start_date": start_day_str,
        "end_date": end_day_str,
        "detail": "",
        "intents": resolved_intents,
        "metrics": metrics,
        "warnings": warnings,
        "totals": {
            "latest_member_count": latest_member_count,
            "member_count_change": member_count_change,
            "joins": total_joins if members_ok else None,
            "leaves": total_leaves if members_ok else None,
            "net_members": (total_joins - total_leaves) if members_ok else None,
            "messages": total_messages if messages_ok else None,
            "unique_active_members": unique_active_members,
            "avg_daily_active_members": avg_daily_active,
            "peak_daily_active_members": peak_daily_active,
            "avg_daily_messages": avg_daily_messages,
        },
        "daily": daily,
        "top_channels": top_channels,
    }
