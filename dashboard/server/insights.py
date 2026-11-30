"""Dashboard server helpers for Discord Server Insights.

Pure stdlib only so offline tests run with zero third-party packages.
Reads aggregated server insights from the worker's authenticated internal API
(``GET /internal/insights?days=N``) with optional local SQLite fallback.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Any

from aria.core.config import is_discord_id
from aria.core.insights import (
    DEFAULT_INSIGHTS_DAYS,
    DEFAULT_INSIGHTS_GUILD_ID,
    TOP_CHANNELS_LIMIT,
    build_insights_snapshot,
    parse_insights_days,
    sanitize_channel_name,
    sanitize_insights_text,
)
from aria.core.store import Store
from dashboard.server.worker_client import WorkerApiClient

_METRIC_KEYS = (
    "member_count",
    "member_joins",
    "member_leaves",
    "messages",
    "active_members",
    "top_channels",
)


def guild_id_from_env(env: Mapping[str, str]) -> str:
    raw = (env.get("DISCORD_GUILD_ID") or "").strip()
    if raw and is_discord_id(raw):
        return raw
    return DEFAULT_INSIGHTS_GUILD_ID


def members_intent_from_env(env: Mapping[str, str]) -> bool:
    raw = (env.get("DISCORD_MEMBERS_INTENT") or "").strip().lower()
    if raw == "true":
        return True
    if raw == "false":
        return False
    return (env.get("CONTRIBUTOR_ROLES_ENABLED") or "").strip().lower() == "true"


def unavailable_insights(
    detail: str,
    *,
    days: int = DEFAULT_INSIGHTS_DAYS,
    guild_id: str = DEFAULT_INSIGHTS_GUILD_ID,
) -> dict[str, Any]:
    """Return a structured unavailable payload for the Insights tab."""
    safe_days = parse_insights_days(days)
    safe_detail = sanitize_insights_text(detail, limit=240)
    return {
        "available": False,
        "guild_id": guild_id,
        "guild_name": f"Guild {guild_id}",
        "days": safe_days,
        "start_date": "",
        "end_date": "",
        "detail": safe_detail,
        "intents": {
            "guilds": False,
            "guild_messages": False,
            "members": False,
        },
        "metrics": {key: "unavailable" for key in _METRIC_KEYS},
        "warnings": [],
        "totals": {
            "latest_member_count": None,
            "member_count_change": None,
            "joins": None,
            "leaves": None,
            "net_members": None,
            "messages": None,
            "unique_active_members": None,
            "avg_daily_active_members": None,
            "peak_daily_active_members": None,
            "avg_daily_messages": None,
        },
        "daily": [],
        "top_channels": [],
    }


def _opt_int(value: object) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return None


def _opt_float(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return round(float(value), 2)
    return None


def normalize_insights_payload(
    raw: Mapping[str, Any],
    *,
    fallback_days: int = DEFAULT_INSIGHTS_DAYS,
    fallback_guild_id: str = DEFAULT_INSIGHTS_GUILD_ID,
) -> dict[str, Any]:
    """Sanitize and normalize an insights JSON payload for the Elm frontend."""
    gid = str(raw.get("guild_id") or "").strip()
    if not is_discord_id(gid):
        gid = fallback_guild_id
    try:
        days = parse_insights_days(raw.get("days"), default=fallback_days)
    except ValueError:
        days = fallback_days

    guild_name = sanitize_insights_text(raw.get("guild_name") or "", limit=80) or f"Guild {gid}"
    detail = sanitize_insights_text(raw.get("detail") or "", limit=240)

    raw_intents = raw.get("intents") if isinstance(raw.get("intents"), Mapping) else {}
    intents = {
        "guilds": bool(raw_intents.get("guilds", True)),
        "guild_messages": bool(raw_intents.get("guild_messages", True)),
        "members": bool(raw_intents.get("members", False)),
    }

    raw_metrics = raw.get("metrics") if isinstance(raw.get("metrics"), Mapping) else {}
    metrics: dict[str, str] = {}
    for key in _METRIC_KEYS:
        val = str(raw_metrics.get(key) or "").strip().lower()
        metrics[key] = "available" if val == "available" else "unavailable"

    warnings: list[str] = []
    raw_warnings = raw.get("warnings")
    if isinstance(raw_warnings, list):
        for item in raw_warnings[:10]:
            cleaned = sanitize_insights_text(item, limit=240)
            if cleaned:
                warnings.append(cleaned)

    raw_totals = raw.get("totals") if isinstance(raw.get("totals"), Mapping) else {}
    totals = {
        "latest_member_count": _opt_int(raw_totals.get("latest_member_count")),
        "member_count_change": _opt_int(raw_totals.get("member_count_change")),
        "joins": _opt_int(raw_totals.get("joins")),
        "leaves": _opt_int(raw_totals.get("leaves")),
        "net_members": _opt_int(raw_totals.get("net_members")),
        "messages": _opt_int(raw_totals.get("messages")),
        "unique_active_members": _opt_int(raw_totals.get("unique_active_members")),
        "avg_daily_active_members": _opt_float(raw_totals.get("avg_daily_active_members")),
        "peak_daily_active_members": _opt_int(raw_totals.get("peak_daily_active_members")),
        "avg_daily_messages": _opt_float(raw_totals.get("avg_daily_messages")),
    }

    daily: list[dict[str, Any]] = []
    raw_daily = raw.get("daily")
    if isinstance(raw_daily, list):
        for entry in raw_daily[:90]:
            if not isinstance(entry, Mapping):
                continue
            day_str = sanitize_insights_text(entry.get("date") or "", limit=16)
            if not day_str:
                continue
            daily.append({
                "date": day_str,
                "member_count": _opt_int(entry.get("member_count")),
                "joins": _opt_int(entry.get("joins")),
                "leaves": _opt_int(entry.get("leaves")),
                "messages": _opt_int(entry.get("messages")),
                "active_members": _opt_int(entry.get("active_members")),
            })

    top_channels: list[dict[str, Any]] = []
    raw_channels = raw.get("top_channels")
    if isinstance(raw_channels, list):
        for item in raw_channels[:TOP_CHANNELS_LIMIT]:
            if not isinstance(item, Mapping):
                continue
            cid = sanitize_insights_text(item.get("channel_id") or "", limit=32)
            name = sanitize_channel_name(item.get("channel_name"), fallback_id=cid)
            msgs = _opt_int(item.get("messages"))
            share = _opt_float(item.get("share_pct"))
            top_channels.append({
                "channel_id": cid,
                "channel_name": name,
                "messages": msgs if msgs is not None and msgs >= 0 else 0,
                "share_pct": share if share is not None and share >= 0.0 else 0.0,
            })

    return {
        "available": bool(raw.get("available", True)),
        "guild_id": gid,
        "guild_name": guild_name,
        "days": days,
        "start_date": sanitize_insights_text(raw.get("start_date") or "", limit=16),
        "end_date": sanitize_insights_text(raw.get("end_date") or "", limit=16),
        "detail": detail,
        "intents": intents,
        "metrics": metrics,
        "warnings": warnings,
        "totals": totals,
        "daily": daily,
        "top_channels": top_channels,
    }


def load_insights_from_worker(
    worker_client: WorkerApiClient,
    *,
    days: int = DEFAULT_INSIGHTS_DAYS,
    fallback_guild_id: str = DEFAULT_INSIGHTS_GUILD_ID,
) -> dict[str, Any]:
    """Fetch Discord server insights from the worker internal API and normalize."""
    parsed_days = parse_insights_days(days)
    raw = worker_client.fetch_insights(days=parsed_days)
    return normalize_insights_payload(
        raw,
        fallback_days=parsed_days,
        fallback_guild_id=fallback_guild_id,
    )


def load_insights_from_store(
    store: Store,
    *,
    days: int = DEFAULT_INSIGHTS_DAYS,
    guild_id: str = DEFAULT_INSIGHTS_GUILD_ID,
    default_members_intent: bool = False,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Build Discord server insights directly from a local SQLite Store."""
    parsed_days = parse_insights_days(days)
    raw = build_insights_snapshot(
        store,
        guild_id=guild_id,
        days=parsed_days,
        now=now,
        default_members_intent=default_members_intent,
    )
    return normalize_insights_payload(
        raw,
        fallback_days=parsed_days,
        fallback_guild_id=guild_id,
    )
