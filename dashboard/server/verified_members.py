"""Dashboard server helpers for the Verified Members admin view and CSV export.

Pure stdlib only so offline tests run with zero third-party packages.
Reads verified member records from the worker's authenticated internal API
(``GET /internal/verified-members``) with local SQLite fallback.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

from aria.core.store import Store
from aria.integrations.discord_verify import (
    DEFAULT_VERIFICATION_METRICS_DAYS,
    build_verification_metrics_snapshot,
    parse_verification_metrics_days,
)
from aria.pr_review.reviews import discord_safe, redact_secrets
from dashboard.server.worker_client import WorkerApiClient

DEFAULT_VERIFIED_LIMIT = 500
MAX_VERIFIED_LIMIT = 10000
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _clean_text(raw: object, *, limit: int = 180) -> str:
    text = discord_safe(redact_secrets(str(raw or "")))
    text = " ".join(text.split()).strip()
    if len(text) > limit:
        return text[: limit - 3].rstrip() + "..."
    return text


def _nonneg_int(raw: object) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        return 0
    return max(0, raw)


def csv_safe_cell(value: object) -> str:
    """Sanitize a CSV cell against spreadsheet formula injection and secret leaks."""
    text = redact_secrets(str(value if value is not None else ""))
    text = text.replace("\r", " ").replace("\n", " ").strip()
    if text and text[0] in _FORMULA_PREFIXES:
        return "'" + text
    return text


def parse_verified_members_query(
    *,
    q: str | None = None,
    limit: str | int | None = None,
    offset: str | int | None = None,
) -> dict[str, Any]:
    """Validate and normalize query parameters for ``GET /api/verified-members``."""
    lim = DEFAULT_VERIFIED_LIMIT
    if limit is not None and str(limit).strip():
        if isinstance(limit, bool):
            raise ValueError(f"limit must be an integer between 1 and {MAX_VERIFIED_LIMIT}")
        try:
            lim = int(limit)
        except (TypeError, ValueError) as err:
            raise ValueError(f"limit must be an integer between 1 and {MAX_VERIFIED_LIMIT}") from err
        if not 1 <= lim <= MAX_VERIFIED_LIMIT:
            raise ValueError(f"limit must be an integer between 1 and {MAX_VERIFIED_LIMIT}")
    off = 0
    if offset is not None and str(offset).strip():
        if isinstance(offset, bool):
            raise ValueError("offset must be a non-negative integer")
        try:
            off = int(offset)
        except (TypeError, ValueError) as err:
            raise ValueError("offset must be a non-negative integer") from err
        if off < 0:
            raise ValueError("offset must be a non-negative integer")
    return {
        "q": (q or "").strip()[:120],
        "limit": lim,
        "offset": off,
    }


def unavailable_verified_members(detail: str) -> dict[str, Any]:
    """Return a structured unavailable payload for the Verified Members tab."""
    return {
        "available": False,
        "detail": _clean_text(detail, limit=240),
        "total": 0,
        "filtered_total": 0,
        "summary": {
            "total": 0,
            "email_verified": 0,
            "role_assigned": 0,
            "github_linked": 0,
        },
        "limit": DEFAULT_VERIFIED_LIMIT,
        "offset": 0,
        "has_more": False,
        "members": [],
    }


def _sanitize_member_row(row: Mapping[str, Any]) -> dict[str, Any]:
    github_login = _clean_text(row.get("github_login") or "", limit=80)
    role_assigned_raw = row.get("role_assigned_at")
    role_assigned_at = _clean_text(role_assigned_raw, limit=64) if role_assigned_raw else ""
    return {
        "discord_user_id": _clean_text(row.get("discord_user_id") or "", limit=32),
        "discord_username": _clean_text(row.get("discord_username") or "", limit=120),
        "discord_global_name": _clean_text(row.get("discord_global_name") or "", limit=120),
        "email": _clean_text(row.get("email") or "", limit=320),
        "email_verified": bool(row.get("email_verified")),
        "github_login": github_login,
        "github_url": f"https://github.com/{github_login}" if github_login else "",
        "guild_id": _clean_text(row.get("guild_id") or "", limit=32),
        "role_assigned_at": role_assigned_at,
        "verified_at": _clean_text(row.get("verified_at") or "", limit=64),
        "updated_at": _clean_text(row.get("updated_at") or "", limit=64),
    }


def _normalize_payload(raw: Mapping[str, Any], *, limit: int, offset: int) -> dict[str, Any]:
    raw_summary = raw.get("summary") if isinstance(raw.get("summary"), Mapping) else {}
    raw_members = raw.get("members") if isinstance(raw.get("members"), Sequence) else []
    members = [
        _sanitize_member_row(item)
        for item in raw_members
        if isinstance(item, Mapping)
    ]
    total = _nonneg_int(raw.get("total", raw_summary.get("total", len(members))))
    filtered_total = _nonneg_int(raw.get("filtered_total", len(members)))
    return {
        "available": True,
        "detail": "",
        "total": total,
        "filtered_total": filtered_total,
        "summary": {
            "total": _nonneg_int(raw_summary.get("total", total)),
            "email_verified": _nonneg_int(raw_summary.get("email_verified", 0)),
            "role_assigned": _nonneg_int(raw_summary.get("role_assigned", 0)),
            "github_linked": _nonneg_int(raw_summary.get("github_linked", 0)),
        },
        "limit": limit,
        "offset": offset,
        "has_more": bool(raw.get("has_more", (offset + len(members)) < filtered_total)),
        "members": members,
    }


def load_verified_members_from_store(
    store: Store,
    *,
    q: str = "",
    limit: int = DEFAULT_VERIFIED_LIMIT,
    offset: int = 0,
) -> dict[str, Any]:
    summary = store.verified_members_summary()
    filtered_total = store.count_verified_members(query=q) if q else summary["total"]
    rows = store.list_verified_members(query=q, limit=limit, offset=offset)
    return _normalize_payload(
        {
            "total": summary["total"],
            "filtered_total": filtered_total,
            "summary": summary,
            "members": rows,
            "has_more": (offset + len(rows)) < filtered_total,
        },
        limit=limit,
        offset=offset,
    )


def load_verified_members_from_worker(
    worker: WorkerApiClient,
    *,
    q: str = "",
    limit: int = DEFAULT_VERIFIED_LIMIT,
    offset: int = 0,
) -> dict[str, Any]:
    raw = worker.fetch_verified_members(q=q, limit=limit, offset=offset)
    return _normalize_payload(raw, limit=limit, offset=offset)


def render_verified_members_csv(members: Sequence[Mapping[str, Any]]) -> str:
    """Render verified members as formula-injection-safe CSV."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow([
        "discord_user_id",
        "discord_username",
        "discord_global_name",
        "email",
        "email_verified",
        "github_login",
        "guild_id",
        "verified_at",
        "role_assigned_at",
        "updated_at",
    ])
    for row in members:
        writer.writerow([
            csv_safe_cell(row.get("discord_user_id") or ""),
            csv_safe_cell(row.get("discord_username") or ""),
            csv_safe_cell(row.get("discord_global_name") or ""),
            csv_safe_cell(row.get("email") or ""),
            "true" if row.get("email_verified") else "false",
            csv_safe_cell(row.get("github_login") or ""),
            csv_safe_cell(row.get("guild_id") or ""),
            csv_safe_cell(row.get("verified_at") or ""),
            csv_safe_cell(row.get("role_assigned_at") or ""),
            csv_safe_cell(row.get("updated_at") or ""),
        ])
    return buf.getvalue()


def _opt_nonneg_float(raw: object) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return round(val, 4) if val >= 0.0 else None
    return None


def parse_verification_metrics_query(
    *,
    days: str | int | None = None,
) -> dict[str, Any]:
    """Validate and normalize query parameters for ``GET /api/verification-metrics``."""
    parsed_days = parse_verification_metrics_days(
        days,
        default=DEFAULT_VERIFICATION_METRICS_DAYS,
    )
    return {"days": parsed_days}


def unavailable_verification_metrics(
    detail: str,
    *,
    days: int | None = DEFAULT_VERIFICATION_METRICS_DAYS,
    guild_id: str = "",
) -> dict[str, Any]:
    """Return a structured unavailable payload for the Verification Funnel section."""
    safe_days = None if days is None else parse_verification_metrics_days(days)
    return {
        "available": False,
        "detail": _clean_text(detail, limit=240),
        "guild_id": _clean_text(guild_id, limit=32),
        "days": safe_days,
        "window": f"{safe_days}d" if safe_days is not None else "all",
        "start_date": "",
        "end_date": "",
        "members_intent": False,
        "summary": {
            "joined": 0,
            "verify_started": 0,
            "verify_denied": 0,
            "verify_error": 0,
            "verified": 0,
            "left_before_verifying": 0,
            "still_unverified": 0,
            "verified_outside_cohort": 0,
            "verified_before_tracking": 0,
            "verified_from_earlier_cohort": 0,
            "untracked_clicks": 0,
            "unattributed_clicks": 0,
        },
        "derived": {
            "join_to_verify_rate": None,
            "click_to_verify_rate": None,
            "bounce_rate": None,
            "median_time_to_verify_seconds": None,
        },
        "by_day": [],
    }


def normalize_verification_metrics_payload(
    raw: Mapping[str, Any],
    *,
    fallback_days: int | None = DEFAULT_VERIFICATION_METRICS_DAYS,
    fallback_guild_id: str = "",
) -> dict[str, Any]:
    """Sanitize and normalize a verification metrics JSON payload for the Elm UI."""
    raw_days = raw.get("days")
    if raw_days is None and str(raw.get("window") or "").strip().lower() == "all":
        parsed_days: int | None = None
    else:
        try:
            parsed_days = parse_verification_metrics_days(raw_days, default=fallback_days)
        except ValueError:
            parsed_days = fallback_days

    raw_summary = raw.get("summary") if isinstance(raw.get("summary"), Mapping) else {}
    raw_derived = raw.get("derived") if isinstance(raw.get("derived"), Mapping) else {}
    raw_by_day = raw.get("by_day") if isinstance(raw.get("by_day"), Sequence) else []

    by_day: list[dict[str, Any]] = []
    for entry in raw_by_day[:400]:
        if not isinstance(entry, Mapping):
            continue
        day_str = _clean_text(entry.get("date") or "", limit=16)
        if not day_str:
            continue
        by_day.append({
            "date": day_str,
            "joined": _nonneg_int(entry.get("joined", 0)),
            "verify_started": _nonneg_int(entry.get("verify_started", 0)),
            "verified": _nonneg_int(entry.get("verified", 0)),
            "left_before_verifying": _nonneg_int(entry.get("left_before_verifying", 0)),
            "still_unverified": _nonneg_int(entry.get("still_unverified", 0)),
            "verify_denied": _nonneg_int(entry.get("verify_denied", 0)),
            "verify_error": _nonneg_int(entry.get("verify_error", 0)),
            "verified_outside_cohort": _nonneg_int(entry.get("verified_outside_cohort", 0)),
        })

    median_raw = raw_derived.get("median_time_to_verify_seconds")
    median_val: float | None = None
    if median_raw is not None and not isinstance(median_raw, bool) and isinstance(median_raw, (int, float)):
        if float(median_raw) >= 0.0:
            median_val = round(float(median_raw), 1)

    return {
        "available": bool(raw.get("available", True)),
        "detail": _clean_text(raw.get("detail") or "", limit=240),
        "guild_id": _clean_text(raw.get("guild_id") or fallback_guild_id, limit=32),
        "days": parsed_days,
        "window": f"{parsed_days}d" if parsed_days is not None else "all",
        "start_date": _clean_text(raw.get("start_date") or "", limit=16),
        "end_date": _clean_text(raw.get("end_date") or "", limit=16),
        "members_intent": bool(raw.get("members_intent", False)),
        "summary": {
            "joined": _nonneg_int(raw_summary.get("joined", 0)),
            "verify_started": _nonneg_int(raw_summary.get("verify_started", 0)),
            "verify_denied": _nonneg_int(raw_summary.get("verify_denied", 0)),
            "verify_error": _nonneg_int(raw_summary.get("verify_error", 0)),
            "verified": _nonneg_int(raw_summary.get("verified", 0)),
            "left_before_verifying": _nonneg_int(raw_summary.get("left_before_verifying", 0)),
            "still_unverified": _nonneg_int(raw_summary.get("still_unverified", 0)),
            "verified_outside_cohort": _nonneg_int(raw_summary.get("verified_outside_cohort", 0)),
            "verified_before_tracking": _nonneg_int(raw_summary.get("verified_before_tracking", 0)),
            "verified_from_earlier_cohort": _nonneg_int(raw_summary.get("verified_from_earlier_cohort", 0)),
            "untracked_clicks": _nonneg_int(raw_summary.get("untracked_clicks", 0)),
            "unattributed_clicks": _nonneg_int(raw_summary.get("unattributed_clicks", 0)),
        },
        "derived": {
            "join_to_verify_rate": _opt_nonneg_float(raw_derived.get("join_to_verify_rate")),
            "click_to_verify_rate": _opt_nonneg_float(raw_derived.get("click_to_verify_rate")),
            "bounce_rate": _opt_nonneg_float(raw_derived.get("bounce_rate")),
            "median_time_to_verify_seconds": median_val,
        },
        "by_day": by_day,
    }


def load_verification_metrics_from_store(
    store: Store,
    *,
    days: int | None = DEFAULT_VERIFICATION_METRICS_DAYS,
    guild_id: str = "",
    default_members_intent: bool = False,
    now: datetime | None = None,
) -> dict[str, Any]:
    parsed_days = None if days is None else parse_verification_metrics_days(days)
    raw = build_verification_metrics_snapshot(
        store,
        guild_id=guild_id,
        days=parsed_days,
        now=now,
        default_members_intent=default_members_intent,
    )
    return normalize_verification_metrics_payload(
        raw,
        fallback_days=parsed_days,
        fallback_guild_id=guild_id,
    )


def load_verification_metrics_from_worker(
    worker: WorkerApiClient,
    *,
    days: int | None = DEFAULT_VERIFICATION_METRICS_DAYS,
    fallback_guild_id: str = "",
) -> dict[str, Any]:
    parsed_days = None if days is None else parse_verification_metrics_days(days)
    raw = worker.fetch_verification_metrics(
        days="all" if parsed_days is None else parsed_days,
        guild_id=fallback_guild_id,
    )
    return normalize_verification_metrics_payload(
        raw,
        fallback_days=parsed_days,
        fallback_guild_id=fallback_guild_id,
    )
