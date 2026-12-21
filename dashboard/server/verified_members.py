"""Dashboard server helpers for the Verified Members admin view and CSV export.

Pure stdlib only so offline tests run with zero third-party packages.
Reads verified member records from the worker's authenticated internal API
(``GET /internal/verified-members``) with local SQLite fallback.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Mapping, Sequence
from typing import Any

from aria.core.store import Store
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
