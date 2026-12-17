"""Dashboard server helpers for the Contributors tab.

Pure stdlib only so offline tests run with zero third-party packages.
Reads contributor identities, metrics, and low-confidence candidates from the
worker's authenticated internal API (``GET /internal/contributors``) with local
SQLite fallback.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from aria.core.store import Store
from aria.engagement.contributors import (
    VALID_ACTIVITY_TIERS,
    VALID_MAPPING_SOURCES,
    VALID_SORT_FIELDS,
    build_contributors_snapshot,
)
from aria.engagement.identity_graph import (
    describe_evidence_signal,
    is_non_identity_evidence,
    positive_evidence_weight,
)
from aria.pr_review.reviews import discord_safe, redact_secrets
from dashboard.server.worker_client import WorkerApiClient

_TIERS = ("core", "active", "new", "dormant")
_SOURCES = ("verified_oauth", "manual", "inferred", "github_only", "unmapped")


def _clean_text(raw: object, *, limit: int = 160) -> str:
    text = discord_safe(redact_secrets(str(raw or "")))
    text = " ".join(text.split()).strip()
    if len(text) > limit:
        return text[: limit - 3].rstrip() + "..."
    return text


def _nonneg_int(raw: object) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        return 0
    return max(0, raw)


def _opt_pos_int(raw: object) -> int | None:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
        return None
    return raw


def _unit_float(raw: object) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return 0.0
    return round(max(0.0, min(1.0, float(raw))), 4)


def parse_contributors_query(
    *,
    view: str | None = None,
    tier: str | None = None,
    source: str | None = None,
    q: str | None = None,
    sort: str | None = None,
    order: str | None = None,
    limit: str | int | None = None,
) -> dict[str, Any]:
    """Validate and normalize query parameters for ``GET /api/contributors``."""
    v = (view or "all").strip().lower()
    if v not in {"all", "mapped", "candidates"}:
        raise ValueError("view must be one of: all, mapped, candidates")
    t = (tier or "").strip().lower()
    if t and t not in VALID_ACTIVITY_TIERS:
        raise ValueError("tier must be one of: core, active, new, dormant")
    s = (source or "").strip().lower()
    if s and s not in VALID_MAPPING_SOURCES:
        raise ValueError("source must be one of: verified_oauth, manual, inferred, github_only, unmapped")
    srt = (sort or "merged_prs").strip().lower()
    if srt not in VALID_SORT_FIELDS:
        raise ValueError(f"sort must be one of: {', '.join(sorted(VALID_SORT_FIELDS))}")
    ord_dir = (order or "desc").strip().lower()
    if ord_dir not in {"asc", "desc"}:
        raise ValueError("order must be asc or desc")
    lim = 500
    if limit is not None and str(limit).strip():
        if isinstance(limit, bool):
            raise ValueError("limit must be an integer between 1 and 1000")
        try:
            lim = int(limit)
        except (TypeError, ValueError) as err:
            raise ValueError("limit must be an integer between 1 and 1000") from err
        if not 1 <= lim <= 1000:
            raise ValueError("limit must be an integer between 1 and 1000")
    return {
        "view": v,
        "tier": t,
        "source": s,
        "q": (q or "").strip()[:100],
        "sort": srt,
        "order": ord_dir,
        "limit": lim,
    }


def unavailable_contributors(repository: str, detail: str) -> dict[str, Any]:
    """Return a structured unavailable payload for the Contributors tab."""
    return {
        "available": False,
        "repository": _clean_text(repository or "BerriAI/litellm", limit=120),
        "detail": _clean_text(detail, limit=240),
        "summary": {
            "total": 0,
            "mapped": 0,
            "active_30d": 0,
            "low_confidence_candidates": 0,
            "by_tier": {k: 0 for k in _TIERS},
            "by_source": {k: 0 for k in _SOURCES},
        },
        "contributors": [],
        "candidates": [],
    }


def _safe_evidence_url(raw: object) -> str:
    url = _clean_text(raw or "", limit=180)
    if url.startswith(("https://discord.com/channels/", "https://github.com/", "https://gist.github.com/")):
        return url
    return ""


def _normalize_evidence(raw_list: object) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not isinstance(raw_list, list):
        return out
    for item in raw_list[:20]:
        if not isinstance(item, Mapping) or is_non_identity_evidence(item):
            continue
        sig = _clean_text(item.get("signal") or "evidence", limit=60)
        raw_score = item.get("score")
        if isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool):
            score = round(float(raw_score), 4)
        elif sig in {"verified_oauth", "manual_config_map", "manual_override"}:
            score = 1.0
        else:
            score = 0.0
        if abs(score) < 1e-6:
            continue
        raw_path = item.get("path")
        path = [_clean_text(p, limit=80) for p in raw_path[:8]] if isinstance(raw_path, list) else []
        raw_mods = item.get("modifiers")
        mods = [_clean_text(m, limit=40) for m in raw_mods[:8]] if isinstance(raw_mods, list) else []
        url = _safe_evidence_url(item.get("url"))
        msg_url = _safe_evidence_url(item.get("message_url"))
        if not msg_url and url.startswith("https://discord.com/channels/"):
            msg_url = url
        desc = _clean_text(
            item.get("description") or describe_evidence_signal(sig, url=url),
            limit=160,
        )
        out.append({
            "signal": sig,
            "description": desc,
            "score": score,
            "depth": _nonneg_int(item.get("depth")),
            "path": [p for p in path if p],
            "url": url,
            "message_url": msg_url,
            "snippet": _clean_text(item.get("snippet") or item.get("detail") or "", limit=160),
            "modifiers": [m for m in mods if m],
        })
    return out


def normalize_contributors_payload(
    raw: Mapping[str, Any],
    *,
    fallback_repository: str = "BerriAI/litellm",
) -> dict[str, Any]:
    """Sanitize and normalize a contributors JSON payload for the Elm frontend."""
    repo = _clean_text(raw.get("repository") or fallback_repository, limit=120) or fallback_repository
    detail = _clean_text(raw.get("detail") or "", limit=240)

    raw_summary = raw.get("summary") if isinstance(raw.get("summary"), Mapping) else {}
    raw_by_tier = raw_summary.get("by_tier") if isinstance(raw_summary.get("by_tier"), Mapping) else {}
    raw_by_source = raw_summary.get("by_source") if isinstance(raw_summary.get("by_source"), Mapping) else {}

    summary = {
        "total": _nonneg_int(raw_summary.get("total")),
        "mapped": _nonneg_int(raw_summary.get("mapped")),
        "active_30d": _nonneg_int(raw_summary.get("active_30d")),
        "low_confidence_candidates": _nonneg_int(raw_summary.get("low_confidence_candidates")),
        "by_tier": {k: _nonneg_int(raw_by_tier.get(k)) for k in _TIERS},
        "by_source": {k: _nonneg_int(raw_by_source.get(k)) for k in _SOURCES},
    }

    contributors: list[dict[str, Any]] = []
    raw_contribs = raw.get("contributors")
    if isinstance(raw_contribs, list):
        for entry in raw_contribs[:1000]:
            if not isinstance(entry, Mapping):
                continue
            login_raw = _clean_text(entry.get("github_login") or "", limit=80)
            gh_login = login_raw if login_raw else None
            src_raw = str(entry.get("mapping_source") or "unmapped").strip().lower()
            src = src_raw if src_raw in VALID_MAPPING_SOURCES else "unmapped"
            raw_m = entry.get("metrics") if isinstance(entry.get("metrics"), Mapping) else {}
            tier_raw = str(raw_m.get("activity_tier") or "new").strip().lower()
            tier = tier_raw if tier_raw in VALID_ACTIVITY_TIERS else "new"
            raw_roles = raw_m.get("earned_roles")
            earned_roles = (
                [_clean_text(r, limit=40) for r in raw_roles[:10] if _clean_text(r, limit=40)]
                if isinstance(raw_roles, list)
                else []
            )
            did_raw = _clean_text(entry.get("discord_user_id") or "", limit=32)
            clean_ev = _normalize_evidence(entry.get("evidence"))
            conf_val = _unit_float(entry.get("confidence"))
            merged_prs_val = _nonneg_int(raw_m.get("merged_prs"))
            if src == "inferred" and positive_evidence_weight(clean_ev) <= 0.0:
                if gh_login and merged_prs_val > 0:
                    src = "github_only"
                    conf_val = 1.0
                    did_raw = ""
                else:
                    src = "unmapped"
                    gh_login = None
                    conf_val = 0.0
            contributors.append({
                "contributor_key": _clean_text(entry.get("contributor_key") or "", limit=120),
                "discord_user_id": did_raw if did_raw else None,
                "discord_username": "" if src == "github_only" else _clean_text(entry.get("discord_username") or "", limit=80),
                "discord_display_name": "" if src == "github_only" else _clean_text(entry.get("discord_display_name") or "", limit=80),
                "discord_left_server": False if src == "github_only" else bool(entry.get("discord_left_server", False)),
                "github_login": gh_login,
                "github_id": _opt_pos_int(entry.get("github_id")) if gh_login else None,
                "github_url": f"https://github.com/{gh_login}" if gh_login else "",
                "mapping_source": src,
                "confidence": conf_val,
                "evidence": clean_ev,
                "first_seen": _clean_text(entry.get("first_seen") or "", limit=40),
                "last_seen": _clean_text(entry.get("last_seen") or "", limit=40),
                "updated_at": _clean_text(entry.get("updated_at") or "", limit=40),
                "metrics": {
                    "merged_prs": _nonneg_int(raw_m.get("merged_prs")),
                    "open_prs": _nonneg_int(raw_m.get("open_prs")),
                    "closed_unmerged_prs": _nonneg_int(raw_m.get("closed_unmerged_prs")),
                    "issues_opened": _nonneg_int(raw_m.get("issues_opened")),
                    "reviews_comments": _nonneg_int(raw_m.get("reviews_comments")),
                    "first_contribution_at": _clean_text(raw_m.get("first_contribution_at") or "", limit=40),
                    "last_contribution_at": _clean_text(raw_m.get("last_contribution_at") or "", limit=40),
                    "contributions_30d": _nonneg_int(raw_m.get("contributions_30d")),
                    "contributions_90d": _nonneg_int(raw_m.get("contributions_90d")),
                    "discord_messages_30d": _nonneg_int(raw_m.get("discord_messages_30d")),
                    "discord_messages_90d": _nonneg_int(raw_m.get("discord_messages_90d")),
                    "discord_active_days_30d": _nonneg_int(raw_m.get("discord_active_days_30d")),
                    "discord_active_days_90d": _nonneg_int(raw_m.get("discord_active_days_90d")),
                    "aria_reviewed_prs": _nonneg_int(raw_m.get("aria_reviewed_prs")),
                    "coauthored_prs": _nonneg_int(raw_m.get("coauthored_prs")),
                    "merge_rate": _unit_float(raw_m.get("merge_rate")),
                    "earned_roles": earned_roles,
                    "activity_tier": tier,
                    "refreshed_at": _clean_text(raw_m.get("refreshed_at") or "", limit=40),
                },
            })

    candidates: list[dict[str, Any]] = []
    dropped_candidates = 0
    raw_cands = raw.get("candidates")
    if isinstance(raw_cands, list):
        for cand in raw_cands[:500]:
            if not isinstance(cand, Mapping):
                dropped_candidates += 1
                continue
            c_login = _clean_text(cand.get("github_login") or "", limit=80)
            c_score = _unit_float(cand.get("score"))
            clean_ev = _normalize_evidence(cand.get("evidence"))
            if not c_login or c_score <= 0.0 or positive_evidence_weight(clean_ev) <= 0.0:
                dropped_candidates += 1
                continue
            candidates.append({
                "discord_user_id": _clean_text(cand.get("discord_user_id") or "", limit=32),
                "discord_username": _clean_text(cand.get("discord_username") or "", limit=80),
                "discord_display_name": _clean_text(cand.get("discord_display_name") or "", limit=80),
                "discord_left_server": bool(cand.get("discord_left_server", False)),
                "github_login": c_login,
                "github_id": _opt_pos_int(cand.get("github_id")),
                "github_url": f"https://github.com/{c_login}",
                "score": c_score,
                "status": _clean_text(cand.get("status") or "pending", limit=24),
                "evidence": clean_ev,
                "updated_at": _clean_text(cand.get("updated_at") or "", limit=40),
            })
    if dropped_candidates > 0:
        summary["low_confidence_candidates"] = max(0, summary["low_confidence_candidates"] - dropped_candidates)

    return {
        "available": bool(raw.get("available", True)),
        "repository": repo,
        "detail": detail,
        "summary": summary,
        "contributors": contributors,
        "candidates": candidates,
    }


def load_contributors_from_worker(
    worker_client: WorkerApiClient,
    repository: str,
    *,
    view: str = "all",
    tier: str = "",
    source: str = "",
    q: str = "",
    sort: str = "merged_prs",
    order: str = "desc",
    limit: int = 500,
) -> dict[str, Any]:
    """Fetch contributors snapshot from the worker internal API and normalize."""
    raw = worker_client.fetch_contributors(
        repository,
        view=view,
        tier=tier,
        source=source,
        q=q,
        sort=sort,
        order=order,
        limit=limit,
    )
    return normalize_contributors_payload(raw, fallback_repository=repository)


def load_contributors_from_store(
    store: Store,
    repository: str,
    *,
    view: str = "all",
    tier: str = "",
    source: str = "",
    q: str = "",
    sort: str = "merged_prs",
    order: str = "desc",
    limit: int = 500,
) -> dict[str, Any]:
    """Build contributors snapshot directly from a local SQLite Store."""
    raw = build_contributors_snapshot(
        store,
        repository=repository,
        view=view,
        tier=tier,
        source=source,
        query=q,
        sort_by=sort,
        order=order,
        limit=limit,
    )
    return normalize_contributors_payload(raw, fallback_repository=repository)
