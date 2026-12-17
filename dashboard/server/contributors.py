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
from aria.engagement.card import (
    DEFAULT_CARD_LIMIT,
    MonthlyCardData,
    build_monthly_card_data,
    monthly_card_data_from_dict,
    parse_card_limit,
    parse_card_month,
    parse_card_size,
)
from aria.engagement.contributors import (
    DEFAULT_CONTRIBUTORS_LIMIT,
    VALID_ACTIVITY_TIERS,
    VALID_MAPPING_SOURCES,
    VALID_SORT_FIELDS,
    build_contributor_prs_payload,
    build_contributors_snapshot,
    parse_role_filter,
    resolve_contributors_pagination,
)
from aria.engagement.identity_graph import (
    describe_evidence_signal,
    is_non_identity_evidence,
    positive_evidence_weight,
)
from aria.engagement.roles import ROLE_KEYS
from aria.pr_review.reviews import discord_safe, redact_secrets
from dashboard.server.worker_client import WorkerApiClient

_TIERS = ("core", "active", "new", "dormant")
_SOURCES = ("verified_oauth", "manual", "inferred", "github_only", "unmapped")
_ROLES = ROLE_KEYS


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
    link: str | None = None,
    role: str | None = None,
    q: str | None = None,
    sort: str | None = None,
    order: str | None = None,
    limit: str | int | None = None,
    offset: str | int | None = None,
    page: str | int | None = None,
    page_size: str | int | None = None,
) -> dict[str, Any]:
    """Validate and normalize query parameters for ``GET /api/contributors``."""
    v = (view or "all").strip().lower()
    if v not in {"all", "mapped", "candidates"}:
        raise ValueError("view must be one of: all, mapped, candidates")
    t = (tier or "").strip().lower()
    if t and t not in VALID_ACTIVITY_TIERS:
        raise ValueError("tier must be one of: core, active, new, dormant")
    s = (source or "").strip().lower()
    if s and s not in VALID_MAPPING_SOURCES and s != "discord_mapped":
        raise ValueError("source must be one of: verified_oauth, manual, inferred, github_only, unmapped, discord_mapped")
    lnk = (link or "").strip().lower()
    if lnk and lnk not in {"all", "discord_mapped", "github_only"}:
        raise ValueError("link must be one of: all, discord_mapped, github_only")
    if lnk == "all":
        lnk = ""
    role_keys = parse_role_filter(role)
    srt = (sort or "merged_prs").strip().lower()
    if srt not in VALID_SORT_FIELDS:
        raise ValueError(f"sort must be one of: {', '.join(sorted(VALID_SORT_FIELDS))}")
    ord_dir = (order or "desc").strip().lower()
    if ord_dir not in {"asc", "desc"}:
        raise ValueError("order must be asc or desc")
    eff_page, eff_page_size, eff_offset = resolve_contributors_pagination(
        page=page,
        page_size=page_size,
        limit=limit,
        offset=offset,
    )
    has_page = page is not None and bool(str(page).strip())
    has_offset = offset is not None and bool(str(offset).strip())
    return {
        "view": v,
        "tier": t,
        "source": s,
        "link": lnk,
        "role": ",".join(role_keys),
        "q": (q or "").strip()[:100],
        "sort": srt,
        "order": ord_dir,
        "limit": eff_page_size,
        "offset": eff_offset,
        "page": eff_page,
        "page_size": eff_page_size,
        "use_offset": (not has_page) and has_offset,
    }


def parse_contributor_prs_query(
    *,
    key: str | None = None,
    limit: str | int | None = None,
    offset: str | int | None = None,
) -> dict[str, Any]:
    """Validate and normalize query parameters for ``GET /api/contributors/prs``."""
    ckey = (key or "").strip()
    if not ckey or len(ckey) > 120:
        raise ValueError("key query parameter is required")
    lim = 10
    if limit is not None and str(limit).strip():
        if isinstance(limit, bool):
            raise ValueError("limit must be an integer between 1 and 100")
        try:
            lim = int(limit)
        except (TypeError, ValueError) as err:
            raise ValueError("limit must be an integer between 1 and 100") from err
        if not 1 <= lim <= 100:
            raise ValueError("limit must be an integer between 1 and 100")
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
    return {"key": ckey, "limit": lim, "offset": off}


def unavailable_contributors(repository: str, detail: str) -> dict[str, Any]:
    """Return a structured unavailable payload for the Contributors tab."""
    return {
        "available": False,
        "repository": _clean_text(repository or "BerriAI/litellm", limit=120),
        "detail": _clean_text(detail, limit=240),
        "summary": {
            "total": 0,
            "mapped": 0,
            "discord_mapped": 0,
            "github_only": 0,
            "active_30d": 0,
            "low_confidence_candidates": 0,
            "by_tier": {k: 0 for k in _TIERS},
            "by_source": {k: 0 for k in _SOURCES},
            "by_role": {k: 0 for k in _ROLES},
        },
        "total": 0,
        "page": 1,
        "page_size": DEFAULT_CONTRIBUTORS_LIMIT,
        "total_pages": 0,
        "has_more": False,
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
    raw_by_role = raw_summary.get("by_role") if isinstance(raw_summary.get("by_role"), Mapping) else None

    summary = {
        "total": _nonneg_int(raw_summary.get("total")),
        "mapped": _nonneg_int(raw_summary.get("mapped")),
        "discord_mapped": _nonneg_int(raw_summary.get("discord_mapped")),
        "github_only": _nonneg_int(raw_summary.get("github_only")),
        "active_30d": _nonneg_int(raw_summary.get("active_30d")),
        "low_confidence_candidates": _nonneg_int(raw_summary.get("low_confidence_candidates")),
        "by_tier": {k: _nonneg_int(raw_by_tier.get(k)) for k in _TIERS},
        "by_source": {k: _nonneg_int(raw_by_source.get(k)) for k in _SOURCES},
        "by_role": {k: _nonneg_int(raw_by_role.get(k)) for k in _ROLES} if raw_by_role is not None else {k: 0 for k in _ROLES},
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
                "is_maintainer_or_staff": bool(entry.get("is_maintainer_or_staff", False)),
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

    if raw_by_role is None:
        fallback_roles = {k: 0 for k in _ROLES}
        for c in contributors:
            c_roles = {str(r).strip().lower() for r in c["metrics"]["earned_roles"]}
            for rk in _ROLES:
                if rk in c_roles:
                    fallback_roles[rk] += 1
        summary["by_role"] = fallback_roles

    raw_total = raw.get("total")
    total = (
        max(0, raw_total)
        if isinstance(raw_total, int) and not isinstance(raw_total, bool)
        else len(contributors)
    )
    page = _opt_pos_int(raw.get("page")) or 1
    raw_page_size = _opt_pos_int(raw.get("page_size"))
    page_size = min(raw_page_size, 1000) if raw_page_size is not None else DEFAULT_CONTRIBUTORS_LIMIT
    raw_total_pages = raw.get("total_pages")
    if isinstance(raw_total_pages, int) and not isinstance(raw_total_pages, bool) and raw_total_pages >= 0:
        total_pages = raw_total_pages
    else:
        total_pages = (total + page_size - 1) // page_size if total > 0 else 0
    raw_has_more = raw.get("has_more")
    if isinstance(raw_has_more, bool):
        has_more = raw_has_more
    else:
        has_more = page < total_pages

    return {
        "available": bool(raw.get("available", True)),
        "repository": repo,
        "detail": detail,
        "summary": summary,
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
        "has_more": has_more,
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
    link: str = "",
    role: str = "",
    q: str = "",
    sort: str = "merged_prs",
    order: str = "desc",
    limit: int | None = None,
    offset: int | None = None,
    page: int | None = None,
    page_size: int | None = None,
) -> dict[str, Any]:
    """Fetch contributors snapshot from the worker internal API and normalize."""
    raw = worker_client.fetch_contributors(
        repository,
        view=view,
        tier=tier,
        source=source,
        link=link,
        role=role,
        q=q,
        sort=sort,
        order=order,
        limit=limit,
        offset=offset,
        page=page,
        page_size=page_size,
    )
    return normalize_contributors_payload(raw, fallback_repository=repository)


def load_contributors_from_store(
    store: Store,
    repository: str,
    *,
    view: str = "all",
    tier: str = "",
    source: str = "",
    link: str = "",
    role: str = "",
    q: str = "",
    sort: str = "merged_prs",
    order: str = "desc",
    limit: int | None = None,
    offset: int | None = None,
    page: int | None = None,
    page_size: int | None = None,
) -> dict[str, Any]:
    """Build contributors snapshot directly from a local SQLite Store."""
    raw = build_contributors_snapshot(
        store,
        repository=repository,
        view=view,
        tier=tier,
        source=source,
        link=link,
        role=role,
        query=q,
        sort_by=sort,
        order=order,
        limit=limit,
        offset=offset,
        page=page,
        page_size=page_size,
    )
    return normalize_contributors_payload(raw, fallback_repository=repository)


def normalize_contributor_prs_payload(
    raw: Mapping[str, Any],
    *,
    fallback_repository: str = "BerriAI/litellm",
) -> dict[str, Any]:
    """Sanitize and normalize a paginated contributor PRs response for the Elm frontend."""
    repo = _clean_text(raw.get("repository") or fallback_repository, limit=120) or fallback_repository
    ckey = _clean_text(raw.get("contributor_key") or "", limit=120)
    total = _nonneg_int(raw.get("total"))
    offset = _nonneg_int(raw.get("offset"))
    limit = max(1, min(_nonneg_int(raw.get("limit")) or 10, 100))
    prs_out: list[dict[str, Any]] = []
    raw_prs = raw.get("prs")
    if isinstance(raw_prs, list):
        for item in raw_prs[:100]:
            if not isinstance(item, Mapping):
                continue
            num = _opt_pos_int(item.get("pr_number"))
            if num is None:
                continue
            role = "coauthor" if str(item.get("role") or "").strip().lower() == "coauthor" else "author"
            state_raw = str(item.get("state") or "open").strip().lower()
            state = state_raw if state_raw in {"merged", "open", "closed"} else "open"
            raw_url = _clean_text(item.get("url") or "", limit=300)
            safe_url = raw_url if raw_url.startswith("https://github.com/") else f"https://github.com/{repo}/pull/{num}"
            prs_out.append({
                "pr_number": num,
                "role": role,
                "title": _clean_text(item.get("title") or "", limit=180),
                "state": state,
                "created_at": _clean_text(item.get("created_at") or "", limit=40),
                "merged_at": _clean_text(item.get("merged_at") or "", limit=40),
                "url": safe_url,
            })
    return {
        "repository": repo,
        "contributor_key": ckey,
        "total": total,
        "offset": offset,
        "limit": limit,
        "has_more": bool(raw.get("has_more", (offset + len(prs_out)) < total)),
        "prs": prs_out,
    }


def load_contributor_prs_from_worker(
    worker_client: WorkerApiClient,
    repository: str,
    contributor_key: str,
    *,
    limit: int = 10,
    offset: int = 0,
) -> dict[str, Any]:
    raw = worker_client.fetch_contributor_prs(
        repository,
        contributor_key,
        limit=limit,
        offset=offset,
    )
    return normalize_contributor_prs_payload(raw, fallback_repository=repository)


def load_contributor_prs_from_store(
    store: Store,
    repository: str,
    contributor_key: str,
    *,
    limit: int = 10,
    offset: int = 0,
) -> dict[str, Any]:
    raw = build_contributor_prs_payload(
        store,
        repository=repository,
        contributor_key=contributor_key,
        limit=limit,
        offset=offset,
    )
    return normalize_contributor_prs_payload(raw, fallback_repository=repository)


def parse_contributor_card_query(
    *,
    month: str | None = None,
    n: str | int | None = None,
    size: str | None = None,
    download: str | None = None,
    now: Any = None,
) -> dict[str, Any]:
    """Validate and normalize query parameters for ``GET /api/contributors/card.png``."""
    month_str, _start, _end, _label = parse_card_month(month, now=now)
    limit = parse_card_limit(n, default=DEFAULT_CARD_LIMIT)
    size_name, _dims = parse_card_size(size)
    dl = (download or "").strip().lower() in {"1", "true", "yes"}
    return {
        "month": month_str,
        "n": limit,
        "size": size_name,
        "download": dl,
    }


def load_monthly_card_data_from_worker(
    worker_client: WorkerApiClient,
    repository: str,
    *,
    month: str,
    limit: int = DEFAULT_CARD_LIMIT,
) -> MonthlyCardData:
    raw = worker_client.fetch_monthly_top_contributors(
        repository,
        month=month,
        limit=limit,
    )
    return monthly_card_data_from_dict(raw, fallback_repository=repository)


def load_monthly_card_data_from_store(
    store: Store,
    repository: str,
    *,
    month: str,
    limit: int = DEFAULT_CARD_LIMIT,
    now: Any = None,
) -> MonthlyCardData:
    return build_monthly_card_data(
        store,
        repository=repository,
        month=month,
        limit=limit,
        now=now,
    )
