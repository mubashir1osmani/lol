"""Monthly 'Top Contributors' Wrapped-style PNG card generator for Aria.

Pure logic and data queries stay stdlib-only; Pillow (``PIL``) is imported lazily
inside the high-fidelity rasterizer so offline stdlib-only unit tests run with
zero third-party packages installed.

Safety invariants:
- Strictly read-only: never posts publicly, never DMs anyone, never writes to GitHub.
- All untrusted GitHub/Discord strings pass through ``discord_safe()`` and ``redact_secrets()``.
- Avatar fetches send zero credentials and only follow HTTPS redirects to
  ``github.com`` or ``avatars.githubusercontent.com``.
- OpenAI Images API requests are pinned to ``https://api.openai.com/v1/images/generations``
  with redirects disabled and secret redaction on all errors/logs.
"""

from __future__ import annotations

import base64
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
import hashlib
import io
import json
import logging
import math
import os
from pathlib import Path
import random
import re
import struct
import tempfile
import threading
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
import zlib

from aria.core.schedule import UTC
from aria.core.store import Store
from aria.engagement.coauthors import is_bot_or_automation_login
from aria.engagement.roles import (
    DEFAULT_ROLE_NAMES,
    OSS_CHAMPION_MIN_IN_MONTH,
    OSS_CHAMPION_MIN_MERGED,
)
from aria.pr_review.reviews import discord_safe, redact_secrets

log = logging.getLogger(__name__)

CARD_SIZES: dict[str, tuple[int, int]] = {
    "portrait": (1080, 1350),
    "story": (1080, 1920),
}
DEFAULT_CARD_SIZE = "portrait"
DEFAULT_CARD_LIMIT = 8
MAX_CARD_LIMIT = 12
DEFAULT_IMAGE_MODEL = "gpt-image-1"
DEFAULT_CACHE_DIR = ".data/contributor_cards"
OPENAI_IMAGES_URL = "https://api.openai.com/v1/images/generations"

_MONTH_RE = re.compile(r"^([0-9]{4})-(0[1-9]|1[0-2])$")
_SAFE_GITHUB_LOGIN_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9]|-(?=[A-Za-z0-9])){0,38}$")
_SAFE_MODEL_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,80}$")
_AVATAR_ALLOWED_HOSTS = frozenset({"github.com", "avatars.githubusercontent.com"})
_MAX_AVATAR_BYTES = 2 * 1024 * 1024
_MAX_BG_IMAGE_BYTES = 16 * 1024 * 1024
_AVATAR_CACHE_TTL_SECONDS = 6 * 3600
_AVATAR_CACHE_MAX_ENTRIES = 256
_BG_MEM_CACHE_MAX_ENTRIES = 16

_ROLE_PRIORITY: tuple[str, ...] = (
    "oss_champion",
    "provider_wizard",
    "agent_builder",
    "contributor",
)

_MONTH_NAMES: tuple[str, ...] = (
    "",
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)

_FONT_BOLD_CANDIDATES: tuple[str, ...] = (
    "/usr/share/fonts/truetype/macos/Inter-Bold.ttf",
    "/usr/share/fonts/truetype/macos/PublicSans-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/croscore/Arimo-Bold.ttf",
)
_FONT_SEMIBOLD_CANDIDATES: tuple[str, ...] = (
    "/usr/share/fonts/truetype/macos/Inter-SemiBold.ttf",
    "/usr/share/fonts/truetype/macos/Inter-Medium.ttf",
    "/usr/share/fonts/truetype/macos/Inter-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)
_FONT_REGULAR_CANDIDATES: tuple[str, ...] = (
    "/usr/share/fonts/truetype/macos/Inter-Regular.ttf",
    "/usr/share/fonts/truetype/macos/PublicSans-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/croscore/Arimo-Regular.ttf",
)
_FONT_MONO_BOLD_CANDIDATES: tuple[str, ...] = (
    "/usr/share/fonts/truetype/macos/JetBrainsMono-Bold.ttf",
    "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-SemiBold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
)


class _NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RuntimeError("Redirects are disabled for credentialed image API requests")


class _SafeAvatarRedirects(HTTPRedirectHandler):
    """Allow at most 2 HTTPS redirects strictly within GitHub's avatar hosts, with zero credentials."""

    max_redirections = 2

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parts = urlsplit(newurl or "")
        if (
            parts.scheme != "https"
            or parts.hostname not in _AVATAR_ALLOWED_HOSTS
            or parts.port is not None
            or parts.username
            or parts.password
            or parts.fragment
            or any(seg in {".", ".."} for seg in parts.path.split("/"))
        ):
            raise RuntimeError("Blocked unsafe avatar redirect destination")
        clean_headers = {
            k: v
            for k, v in req.header_items()
            if k.lower() not in {"authorization", "cookie"}
        }
        return Request(newurl, headers=clean_headers, method="GET")


_OPENAI_OPENER = build_opener(ProxyHandler({}), _NoRedirects()).open
_AVATAR_OPENER = build_opener(ProxyHandler({}), _SafeAvatarRedirects()).open

_CACHE_LOCK = threading.Lock()
_AVATAR_MEM_CACHE: dict[str, tuple[float, bytes | None]] = {}
_BG_MEM_CACHE: dict[str, bytes] = {}


def reset_card_caches_for_tests() -> None:
    """Clear in-memory avatar and background caches (for deterministic tests)."""
    with _CACHE_LOCK:
        _AVATAR_MEM_CACHE.clear()
        _BG_MEM_CACHE.clear()


def _safe_text(raw: object, *, limit: int = 80) -> str:
    text = discord_safe(redact_secrets(str(raw or "")))
    text = re.sub(r"[\x00-\x1f\x7f]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > limit:
        return text[: max(1, limit - 3)].rstrip() + "..."
    return text


def _sanitize_error(raw: object, *, secret: str = "") -> str:
    text = redact_secrets(str(raw or ""))
    if secret and len(secret) >= 4 and secret in text:
        text = text.replace(secret, "[redacted]")
    env_key = (os.environ.get("OPENAI_API_KEY") or "").strip()
    if len(env_key) >= 6 and env_key in text:
        text = text.replace(env_key, "[redacted]")
    return _safe_text(text, limit=200)


@dataclass(frozen=True)
class CardContributor:
    rank: int
    github_login: str
    display_name: str
    discord_name: str
    merged_prs: int
    authored_prs: int
    coauthored_prs: int
    lifetime_merged_prs: int
    role_key: str
    role_badge: str
    avatar_url: str


@dataclass(frozen=True)
class MonthlyCardData:
    repository: str
    month: str
    month_label: str
    total_merged_prs: int
    total_contributors: int
    limit: int
    contributors: tuple[CardContributor, ...]


def parse_card_month(
    raw: str | None = None,
    *,
    now: datetime | None = None,
) -> tuple[str, datetime, datetime, str]:
    """Parse ``YYYY-MM`` (defaulting to current UTC month) into UTC bounds and label."""
    cleaned = (raw or "").strip()
    if not cleaned:
        moment = now or datetime.now(UTC)
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=UTC)
        else:
            moment = moment.astimezone(UTC)
        year, month = moment.year, moment.month
    else:
        match = _MONTH_RE.fullmatch(cleaned)
        if not match:
            raise ValueError("month must be YYYY-MM (for example 2026-11)")
        year, month = int(match.group(1)), int(match.group(2))
        if not 2000 <= year <= 2100:
            raise ValueError("month year must be between 2000 and 2100")

    month_start = datetime(year, month, 1, 0, 0, 0, tzinfo=UTC)
    if month == 12:
        month_end = datetime(year + 1, 1, 1, 0, 0, 0, tzinfo=UTC)
    else:
        month_end = datetime(year, month + 1, 1, 0, 0, 0, tzinfo=UTC)
    month_str = f"{year:04d}-{month:02d}"
    month_label = f"{_MONTH_NAMES[month]} {year:04d}"
    return month_str, month_start, month_end, month_label


def parse_card_limit(raw: object = None, *, default: int = DEFAULT_CARD_LIMIT) -> int:
    """Validate top-N contributor count ``1..12`` (default 8)."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return default
    if isinstance(raw, bool):
        raise ValueError(f"n must be an integer between 1 and {MAX_CARD_LIMIT}")
    try:
        val = int(raw)
    except (TypeError, ValueError) as err:
        raise ValueError(f"n must be an integer between 1 and {MAX_CARD_LIMIT}") from err
    if not 1 <= val <= MAX_CARD_LIMIT:
        raise ValueError(f"n must be an integer between 1 and {MAX_CARD_LIMIT}")
    return val


def parse_card_size(raw: str | None = None) -> tuple[str, tuple[int, int]]:
    """Resolve card size name (``portrait``/``1080x1350`` or ``story``/``1080x1920``)."""
    cleaned = (raw or DEFAULT_CARD_SIZE).strip().lower()
    if cleaned in {"", "portrait", "1080x1350", "4:5"}:
        return "portrait", CARD_SIZES["portrait"]
    if cleaned in {"story", "1080x1920", "9:16"}:
        return "story", CARD_SIZES["story"]
    raise ValueError("size must be 'portrait' (1080x1350) or 'story' (1080x1920)")


def card_filename(month: str, *, size_name: str = "portrait") -> str:
    """Return a clean download/attachment PNG filename for a month and size."""
    safe_month = month if _MONTH_RE.fullmatch(month or "") else "monthly"
    if size_name == "story":
        return f"litellm-top-contributors-{safe_month}-story.png"
    return f"litellm-top-contributors-{safe_month}.png"


def _select_role_badge(
    earned_roles: set[str],
    *,
    month_merged: int,
    lifetime_merged: int,
    role_names: Mapping[str, str] | None = None,
) -> tuple[str, str]:
    """Choose the highest-prestige earned role badge, applying qualifies_oss_champion rules."""
    effective = set(earned_roles)
    if month_merged >= OSS_CHAMPION_MIN_IN_MONTH or lifetime_merged >= OSS_CHAMPION_MIN_MERGED:
        effective.add("oss_champion")
    if month_merged >= 1 or lifetime_merged >= 1:
        effective.add("contributor")

    names = dict(DEFAULT_ROLE_NAMES)
    if role_names:
        for k, v in role_names.items():
            clean_v = _safe_text(v, limit=32)
            if k in names and clean_v:
                names[k] = clean_v

    for key in _ROLE_PRIORITY:
        if key in effective:
            return key, names[key]
    return "contributor", names["contributor"]


def build_monthly_card_data(
    store: Store,
    *,
    repository: str = "BerriAI/litellm",
    month: str | None = None,
    limit: int = DEFAULT_CARD_LIMIT,
    role_names: Mapping[str, str] | None = None,
    now: datetime | None = None,
) -> MonthlyCardData:
    """Rank human contributors by merged PRs (including co-authored PRs) in a UTC month."""
    repo = (repository or "BerriAI/litellm").strip()
    month_str, month_start, month_end, month_label = parse_card_month(month, now=now)
    bounded_limit = parse_card_limit(limit)

    snap = store.list_monthly_merged_pr_records(
        repo,
        month_start=month_start,
        month_end=month_end,
    )
    contributors_by_key: dict[str, dict[str, Any]] = snap["contributors_by_key"]
    contributors_by_login: dict[str, dict[str, Any]] = snap["contributors_by_login"]
    contributors_by_gh_id: dict[int, dict[str, Any]] = snap["contributors_by_gh_id"]
    metrics_by_key: dict[str, dict[str, Any]] = snap["metrics_by_key"]
    github_names_by_login: dict[str, dict[str, str]] = snap["github_names_by_login"]
    role_grants_by_discord: dict[str, list[str]] = snap["role_grants_by_discord"]
    role_snapshots_by_login: dict[str, list[str]] = snap["role_snapshots_by_login"]

    # Bucket distinct PR numbers per canonical lowercased GitHub login.
    buckets: dict[str, dict[str, Any]] = {}
    all_human_pr_numbers: set[int] = set()

    def _resolve_login_and_record(
        *,
        ckey: str = "",
        gh_login: str = "",
        gh_id: int = 0,
    ) -> tuple[str, dict[str, Any] | None]:
        rec: dict[str, Any] | None = None
        if ckey and ckey in contributors_by_key:
            rec = contributors_by_key[ckey]
        elif gh_id > 0 and gh_id in contributors_by_gh_id:
            rec = contributors_by_gh_id[gh_id]
        elif gh_login and gh_login.lower() in contributors_by_login:
            rec = contributors_by_login[gh_login.lower()]

        login = (rec.get("github_login") if rec else "") or gh_login
        if not login and ckey.startswith("gh_login:"):
            login = ckey.removeprefix("gh_login:")
        login = (login or "").strip()
        if not login or not _SAFE_GITHUB_LOGIN_RE.fullmatch(login):
            return "", None
        if is_bot_or_automation_login(login):
            return "", None
        return login, rec

    def _add_pr(
        pr_number: int,
        role: str,
        *,
        ckey: str = "",
        gh_login: str = "",
        gh_id: int = 0,
    ) -> None:
        if pr_number <= 0:
            return
        login, rec = _resolve_login_and_record(ckey=ckey, gh_login=gh_login, gh_id=gh_id)
        if not login:
            return
        low = login.lower()
        entry = buckets.get(low)
        if entry is None:
            entry = {
                "github_login": login,
                "record": rec,
                "keys": set(),
                "authored": set(),
                "coauthored": set(),
                "distinct": set(),
            }
            buckets[low] = entry
        elif rec is not None and entry["record"] is None:
            entry["record"] = rec
            if rec.get("github_login"):
                entry["github_login"] = str(rec["github_login"]).strip()
        if ckey:
            entry["keys"].add(ckey)
        if rec is not None and rec.get("contributor_key"):
            entry["keys"].add(str(rec["contributor_key"]))
        if role == "coauthor":
            entry["coauthored"].add(pr_number)
        else:
            entry["authored"].add(pr_number)
        entry["distinct"].add(pr_number)
        all_human_pr_numbers.add(pr_number)

    for row in snap["contributor_pr_rows"]:
        _add_pr(
            int(row["pr_number"]),
            str(row["role"]),
            ckey=str(row["contributor_key"]),
        )
    for row in snap["legacy_pull_rows"]:
        _add_pr(
            int(row["pr_number"]),
            str(row["role"]),
            gh_login=str(row["github_login"]),
            gh_id=int(row["github_user_id"]),
        )
    for row in snap["legacy_coauthor_rows"]:
        _add_pr(
            int(row["pr_number"]),
            "coauthor",
            gh_login=str(row["github_login"]),
            gh_id=int(row["github_user_id"]),
        )

    ranked_raw: list[dict[str, Any]] = []
    for low, entry in buckets.items():
        distinct_count = len(entry["distinct"])
        if distinct_count <= 0:
            continue
        login = str(entry["github_login"])
        rec = entry["record"] or {}
        src = str(rec.get("mapping_source") or "github_only")
        is_discord_linked = bool(rec.get("discord_user_id")) and src in {
            "verified_oauth",
            "manual",
            "inferred",
        }
        discord_uid = str(rec.get("discord_user_id") or "") if is_discord_linked else ""
        discord_username = _safe_text(rec.get("discord_username") or "", limit=48) if is_discord_linked else ""
        discord_display = _safe_text(rec.get("discord_display_name") or "", limit=48) if is_discord_linked else ""
        discord_name = discord_username or discord_display

        gh_names = github_names_by_login.get(low) or {}
        gh_full_name = _safe_text(gh_names.get("name") or "", limit=48)
        gh_commit_name = _safe_text(gh_names.get("commit_name") or "", limit=48)
        display_name = gh_full_name or discord_display or gh_commit_name or discord_username or login

        lifetime_merged = distinct_count
        earned: set[str] = set()
        for k in entry["keys"]:
            m = metrics_by_key.get(k)
            if m:
                lifetime_merged = max(lifetime_merged, int(m.get("merged_prs") or 0))
                for rk in m.get("earned_roles") or ():
                    if rk:
                        earned.add(str(rk).strip())
        if discord_uid:
            for rk in role_grants_by_discord.get(discord_uid, ()):
                earned.add(rk)
        for rk in role_snapshots_by_login.get(low, ()):
            earned.add(rk)

        role_key, role_badge = _select_role_badge(
            earned,
            month_merged=distinct_count,
            lifetime_merged=lifetime_merged,
            role_names=role_names,
        )
        ranked_raw.append({
            "github_login": _safe_text(login, limit=40),
            "display_name": _safe_text(display_name, limit=48) or _safe_text(login, limit=40),
            "discord_name": discord_name,
            "merged_prs": distinct_count,
            "authored_prs": len(entry["authored"]),
            "coauthored_prs": len(entry["coauthored"] - entry["authored"]),
            "lifetime_merged_prs": lifetime_merged,
            "role_key": role_key,
            "role_badge": role_badge,
            "avatar_url": f"https://github.com/{login}.png",
        })

    ranked_raw.sort(
        key=lambda item: (
            -int(item["merged_prs"]),
            -int(item["lifetime_merged_prs"]),
            str(item["github_login"]).lower(),
        )
    )

    top_items = tuple(
        CardContributor(
            rank=idx + 1,
            github_login=item["github_login"],
            display_name=item["display_name"],
            discord_name=item["discord_name"],
            merged_prs=item["merged_prs"],
            authored_prs=item["authored_prs"],
            coauthored_prs=item["coauthored_prs"],
            lifetime_merged_prs=item["lifetime_merged_prs"],
            role_key=item["role_key"],
            role_badge=item["role_badge"],
            avatar_url=item["avatar_url"],
        )
        for idx, item in enumerate(ranked_raw[:bounded_limit])
    )

    return MonthlyCardData(
        repository=_safe_text(repo, limit=120),
        month=month_str,
        month_label=month_label,
        total_merged_prs=len(all_human_pr_numbers),
        total_contributors=len(ranked_raw),
        limit=bounded_limit,
        contributors=top_items,
    )


def monthly_card_data_to_dict(data: MonthlyCardData) -> dict[str, Any]:
    """Serialize ``MonthlyCardData`` into a sanitized JSON-compatible dictionary."""
    return {
        "repository": data.repository,
        "month": data.month,
        "month_label": data.month_label,
        "total_merged_prs": data.total_merged_prs,
        "total_contributors": data.total_contributors,
        "limit": data.limit,
        "contributors": [
            {
                "rank": c.rank,
                "github_login": c.github_login,
                "display_name": c.display_name,
                "discord_name": c.discord_name,
                "merged_prs": c.merged_prs,
                "authored_prs": c.authored_prs,
                "coauthored_prs": c.coauthored_prs,
                "lifetime_merged_prs": c.lifetime_merged_prs,
                "role_key": c.role_key,
                "role_badge": c.role_badge,
                "avatar_url": c.avatar_url,
            }
            for c in data.contributors
        ],
    }


def monthly_card_data_from_dict(
    raw: Mapping[str, Any],
    *,
    fallback_repository: str = "BerriAI/litellm",
) -> MonthlyCardData:
    """Validate and deserialize a ``MonthlyCardData`` JSON payload from the worker API."""
    month_str, _start, _end, default_label = parse_card_month(str(raw.get("month") or ""))
    repo = _safe_text(raw.get("repository") or fallback_repository, limit=120) or fallback_repository
    limit = parse_card_limit(raw.get("limit"), default=DEFAULT_CARD_LIMIT)

    def _nonneg(val: object) -> int:
        if isinstance(val, bool) or not isinstance(val, int):
            return 0
        return max(0, val)

    contributors: list[CardContributor] = []
    raw_list = raw.get("contributors")
    if isinstance(raw_list, list):
        for idx, item in enumerate(raw_list[:MAX_CARD_LIMIT]):
            if not isinstance(item, Mapping):
                continue
            login = str(item.get("github_login") or "").strip()
            if not login or not _SAFE_GITHUB_LOGIN_RE.fullmatch(login) or is_bot_or_automation_login(login):
                continue
            role_key = str(item.get("role_key") or "contributor").strip().lower()
            if role_key not in DEFAULT_ROLE_NAMES:
                role_key = "contributor"
            role_badge = _safe_text(item.get("role_badge") or DEFAULT_ROLE_NAMES[role_key], limit=32)
            contributors.append(
                CardContributor(
                    rank=idx + 1,
                    github_login=_safe_text(login, limit=40),
                    display_name=_safe_text(item.get("display_name") or login, limit=48),
                    discord_name=_safe_text(item.get("discord_name") or "", limit=48),
                    merged_prs=_nonneg(item.get("merged_prs")),
                    authored_prs=_nonneg(item.get("authored_prs")),
                    coauthored_prs=_nonneg(item.get("coauthored_prs")),
                    lifetime_merged_prs=_nonneg(item.get("lifetime_merged_prs")),
                    role_key=role_key,
                    role_badge=role_badge or DEFAULT_ROLE_NAMES[role_key],
                    avatar_url=f"https://github.com/{login}.png",
                )
            )

    return MonthlyCardData(
        repository=repo,
        month=month_str,
        month_label=_safe_text(raw.get("month_label") or default_label, limit=40) or default_label,
        total_merged_prs=_nonneg(raw.get("total_merged_prs")),
        total_contributors=_nonneg(raw.get("total_contributors")),
        limit=limit,
        contributors=tuple(contributors[:limit]),
    )


def fetch_github_avatar(
    login: str,
    *,
    opener: Callable[..., Any] | None = None,
    timeout: float = 5.0,
    use_cache: bool = True,
) -> bytes | None:
    """Fetch ``https://github.com/<login>.png`` with zero credentials and safe redirects."""
    clean = (login or "").strip()
    if not _SAFE_GITHUB_LOGIN_RE.fullmatch(clean) or is_bot_or_automation_login(clean):
        return None
    cache_key = clean.lower()
    now_mono = time.monotonic()
    if use_cache:
        with _CACHE_LOCK:
            cached = _AVATAR_MEM_CACHE.get(cache_key)
            if cached is not None and (now_mono - cached[0]) < _AVATAR_CACHE_TTL_SECONDS:
                return cached[1]

    url = f"https://github.com/{clean}.png?size=160"
    req = Request(
        url,
        headers={
            "Accept": "image/png,image/jpeg,image/webp,*/*;q=0.5",
            "User-Agent": "aria-litellm-contributor-card",
        },
        method="GET",
    )
    open_fn = opener or _AVATAR_OPENER
    data: bytes | None = None
    try:
        response = open_fn(req, timeout=timeout)
        with response:
            status = getattr(response, "status", None) or response.getcode()
            if status == 200:
                raw = response.read(_MAX_AVATAR_BYTES + 1)
                if 0 < len(raw) <= _MAX_AVATAR_BYTES:
                    data = bytes(raw)
    except (HTTPError, URLError, TimeoutError, OSError, RuntimeError, ValueError) as err:
        log.debug("Avatar fetch failed for %s: %s", clean, _sanitize_error(err))
        data = None

    if use_cache:
        with _CACHE_LOCK:
            if len(_AVATAR_MEM_CACHE) >= _AVATAR_CACHE_MAX_ENTRIES:
                oldest_key = min(_AVATAR_MEM_CACHE, key=lambda k: _AVATAR_MEM_CACHE[k][0])
                _AVATAR_MEM_CACHE.pop(oldest_key, None)
            _AVATAR_MEM_CACHE[cache_key] = (now_mono, data)
    return data


def fetch_avatars_for_card(
    contributors: tuple[CardContributor, ...] | list[CardContributor],
    *,
    avatar_fetcher: Callable[[str], bytes | None] | None = None,
    timeout: float = 5.0,
) -> dict[str, bytes | None]:
    """Fetch avatars concurrently for up to 12 contributors."""
    if not contributors:
        return {}
    fetcher = avatar_fetcher or (lambda login: fetch_github_avatar(login, timeout=timeout))
    results: dict[str, bytes | None] = {}
    unique_logins = list(dict.fromkeys(c.github_login for c in contributors if c.github_login))
    if len(unique_logins) == 1:
        login = unique_logins[0]
        try:
            results[login] = fetcher(login)
        except Exception:
            results[login] = None
        return results

    with ThreadPoolExecutor(max_workers=min(6, len(unique_logins))) as pool:
        futures = {pool.submit(fetcher, login): login for login in unique_logins}
        for fut, login in futures.items():
            try:
                results[login] = fut.result(timeout=max(2.0, timeout + 2.0))
            except Exception:
                results[login] = None
    return results


def _background_prompt_for_month(month: str) -> str:
    """Build an abstract text-free Wrapped-style background prompt varied subtly by month."""
    month_num = int(month.split("-")[1]) if _MONTH_RE.fullmatch(month or "") else 1
    accents = (
        "deep royal violet, electric periwinkle, and faint sunlit gold mist",
        "midnight indigo, iridescent lavender, and soft holographic cyan shimmer",
        "deep obsidian plum, luminous cobalt blue, and pale pearl stardust",
        "dark velvet violet, cool aurora blue, and subtle champagne light leak",
    )
    palette = accents[(month_num - 1) % len(accents)]
    return (
        "Abstract dark Spotify Wrapped inspired backdrop art. "
        f"Deep matte obsidian black center with smooth atmospheric corner gradients in {palette}, "
        "subtle iridescent holographic light glow along the edges, and delicate fine cosmic sparkle "
        "and stardust particle texture. Minimalist, clean, high-contrast studio graphic design. "
        "STRICTLY abstract background texture only: absolutely NO text, NO letters, NO numbers, "
        "NO words, NO logos, NO symbols, NO people, NO faces, NO borders, NO cards, NO UI elements."
    )


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    """Atomically write bytes without following pre-planted symlinks."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
        if path.is_symlink():
            raise OSError("Refusing to overwrite symlink cache file")
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def get_or_generate_card_background(
    month: str,
    size: tuple[int, int],
    *,
    openai_api_key: str | None = None,
    image_model: str | None = None,
    cache_dir: str | Path | None = None,
    opener: Callable[..., Any] | None = None,
    timeout: float = 45.0,
) -> bytes | None:
    """Return cached or freshly generated abstract Wrapped background art via OpenAI Images API.

    Returns ``None`` when ``OPENAI_API_KEY`` is unset or when the API fails so
    the caller seamlessly falls back to the procedural gradient + sparkle background.
    """
    if not _MONTH_RE.fullmatch(month or ""):
        return None
    model = (image_model or DEFAULT_IMAGE_MODEL).strip() or DEFAULT_IMAGE_MODEL
    if not _SAFE_MODEL_RE.fullmatch(model):
        model = DEFAULT_IMAGE_MODEL
    model_slug = re.sub(r"[^A-Za-z0-9_-]+", "_", model).strip("_") or "img"
    w, h = int(size[0]), int(size[1])
    cache_key = f"bg_{month}_{w}x{h}_{model_slug}"

    with _CACHE_LOCK:
        mem_hit = _BG_MEM_CACHE.get(cache_key)
        if mem_hit is not None:
            return mem_hit

    disk_path: Path | None = None
    if cache_dir:
        disk_path = Path(cache_dir) / f"{cache_key}.png"
        try:
            if disk_path.is_file() and not disk_path.is_symlink():
                raw_disk = disk_path.read_bytes()
                if 64 <= len(raw_disk) <= _MAX_BG_IMAGE_BYTES:
                    with _CACHE_LOCK:
                        _BG_MEM_CACHE[cache_key] = raw_disk
                    return raw_disk
        except OSError as err:
            log.warning("Could not read cached contributor card background %s: %s", disk_path, err)

    api_key = (openai_api_key or "").strip()
    if not api_key:
        return None

    prompt = _background_prompt_for_month(month)
    body_obj: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "n": 1,
    }
    if model.lower().startswith("gpt-image"):
        body_obj["size"] = "1024x1536"
        body_obj["quality"] = "medium"
    else:
        body_obj["size"] = "1024x1792"
        body_obj["response_format"] = "b64_json"

    req = Request(
        OPENAI_IMAGES_URL,
        data=json.dumps(body_obj, separators=(",", ":")).encode(),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "aria-litellm-contributor-card",
        },
        method="POST",
    )
    open_fn = opener or _OPENAI_OPENER
    try:
        response = open_fn(req, timeout=timeout)
        with response:
            status = getattr(response, "status", None) or response.getcode()
            raw = response.read(_MAX_BG_IMAGE_BYTES + 1)
    except (HTTPError, URLError, TimeoutError, OSError, RuntimeError, ValueError) as err:
        log.warning(
            "OpenAI Images API background generation failed for %s (%s); using procedural fallback",
            month,
            _sanitize_error(err, secret=api_key),
        )
        return None

    if status != 200 or len(raw) > _MAX_BG_IMAGE_BYTES:
        log.warning(
            "OpenAI Images API returned HTTP %s (bytes=%d) for %s; using procedural fallback",
            status,
            len(raw),
            month,
        )
        return None

    try:
        parsed = json.loads(raw.decode("utf-8"))
        items = parsed.get("data") if isinstance(parsed, dict) else None
        first = items[0] if isinstance(items, list) and items and isinstance(items[0], dict) else None
        b64_str = first.get("b64_json") if isinstance(first, dict) else None
        if not isinstance(b64_str, str) or not b64_str.strip():
            raise ValueError("Missing data[0].b64_json in OpenAI Images API response")
        img_bytes = base64.b64decode(b64_str, validate=True)
        if not (64 <= len(img_bytes) <= _MAX_BG_IMAGE_BYTES):
            raise ValueError("Decoded background image size out of bounds")
    except (UnicodeDecodeError, ValueError) as err:
        log.warning(
            "Invalid OpenAI Images API payload for %s (%s); using procedural fallback",
            month,
            _sanitize_error(err, secret=api_key),
        )
        return None

    with _CACHE_LOCK:
        if len(_BG_MEM_CACHE) >= _BG_MEM_CACHE_MAX_ENTRIES:
            first_key = next(iter(_BG_MEM_CACHE))
            _BG_MEM_CACHE.pop(first_key, None)
        _BG_MEM_CACHE[cache_key] = img_bytes

    if disk_path is not None:
        try:
            _atomic_write_bytes(disk_path, img_bytes)
        except OSError as err:
            log.warning("Could not cache contributor card background to %s: %s", disk_path, err)

    return img_bytes


def _load_font(candidates: tuple[str, ...], size: int) -> Any:
    from PIL import ImageFont

    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _lerp_color(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    clamped = max(0.0, min(1.0, t))
    return (
        int(round(c1[0] + (c2[0] - c1[0]) * clamped)),
        int(round(c1[1] + (c2[1] - c1[1]) * clamped)),
        int(round(c1[2] + (c2[2] - c1[2]) * clamped)),
    )


def _sample_gradient(stops: list[tuple[float, tuple[int, int, int]]], t: float) -> tuple[int, int, int]:
    if t <= stops[0][0]:
        return stops[0][1]
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if t <= t1:
            span = max(1e-6, t1 - t0)
            return _lerp_color(c0, c1, (t - t0) / span)
    return stops[-1][1]


def _seed_for_month(month: str) -> int:
    digest = hashlib.sha256(f"litellm-card-{month}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _build_procedural_backdrop_pillow(width: int, height: int, month: str) -> Any:
    """Create a rich dark Wrapped-style procedural gradient + glow + stardust backdrop."""
    from PIL import Image, ImageDraw, ImageFilter

    rng = random.Random(_seed_for_month(month))
    month_idx = (int(month.split("-")[1]) - 1) if _MONTH_RE.fullmatch(month or "") else 0
    glow_palettes = (
        ((96, 78, 224), (72, 118, 214), (112, 74, 198)),
        ((106, 84, 232), (62, 134, 224), (132, 82, 206)),
        ((88, 86, 226), (78, 128, 218), (98, 72, 192)),
        ((114, 80, 218), (68, 122, 210), (124, 92, 196)),
    )
    c_tl, c_tr, c_br = glow_palettes[month_idx % len(glow_palettes)]

    # Render smooth base gradient at 1/4 resolution then upscale cleanly with BICUBIC.
    gw, gh = max(64, width // 4), max(64, height // 4)
    base = Image.new("RGB", (gw, gh))
    px = base.load()
    for y in range(gh):
        ny = y / max(1, gh - 1)
        for x in range(gw):
            nx = x / max(1, gw - 1)
            # Obsidian core with subtle diagonal royal-violet corner luminescence.
            d_tl = math.hypot(nx * 1.15, ny * 1.05)
            d_tr = math.hypot((1.0 - nx) * 1.25, ny * 1.25)
            d_br = math.hypot((1.0 - nx) * 1.10, (1.0 - ny) * 1.05)
            w_tl = max(0.0, 1.0 - d_tl / 0.92) ** 2.1 * 0.42
            w_tr = max(0.0, 1.0 - d_tr / 0.85) ** 2.4 * 0.22
            w_br = max(0.0, 1.0 - d_br / 0.95) ** 2.0 * 0.38
            r = 10 + c_tl[0] * w_tl + c_tr[0] * w_tr + c_br[0] * w_br
            g = 11 + c_tl[1] * w_tl + c_tr[1] * w_tr + c_br[1] * w_br
            b = 17 + c_tl[2] * w_tl + c_tr[2] * w_tr + c_br[2] * w_br
            px[x, y] = (min(255, int(r)), min(255, int(g)), min(255, int(b)))

    canvas = base.resize((width, height), Image.Resampling.BICUBIC).convert("RGBA")

    # Soft atmospheric radial blooms
    bloom = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    bdraw = ImageDraw.Draw(bloom)
    bdraw.ellipse(
        (-int(width * 0.25), -int(height * 0.14), int(width * 0.65), int(height * 0.38)),
        fill=(*c_tl, 72),
    )
    bdraw.ellipse(
        (int(width * 0.42), int(height * 0.66), int(width * 1.22), int(height * 1.16)),
        fill=(*c_br, 64),
    )
    bloom = bloom.filter(ImageFilter.GaussianBlur(radius=95))
    canvas.alpha_composite(bloom)

    # Fine outer cosmic dust
    dust = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    ddraw = ImageDraw.Draw(dust)
    for _ in range(220):
        sx = rng.randint(0, width - 1)
        sy = rng.randint(0, height - 1)
        alpha = rng.randint(25, 110)
        radius = 1 if rng.random() < 0.82 else 2
        tint = rng.choice(((230, 232, 255), (186, 190, 255), (255, 240, 210)))
        if radius == 1:
            ddraw.point((sx, sy), fill=(*tint, alpha))
        else:
            ddraw.ellipse((sx - 1, sy - 1, sx + 1, sy + 1), fill=(*tint, alpha))
    canvas.alpha_composite(dust)
    return canvas


def _build_card_mask_pillow(card_w: int, card_h: int, *, top_left_r: int = 112, corner_r: int = 38) -> Any:
    """Create a 2x-supersampled asymmetric rounded rectangle mask (large top-left Spotify Wrapped curve)."""
    from PIL import Image, ImageDraw

    scale = 2
    sw, sh = card_w * scale, card_h * scale
    tl = top_left_r * scale
    cr = corner_r * scale

    mask = Image.new("L", (sw, sh), 0)
    draw = ImageDraw.Draw(mask)
    # Main rounded rect with standard corner radius
    draw.rounded_rectangle((0, 0, sw - 1, sh - 1), radius=cr, fill=255)
    # Carve out top-left square and replace with sweeping circular arc of radius `tl`
    draw.rectangle((0, 0, tl, tl), fill=0)
    draw.pieslice((0, 0, tl * 2, tl * 2), start=180, end=270, fill=255)
    return mask.resize((card_w, card_h), Image.Resampling.LANCZOS)


def _draw_sparkle_field_pillow(layer: Any, width: int, height: int, *, seed: int) -> None:
    """Scatter organic stardust clusters and subtle 4-point star glints onto an RGBA layer."""
    from PIL import ImageDraw

    rng = random.Random(seed)
    draw = ImageDraw.Draw(layer)

    # Organic clusters around card perimeter and diagonal band (mirroring the reference card)
    centers = [
        (int(width * 0.14), int(height * 0.14), 170),
        (int(width * 0.72), int(height * 0.12), 140),
        (int(width * 0.16), int(height * 0.58), 190),
        (int(width * 0.28), int(height * 0.74), 165),
        (int(width * 0.68), int(height * 0.86), 150),
    ]
    for cx, cy, spread in centers:
        for _ in range(95):
            px = int(rng.gauss(cx, spread * 0.52))
            py = int(rng.gauss(cy, spread * 0.52))
            if not (4 <= px < width - 4 and 4 <= py < height - 4):
                continue
            alpha = rng.randint(35, 165)
            tint = rng.choice(((255, 255, 255), (210, 214, 255), (185, 230, 255), (255, 238, 198)))
            r = 1 if rng.random() < 0.78 else 2
            if r == 1:
                draw.point((px, py), fill=(*tint, alpha))
            else:
                draw.ellipse((px - 1, py - 1, px + 1, py + 1), fill=(*tint, alpha))

    # Ambient fine dust across whole card
    for _ in range(240):
        px = rng.randint(8, width - 8)
        py = rng.randint(8, height - 8)
        alpha = rng.randint(18, 95)
        draw.point((px, py), fill=(236, 238, 255, alpha))

    # A handful of crisp 4-point star glints
    for _ in range(14):
        sx = rng.randint(24, width - 24)
        sy = rng.randint(24, height - 24)
        arm = rng.randint(3, 6)
        alpha = rng.randint(110, 200)
        col = (242, 245, 255, alpha)
        draw.line((sx - arm, sy, sx + arm, sy), fill=col, width=1)
        draw.line((sx, sy - arm, sx, sy + arm), fill=col, width=1)
        draw.ellipse((sx - 1, sy - 1, sx + 1, sy + 1), fill=(255, 255, 255, min(255, alpha + 45)))


def _build_holographic_strip_pillow(
    card_w: int,
    card_h: int,
    *,
    month_label: str,
    year_str: str,
    total_prs: int,
    seed: int,
    wide_w: int = 128,
    narrow_w: int = 92,
) -> tuple[Any, int, int]:
    """Build the iconic right-side holographic vertical gradient strip with curved notch & rotated text.

    Returns ``(rgba_layer, wide_left_x, narrow_left_x)`` in card-local coordinates.
    """
    from PIL import Image, ImageDraw

    stops = [
        (0.00, (124, 114, 248)),  # electric periwinkle-violet
        (0.22, (126, 152, 252)),  # bright cornflower
        (0.46, (140, 198, 252)),  # holographic sky blue
        (0.70, (214, 228, 232)),  # pearl silver
        (0.86, (238, 221, 182)),  # champagne
        (1.00, (244, 188, 86)),   # sunlit gold
    ]

    # Curved notch transition from `wide_w` (upper) to `narrow_w` (lower)
    notch_y0 = int(card_h * 0.42)
    notch_y1 = int(card_h * 0.50)
    wide_left = card_w - wide_w
    narrow_left = card_w - narrow_w

    # Build vertical gradient strip image of width `wide_w`
    grad = Image.new("RGBA", (wide_w, card_h), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(grad)
    for y in range(card_h):
        t = y / max(1, card_h - 1)
        col = _sample_gradient(stops, t)
        gdraw.line((0, y, wide_w - 1, y), fill=(*col, 255))

    # Add subtle diagonal iridescent sheen & top sparkles on the strip
    rng = random.Random(seed ^ 0x5A17)
    sheen = Image.new("RGBA", (wide_w, card_h), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(sheen)
    for _ in range(90):
        sx = rng.randint(4, wide_w - 4)
        sy = rng.randint(6, int(card_h * 0.36))
        alpha = rng.randint(40, 155)
        r = 1 if rng.random() < 0.75 else 2
        if r == 1:
            sdraw.point((sx, sy), fill=(255, 255, 255, alpha))
        else:
            sdraw.ellipse((sx - 1, sy - 1, sx + 1, sy + 1), fill=(255, 255, 255, alpha))
    grad.alpha_composite(sheen)

    # 2x supersampled S-curve alpha mask for the strip contour
    scale = 2
    mw, mh = wide_w * scale, card_h * scale
    smask = Image.new("L", (mw, mh), 0)
    mdraw = ImageDraw.Draw(smask)
    step_dx = (wide_w - narrow_w) * scale
    ny0 = notch_y0 * scale
    ny1 = notch_y1 * scale
    for sy in range(mh):
        if sy <= ny0:
            left_x = 0
        elif sy >= ny1:
            left_x = step_dx
        else:
            frac = (sy - ny0) / max(1, ny1 - ny0)
            smooth = 0.5 - 0.5 * math.cos(math.pi * frac)
            left_x = int(round(step_dx * smooth))
        mdraw.line((left_x, sy, mw - 1, sy), fill=255)
    strip_mask = smask.resize((wide_w, card_h), Image.Resampling.LANCZOS)

    strip_rgba = Image.new("RGBA", (wide_w, card_h), (0, 0, 0, 0))
    strip_rgba.paste(grad, (0, 0), strip_mask)

    # Subtle luminous left-edge highlight along the curve
    ink = (15, 16, 26, 245)
    ink_soft = (24, 26, 38, 225)

    # Rotated vertical text helper: render horizontal, then rotate -90 deg (reads top-to-bottom).
    def _paste_vertical_text(
        text: str,
        font: Any,
        *,
        center_x: int,
        top_y: int,
        fill: tuple[int, int, int, int],
        letter_spacing: int = 0,
    ) -> int:
        probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
        if letter_spacing > 0:
            widths = [max(1, int(probe.textlength(ch, font=font))) for ch in text]
            tw = sum(widths) + letter_spacing * max(0, len(text) - 1)
        else:
            tw = max(1, int(math.ceil(probe.textlength(text, font=font))))
        bbox = probe.textbbox((0, 0), text, font=font)
        th = max(1, bbox[3] - bbox[1])
        pad = 8
        txt_img = Image.new("RGBA", (tw + pad * 2, th + pad * 2), (0, 0, 0, 0))
        tdraw = ImageDraw.Draw(txt_img)
        if letter_spacing > 0:
            cx_cur = pad
            for ch in text:
                tdraw.text((cx_cur, pad - bbox[1]), ch, font=font, fill=fill)
                cx_cur += int(probe.textlength(ch, font=font)) + letter_spacing
        else:
            tdraw.text((pad, pad - bbox[1]), text, font=font, fill=fill)
        rotated = txt_img.rotate(-90, expand=True, resample=Image.Resampling.BICUBIC)
        px = int(round(center_x - rotated.width / 2))
        py = int(round(top_y))
        strip_rgba.alpha_composite(rotated, (px, py))
        return py + rotated.height

    # Top emblem circle inside upper strip (like the Spotify mark in the reference)
    upper_cx = wide_w // 2
    emblem_r = 22
    emblem_cy = 58
    edraw = ImageDraw.Draw(strip_rgba)
    edraw.ellipse(
        (upper_cx - emblem_r, emblem_cy - emblem_r, upper_cx + emblem_r, emblem_cy + emblem_r),
        fill=ink,
    )
    # Three crisp stylized LiteLLM bars inside the dark emblem circle
    for offset_y, half_w in ((-7, 11), (0, 13), (7, 9)):
        edraw.rounded_rectangle(
            (upper_cx - half_w, emblem_cy + offset_y - 2, upper_cx + half_w, emblem_cy + offset_y + 2),
            radius=2,
            fill=(145, 146, 252, 255),
        )

    font_wrapped = _load_font(_FONT_BOLD_CANDIDATES, 42)
    font_month = _load_font(_FONT_SEMIBOLD_CANDIDATES, 22)
    font_num = _load_font(_FONT_BOLD_CANDIDATES, 32)
    font_unit = _load_font(_FONT_SEMIBOLD_CANDIDATES, 14)

    _paste_vertical_text(
        f"{year_str} WRAPPED",
        font_wrapped,
        center_x=upper_cx,
        top_y=emblem_cy + emblem_r + 18,
        fill=ink,
    )

    lower_cx = (wide_w - narrow_w) + narrow_w // 2
    mid_top = notch_y1 + int((card_h - notch_y1) * 0.08)
    after_month = _paste_vertical_text(
        month_label.upper(),
        font_month,
        center_x=lower_cx,
        top_y=mid_top,
        fill=ink_soft,
        letter_spacing=2,
    )

    # Thin dark ink horizontal rule across lower strip (like the divider above `396` in reference)
    divider_y = max(after_month + 26, int(card_h * 0.78))
    if divider_y < card_h - 115:
        edraw.line(
            (lower_cx - 22, divider_y, lower_cx + 22, divider_y),
            fill=(20, 22, 34, 150),
            width=2,
        )
        num_y = divider_y + 22
    else:
        num_y = card_h - 110

    after_num = _paste_vertical_text(
        f"{total_prs:,}",
        font_num,
        center_x=lower_cx,
        top_y=num_y,
        fill=ink,
    )
    if after_num + 34 < card_h - 14:
        _paste_vertical_text(
            "PRs",
            font_unit,
            center_x=lower_cx,
            top_y=after_num + 6,
            fill=ink_soft,
            letter_spacing=1,
        )

    layer = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
    layer.alpha_composite(strip_rgba, (wide_left, 0))
    return layer, wide_left, narrow_left


def _circle_avatar_pillow(
    raw_bytes: bytes | None,
    *,
    diameter: int,
    display_name: str,
    login: str,
    ring_color: tuple[int, int, int, int],
) -> Any:
    """Circle-crop GitHub avatar bytes with anti-aliased ring, or render a crisp monogram fallback."""
    from PIL import Image, ImageDraw, ImageOps

    scale = 2
    sd = diameter * scale
    ring_w = max(2, int(round(diameter * 0.045))) * scale
    inner_d = sd - ring_w * 2

    avatar_img = None
    if raw_bytes:
        try:
            with Image.open(io.BytesIO(raw_bytes)) as opened:
                avatar_img = ImageOps.fit(
                    opened.convert("RGBA"),
                    (inner_d, inner_d),
                    method=Image.Resampling.LANCZOS,
                )
        except Exception:
            avatar_img = None

    if avatar_img is None:
        # Deterministic pleasant gradient monogram avatar fallback
        digest = hashlib.sha256(login.lower().encode()).digest()
        palettes = (
            ((124, 108, 255), (72, 168, 255)),
            ((236, 132, 92), (246, 198, 92)),
            ((74, 198, 174), (88, 146, 255)),
            ((196, 112, 248), (118, 128, 255)),
            ((238, 114, 162), (162, 114, 248)),
            ((94, 184, 246), (134, 232, 194)),
        )
        c1, c2 = palettes[digest[0] % len(palettes)]
        avatar_img = Image.new("RGBA", (inner_d, inner_d), (0, 0, 0, 0))
        adraw = ImageDraw.Draw(avatar_img)
        for y in range(inner_d):
            col = _lerp_color(c1, c2, y / max(1, inner_d - 1))
            adraw.line((0, y, inner_d - 1, y), fill=(*col, 255))
        words = [w for w in re.split(r"[\s_-]+", (display_name or login).strip()) if w]
        if len(words) >= 2:
            initials = (words[0][0] + words[1][0]).upper()
        elif words:
            initials = words[0][:2].upper()
        else:
            initials = "?"
        mfont = _load_font(_FONT_BOLD_CANDIDATES, int(inner_d * 0.40))
        bbox = adraw.textbbox((0, 0), initials, font=mfont)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        adraw.text(
            ((inner_d - tw) / 2 - bbox[0], (inner_d - th) / 2 - bbox[1]),
            initials,
            font=mfont,
            fill=(16, 18, 28, 245),
        )

    out = Image.new("RGBA", (sd, sd), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(out)
    odraw.ellipse((0, 0, sd - 1, sd - 1), fill=ring_color)

    circle_mask = Image.new("L", (inner_d, inner_d), 0)
    ImageDraw.Draw(circle_mask).ellipse((0, 0, inner_d - 1, inner_d - 1), fill=255)
    out.paste(avatar_img, (ring_w, ring_w), circle_mask)
    return out.resize((diameter, diameter), Image.Resampling.LANCZOS)


def _truncate_to_width(draw: Any, text: str, font: Any, max_width: float) -> str:
    if max_width <= 8 or not text:
        return ""
    if draw.textlength(text, font=font) <= max_width:
        return text
    ellipsis = "..."
    ell_w = draw.textlength(ellipsis, font=font)
    if ell_w >= max_width:
        return ""
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        candidate = text[:mid].rstrip() + ellipsis
        if draw.textlength(candidate, font=font) <= max_width:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo].rstrip() + ellipsis if lo > 0 else ""


def _draw_gradient_text_pillow(
    target: Any,
    xy: tuple[int, int],
    text: str,
    font: Any,
    c_left: tuple[int, int, int],
    c_right: tuple[int, int, int],
) -> tuple[int, int]:
    """Render bold headline text filled with a horizontal iridescent gradient."""
    from PIL import Image, ImageDraw

    probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    bbox = probe.textbbox((0, 0), text, font=font)
    tw = max(1, bbox[2] - bbox[0] + 6)
    th = max(1, bbox[3] - bbox[1] + 6)

    mask = Image.new("L", (tw, th), 0)
    ImageDraw.Draw(mask).text((2 - bbox[0], 2 - bbox[1]), text, font=font, fill=255)

    grad = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(grad)
    for x in range(tw):
        col = _lerp_color(c_left, c_right, x / max(1, tw - 1))
        gdraw.line((x, 0, x, th - 1), fill=(*col, 255))

    txt_layer = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    txt_layer.paste(grad, (0, 0), mask)
    target.alpha_composite(txt_layer, (xy[0], xy[1]))
    return tw, th


def _role_badge_style(role_key: str) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Return ``(fill_rgba, border_rgba, text_rgba)`` for a contributor role pill."""
    styles = {
        "oss_champion": (
            (244, 190, 82, 34),
            (246, 202, 108, 128),
            (252, 217, 134, 255),
        ),
        "provider_wizard": (
            (96, 192, 255, 32),
            (126, 212, 255, 120),
            (160, 224, 255, 255),
        ),
        "agent_builder": (
            (166, 136, 255, 34),
            (190, 166, 255, 124),
            (212, 194, 255, 255),
        ),
        "contributor": (
            (108, 224, 174, 28),
            (134, 236, 192, 110),
            (162, 242, 208, 255),
        ),
    }
    return styles.get(role_key, styles["contributor"])


def _render_card_pillow(
    data: MonthlyCardData,
    *,
    width: int,
    height: int,
    background_bytes: bytes | None = None,
    avatars: Mapping[str, bytes | None] | None = None,
) -> bytes:
    """Render the Spotify-Wrapped-inspired Top Contributors card using Pillow."""
    from PIL import Image, ImageDraw, ImageFilter, ImageOps

    is_story = height >= 1700
    seed = _seed_for_month(data.month)

    # 1. Outer backdrop (OpenAI generated abstract Wrapped art if present, else procedural)
    canvas = None
    if background_bytes:
        try:
            with Image.open(io.BytesIO(background_bytes)) as bg_img:
                fitted = ImageOps.fit(
                    bg_img.convert("RGBA"),
                    (width, height),
                    method=Image.Resampling.LANCZOS,
                )
            # Subtle dark veil ensures lavender header/footer text stays crisp over any AI art
            veil = Image.new("RGBA", (width, height), (8, 9, 16, 105))
            fitted.alpha_composite(veil)
            canvas = fitted
        except Exception as err:
            log.warning("Could not decode cached/API background image (%s); using procedural fallback", err)
            canvas = None

    if canvas is None:
        canvas = _build_procedural_backdrop_pillow(width, height, data.month)

    draw = ImageDraw.Draw(canvas)

    # 2. Outer top header (mirrors 'My Top Artist' above the card in the reference)
    top_label = f"LiteLLM Top Contributors  ·  {data.month_label}"
    top_font = _load_font(_FONT_BOLD_CANDIDATES, 30 if is_story else 26)
    top_w = draw.textlength(top_label, font=top_font)
    top_y = 62 if is_story else 34
    draw.text(
        ((width - top_w) / 2, top_y),
        top_label,
        font=top_font,
        fill=(182, 178, 255, 255),
    )

    # 3. Main floating card geometry
    card_margin_x = 52
    card_x = card_margin_x
    card_y = 132 if is_story else 88
    card_w = width - card_margin_x * 2
    card_h = (height - 270) if is_story else (height - 178)

    card_mask = _build_card_mask_pillow(
        card_w,
        card_h,
        top_left_r=118 if is_story else 104,
        corner_r=38,
    )

    # Soft outer drop shadow under the floating card
    shadow_pad = 36
    shadow = Image.new("RGBA", (card_w + shadow_pad * 2, card_h + shadow_pad * 2), (0, 0, 0, 0))
    shadow_fill = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 170))
    shadow.paste(shadow_fill, (shadow_pad, shadow_pad + 10), card_mask)
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=22))
    canvas.alpha_composite(shadow, (card_x - shadow_pad, card_y - shadow_pad))

    # Build card interior surface (carbon-obsidian vertical gradient + sparkle texture)
    card_img = Image.new("RGBA", (card_w, card_h), (14, 15, 21, 255))
    cdraw = ImageDraw.Draw(card_img)
    for y in range(card_h):
        col = _lerp_color((20, 21, 30), (11, 12, 17), y / max(1, card_h - 1))
        cdraw.line((0, y, card_w - 1, y), fill=(*col, 255))

    # Subtle radial glow inside top-left of card
    inner_glow = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
    igdraw = ImageDraw.Draw(inner_glow)
    igdraw.ellipse((-120, -140, 520, 360), fill=(116, 108, 250, 28))
    igdraw.ellipse((140, card_h - 320, 760, card_h + 160), fill=(104, 182, 248, 18))
    inner_glow = inner_glow.filter(ImageFilter.GaussianBlur(radius=70))
    card_img.alpha_composite(inner_glow)

    sparkle_layer = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
    _draw_sparkle_field_pillow(sparkle_layer, card_w, card_h, seed=seed)
    card_img.alpha_composite(sparkle_layer)

    # 4. Right-side holographic gradient strip with curved notch & vertical text
    year_str = data.month.split("-")[0]
    strip_layer, strip_wide_x, _strip_narrow_x = _build_holographic_strip_pillow(
        card_w,
        card_h,
        month_label=data.month_label,
        year_str=year_str,
        total_prs=data.total_merged_prs,
        seed=seed,
        wide_w=132,
        narrow_w=94,
    )
    card_img.alpha_composite(strip_layer)

    cdraw = ImageDraw.Draw(card_img)
    content_left = 44
    upper_content_right = strip_wide_x - 24

    # 5. Card hero title & subtitle
    title_y = 50 if is_story else 38
    title_font = _load_font(_FONT_BOLD_CANDIDATES, 54 if is_story else 46)
    _tw, title_h = _draw_gradient_text_pillow(
        card_img,
        (content_left, title_y),
        "Top Contributors",
        title_font,
        (255, 255, 255),
        (194, 232, 255),
    )

    sub_font = _load_font(_FONT_REGULAR_CANDIDATES, 22 if is_story else 19)
    sub_y = title_y + title_h + 10
    sub_text = _truncate_to_width(
        cdraw,
        f"{data.month_label}  ·  {data.repository}",
        sub_font,
        upper_content_right - content_left,
    )
    cdraw.text((content_left + 2, sub_y), sub_text, font=sub_font, fill=(176, 180, 214, 235))

    # 6. Contributor list rows (scaled dynamically for N=1..12 on 1080x1350 and 1080x1920)
    footer_height = 148 if is_story else 124
    list_top = sub_y + (50 if is_story else 38)
    list_bottom = card_h - footer_height - 16
    list_avail_h = max(120, list_bottom - list_top)

    contribs = data.contributors
    count = len(contribs)
    avatar_map = avatars or {}

    if count == 0:
        empty_font = _load_font(_FONT_SEMIBOLD_CANDIDATES, 26)
        empty_sub_font = _load_font(_FONT_REGULAR_CANDIDATES, 19)
        msg1 = f"No merged human PRs recorded for {data.month_label}"
        msg2 = "Run /contributor action:refresh or check another month."
        box_y = list_top + list_avail_h // 2 - 58
        cdraw.rounded_rectangle(
            (content_left, box_y, upper_content_right, box_y + 116),
            radius=20,
            fill=(255, 255, 255, 12),
            outline=(180, 186, 255, 42),
            width=1,
        )
        m1 = _truncate_to_width(cdraw, msg1, empty_font, upper_content_right - content_left - 48)
        m2 = _truncate_to_width(cdraw, msg2, empty_sub_font, upper_content_right - content_left - 48)
        cdraw.text(
            (content_left + (upper_content_right - content_left - cdraw.textlength(m1, font=empty_font)) / 2, box_y + 26),
            m1,
            font=empty_font,
            fill=(240, 242, 255, 245),
        )
        cdraw.text(
            (content_left + (upper_content_right - content_left - cdraw.textlength(m2, font=empty_sub_font)) / 2, box_y + 68),
            m2,
            font=empty_sub_font,
            fill=(164, 168, 202, 225),
        )
    else:
        # Cap max row height so cards with only 2-3 contributors still look sleek and well-proportioned
        max_row_h = 132 if is_story else 104
        gap = 14 if (is_story or count <= 8) else (10 if count <= 10 else 8)
        row_h = min(max_row_h, max(54, (list_avail_h - gap * (count - 1)) // count))
        total_list_h = row_h * count + gap * (count - 1)
        start_y = list_top + max(0, (list_avail_h - total_list_h) // 2)

        # Scale typography and avatar size proportionally to row height
        avatar_d = max(40, min(72 if is_story else 62, int(row_h * 0.68)))
        name_size = max(18, min(28 if is_story else 24, int(row_h * 0.27)))
        sub_size = max(13, min(19 if is_story else 16, int(row_h * 0.19)))
        badge_size = max(11, min(15, int(row_h * 0.155)))
        rank_size = max(16, min(23, int(row_h * 0.23)))
        pr_num_size = max(22, min(36 if is_story else 31, int(row_h * 0.35)))
        pr_lbl_size = max(10, min(12, int(row_h * 0.125)))

        font_name = _load_font(_FONT_BOLD_CANDIDATES, name_size)
        font_sub = _load_font(_FONT_REGULAR_CANDIDATES, sub_size)
        font_badge = _load_font(_FONT_SEMIBOLD_CANDIDATES, badge_size)
        font_rank = _load_font(_FONT_MONO_BOLD_CANDIDATES, rank_size)
        font_pr_num = _load_font(_FONT_BOLD_CANDIDATES, pr_num_size)
        font_pr_lbl = _load_font(_FONT_SEMIBOLD_CANDIDATES, pr_lbl_size)

        rank_colors = {
            1: (250, 210, 108, 255),
            2: (206, 226, 255, 255),
            3: (236, 174, 128, 255),
        }
        ring_colors = {
            1: (246, 202, 102, 235),
            2: (166, 206, 255, 210),
            3: (230, 166, 122, 200),
        }

        for idx, contrib in enumerate(contribs):
            ry = start_y + idx * (row_h + gap)
            row_right = upper_content_right
            row_radius = min(18, row_h // 3)

            if contrib.rank == 1:
                row_fill = (138, 130, 255, 32)
                row_outline = (176, 172, 255, 92)
            elif contrib.rank <= 3:
                row_fill = (255, 255, 255, 16)
                row_outline = (182, 192, 255, 48)
            else:
                row_fill = (255, 255, 255, 10)
                row_outline = (165, 172, 224, 30)

            cdraw.rounded_rectangle(
                (content_left, ry, row_right, ry + row_h),
                radius=row_radius,
                fill=row_fill,
                outline=row_outline,
                width=1,
            )

            # Rank label (#1..#12), centered cleanly in a fixed-width rank gutter
            rank_text = f"#{contrib.rank}"
            rank_col = rank_colors.get(contrib.rank, (144, 149, 188, 230))
            rbbox = cdraw.textbbox((0, 0), rank_text, font=font_rank)
            r_w = rbbox[2] - rbbox[0]
            r_h = rbbox[3] - rbbox[1]
            rank_gutter_w = 58
            rank_x = content_left + 10 + (rank_gutter_w - r_w) / 2 - rbbox[0]
            cdraw.text(
                (rank_x, ry + (row_h - r_h) / 2 - rbbox[1]),
                rank_text,
                font=font_rank,
                fill=rank_col,
            )

            # Circle-cropped GitHub avatar
            av_x = content_left + 72
            av_y = ry + (row_h - avatar_d) // 2
            av_ring = ring_colors.get(contrib.rank, (148, 154, 212, 130))
            av_img = _circle_avatar_pillow(
                avatar_map.get(contrib.github_login),
                diameter=avatar_d,
                display_name=contrib.display_name,
                login=contrib.github_login,
                ring_color=av_ring,
            )
            card_img.alpha_composite(av_img, (av_x, av_y))

            # Right-aligned PR stat block
            pr_num_text = f"{contrib.merged_prs:,}"
            pr_lbl_text = "PR" if contrib.merged_prs == 1 else "PRs"
            pn_bbox = cdraw.textbbox((0, 0), pr_num_text, font=font_pr_num)
            pn_w = pn_bbox[2] - pn_bbox[0]
            pn_h = pn_bbox[3] - pn_bbox[1]
            pl_bbox = cdraw.textbbox((0, 0), pr_lbl_text, font=font_pr_lbl)
            pl_w = pl_bbox[2] - pl_bbox[0]
            pl_h = pl_bbox[3] - pl_bbox[1]

            stat_col_w = max(72, int(max(pn_w, pl_w)) + 12)
            stat_right = row_right - 18
            stat_left = stat_right - stat_col_w
            stat_gap = 6
            stat_stack_h = pn_h + stat_gap + pl_h
            stat_top = ry + (row_h - stat_stack_h) / 2
            pr_color = (254, 224, 140, 255) if contrib.rank == 1 else (246, 248, 255, 255)
            cdraw.text(
                (stat_right - pn_w - pn_bbox[0], stat_top - pn_bbox[1]),
                pr_num_text,
                font=font_pr_num,
                fill=pr_color,
            )
            cdraw.text(
                (stat_right - pl_w - pl_bbox[0], stat_top + pn_h + stat_gap - pl_bbox[1]),
                pr_lbl_text,
                font=font_pr_lbl,
                fill=(152, 158, 194, 225),
            )

            # Text block: display name + role badge pill on line 1; @github + Discord on line 2
            text_x = av_x + avatar_d + 16
            text_max_right = stat_left - 14
            text_avail_w = max(80, text_max_right - text_x)

            # Measure role badge pill first so display name never collides with it
            badge_text = contrib.role_badge
            bb = cdraw.textbbox((0, 0), badge_text, font=font_badge)
            badge_tw = bb[2] - bb[0]
            badge_th = bb[3] - bb[1]
            badge_pad_x = 10
            badge_pad_y = 4
            badge_w = badge_tw + badge_pad_x * 2
            badge_h = badge_th + badge_pad_y * 2
            badge_gap = 10

            name_max_w = max(60, text_avail_w - badge_w - badge_gap)
            name_str = _truncate_to_width(cdraw, contrib.display_name, font_name, name_max_w)
            nb = cdraw.textbbox((0, 0), name_str or "A", font=font_name)
            name_h = nb[3] - nb[1]
            name_w = cdraw.textlength(name_str, font=font_name)

            # Subtitle line: @github + Discord name when linked
            gh_part = f"@{contrib.github_login}"
            if contrib.discord_name:
                sub_raw = f"{gh_part}  ·  Discord: {contrib.discord_name}"
            else:
                sub_raw = gh_part
            sub_str = _truncate_to_width(cdraw, sub_raw, font_sub, text_avail_w)
            sb = cdraw.textbbox((0, 0), sub_str or "@", font=font_sub)
            sub_h = sb[3] - sb[1]

            line_gap = max(5, int(row_h * 0.08))
            block_h = max(name_h, badge_h) + line_gap + sub_h
            line1_y = ry + (row_h - block_h) / 2
            line2_y = line1_y + max(name_h, badge_h) + line_gap

            cdraw.text(
                (text_x, line1_y + (max(name_h, badge_h) - name_h) / 2 - nb[1]),
                name_str,
                font=font_name,
                fill=(248, 250, 255, 255),
            )

            # Draw role badge pill right after display name
            b_fill, b_border, b_text = _role_badge_style(contrib.role_key)
            bx0 = int(round(text_x + name_w + badge_gap))
            by0 = int(round(line1_y + (max(name_h, badge_h) - badge_h) / 2))
            if bx0 + badge_w <= text_max_right + 2:
                cdraw.rounded_rectangle(
                    (bx0, by0, bx0 + badge_w, by0 + badge_h),
                    radius=badge_h // 2,
                    fill=b_fill,
                    outline=b_border,
                    width=1,
                )
                cdraw.text(
                    (bx0 + badge_pad_x - bb[0], by0 + badge_pad_y - bb[1]),
                    badge_text,
                    font=font_badge,
                    fill=b_text,
                )

            # Draw subtitle (@github in silver-blue, Discord handle highlighted softly if present)
            if contrib.discord_name and "  ·  Discord: " in sub_str:
                left_seg, right_seg = sub_str.split("  ·  ", 1)
                cdraw.text(
                    (text_x, line2_y - sb[1]),
                    left_seg,
                    font=font_sub,
                    fill=(176, 182, 214, 230),
                )
                lx = text_x + cdraw.textlength(left_seg, font=font_sub)
                cdraw.text(
                    (lx, line2_y - sb[1]),
                    "  ·  ",
                    font=font_sub,
                    fill=(116, 122, 158, 200),
                )
                rx = lx + cdraw.textlength("  ·  ", font=font_sub)
                cdraw.text(
                    (rx, line2_y - sb[1]),
                    right_seg,
                    font=font_sub,
                    fill=(166, 162, 248, 235),
                )
            else:
                cdraw.text(
                    (text_x, line2_y - sb[1]),
                    sub_str,
                    font=font_sub,
                    fill=(176, 182, 214, 230),
                )

    # 7. Bottom Spotify-Wrapped-style stat row inside the card
    stat_rule_y = card_h - footer_height
    cdraw.line(
        (content_left, stat_rule_y, upper_content_right, stat_rule_y),
        fill=(235, 238, 255, 195),
        width=2,
    )

    top_prs_sum = sum(c.merged_prs for c in contribs)
    share_pct = int(round(min(100.0, (top_prs_sum / data.total_merged_prs) * 100.0))) if data.total_merged_prs > 0 else 0

    stat_lbl_font = _load_font(_FONT_BOLD_CANDIDATES, 15 if is_story else 14)
    stat_val_font = _load_font(_FONT_BOLD_CANDIDATES, 42 if is_story else 36)
    pill_font = _load_font(_FONT_BOLD_CANDIDATES, 11)

    stat_cols = [
        ("MERGED PRs", f"{data.total_merged_prs:,}", None),
        ("CONTRIBUTORS", f"{data.total_contributors:,}", None),
        (f"TOP {max(1, len(contribs))} SHARE", f"{share_pct}%", "CO-AUTHORS INCL."),
    ]
    col_span = (upper_content_right - content_left) // 3
    for i, (lbl, val, pill_txt) in enumerate(stat_cols):
        cx = content_left + i * col_span
        ly = stat_rule_y + (22 if is_story else 16)
        vy = ly + (26 if is_story else 22)
        cdraw.text((cx, ly), lbl, font=stat_lbl_font, fill=(212, 216, 240, 235))
        cdraw.text((cx, vy), val, font=stat_val_font, fill=(252, 253, 255, 255))
        if pill_txt:
            pb = cdraw.textbbox((0, 0), pill_txt, font=pill_font)
            pw = (pb[2] - pb[0]) + 14
            ph = (pb[3] - pb[1]) + 8
            py = vy + (50 if is_story else 42)
            cdraw.rounded_rectangle(
                (cx, py, cx + pw, py + ph),
                radius=ph // 2,
                fill=(248, 250, 255, 240),
            )
            cdraw.text(
                (cx + 7 - pb[0], py + 4 - pb[1]),
                pill_txt,
                font=pill_font,
                fill=(14, 15, 22, 255),
            )

    # Subtle specular hairline border around the rounded card
    border_img = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
    border_edge = Image.new("RGBA", (card_w, card_h), (210, 214, 255, 42))
    inner_mask = _build_card_mask_pillow(
        card_w - 2,
        card_h - 2,
        top_left_r=(118 if is_story else 104) - 1,
        corner_r=37,
    )
    outer_only = card_mask.copy()
    inner_padded = Image.new("L", (card_w, card_h), 0)
    inner_padded.paste(inner_mask, (1, 1))
    # Subtract inner from outer to form 1px crisp card rim
    rim_px = outer_only.load()
    in_px = inner_padded.load()
    for y in range(card_h):
        for x in range(card_w):
            v = rim_px[x, y] - in_px[x, y]
            rim_px[x, y] = v if v > 0 else 0
    border_img.paste(border_edge, (0, 0), outer_only)
    card_img.alpha_composite(border_img)

    # Composite masked card onto main canvas
    clipped_card = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
    clipped_card.paste(card_img, (0, 0), card_mask)
    canvas.alpha_composite(clipped_card, (card_x, card_y))

    # 8. Bottom footer below card (mirrors Spotify mark + SPOTIFY.COM/WRAPPED)
    footer_cy = card_y + card_h + ((height - (card_y + card_h)) // 2)
    mark_r = 22
    mark_cx = card_x + mark_r + 6
    draw.ellipse(
        (mark_cx - mark_r, footer_cy - mark_r, mark_cx + mark_r, footer_cy + mark_r),
        fill=(172, 168, 255, 255),
    )
    for dy, hw in ((-7, 11), (0, 13), (7, 9)):
        draw.rounded_rectangle(
            (mark_cx - hw, footer_cy + dy - 2, mark_cx + hw, footer_cy + dy + 2),
            radius=2,
            fill=(16, 17, 26, 255),
        )
    brand_font = _load_font(_FONT_BOLD_CANDIDATES, 22)
    bb = draw.textbbox((0, 0), "LITELLM", font=brand_font)
    draw.text(
        (mark_cx + mark_r + 14, footer_cy - (bb[3] - bb[1]) / 2 - bb[1]),
        "LITELLM",
        font=brand_font,
        fill=(182, 178, 255, 245),
    )

    url_text = f"GITHUB.COM/{data.repository.upper()}"
    url_font = _load_font(_FONT_BOLD_CANDIDATES, 22)
    ub = draw.textbbox((0, 0), url_text, font=url_font)
    uw = ub[2] - ub[0]
    draw.text(
        (card_x + card_w - uw - 6 - ub[0], footer_cy - (ub[3] - ub[1]) / 2 - ub[1]),
        url_text,
        font=url_font,
        fill=(182, 178, 255, 245),
    )

    out_buf = io.BytesIO()
    canvas.convert("RGB").save(out_buf, format="PNG", optimize=True)
    return out_buf.getvalue()


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _render_card_stdlib(data: MonthlyCardData, *, width: int, height: int) -> bytes:
    """Zero-dependency stdlib PNG fallback when Pillow is not installed (e.g. offline CI)."""
    card_x0 = 52
    card_x1 = width - 52
    card_y0 = 88 if height < 1700 else 132
    card_y1 = height - (90 if height < 1700 else 138)
    strip_x = card_x1 - 110

    # Precompute holographic strip RGB per row
    strip_stops = [
        (0.00, (124, 114, 248)),
        (0.45, (140, 198, 252)),
        (0.75, (218, 228, 224)),
        (1.00, (244, 188, 86)),
    ]

    rng = random.Random(_seed_for_month(data.month))
    sparkles: dict[int, list[int]] = {}
    for _ in range(180):
        sy = rng.randint(card_y0 + 12, card_y1 - 12)
        sx = rng.randint(card_x0 + 12, strip_x - 12)
        sparkles.setdefault(sy, []).append(sx)

    # Row-band highlights representing ranked contributor rows
    n_rows = max(1, len(data.contributors))
    list_top = card_y0 + 160
    list_bottom = card_y1 - 140
    step = max(24, (list_bottom - list_top) // n_rows)
    row_bands: set[int] = set()
    for i in range(len(data.contributors)):
        ry0 = list_top + i * step
        ry1 = min(list_bottom, ry0 + max(16, step - 12))
        for ry in range(ry0, ry1):
            row_bands.add(ry)

    raw_rows = bytearray()
    for y in range(height):
        ny = y / max(1, height - 1)
        bg_r = int(16 + 22 * (1.0 - abs(ny - 0.15)))
        bg_g = int(15 + 16 * (1.0 - abs(ny - 0.25)))
        bg_b = int(34 + 36 * (1.0 - abs(ny - 0.20)))
        bg_pixel = bytes((bg_r, bg_g, bg_b))

        row = bytearray(1 + width * 3)
        row[0] = 0  # PNG filter type 0 (None)
        if card_y0 <= y < card_y1:
            t_strip = (y - card_y0) / max(1, card_y1 - card_y0 - 1)
            sc = _sample_gradient(strip_stops, t_strip)
            card_col = b"\x1a\x1c\x2a" if y in row_bands else b"\x0f\x10\x16"
            left_pad = bg_pixel * card_x0
            card_body = card_col * (strip_x - card_x0)
            strip_body = bytes(sc) * (card_x1 - strip_x)
            right_pad = bg_pixel * (width - card_x1)
            row[1:] = left_pad + card_body + strip_body + right_pad
            for sx in sparkles.get(y, ()):
                pos = 1 + sx * 3
                row[pos : pos + 3] = b"\xdc\xe0\xff"
        else:
            row[1:] = bg_pixel * width
        raw_rows.extend(row)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    compressed = zlib.compress(bytes(raw_rows), level=6)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", compressed)
        + _png_chunk(b"IEND", b"")
    )


def render_top_contributors_card(
    data: MonthlyCardData,
    *,
    size: str = DEFAULT_CARD_SIZE,
    background_bytes: bytes | None = None,
    avatars: Mapping[str, bytes | None] | None = None,
) -> bytes:
    """Render a monthly Top Contributors card PNG (uses Pillow when available, stdlib PNG fallback otherwise)."""
    _size_name, (width, height) = parse_card_size(size)
    try:
        import PIL  # noqa: F401
    except ImportError:
        log.warning("Pillow is not installed; rendering fallback stdlib PNG for contributor card")
        return _render_card_stdlib(data, width=width, height=height)
    return _render_card_pillow(
        data,
        width=width,
        height=height,
        background_bytes=background_bytes,
        avatars=avatars,
    )


def generate_monthly_contributors_card(
    store: Store,
    *,
    repository: str = "BerriAI/litellm",
    month: str | None = None,
    limit: int = DEFAULT_CARD_LIMIT,
    size: str = DEFAULT_CARD_SIZE,
    openai_api_key: str | None = None,
    image_model: str | None = None,
    cache_dir: str | Path | None = DEFAULT_CACHE_DIR,
    role_names: Mapping[str, str] | None = None,
    now: datetime | None = None,
    avatar_fetcher: Callable[[str], bytes | None] | None = None,
    background_fetcher: Callable[[str, tuple[int, int]], bytes | None] | None = None,
) -> tuple[MonthlyCardData, bytes, str]:
    """End-to-end helper: query DB, fetch avatars + cached/AI background, and render PNG bytes."""
    size_name, dims = parse_card_size(size)
    data = build_monthly_card_data(
        store,
        repository=repository,
        month=month,
        limit=limit,
        role_names=role_names,
        now=now,
    )
    return render_monthly_contributors_card_from_data(
        data,
        size=size_name,
        openai_api_key=openai_api_key,
        image_model=image_model,
        cache_dir=cache_dir,
        avatar_fetcher=avatar_fetcher,
        background_fetcher=background_fetcher,
    )


def render_monthly_contributors_card_from_data(
    data: MonthlyCardData,
    *,
    size: str = DEFAULT_CARD_SIZE,
    openai_api_key: str | None = None,
    image_model: str | None = None,
    cache_dir: str | Path | None = DEFAULT_CACHE_DIR,
    avatar_fetcher: Callable[[str], bytes | None] | None = None,
    background_fetcher: Callable[[str, tuple[int, int]], bytes | None] | None = None,
) -> tuple[MonthlyCardData, bytes, str]:
    """Render PNG bytes from an already-assembled ``MonthlyCardData`` (used by dashboard & bot)."""
    size_name, dims = parse_card_size(size)
    if background_fetcher is not None:
        bg_bytes = background_fetcher(data.month, dims)
    else:
        bg_bytes = get_or_generate_card_background(
            data.month,
            dims,
            openai_api_key=openai_api_key,
            image_model=image_model,
            cache_dir=cache_dir,
        )
    avatars = fetch_avatars_for_card(data.contributors, avatar_fetcher=avatar_fetcher)
    png_bytes = render_top_contributors_card(
        data,
        size=size_name,
        background_bytes=bg_bytes,
        avatars=avatars,
    )
    return data, png_bytes, card_filename(data.month, size_name=size_name)
