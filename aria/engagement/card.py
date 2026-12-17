"""Monthly 'Top Contributors' editorial poster PNG card generator for Aria.

Pure logic and data queries stay stdlib-only; Pillow (``PIL``) is imported lazily
inside the rasterizer so offline stdlib-only unit tests run with zero
third-party packages installed.

Design language:
- Printed zine / indie poster aesthetic on warm archival paper (``#F4EFE6``)
  with subtle organic grain, near-black ink (``#141414``), and vermilion
  (``#E8452C``) used sparingly as the single accent color.
- Bundled OFL fonts (``Fraunces``, ``Space Grotesk``, ``Space Mono``) in
  ``aria/engagement/fonts/`` so output is identical across Linux, macOS, and CI.
- Asymmetric yearbook square photo-grid (1–12 contributors, ``1080x1350`` and
  ``1080x1920``) with a 2x2 hero tile for the top contributor.

Safety invariants:
- Strictly read-only: never posts publicly, never DMs anyone, never writes to GitHub.
- All untrusted GitHub/Discord strings pass through ``discord_safe()`` and ``redact_secrets()``.
- Avatar fetches send zero credentials and only follow HTTPS redirects to
  ``github.com`` or ``avatars.githubusercontent.com``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
import hashlib
import io
import logging
import math
from pathlib import Path
import random
import re
import struct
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
DEFAULT_CACHE_DIR = ".data/contributor_cards"

CARD_HEADLINE = "Thank you to our contributors!"
TOP_STICKER_LABEL = "MOST MERGED"

# Printed poster palette (warm paper, near-black ink, single vermilion accent)
PAPER_RGB: tuple[int, int, int] = (244, 239, 230)       # #F4EFE6
PAPER_WARM_RGB: tuple[int, int, int] = (231, 223, 210)  # #E7DFD2 (subtle monogram / empty box)
INK_RGB: tuple[int, int, int] = (20, 20, 20)            # #141414
INK_MUTED_RGB: tuple[int, int, int] = (74, 69, 62)      # #4A453E (crisp secondary print ink)
RULE_LIGHT_RGB: tuple[int, int, int] = (196, 187, 173)  # #C4BBAD
ACCENT_RGB: tuple[int, int, int] = (232, 69, 44)        # #E8452C (vermilion)

_FONTS_DIR = Path(__file__).resolve().parent / "fonts"
_FONT_DISPLAY_PATH = _FONTS_DIR / "Fraunces.ttf"
_FONT_SANS_PATH = _FONTS_DIR / "SpaceGrotesk.ttf"
_FONT_MONO_REGULAR_PATH = _FONTS_DIR / "SpaceMono-Regular.ttf"
_FONT_MONO_BOLD_PATH = _FONTS_DIR / "SpaceMono-Bold.ttf"

_MONTH_RE = re.compile(r"^([0-9]{4})-(0[1-9]|1[0-2])$")
_SAFE_GITHUB_LOGIN_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9]|-(?=[A-Za-z0-9])){0,38}$")
_AVATAR_ALLOWED_HOSTS = frozenset({"github.com", "avatars.githubusercontent.com"})
_MAX_AVATAR_BYTES = 2 * 1024 * 1024
_AVATAR_CACHE_TTL_SECONDS = 6 * 3600
_AVATAR_CACHE_MAX_ENTRIES = 256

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


_AVATAR_OPENER = build_opener(ProxyHandler({}), _SafeAvatarRedirects()).open

_CACHE_LOCK = threading.Lock()
_AVATAR_MEM_CACHE: dict[str, tuple[float, bytes | None]] = {}


def reset_card_caches_for_tests() -> None:
    """Clear in-memory avatar cache (for deterministic tests)."""
    with _CACHE_LOCK:
        _AVATAR_MEM_CACHE.clear()


def _safe_text(raw: object, *, limit: int = 80) -> str:
    text = discord_safe(redact_secrets(str(raw or "")))
    text = re.sub(r"[\x00-\x1f\x7f]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > limit:
        return text[: max(1, limit - 3)].rstrip() + "..."
    return text


def _sanitize_error(raw: object) -> str:
    return _safe_text(redact_secrets(str(raw or "")), limit=200)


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


def format_footer_total(total_merged_prs: int, total_contributors: int) -> str:
    """Format the one-line editorial footer summary."""
    pr_word = "merged PR" if total_merged_prs == 1 else "merged PRs"
    people_word = "person" if total_contributors == 1 else "people"
    return f"{total_merged_prs:,} {pr_word} from {total_contributors:,} {people_word} this month"


def _select_role_badge(
    earned_roles: set[str],
    *,
    month_merged: int,
    lifetime_merged: int,
    role_names: Mapping[str, str] | None = None,
) -> tuple[str, str]:
    """Choose the highest-prestige earned role, applying qualifies_oss_champion rules."""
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

    url = f"https://github.com/{clean}.png?size=460"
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


# ---------------------------------------------------------------------------
# Pure layout math for the asymmetric yearbook grid (tested offline without PIL)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GridTileSpec:
    index: int
    col: int
    row: int
    col_span: int
    row_span: int
    is_hero: bool


def compute_yearbook_grid(count: int) -> tuple[int, int, tuple[GridTileSpec, ...]]:
    """Compute an asymmetric yearbook grid ``(cols, rows, tiles)`` for ``0..12`` contributors.

    Contributor #1 gets a featured larger tile (2x2 for N >= 3, 2-col for N == 2,
    hero single for N == 1).
    """
    n = max(0, min(MAX_CARD_LIMIT, int(count)))
    if n == 0:
        return 1, 1, ()
    if n == 1:
        return 1, 1, (GridTileSpec(0, 0, 0, 1, 1, True),)
    if n == 2:
        return 3, 1, (
            GridTileSpec(0, 0, 0, 2, 1, True),
            GridTileSpec(1, 2, 0, 1, 1, False),
        )
    if n <= 6:
        # 3 columns: #1 is 2x2 at (0..1, 0..1), #2 & #3 stacked at col 2, #4..#6 on row 2
        tiles: list[GridTileSpec] = [
            GridTileSpec(0, 0, 0, 2, 2, True),
            GridTileSpec(1, 2, 0, 1, 1, False),
            GridTileSpec(2, 2, 1, 1, 1, False),
        ]
        for idx in range(3, n):
            tiles.append(GridTileSpec(idx, idx - 3, 2, 1, 1, False))
        rows = 2 if n == 3 else 3
        return 3, rows, tuple(tiles)

    # 7..12 contributors: 4-column asymmetric grid
    # Rows 0..1: #1 is 2x2 at (0..1, 0..1); #2,#3 at row 0 cols 2..3; #4,#5 at row 1 cols 2..3
    # Row 2: #6..#9 across cols 0..3
    # Row 3: #10..#12 across cols 0..2 (col 3 left open as editorial breathing room)
    tiles = [
        GridTileSpec(0, 0, 0, 2, 2, True),
        GridTileSpec(1, 2, 0, 1, 1, False),
        GridTileSpec(2, 3, 0, 1, 1, False),
        GridTileSpec(3, 2, 1, 1, 1, False),
        GridTileSpec(4, 3, 1, 1, 1, False),
    ]
    for idx in range(5, min(n, 9)):
        tiles.append(GridTileSpec(idx, idx - 5, 2, 1, 1, False))
    for idx in range(9, n):
        tiles.append(GridTileSpec(idx, idx - 9, 3, 1, 1, False))
    rows = 3 if n <= 9 else 4
    return 4, rows, tuple(tiles)


# ---------------------------------------------------------------------------
# Bundled OFL font loaders & Pillow editorial poster renderer
# ---------------------------------------------------------------------------


def _seed_for_month(month: str) -> int:
    digest = hashlib.sha256(f"litellm-poster:{month}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def _load_display_font(size: int, *, weight: int = 880, opsz: int = 144, soft: int = 35, wonk: int = 1) -> Any:
    from PIL import ImageFont

    if _FONT_DISPLAY_PATH.is_file():
        font = ImageFont.truetype(str(_FONT_DISPLAY_PATH), size)
        try:
            # Fraunces axis order: [Optical Size, Weight, Softness, Wonky]
            font.set_variation_by_axes([opsz, weight, soft, wonk])
        except Exception:
            pass
        return font
    return ImageFont.load_default()


def _load_sans_font(size: int, *, weight: int = 700) -> Any:
    from PIL import ImageFont

    if _FONT_SANS_PATH.is_file():
        font = ImageFont.truetype(str(_FONT_SANS_PATH), size)
        try:
            font.set_variation_by_axes([weight])
        except Exception:
            pass
        return font
    return ImageFont.load_default()


def _load_mono_font(size: int, *, bold: bool = False) -> Any:
    from PIL import ImageFont

    path = _FONT_MONO_BOLD_PATH if bold else _FONT_MONO_REGULAR_PATH
    if path.is_file():
        return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def _build_paper_canvas_pillow(width: int, height: int, month: str) -> Any:
    """Render warm archival paper (#F4EFE6) with very subtle deterministic cotton-paper grain."""
    from PIL import Image, ImageDraw

    rng = random.Random(_seed_for_month(month))
    base = Image.new("RGB", (width, height), PAPER_RGB)

    # Fine, low-contrast paper grain tile (180x180 tiled seamlessly across the poster).
    tile_s = 180
    tile = Image.new("RGB", (tile_s, tile_s), PAPER_RGB)
    px = tile.load()
    pr, pg, pb = PAPER_RGB
    for y in range(tile_s):
        for x in range(tile_s):
            delta = rng.randint(-4, 4)
            # Occasional subtle warm paper fiber fleck
            if rng.random() < 0.014:
                delta -= rng.randint(4, 9)
            px[x, y] = (
                max(0, min(255, pr + delta)),
                max(0, min(255, pg + delta - (1 if delta < -5 else 0))),
                max(0, min(255, pb + delta - (2 if delta < -5 else 0))),
            )

    for ty in range(0, height, tile_s):
        for tx in range(0, width, tile_s):
            base.paste(tile, (tx, ty))

    canvas = base.convert("RGBA")
    # Tiny faint cotton-fiber hairlines at 5% ink opacity for print tactility
    fibers = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    fdraw = ImageDraw.Draw(fibers)
    for _ in range(140):
        fx = rng.randint(0, width - 1)
        fy = rng.randint(0, height - 1)
        flen = rng.randint(4, 14)
        angle = rng.uniform(0, math.pi)
        fx2 = int(round(fx + math.cos(angle) * flen))
        fy2 = int(round(fy + math.sin(angle) * flen))
        fdraw.line((fx, fy, fx2, fy2), fill=(110, 98, 82, rng.randint(10, 20)), width=1)
    canvas.alpha_composite(fibers)
    return canvas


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


def _draw_tracked_text(
    draw: Any,
    xy: tuple[float, float],
    text: str,
    font: Any,
    *,
    fill: tuple[int, int, int, int],
    tracking: float = 0.0,
) -> float:
    """Draw single-line text with optional letter-spacing; returns final x."""
    x, y = xy
    if tracking <= 0.0:
        draw.text((x, y), text, font=font, fill=fill)
        return x + float(draw.textlength(text, font=font))
    cur = x
    for ch in text:
        draw.text((cur, y), ch, font=font, fill=fill)
        cur += float(draw.textlength(ch, font=font)) + tracking
    return cur - tracking


def _square_avatar_pillow(
    raw_bytes: bytes | None,
    *,
    size: int,
    display_name: str,
    login: str,
    is_hero: bool,
    border_width: int = 2,
) -> Any:
    """Render a crisp square GitHub avatar photo with an ink border, or an editorial monogram square."""
    from PIL import Image, ImageDraw, ImageOps

    inner = max(8, size - border_width * 2)
    photo = None
    if raw_bytes:
        try:
            with Image.open(io.BytesIO(raw_bytes)) as opened:
                photo = ImageOps.fit(
                    opened.convert("RGB"),
                    (inner, inner),
                    method=Image.Resampling.LANCZOS,
                )
        except Exception:
            photo = None

    if photo is None:
        # Print-palette monogram square (keep #1 ink so its vermilion offset block pops cleanly)
        digest = hashlib.sha256(login.lower().encode()).digest()
        if is_hero:
            bg, fg = INK_RGB, PAPER_RGB
        else:
            swatches = (
                (INK_RGB, PAPER_RGB),
                (PAPER_WARM_RGB, INK_RGB),
            )
            bg, fg = swatches[digest[0] % len(swatches)]

        photo = Image.new("RGB", (inner, inner), bg)
        mdraw = ImageDraw.Draw(photo)

        # Subtle inner hairline frame inside monogram square for print craft
        inset = max(8, inner // 14)
        frame_col = (
            (244, 239, 230) if bg != PAPER_WARM_RGB else (20, 20, 20)
        )
        # Blend subtle inner frame toward background
        soft_frame = tuple(int(bg[i] * 0.72 + frame_col[i] * 0.28) for i in range(3))
        mdraw.rectangle((inset, inset, inner - 1 - inset, inner - 1 - inset), outline=soft_frame, width=1)

        words = [w for w in re.split(r"[\s_-]+", (display_name or login).strip()) if w]
        if len(words) >= 2:
            initials = (words[0][0] + words[1][0]).upper()
        elif words:
            initials = words[0][:2].upper()
        else:
            initials = "?"
        mfont = _load_display_font(max(24, int(inner * 0.40)), weight=860, opsz=72, soft=40, wonk=1)
        bbox = mdraw.textbbox((0, 0), initials, font=mfont)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        mdraw.text(
            ((inner - tw) / 2 - bbox[0], (inner - th) / 2 - bbox[1]),
            initials,
            font=mfont,
            fill=fg,
        )

    out = Image.new("RGBA", (size, size), (*INK_RGB, 255))
    out.paste(photo.convert("RGBA"), (border_width, border_width))
    return out


def _draw_top_sticker_pillow(canvas: Any, *, anchor_right: int, anchor_top: int, scale_factor: float = 1.0) -> None:
    """Paste a small rotated vermilion print sticker ('MOST MERGED') on the #1 tile only."""
    from PIL import Image, ImageDraw

    font_size = max(13, int(round(15 * scale_factor)))
    font = _load_mono_font(font_size, bold=True)
    probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    text = TOP_STICKER_LABEL
    tracking = 1.2
    tw = sum(float(probe.textlength(ch, font=font)) for ch in text) + tracking * max(0, len(text) - 1)
    bbox = probe.textbbox((0, 0), text, font=font)
    th = bbox[3] - bbox[1]

    pad_x = int(round(14 * scale_factor))
    pad_y = int(round(8 * scale_factor))
    bw = int(math.ceil(tw)) + pad_x * 2
    bh = th + pad_y * 2

    # Render at 2x for crisp anti-aliased rotation
    ss = 2
    sticker = Image.new("RGBA", (bw * ss, bh * ss), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(sticker)
    sfont = _load_mono_font(font_size * ss, bold=True)
    sbbox = sdraw.textbbox((0, 0), text, font=sfont)

    # Flat ink offset shadow + vermilion rectangular sticker with sharp ink border
    off = 3 * ss
    tag_w = bw * ss - off
    tag_h = bh * ss - off
    sdraw.rectangle((off, off, bw * ss - 1, bh * ss - 1), fill=(*INK_RGB, 255))
    sdraw.rectangle((0, 0, tag_w - 1, tag_h - 1), fill=(*ACCENT_RGB, 255), outline=(*INK_RGB, 255), width=2 * ss)

    # Center text inside tag_w x tag_h
    stw = sum(float(sdraw.textlength(ch, font=sfont)) for ch in text) + (tracking * ss) * max(0, len(text) - 1)
    sth = sbbox[3] - sbbox[1]
    tx = (tag_w - stw) / 2
    ty = (tag_h - sth) / 2 - sbbox[1]
    _draw_tracked_text(sdraw, (tx, ty), text, sfont, fill=(*PAPER_RGB, 255), tracking=tracking * ss)

    rotated_hi = sticker.rotate(-4.5, expand=True, resample=Image.Resampling.BICUBIC)
    rotated = rotated_hi.resize(
        (max(1, rotated_hi.width // ss), max(1, rotated_hi.height // ss)),
        Image.Resampling.LANCZOS,
    )
    px = anchor_right - rotated.width + int(round(12 * scale_factor))
    py = anchor_top - int(round(14 * scale_factor))
    canvas.alpha_composite(rotated, (px, py))


def _draw_handle_and_prs_line(
    draw: Any,
    *,
    x: int,
    y: int,
    max_width: int,
    login: str,
    merged_prs: int,
    font_reg: Any,
    font_bold: Any,
    accent_prs: bool,
) -> int:
    """Draw ``@handle · N PRs`` in baseline-locked monospace; never clips ``N PRs``."""
    pr_unit = "PR" if merged_prs == 1 else "PRs"
    pr_str = f"{merged_prs} {pr_unit}"
    sep = " · "

    pr_w = float(draw.textlength(pr_str, font=font_bold))
    sep_w = float(draw.textlength(sep, font=font_reg))
    handle_budget = max_width - pr_w - sep_w
    handle_text = _truncate_to_width(draw, f"@{login}", font_reg, handle_budget)

    # Lock Regular and Bold onto the exact same typographic baseline
    ascent, descent = font_bold.getmetrics()
    baseline_y = y + ascent

    cur_x = float(x)
    if handle_text:
        draw.text((cur_x, baseline_y), handle_text, font=font_reg, fill=(*INK_MUTED_RGB, 255), anchor="ls")
        cur_x += float(draw.textlength(handle_text, font=font_reg))
        draw.text((cur_x, baseline_y), sep, font=font_reg, fill=(*INK_MUTED_RGB, 255), anchor="ls")
        cur_x += sep_w

    pr_fill = (*ACCENT_RGB, 255) if accent_prs else (*INK_RGB, 255)
    draw.text((cur_x, baseline_y), pr_str, font=font_bold, fill=pr_fill, anchor="ls")
    return y + ascent + max(2, descent // 2)


def _render_card_pillow(
    data: MonthlyCardData,
    *,
    width: int,
    height: int,
    avatars: Mapping[str, bytes | None] | None = None,
) -> bytes:
    """Render the printed poster / yearbook grid card using Pillow and bundled OFL fonts."""
    from PIL import ImageDraw

    is_story = height >= 1700
    canvas = _build_paper_canvas_pillow(width, height, data.month)
    draw = ImageDraw.Draw(canvas)

    margin_x = 64
    content_w = width - margin_x * 2
    top_y = 58 if is_story else 42

    # 1. Masthead rule + secondary line (Month · BerriAI/litellm)
    draw.line((margin_x, top_y, width - margin_x, top_y), fill=(*INK_RGB, 255), width=2)

    kicker_y = top_y + 14
    kicker_font_bold = _load_mono_font(17 if is_story else 16, bold=True)
    kicker_font_reg = _load_mono_font(17 if is_story else 16, bold=False)

    month_upper = data.month_label.upper()
    _draw_tracked_text(
        draw,
        (margin_x, kicker_y),
        month_upper,
        kicker_font_bold,
        fill=(*INK_RGB, 255),
        tracking=1.4,
    )
    repo_label = data.repository
    repo_w = float(draw.textlength(repo_label, font=kicker_font_reg))
    draw.text(
        (width - margin_x - repo_w, kicker_y),
        repo_label,
        font=kicker_font_reg,
        fill=(*INK_MUTED_RGB, 255),
    )

    # 2. Big, confident 2-line display headline set in Fraunces Black
    # Exact headline text: "Thank you to our contributors!"
    line1 = "Thank you to"
    line2 = "our contributors!"
    headline_size = 114 if is_story else 104
    headline_font = _load_display_font(headline_size, weight=880, opsz=144, soft=35, wonk=1)

    # Shrink gracefully only if wider than printable column
    while headline_size > 56 and max(
        draw.textlength(line1, font=headline_font),
        draw.textlength(line2, font=headline_font),
    ) > content_w:
        headline_size -= 2
        headline_font = _load_display_font(headline_size, weight=880, opsz=144, soft=35, wonk=1)

    h_y1 = kicker_y + (42 if is_story else 30)
    b1 = draw.textbbox((0, 0), line1, font=headline_font)
    b2 = draw.textbbox((0, 0), line2, font=headline_font)
    draw.text((margin_x - b1[0], h_y1 - b1[1]), line1, font=headline_font, fill=(*INK_RGB, 255))

    line_step = int(round(headline_size * 0.92))
    h_y2 = h_y1 + line_step
    draw.text((margin_x - b2[0], h_y2 - b2[1]), line2, font=headline_font, fill=(*INK_RGB, 255))

    # Crisp vermilion editorial underline strictly under "contributors!"
    our_prefix = "our "
    prefix_w = float(draw.textlength(our_prefix, font=headline_font))
    line2_w = float(draw.textlength(line2, font=headline_font))
    underline_y = h_y2 + (b2[3] - b2[1]) + (7 if is_story else 5)
    draw.rectangle(
        (
            int(round(margin_x + prefix_w)),
            underline_y,
            int(round(margin_x + line2_w)),
            underline_y + (8 if is_story else 7),
        ),
        fill=(*ACCENT_RGB, 255),
    )

    header_rule_y = underline_y + (34 if is_story else 24)
    draw.line((margin_x, header_rule_y, width - margin_x, header_rule_y), fill=(*INK_RGB, 255), width=2)

    # 3. Footer geometry reserved cleanly at the bottom
    footer_bottom_margin = 52 if is_story else 40
    footer_h = 84 if is_story else 76
    footer_rule_y = height - footer_bottom_margin - footer_h

    # 4. Yearbook square photo-grid (1..12 contributors, asymmetric layout)
    grid_top = header_rule_y + (34 if is_story else 26)
    grid_bottom = footer_rule_y - (32 if is_story else 24)
    grid_avail_h = max(160, grid_bottom - grid_top)

    contribs = data.contributors
    count = len(contribs)
    avatar_map = avatars or {}

    if count == 0:
        box_h = 180
        box_y = grid_top + (grid_avail_h - box_h) // 2
        draw.rectangle(
            (margin_x, box_y, width - margin_x, box_y + box_h),
            fill=(*PAPER_WARM_RGB, 255),
            outline=(*INK_RGB, 255),
            width=2,
        )
        efont = _load_sans_font(28, weight=700)
        esub = _load_mono_font(16, bold=False)
        msg1 = f"No merged human PRs recorded for {data.month_label}."
        msg2 = "Check another UTC month or run /contributor action:refresh."
        m1 = _truncate_to_width(draw, msg1, efont, content_w - 64)
        m2 = _truncate_to_width(draw, msg2, esub, content_w - 64)
        draw.text((margin_x + 32, box_y + 48), m1, font=efont, fill=(*INK_RGB, 255))
        draw.text((margin_x + 32, box_y + 102), m2, font=esub, fill=(*INK_MUTED_RGB, 255))
    else:
        cols, rows, tile_specs = compute_yearbook_grid(count)
        gutter_x = 28 if cols <= 3 else 24
        gutter_y = (32 if is_story else 24) if rows <= 3 else (28 if is_story else 16)

        if cols == 1:
            col_w = content_w
        else:
            col_w = (content_w - gutter_x * (cols - 1)) // cols

        row_h = (grid_avail_h - gutter_y * (rows - 1)) // rows

        # Regular tile typography block height scales cleanly with density
        compact_portrait = (not is_story) and rows >= 4
        reg_text_h = 62 if compact_portrait else (74 if cols == 4 else 84)
        reg_photo_s = max(96, min(col_w, row_h - reg_text_h))
        actual_row_h = reg_photo_s + reg_text_h

        # Center the grid vertically inside grid_avail_h with generous whitespace
        if count == 1:
            hero_box_w = min(content_w, 540 if is_story else 480)
            hero_photo_s = min(hero_box_w, grid_avail_h - 150)
            total_grid_h = hero_photo_s + 140
        else:
            total_grid_h = actual_row_h * rows + gutter_y * (rows - 1)

        origin_y = grid_top + max(0, (grid_avail_h - total_grid_h) // 2)

        # Render tiles (draw regular tiles first, hero tile last so sticker overlaps cleanly)
        ordered_specs = sorted(tile_specs, key=lambda s: (1 if s.is_hero else 0, s.index))
        for spec in ordered_specs:
            item = contribs[spec.index]
            tile_x = margin_x + spec.col * (col_w + gutter_x)
            tile_w = col_w * spec.col_span + gutter_x * (spec.col_span - 1)

            if count == 1:
                tile_y = origin_y
                tile_h = total_grid_h
                photo_s = hero_photo_s
            else:
                tile_y = origin_y + spec.row * (actual_row_h + gutter_y)
                tile_h = actual_row_h * spec.row_span + gutter_y * (spec.row_span - 1)
                if spec.is_hero:
                    hero_text_reserve = 112 if compact_portrait else (138 if cols == 4 else 150)
                    photo_s = max(140, min(tile_w, tile_h - hero_text_reserve))
                else:
                    photo_s = reg_photo_s

            # Photo placement (left-aligned to the architectural column line)
            photo_x = tile_x
            photo_y = tile_y

            if spec.is_hero:
                # Flat screenprint vermilion offset block behind #1 square photo (zero blur/glow)
                off = 8 if photo_s >= 320 else 6
                draw.rectangle(
                    (photo_x + off, photo_y + off, photo_x + photo_s + off, photo_y + photo_s + off),
                    fill=(*ACCENT_RGB, 255),
                )

            avatar_img = _square_avatar_pillow(
                avatar_map.get(item.github_login),
                size=photo_s,
                display_name=item.display_name,
                login=item.github_login,
                is_hero=spec.is_hero,
                border_width=3 if spec.is_hero else 2,
            )
            canvas.alpha_composite(avatar_img, (photo_x, photo_y))

            if spec.is_hero:
                _draw_top_sticker_pillow(
                    canvas,
                    anchor_right=photo_x + photo_s,
                    anchor_top=photo_y,
                    scale_factor=1.0 if photo_s >= 360 else 0.88,
                )

            # Typography block directly beneath the square photo
            text_top = photo_y + photo_s + (14 if spec.is_hero else (8 if compact_portrait else 11))
            text_w = max(photo_s, tile_w)

            if spec.is_hero:
                name_size = 38 if photo_s >= 380 else (30 if photo_s >= 300 else 25)
                meta_size = 19 if photo_s >= 380 else 15
                role_size = 13 if photo_s >= 380 else 12
                gap_1 = 9 if photo_s >= 380 else 6
                gap_2 = 8 if photo_s >= 380 else 5
            elif compact_portrait:
                name_size = 16
                meta_size = 11
                role_size = 10
                gap_1 = 4
                gap_2 = 4
            elif cols == 4:
                name_size = 20 if is_story else 19
                meta_size = 13
                role_size = 12 if is_story else 11
                gap_1 = 5
                gap_2 = 5
            else:
                name_size = 24 if is_story else 21
                meta_size = 14
                role_size = 12
                gap_1 = 6
                gap_2 = 5

            font_name = _load_sans_font(name_size, weight=700)
            font_meta_reg = _load_mono_font(meta_size, bold=False)
            font_meta_bold = _load_mono_font(meta_size, bold=True)
            font_role = _load_mono_font(role_size, bold=False)

            name_str = _truncate_to_width(draw, item.display_name, font_name, text_w)
            nb = draw.textbbox((0, 0), name_str or "Ag", font=font_name)
            draw.text((photo_x, text_top - nb[1]), name_str, font=font_name, fill=(*INK_RGB, 255))

            meta_y = text_top + (nb[3] - nb[1]) + gap_1
            after_meta_y = _draw_handle_and_prs_line(
                draw,
                x=photo_x,
                y=meta_y,
                max_width=text_w,
                login=item.github_login,
                merged_prs=item.merged_prs,
                font_reg=font_meta_reg,
                font_bold=font_meta_bold,
                accent_prs=spec.is_hero,
            )

            # Optional plain small-caps role (never a pill!) + Discord handle if linked
            role_parts: list[str] = []
            if item.role_badge and item.role_key != "contributor":
                role_parts.append(item.role_badge.upper())
            if item.discord_name and item.discord_name.lower() != item.github_login.lower():
                if spec.is_hero or not role_parts:
                    role_parts.append(f"DC @{item.discord_name.upper()}")
            if role_parts:
                role_line = _truncate_to_width(draw, " · ".join(role_parts), font_role, text_w)
                role_y = after_meta_y + gap_2
                if role_y + role_size <= tile_y + tile_h + 6:
                    _draw_tracked_text(
                        draw,
                        (photo_x, role_y),
                        role_line,
                        font_role,
                        fill=(*INK_MUTED_RGB, 255),
                        tracking=0.5,
                    )

        # Subtle unboxed editorial colophon note in the open bottom-right cell when asymmetric (e.g. N=8, N=12)
        occupied = {
            (c, r)
            for s in tile_specs
            for c in range(s.col, s.col + s.col_span)
            for r in range(s.row, s.row + s.row_span)
        }
        empty_corner = (cols - 1, rows - 1)
        if cols >= 3 and count >= 4 and empty_corner not in occupied:
            ex = margin_x + empty_corner[0] * (col_w + gutter_x)
            ey = origin_y + empty_corner[1] * (actual_row_h + gutter_y)
            cfont_b = _load_mono_font(12, bold=True)
            cfont_r = _load_mono_font(12, bold=False)
            year_s, mon_s = data.month.split("-")
            # Align quietly near bottom of open cell, matching the row's photo bottom edge
            colophon_y = ey + reg_photo_s - 66
            draw.rectangle((ex, colophon_y, ex + 28, colophon_y + 3), fill=(*ACCENT_RGB, 255))
            _draw_tracked_text(
                draw,
                (ex, colophon_y + 14),
                f"NO. {mon_s} / {year_s}",
                cfont_b,
                fill=(*INK_RGB, 255),
                tracking=1.0,
            )
            draw.text((ex, colophon_y + 34), "HUMANS ONLY", font=cfont_r, fill=(*INK_MUTED_RGB, 255))
            draw.text((ex, colophon_y + 52), "CO-AUTHORS INCL.", font=cfont_r, fill=(*INK_MUTED_RGB, 255))

    # 5. Editorial footer below crisp ink rule
    draw.line((margin_x, footer_rule_y, width - margin_x, footer_rule_y), fill=(*INK_RGB, 255), width=2)

    total_font = _load_sans_font(21 if is_story else 19, weight=600)
    total_line = format_footer_total(data.total_merged_prs, data.total_contributors)
    total_y = footer_rule_y + (16 if is_story else 14)
    draw.text((margin_x, total_y), total_line, font=total_font, fill=(*INK_RGB, 255))

    bottom_row_y = total_y + (36 if is_story else 32)
    wordmark_font = _load_display_font(22 if is_story else 20, weight=850, opsz=36, soft=25, wonk=0)
    repo_footer_font = _load_mono_font(15 if is_story else 14, bold=False)

    draw.text((margin_x, bottom_row_y), "LiteLLM", font=wordmark_font, fill=(*INK_RGB, 255))
    footer_url = f"github.com/{data.repository}"
    fu_w = float(draw.textlength(footer_url, font=repo_footer_font))
    wb = draw.textbbox((0, 0), "LiteLLM", font=wordmark_font)
    fb = draw.textbbox((0, 0), footer_url, font=repo_footer_font)
    url_y = bottom_row_y + max(0, ((wb[3] - wb[1]) - (fb[3] - fb[1])) // 2)
    draw.text((width - margin_x - fu_w, url_y), footer_url, font=repo_footer_font, fill=(*INK_MUTED_RGB, 255))

    out_buf = io.BytesIO()
    canvas.convert("RGB").save(out_buf, format="PNG", optimize=True)
    return out_buf.getvalue()


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _render_card_stdlib(data: MonthlyCardData, *, width: int, height: int) -> bytes:
    """Zero-dependency stdlib PNG fallback when Pillow is not installed (offline CI)."""
    margin_x = 64
    top_rule_y = 58 if height >= 1700 else 42
    header_rule_y = 330 if height >= 1700 else 284
    footer_rule_y = height - (136 if height >= 1700 else 116)
    hero_x0 = margin_x
    hero_x1 = min(width - margin_x, margin_x + 420)
    hero_y0 = header_rule_y + 30
    hero_y1 = min(footer_rule_y - 40, hero_y0 + 420)

    paper_bytes = bytes(PAPER_RGB)
    ink_bytes = bytes(INK_RGB)
    accent_bytes = bytes(ACCENT_RGB)
    warm_bytes = bytes(PAPER_WARM_RGB)

    full_paper_row = b"\x00" + paper_bytes * width
    rule_row = (
        b"\x00"
        + paper_bytes * margin_x
        + ink_bytes * (width - margin_x * 2)
        + paper_bytes * margin_x
    )

    raw_rows: list[bytes] = []
    for y in range(height):
        if y in {top_rule_y, top_rule_y + 1, header_rule_y, header_rule_y + 1, footer_rule_y, footer_rule_y + 1}:
            raw_rows.append(rule_row)
            continue
        if header_rule_y - 26 <= y <= header_rule_y - 20:
            # Vermilion headline underline
            ul_x0 = margin_x + 150
            ul_x1 = min(width - margin_x, margin_x + 760)
            row = bytearray(full_paper_row)
            row[1 + ul_x0 * 3 : 1 + ul_x1 * 3] = accent_bytes * (ul_x1 - ul_x0)
            raw_rows.append(bytes(row))
            continue
        if data.contributors and hero_y0 <= y <= hero_y1 + 8:
            row = bytearray(full_paper_row)
            # Vermilion offset block + warm square placeholder with ink border
            if hero_y0 + 8 <= y <= hero_y1 + 8:
                sx0, sx1 = hero_x0 + 8, hero_x1 + 8
                row[1 + sx0 * 3 : 1 + sx1 * 3] = accent_bytes * (sx1 - sx0)
            if hero_y0 <= y <= hero_y1:
                if y in {hero_y0, hero_y0 + 1, hero_y1 - 1, hero_y1}:
                    row[1 + hero_x0 * 3 : 1 + hero_x1 * 3] = ink_bytes * (hero_x1 - hero_x0)
                else:
                    row[1 + hero_x0 * 3 : 1 + (hero_x0 + 2) * 3] = ink_bytes * 2
                    row[1 + (hero_x0 + 2) * 3 : 1 + (hero_x1 - 2) * 3] = warm_bytes * (hero_x1 - hero_x0 - 4)
                    row[1 + (hero_x1 - 2) * 3 : 1 + hero_x1 * 3] = ink_bytes * 2
            raw_rows.append(bytes(row))
            continue
        raw_rows.append(full_paper_row)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"".join(raw_rows), level=6)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


def generate_monthly_contributors_card(
    store: Store,
    *,
    repository: str = "BerriAI/litellm",
    month: str | None = None,
    limit: int = DEFAULT_CARD_LIMIT,
    size: str = DEFAULT_CARD_SIZE,
    role_names: Mapping[str, str] | None = None,
    now: datetime | None = None,
    avatar_fetcher: Callable[[str], bytes | None] | None = None,
    **_legacy_kwargs: Any,
) -> tuple[MonthlyCardData, bytes, str]:
    """Query the store, fetch avatars, and render the monthly poster PNG card."""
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
        size=size,
        avatar_fetcher=avatar_fetcher,
    )


def render_monthly_contributors_card_from_data(
    data: MonthlyCardData,
    *,
    size: str = DEFAULT_CARD_SIZE,
    avatar_fetcher: Callable[[str], bytes | None] | None = None,
    **_legacy_kwargs: Any,
) -> tuple[MonthlyCardData, bytes, str]:
    """Render PNG bytes from an already-assembled ``MonthlyCardData`` (used by dashboard & bot)."""
    size_name, dims = parse_card_size(size)
    avatars = fetch_avatars_for_card(data.contributors, avatar_fetcher=avatar_fetcher)

    try:
        import PIL  # noqa: F401
        has_pillow = True
    except ImportError:
        has_pillow = False

    if has_pillow:
        png_bytes = _render_card_pillow(
            data,
            width=dims[0],
            height=dims[1],
            avatars=avatars,
        )
    else:
        log.warning("Pillow is not installed; rendering fallback stdlib PNG for contributor card")
        png_bytes = _render_card_stdlib(data, width=dims[0], height=dims[1])

    filename = card_filename(data.month, size_name=size_name)
    return data, png_bytes, filename
