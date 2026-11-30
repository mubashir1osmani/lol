"""Todo list of pull requests shared in Discord.

``pr_link_posters`` is the source of truth: the bot records every non-bot guild
message that contains a ``github.com/<repo>/pull/<N>`` link (live gateway,
review-thread backfill, and ``/links-backfill``). Pickup names live in
``pr_claims`` because nothing else records which maintainer took a PR.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from aria.core.config import is_discord_id
from aria.core.store import Store
from aria.pr_review.reviews import discord_safe, redact_secrets

log = logging.getLogger(__name__)

DEFAULT_GITHUB_REPO = "BerriAI/litellm"
GITHUB_LOOKUP_LIMIT = 40
GITHUB_CACHE_SECONDS = 600.0
GITHUB_MISS_CACHE_SECONDS = 60.0
_GITHUB_API = "https://api.github.com"
_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_LOGIN_RE = re.compile(r"^[A-Za-z0-9-]+$")
_AVATAR_PREFIX = "https://avatars.githubusercontent.com/"


class _NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        raise RuntimeError("GitHub API redirects are disabled")


_open_request = build_opener(ProxyHandler({}), _NoRedirects()).open


def resolve_db_path(env: Mapping[str, str], *, cwd: Path | None = None) -> str | None:
    """Path to the bot SQLite file, or None when the dashboard should not open one.

    ``DASHBOARD_DB_PATH`` wins, then ``ROLES_DB_PATH``. When neither is set, use
    the bot's default ``.data/contributor_roles.db`` only if that file already
    exists so a dashboard boot does not create an empty database.
    """
    explicit = (env.get("DASHBOARD_DB_PATH") or env.get("ROLES_DB_PATH") or "").strip()
    if explicit:
        return explicit
    default = (cwd or Path.cwd()) / ".data" / "contributor_roles.db"
    if default.is_file():
        return str(default)
    return None


def repository_from_env(env: Mapping[str, str]) -> str:
    repo = (env.get("GITHUB_REPOSITORY") or DEFAULT_GITHUB_REPO).strip() or DEFAULT_GITHUB_REPO
    if not _REPO_RE.fullmatch(repo):
        return DEFAULT_GITHUB_REPO
    return repo


def github_token_from_env(env: Mapping[str, str]) -> str | None:
    for key in ("GITHUB_TOKEN", "GITHUB_ACTOR_TOKEN"):
        token = (env.get(key) or "").strip()
        if token:
            return token
    return None


def public_text(raw: object, *, limit: int = 180) -> str:
    """Collapse untrusted GitHub or Discord text and strip pings and secrets."""
    text = discord_safe(redact_secrets(str(raw or "")))
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > limit:
        return text[: limit - 3].rstrip() + "..."
    return text


def format_age(start: datetime, now: datetime) -> str:
    seconds = int((now - start).total_seconds())
    if seconds < 60:
        return "just now"
    if seconds < 3600:
        return f"{seconds // 60}m"
    if seconds < 86400:
        return f"{seconds // 3600}h"
    days = seconds // 86400
    if days < 14:
        return f"{days}d"
    if days < 60:
        return f"{days // 7}w"
    if days < 365:
        months = max(1, days // 30)
        return f"{months}mo"
    return f"{max(1, days // 365)}y"


def parse_timestamp(raw: object) -> datetime | None:
    text = str(raw or "").strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _valid_login(raw: object) -> str:
    text = str(raw or "").strip()
    if not text or text.endswith("[bot]") or not _LOGIN_RE.fullmatch(text):
        return ""
    return text


def _avatar_url(login: str, raw: object) -> str:
    candidate = str(raw or "").strip()
    if (
        login
        and candidate.startswith(_AVATAR_PREFIX)
        and " " not in candidate
        and len(candidate) < 300
    ):
        return candidate
    if login:
        return f"https://github.com/{login}.png"
    return ""


def normalize_github_pull(payload: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Reduce a GitHub pull payload to the fields the Todo list renders."""
    if not isinstance(payload, Mapping):
        return None
    if "login" in payload and "title" in payload and "user" not in payload:
        login = _valid_login(payload.get("login"))
        return {
            "title": str(payload.get("title") or ""),
            "state": str(payload.get("state") or "").lower(),
            "merged": bool(payload.get("merged")),
            "draft": bool(payload.get("draft")),
            "created_at": str(payload.get("created_at") or ""),
            "login": login,
            "avatar_url": str(payload.get("avatar_url") or ""),
        }
    user = payload.get("user") if isinstance(payload.get("user"), Mapping) else {}
    login = _valid_login(user.get("login"))
    return {
        "title": str(payload.get("title") or ""),
        "state": str(payload.get("state") or "").lower(),
        "merged": bool(payload.get("merged")),
        "draft": bool(payload.get("draft")),
        "created_at": str(payload.get("created_at") or ""),
        "login": login,
        "avatar_url": str(user.get("avatar_url") or ""),
    }


def _status(github: Mapping[str, Any] | None, merged_locally: bool) -> str:
    if github:
        if github.get("merged"):
            return "merged"
        if github.get("draft"):
            return "draft"
        state = str(github.get("state") or "")
        if state in {"open", "closed"}:
            return state
    if merged_locally:
        return "merged"
    return "unknown"


def _better_match(current: Mapping[str, Any] | None, candidate: Mapping[str, Any]) -> Mapping[str, Any]:
    if current is None:
        return candidate
    current_conf = float(current.get("confidence") or 0)
    candidate_conf = float(candidate.get("confidence") or 0)
    if candidate_conf > current_conf:
        return candidate
    if candidate_conf < current_conf:
        return current
    if str(candidate.get("matched_at") or "") > str(current.get("matched_at") or ""):
        return candidate
    return current


def _earliest_poster(rows: list[dict]) -> dict:
    return min(rows, key=lambda row: (str(row.get("ts") or ""), str(row.get("message_id") or "")))


def _latest_ts(rows: list[dict]) -> str:
    return max(str(row.get("ts") or "") for row in rows)


def unavailable_todo(repository: str, detail: str) -> dict[str, Any]:
    return {
        "available": False,
        "repository": repository,
        "source": "pr_link_posters",
        "detail": detail,
        "total": 0,
        "unclaimed": 0,
        "open_count": 0,
        "items": [],
    }


def load_discord_todo(
    store: Store,
    repository: str,
    *,
    now: datetime | None = None,
    github_lookup: Callable[[str, int], Mapping[str, Any] | None] | None = None,
    lookup_limit: int = GITHUB_LOOKUP_LIMIT,
) -> dict[str, Any]:
    """Build the Todo payload from ``pr_link_posters``, links, and optional GitHub metadata."""
    repo = (repository or "").strip()
    if not _REPO_RE.fullmatch(repo):
        raise ValueError("Invalid repository")
    moment = now or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)

    grouped: dict[int, list[dict]] = {}
    for row in store.all_pr_link_posters(repo):
        number = int(row["pr_number"])
        grouped.setdefault(number, []).append(row)

    claims = {int(row["number"]): row for row in store.pr_claims(repo)}
    link_by_discord = {str(row["discord_id"]): row for row in store.all_links()}
    link_by_login = {str(row["github_login"]).lower(): row for row in store.all_links()}
    match_by_discord: dict[str, Mapping[str, Any]] = {}
    match_by_login: dict[str, Mapping[str, Any]] = {}
    for row in store.all_confirmed_matches():
        discord_id = str(row.get("discord_id") or "")
        if is_discord_id(discord_id):
            match_by_discord[discord_id] = _better_match(match_by_discord.get(discord_id), row)
        login = str(row.get("github_login") or "").lower()
        if login:
            match_by_login[login] = row

    github_by_number: dict[int, dict[str, Any]] = {}
    if github_lookup is not None and grouped:
        ordered = sorted(grouped, key=lambda number: _latest_ts(grouped[number]), reverse=True)
        for number in ordered[: max(0, int(lookup_limit))]:
            try:
                raw = github_lookup(repo, number)
            except Exception:
                log.warning("GitHub lookup failed for %s#%s", repo, number)
                raw = None
            normalized = normalize_github_pull(raw)
            if normalized is not None:
                github_by_number[number] = normalized

    items: list[dict[str, Any]] = []
    for number, rows in grouped.items():
        poster = _earliest_poster(rows)
        poster_id = str(poster.get("discord_id") or "")
        shared_at = str(poster.get("ts") or "")
        github = github_by_number.get(number)
        merged = store.get_pull(repo, number)
        login = ""
        if github:
            login = _valid_login(github.get("login"))
        if not login and merged:
            login = _valid_login(merged.get("github_login"))
        if not login and is_discord_id(poster_id):
            linked = link_by_discord.get(poster_id)
            if linked:
                login = _valid_login(linked.get("github_login"))
            if not login:
                matched = match_by_discord.get(poster_id)
                if matched:
                    login = _valid_login(matched.get("github_login"))

        discord_id = ""
        if login:
            linked_login = link_by_login.get(login.lower())
            if linked_login and is_discord_id(str(linked_login.get("discord_id") or "")):
                discord_id = str(linked_login["discord_id"])
            else:
                matched_login = match_by_login.get(login.lower())
                if matched_login and is_discord_id(str(matched_login.get("discord_id") or "")):
                    discord_id = str(matched_login["discord_id"])
        if not discord_id and is_discord_id(poster_id):
            discord_id = poster_id

        title = public_text(github.get("title") if github else "", limit=180)
        if not title and merged:
            title = public_text(merged.get("title") or "", limit=180)
        if not title:
            title = f"PR #{number}"

        created_raw = str(github.get("created_at") or "") if github else ""
        age_source = parse_timestamp(created_raw) or parse_timestamp(shared_at)
        claim = claims.get(number)
        claimed_by = public_text(claim.get("claimed_by") if claim else "", limit=40)
        items.append({
            "pr_number": number,
            "title": title,
            "pr_url": f"https://github.com/{repo}/pull/{number}",
            "status": _status(github, merged is not None),
            "age": format_age(age_source, moment) if age_source is not None else "",
            "created_at": created_raw,
            "shared_at": shared_at,
            "github_login": login,
            "github_url": f"https://github.com/{login}" if login else "",
            "avatar_url": _avatar_url(login, github.get("avatar_url") if github else ""),
            "discord_id": discord_id,
            "claimed_by": claimed_by,
            "claimed_at": str(claim.get("claimed_at") or "") if claim and claimed_by else "",
        })

    items.sort(key=lambda item: (str(item["shared_at"]), int(item["pr_number"])), reverse=True)
    return {
        "available": True,
        "repository": repo,
        "source": "pr_link_posters",
        "detail": "",
        "total": len(items),
        "unclaimed": sum(1 for item in items if not item["claimed_by"]),
        "open_count": sum(1 for item in items if item["status"] in {"open", "draft"}),
        "items": items,
    }


def fetch_github_pull(
    repository: str,
    number: int,
    token: str | None,
    *,
    opener: Callable[..., Any] | None = None,
    timeout: float = 8.0,
) -> dict[str, Any] | None:
    """Read one public pull request. Returns None on any failure. Never follows redirects."""
    if not _REPO_RE.fullmatch(repository) or not isinstance(number, int) or number <= 0:
        return None
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "aria-pr-dashboard",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = Request(f"{_GITHUB_API}/repos/{repository}/pulls/{number}", headers=headers)
    open_fn = opener or _open_request
    try:
        with open_fn(request, timeout=timeout) as response:
            status = getattr(response, "status", None) or response.getcode()
            body = response.read()
    except (HTTPError, URLError, TimeoutError, OSError, RuntimeError):
        return None
    if status != 200 or not body:
        return None
    try:
        payload = json.loads(body)
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    return normalize_github_pull(payload)


def caching_github_lookup(
    token: str | None,
    *,
    opener: Callable[..., Any] | None = None,
    ttl_seconds: float = GITHUB_CACHE_SECONDS,
    miss_ttl_seconds: float = GITHUB_MISS_CACHE_SECONDS,
    clock: Callable[[], float] | None = None,
) -> Callable[[str, int], dict[str, Any] | None]:
    """Lookup that remembers GitHub responses so a dashboard refresh does not refetch every PR."""
    cache: dict[tuple[str, int], tuple[float, dict[str, Any] | None]] = {}
    lock = threading.Lock()
    now_fn = clock or time.monotonic

    def lookup(repository: str, number: int) -> dict[str, Any] | None:
        key = (repository.lower(), int(number))
        current = now_fn()
        with lock:
            hit = cache.get(key)
            if hit is not None:
                age = current - hit[0]
                limit = ttl_seconds if hit[1] is not None else miss_ttl_seconds
                if age < limit:
                    return hit[1]
        value = fetch_github_pull(repository, number, token, opener=opener)
        with lock:
            cache[key] = (now_fn(), value)
        return value

    return lookup
