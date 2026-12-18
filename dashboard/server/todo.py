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
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from aria.core.config import is_discord_id
from aria.core.internal_api import build_pr_queue_snapshot
from aria.core.store import (
    Store,
    TODO_CARD_NOTES_MAX_CHARS,
    VALID_TODO_STAGES,
)
from aria.core.tracing import discord_source_url
from aria.pr_review.reviews import discord_safe, redact_secrets
from dashboard.server.worker_client import WorkerApiClient

log = logging.getLogger(__name__)

DEFAULT_GITHUB_REPO = "BerriAI/litellm"
GITHUB_LOOKUP_LIMIT = 40
GITHUB_LOOKUP_WORKERS = 8
GITHUB_FETCH_TIMEOUT_SECONDS = 4.0
GITHUB_CACHE_SECONDS = 600.0
GITHUB_MISS_CACHE_SECONDS = 60.0
_GITHUB_API = "https://api.github.com"
_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_LOGIN_RE = re.compile(r"^[A-Za-z0-9-]+$")
_AVATAR_PREFIX = "https://avatars.githubusercontent.com/"
_MAX_PR_NUMBER = 10_000_000
_BARE_PR_INPUT_RE = re.compile(
    r"^(?:#|(?:pr|pull(?:\s+request)?)\s*#?\s*|pull/)?([1-9][0-9]{0,7})$",
    re.IGNORECASE,
)
_REPO_PR_SHORTHAND_RE = re.compile(
    r"^(?:(?:https?://)?(?:www\.)?github\.com/)?([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)(?:/pull/|#)([1-9][0-9]{0,7})(?:/.*)?$",
    re.IGNORECASE,
)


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


def public_notes(raw: object, *, limit: int = TODO_CARD_NOTES_MAX_CHARS) -> str:
    """Sanitize multi-line handoff/test notes while preserving line breaks."""
    text = str(raw or "").replace("\r\n", "\n").replace("\r", "\n")
    text = discord_safe(redact_secrets(text))
    text = "".join(ch for ch in text if ch == "\n" or ord(ch) >= 32)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) > limit:
        return text[: limit - 3].rstrip() + "..."
    return text


def parse_pr_input(raw: object, expected_repo: str) -> int:
    """Parse a PR number (``#59495``, ``PR 59495``, ``59495``) or GitHub PR URL for ``expected_repo``."""
    if isinstance(raw, bool):
        raise ValueError("Enter a pull request number (e.g. #59495) or GitHub PR URL.")
    if isinstance(raw, int):
        if 1 <= raw <= _MAX_PR_NUMBER:
            return raw
        raise ValueError("Pull request number is out of range.")
    text = str(raw or "").strip()
    if not text or len(text) > 300:
        raise ValueError("Enter a pull request number (e.g. #59495) or GitHub PR URL.")

    bare = _BARE_PR_INPUT_RE.fullmatch(text)
    if bare:
        num = int(bare.group(1))
        if 1 <= num <= _MAX_PR_NUMBER:
            return num
        raise ValueError("Pull request number is out of range.")

    if "://" in text:
        try:
            parts = urlsplit(text)
        except ValueError as err:
            raise ValueError("Invalid pull request URL.") from err
        host = (parts.hostname or "").lower()
        if parts.scheme not in {"http", "https"} or host not in {"github.com", "www.github.com"} or parts.username or parts.password:
            raise ValueError(f"Pull request URL must be a GitHub PR link for {expected_repo}.")
        path_match = re.fullmatch(r"/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/pull/([1-9][0-9]{0,7})(?:/.*)?", parts.path)
        if not path_match:
            raise ValueError(f"Pull request URL must be a GitHub PR link for {expected_repo}.")
        found_repo, num_str = path_match.group(1), path_match.group(2)
        if found_repo.lower() != expected_repo.lower():
            raise ValueError(f"Pull request URL must belong to {expected_repo}.")
        num = int(num_str)
        if 1 <= num <= _MAX_PR_NUMBER:
            return num
        raise ValueError("Pull request number is out of range.")

    shorthand = _REPO_PR_SHORTHAND_RE.fullmatch(text)
    if shorthand:
        found_repo, num_str = shorthand.group(1), shorthand.group(2)
        if found_repo.lower() != expected_repo.lower():
            raise ValueError(f"Pull request must belong to {expected_repo}.")
        num = int(num_str)
        if 1 <= num <= _MAX_PR_NUMBER:
            return num
        raise ValueError("Pull request number is out of range.")

    raise ValueError("Enter a pull request number (e.g. #59495) or GitHub PR URL.")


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


def _effective_stage(stored_stage: str, status: str, claimed_by: str) -> str:
    if status in {"merged", "closed"}:
        return "done"
    clean = str(stored_stage or "").strip().lower()
    if clean in VALID_TODO_STAGES:
        return clean
    if claimed_by:
        return "testing"
    return "to_test"


def _empty_stage_counts() -> dict[str, int]:
    return {stage: 0 for stage in VALID_TODO_STAGES}


def unavailable_todo(repository: str, detail: str) -> dict[str, Any]:
    return {
        "available": False,
        "repository": repository,
        "source": "pr_link_posters",
        "detail": detail,
        "total": 0,
        "unclaimed": 0,
        "open_count": 0,
        "stage_counts": _empty_stage_counts(),
        "known_people": [],
        "items": [],
    }


def _lookup_github_pulls(
    repo: str,
    numbers: list[int],
    github_lookup: Callable[[str, int], Mapping[str, Any] | None],
    *,
    max_workers: int = GITHUB_LOOKUP_WORKERS,
    cache_only: bool = False,
) -> dict[int, dict[str, Any]]:
    """Resolve GitHub PR metadata, running live lookups concurrently and preserving order."""
    if not numbers:
        return {}

    unique_numbers = list(dict.fromkeys(numbers))
    is_caching = isinstance(github_lookup, CachingGitHubLookup)
    is_cache_only_view = bool(getattr(github_lookup, "is_cache_only", False))

    if cache_only and not is_caching and not is_cache_only_view:
        return {}

    def _fetch_one(number: int) -> tuple[int, dict[str, Any] | None]:
        try:
            if cache_only and is_caching:
                raw = github_lookup(repo, number, cache_only=True)
            else:
                raw = github_lookup(repo, number)
        except Exception:
            log.warning("GitHub lookup failed for %s#%s", repo, number)
            return number, None
        return number, normalize_github_pull(raw)

    github_by_number: dict[int, dict[str, Any]] = {}
    worker_count = min(max(1, int(max_workers)), len(unique_numbers))
    if cache_only or is_cache_only_view or worker_count <= 1:
        for number in unique_numbers:
            num, normalized = _fetch_one(number)
            if normalized is not None:
                github_by_number[num] = normalized
        return github_by_number

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = [executor.submit(_fetch_one, number) for number in unique_numbers]
        for future in futures:
            num, normalized = future.result()
            if normalized is not None:
                github_by_number[num] = normalized
    return github_by_number


def build_discord_todo(
    snapshot: Mapping[str, Any],
    *,
    now: datetime | None = None,
    github_lookup: Callable[[str, int], Mapping[str, Any] | None] | None = None,
    lookup_limit: int = GITHUB_LOOKUP_LIMIT,
    guild_id: str | None = None,
    cache_only: bool = False,
    max_workers: int = GITHUB_LOOKUP_WORKERS,
) -> dict[str, Any]:
    """Build the Todo Kanban payload from a PR queue snapshot and optional GitHub metadata."""
    repo = str(snapshot.get("repository") or "").strip()
    if not _REPO_RE.fullmatch(repo):
        raise ValueError("Invalid repository")
    moment = now or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)

    eff_guild_id = str(snapshot.get("guild_id") or guild_id or "").strip()
    if not is_discord_id(eff_guild_id):
        eff_guild_id = ""

    raw_items = [row for row in (snapshot.get("items") or []) if isinstance(row, Mapping)]
    raw_map = snapshot.get("login_discord_map")
    login_discord_map: dict[str, str] = {}
    if isinstance(raw_map, Mapping):
        for login_key, did in raw_map.items():
            key = str(login_key or "").strip().lower()
            val = str(did or "").strip()
            if key and is_discord_id(val):
                login_discord_map[key] = val

    github_by_number: dict[int, dict[str, Any]] = {}
    eff_limit = max(0, int(lookup_limit))
    if github_lookup is not None and raw_items and eff_limit > 0:
        ordered = sorted(
            raw_items,
            key=lambda row: str(row.get("latest_shared_at") or row.get("shared_at") or ""),
            reverse=True,
        )
        is_cache_read = cache_only or bool(getattr(github_lookup, "is_cache_only", False))
        # Cache-only reads are pure in-memory lookups, so checking all rows keeps
        # cached metadata for PRs beyond lookup_limit without any network cost.
        rows_to_lookup = ordered if is_cache_read else ordered[:eff_limit]
        lookup_numbers = [int(row["pr_number"]) for row in rows_to_lookup]
        github_by_number = _lookup_github_pulls(
            repo,
            lookup_numbers,
            github_lookup,
            max_workers=max_workers,
            cache_only=cache_only,
        )

    items: list[dict[str, Any]] = []
    stage_counts = _empty_stage_counts()
    people_by_lower: dict[str, str] = {}

    for row in raw_items:
        number = int(row["pr_number"])
        poster_id = str(row.get("poster_discord_id") or "")
        shared_at = str(row.get("shared_at") or "")
        github = github_by_number.get(number)
        merged_locally = bool(row.get("merged"))

        login = ""
        if github:
            login = _valid_login(github.get("login"))
        if not login:
            login = _valid_login(row.get("merged_login"))
        if not login:
            login = _valid_login(row.get("linked_login"))

        discord_id = ""
        if login:
            mapped_id = login_discord_map.get(login.lower(), "")
            if is_discord_id(mapped_id):
                discord_id = mapped_id
        if not discord_id and is_discord_id(poster_id):
            discord_id = poster_id

        title = public_text(github.get("title") if github else "", limit=180)
        if not title:
            title = public_text(row.get("merged_title") or "", limit=180)
        if not title:
            title = f"PR #{number}"

        created_raw = str(github.get("created_at") or "") if github else ""
        age_source = parse_timestamp(created_raw) or parse_timestamp(shared_at)
        claimed_by = public_text(row.get("claimed_by") or "", limit=40)
        claimed_at = str(row.get("claimed_at") or "") if claimed_by else ""
        maintainer = public_text(row.get("maintainer") or "", limit=40)
        notes = public_notes(row.get("notes") or "")
        status = _status(github, merged_locally)
        stage = _effective_stage(str(row.get("stage") or ""), status, claimed_by)
        card_source = str(row.get("card_source") or "").strip().lower()
        if card_source not in {"discord", "manual"}:
            card_source = "discord" if poster_id else "manual"
        updated_at = str(row.get("updated_at") or "")

        discord_url = str(row.get("discord_url") or "").strip()
        if not discord_url.startswith("https://discord.com/channels/"):
            discord_url = ""
        if not discord_url and eff_guild_id:
            thread_id = str(row.get("discord_thread_id") or "")
            channel_id = str(row.get("discord_channel_id") or "")
            message_id = str(row.get("discord_message_id") or "")
            if is_discord_id(thread_id):
                discord_url = discord_source_url(eff_guild_id, thread_id)
            elif is_discord_id(channel_id):
                discord_url = discord_source_url(
                    eff_guild_id,
                    channel_id,
                    message_id if is_discord_id(message_id) else None,
                )

        stage_counts[stage] = stage_counts.get(stage, 0) + 1
        for person in (claimed_by, maintainer):
            if person:
                people_by_lower.setdefault(person.casefold(), person)

        items.append({
            "pr_number": number,
            "title": title,
            "pr_url": f"https://github.com/{repo}/pull/{number}",
            "status": status,
            "stage": stage,
            "age": format_age(age_source, moment) if age_source is not None else "",
            "created_at": created_raw,
            "shared_at": shared_at,
            "github_login": login,
            "github_url": f"https://github.com/{login}" if login else "",
            "avatar_url": _avatar_url(login, github.get("avatar_url") if github else ""),
            "discord_id": discord_id,
            "discord_url": discord_url,
            "claimed_by": claimed_by,
            "claimed_at": claimed_at,
            "maintainer": maintainer,
            "notes": notes,
            "card_source": card_source,
            "updated_at": updated_at,
        })

    items.sort(key=lambda item: (str(item["shared_at"]), int(item["pr_number"])), reverse=True)
    known_people = sorted(people_by_lower.values(), key=str.casefold)
    return {
        "available": True,
        "repository": repo,
        "source": "pr_link_posters",
        "detail": "",
        "total": len(items),
        "unclaimed": sum(1 for item in items if not item["claimed_by"]),
        "open_count": sum(1 for item in items if item["status"] in {"open", "draft"}),
        "stage_counts": stage_counts,
        "known_people": known_people,
        "items": items,
    }


def load_discord_todo(
    store: Store,
    repository: str,
    *,
    now: datetime | None = None,
    github_lookup: Callable[[str, int], Mapping[str, Any] | None] | None = None,
    lookup_limit: int = GITHUB_LOOKUP_LIMIT,
    guild_id: str | None = None,
    cache_only: bool = False,
    max_workers: int = GITHUB_LOOKUP_WORKERS,
) -> dict[str, Any]:
    """Build the Todo payload from local SQLite ``pr_link_posters``, cards, links, and GitHub."""
    snapshot = build_pr_queue_snapshot(store, repository, limit=None, guild_id=guild_id)
    return build_discord_todo(
        snapshot,
        now=now,
        github_lookup=github_lookup,
        lookup_limit=lookup_limit,
        guild_id=guild_id,
        cache_only=cache_only,
        max_workers=max_workers,
    )


def load_discord_todo_from_worker(
    worker_client: WorkerApiClient,
    repository: str,
    *,
    now: datetime | None = None,
    github_lookup: Callable[[str, int], Mapping[str, Any] | None] | None = None,
    lookup_limit: int = GITHUB_LOOKUP_LIMIT,
    guild_id: str | None = None,
    cache_only: bool = False,
    max_workers: int = GITHUB_LOOKUP_WORKERS,
) -> dict[str, Any]:
    """Build the Todo payload by reading the PR queue from the worker internal API."""
    snapshot = worker_client.fetch_pr_queue(repository)
    return build_discord_todo(
        snapshot,
        now=now,
        github_lookup=github_lookup,
        lookup_limit=lookup_limit,
        guild_id=guild_id,
        cache_only=cache_only,
        max_workers=max_workers,
    )


def fetch_github_pull(
    repository: str,
    number: int,
    token: str | None,
    *,
    opener: Callable[..., Any] | None = None,
    timeout: float = GITHUB_FETCH_TIMEOUT_SECONDS,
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


class _CacheOnlyGitHubLookup:
    """Two-argument cache-only view over a ``CachingGitHubLookup``."""

    is_cache_only: bool = True

    def __init__(self, parent: CachingGitHubLookup) -> None:
        self._parent = parent

    def __call__(self, repository: str, number: int) -> dict[str, Any] | None:
        return self._parent(repository, number, cache_only=True)


class CachingGitHubLookup:
    """Thread-safe caching GitHub PR lookup supporting live and cache-only reads."""

    def __init__(
        self,
        token: str | None = None,
        *,
        opener: Callable[..., Any] | None = None,
        fetcher: Callable[[str, int], Mapping[str, Any] | None] | None = None,
        ttl_seconds: float = GITHUB_CACHE_SECONDS,
        miss_ttl_seconds: float = GITHUB_MISS_CACHE_SECONDS,
        timeout: float = GITHUB_FETCH_TIMEOUT_SECONDS,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._token = token
        self._opener = opener
        self._fetcher = fetcher
        self._ttl_seconds = ttl_seconds
        self._miss_ttl_seconds = miss_ttl_seconds
        self._timeout = timeout
        self._clock = clock or time.monotonic
        self._cache: dict[tuple[str, int], tuple[float, dict[str, Any] | None]] = {}
        self._lock = threading.Lock()

    def __call__(
        self,
        repository: str,
        number: int,
        *,
        cache_only: bool = False,
    ) -> dict[str, Any] | None:
        key = (repository.lower(), int(number))
        current = self._clock()
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                if cache_only:
                    return hit[1]
                age = current - hit[0]
                limit = self._ttl_seconds if hit[1] is not None else self._miss_ttl_seconds
                if age < limit:
                    return hit[1]
        if cache_only:
            return None
        if self._fetcher is not None:
            value = normalize_github_pull(self._fetcher(repository, number))
        else:
            value = fetch_github_pull(
                repository,
                number,
                self._token,
                opener=self._opener,
                timeout=self._timeout,
            )
        with self._lock:
            self._cache[key] = (self._clock(), value)
        return value

    def get_cached(self, repository: str, number: int) -> dict[str, Any] | None:
        return self(repository, number, cache_only=True)

    def cache_only_view(self) -> Callable[[str, int], dict[str, Any] | None]:
        return _CacheOnlyGitHubLookup(self)


def caching_github_lookup(
    token: str | None,
    *,
    opener: Callable[..., Any] | None = None,
    fetcher: Callable[[str, int], Mapping[str, Any] | None] | None = None,
    ttl_seconds: float = GITHUB_CACHE_SECONDS,
    miss_ttl_seconds: float = GITHUB_MISS_CACHE_SECONDS,
    timeout: float = GITHUB_FETCH_TIMEOUT_SECONDS,
    clock: Callable[[], float] | None = None,
) -> CachingGitHubLookup:
    """Lookup that remembers GitHub responses so a dashboard refresh does not refetch every PR."""
    return CachingGitHubLookup(
        token,
        opener=opener,
        fetcher=fetcher,
        ttl_seconds=ttl_seconds,
        miss_ttl_seconds=miss_ttl_seconds,
        timeout=timeout,
        clock=clock,
    )
