"""Credit GitHub co-authors on merged pull requests for the Friday list and roles."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import urlencode

from aria.core.api import GITHUB_API, github_get_json

_CO_AUTHORED_BY = re.compile(
    r"^Co-authored-by:\s*(.+?)\s*<([^>\s]+)>\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_NOREPLY_EMAIL = re.compile(
    r"^(?:(?P<id>\d+)\+)?(?P<login>[A-Za-z0-9](?:[A-Za-z0-9]|-(?=[A-Za-z0-9])){0,38})"
    r"@users\.noreply\.github\.com$",
    re.IGNORECASE,
)
_GITHUB_LOGIN = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9]|-(?=[A-Za-z0-9])){0,38}$")
_SHA = re.compile(r"^[0-9a-fA-F]{40}$")

Getter = Callable[..., Any]


def parse_co_authored_by(text: str | None) -> list[tuple[str, str]]:
    """Return unique ``(name, email)`` pairs from ``Co-authored-by`` trailers."""
    if not text:
        return []
    found: list[tuple[str, str]] = []
    seen: set[str] = set()
    for match in _CO_AUTHORED_BY.finditer(text):
        name = (match.group(1) or "").strip()
        email = (match.group(2) or "").strip()
        if not name or not email or "@" not in email:
            continue
        key = email.casefold()
        if key in seen:
            continue
        seen.add(key)
        found.append((name, email))
    return found


def login_from_noreply_email(email: str) -> tuple[str | None, int | None]:
    """Parse a GitHub noreply address into ``(login, optional numeric id)``."""
    match = _NOREPLY_EMAIL.fullmatch((email or "").strip())
    if not match:
        return None, None
    login = match.group("login")
    if not login or _is_bot_login(login, ""):
        return None, None
    raw_id = match.group("id")
    user_id = int(raw_id) if raw_id and raw_id.isdigit() else None
    if user_id is not None and user_id <= 0:
        user_id = None
    return login, user_id


def _is_bot_login(login: str, user_type: str = "") -> bool:
    if (user_type or "").lower() == "bot":
        return True
    lowered = (login or "").lower()
    return (not lowered) or lowered.endswith(("[bot]", "-bot")) or "[bot]" in lowered


def _valid_login(login: str | None) -> str | None:
    text = (login or "").strip()
    if not text or not _GITHUB_LOGIN.fullmatch(text) or _is_bot_login(text, ""):
        return None
    return text


def _commit_email_users(commit: dict) -> dict[str, dict[str, Any]]:
    """Map lowercased author/committer emails to their linked GitHub user, if any."""
    mapped: dict[str, dict[str, Any]] = {}
    if not isinstance(commit, dict):
        return mapped
    meta = commit.get("commit") if isinstance(commit.get("commit"), dict) else {}
    for role in ("author", "committer"):
        user = commit.get(role) if isinstance(commit.get(role), dict) else {}
        identity = meta.get(role) if isinstance(meta.get(role), dict) else {}
        email = identity.get("email") if isinstance(identity.get("email"), str) else ""
        login = _valid_login(user.get("login") if isinstance(user.get("login"), str) else "")
        if not email or not login:
            continue
        user_id = user.get("id") if isinstance(user.get("id"), int) and user["id"] > 0 else None
        user_type = user.get("type") if isinstance(user.get("type"), str) else "User"
        if _is_bot_login(login, user_type):
            continue
        mapped[email.casefold()] = {
            "login": login,
            "user_id": user_id,
            "type": user_type or "User",
        }
    return mapped


def _call_getter(getter: Getter, url: str, token: str | None) -> Any:
    try:
        return getter(url, token)
    except TypeError:
        return getter(url, token, pace=False)
    except Exception as error:
        logging.info("Co-author lookup failed for %s: %s", url, error)
        return None


def _iter_pr_commits(
    repository: str,
    number: int,
    token: str | None,
    getter: Getter,
    *,
    deadline: float | None = None,
    max_pages: int = 3,
) -> list[dict]:
    commits: list[dict] = []
    for page in range(1, max(1, max_pages) + 1):
        if deadline is not None and time.monotonic() >= deadline:
            break
        payload = _call_getter(
            getter,
            f"{GITHUB_API}/repos/{repository}/pulls/{number}/commits?per_page=100&page={page}",
            token,
        )
        if not isinstance(payload, list):
            break
        commits.extend(item for item in payload if isinstance(item, dict))
        if len(payload) < 100:
            break
    return commits


def _search_user_by_email(email: str, token: str | None, getter: Getter) -> dict[str, Any] | None:
    params = urlencode({"q": f"{email} in:email", "per_page": 5})
    payload = _call_getter(getter, f"{GITHUB_API}/search/users?{params}", token)
    items = payload.get("items") if isinstance(payload, dict) else None
    if not isinstance(items, list) or len(items) != 1 or not isinstance(items[0], dict):
        return None
    login = _valid_login(items[0].get("login") if isinstance(items[0].get("login"), str) else "")
    if not login:
        return None
    user_id = items[0].get("id") if isinstance(items[0].get("id"), int) and items[0]["id"] > 0 else None
    user_type = items[0].get("type") if isinstance(items[0].get("type"), str) else "User"
    if _is_bot_login(login, user_type):
        return None
    return {"login": login, "user_id": user_id, "type": user_type or "User"}


def _fetch_user(login: str, token: str | None, getter: Getter) -> dict[str, Any] | None:
    payload = _call_getter(getter, f"{GITHUB_API}/users/{login}", token)
    if not isinstance(payload, dict):
        return None
    resolved = _valid_login(payload.get("login") if isinstance(payload.get("login"), str) else login)
    if not resolved:
        return None
    user_id = payload.get("id") if isinstance(payload.get("id"), int) and payload["id"] > 0 else None
    user_type = payload.get("type") if isinstance(payload.get("type"), str) else "User"
    if _is_bot_login(resolved, user_type):
        return None
    return {"login": resolved, "user_id": user_id, "type": user_type or "User"}


def _resolve_trailer(
    email: str,
    *,
    email_users: dict[str, dict[str, Any]],
    token: str | None,
    getter: Getter,
    allow_search: bool,
) -> dict[str, Any] | None:
    login, user_id = login_from_noreply_email(email)
    if login:
        return {"login": login, "user_id": user_id, "type": "User"}
    mapped = email_users.get(email.casefold())
    if mapped:
        return dict(mapped)
    if allow_search:
        return _search_user_by_email(email, token, getter)
    return None


def fetch_pr_coauthors(
    repository: str,
    number: int,
    token: str | None,
    *,
    pull: dict | None = None,
    getter: Getter | None = None,
    list_pr_commits: bool = True,
    deadline: float | None = None,
) -> list[dict[str, Any]]:
    """Return unique human co-authors ``{login, user_id, type}`` for one pull request.

    Trailers are read from the PR body, the squash-merge commit message, and
    commit messages on the PR. Logins come from GitHub noreply addresses, the
    linked commit author/committer, or ``/search/users`` by email. Unresolved
    and bot identities are skipped.
    """
    if not repository or "/" not in repository or not isinstance(number, int) or number <= 0:
        return []
    if deadline is not None and time.monotonic() >= deadline:
        return []
    get = getter or github_get_json
    texts: list[str] = []
    email_users: dict[str, dict[str, Any]] = {}

    loaded_pull = pull if isinstance(pull, dict) else None
    if loaded_pull is None:
        loaded_pull = _call_getter(get, f"{GITHUB_API}/repos/{repository}/pulls/{number}", token)
        loaded_pull = loaded_pull if isinstance(loaded_pull, dict) else None
    if loaded_pull:
        body = loaded_pull.get("body")
        if isinstance(body, str) and body:
            texts.append(body)

    merge_sha = loaded_pull.get("merge_commit_sha") if loaded_pull else None
    if isinstance(merge_sha, str) and _SHA.fullmatch(merge_sha):
        if deadline is None or time.monotonic() < deadline:
            commit = _call_getter(get, f"{GITHUB_API}/repos/{repository}/commits/{merge_sha}", token)
            if isinstance(commit, dict):
                message = (commit.get("commit") or {}).get("message") if isinstance(commit.get("commit"), dict) else None
                if isinstance(message, str) and message:
                    texts.append(message)
                email_users.update(_commit_email_users(commit))

    trailers = []
    seen_emails: set[str] = set()
    for text in texts:
        for name, email in parse_co_authored_by(text):
            if email.casefold() in seen_emails:
                continue
            seen_emails.add(email.casefold())
            trailers.append((name, email))

    need_pr_commits = list_pr_commits or (
        bool(trailers) and any(login_from_noreply_email(email)[0] is None and email.casefold() not in email_users for _, email in trailers)
    )
    pr_commits: list[dict] = []
    if need_pr_commits and (deadline is None or time.monotonic() < deadline):
        pr_commits = _iter_pr_commits(repository, number, token, get, deadline=deadline)
        for commit in pr_commits:
            message = (commit.get("commit") or {}).get("message") if isinstance(commit.get("commit"), dict) else None
            if isinstance(message, str) and message:
                for name, email in parse_co_authored_by(message):
                    if email.casefold() in seen_emails:
                        continue
                    seen_emails.add(email.casefold())
                    trailers.append((name, email))
            email_users.update(_commit_email_users(commit))

    if not trailers:
        return []

    resolved: list[dict[str, Any]] = []
    seen_logins: set[str] = set()
    for _name, email in trailers:
        if deadline is not None and time.monotonic() >= deadline:
            break
        person = _resolve_trailer(
            email,
            email_users=email_users,
            token=token,
            getter=get,
            allow_search=True,
        )
        if not person:
            continue
        login = _valid_login(person.get("login"))
        if not login:
            continue
        key = login.casefold()
        if key in seen_logins:
            continue
        if not person.get("user_id"):
            profile = _fetch_user(login, token, get)
            if profile:
                person = {**person, **{k: v for k, v in profile.items() if v}}
                login = _valid_login(person.get("login")) or login
                key = login.casefold()
                if key in seen_logins:
                    continue
        seen_logins.add(key)
        resolved.append({
            "login": login,
            "user_id": person.get("user_id") if isinstance(person.get("user_id"), int) and person["user_id"] > 0 else None,
            "type": person.get("type") if isinstance(person.get("type"), str) and person["type"] else "User",
        })
    return resolved


def _author_excluded(
    login: str,
    user_type: str,
    author_association: str,
    maintainers: tuple[str, ...] | frozenset[str] | set[str],
    org_members: frozenset[str] | set[str],
    org: str | None,
    *,
    community_associations: frozenset[str],
    staff_login,
) -> bool:
    if not login or _is_bot_login(login, user_type):
        return True
    lowered = login.strip().lower()
    if lowered in {m.lower() for m in maintainers if m}:
        return True
    if org_members and lowered in {m.lower() for m in org_members}:
        return True
    if staff_login and staff_login(login, org):
        return True
    association = (author_association or "").strip().upper()
    if association and association not in community_associations:
        return True
    return False


def expand_rows_with_coauthors(
    rows: list[dict],
    repository: str,
    token: str | None,
    *,
    getter: Getter | None = None,
    maintainers: tuple[str, ...] | frozenset[str] = (),
    org_members: frozenset[str] | set[str] = frozenset(),
    org: str | None = "BerriAI",
    deadline: float | None = None,
    staff_login=None,
    community_associations: frozenset[str] | None = None,
) -> list[dict]:
    """Append one row per resolvable co-author, even when the PR author is excluded.

    Co-author rows are marked ``is_coauthor=True`` so grouping can skip the PR
    author's ``author_association``. Existing maintainer/org/staff/bot
    exclusions still apply to the co-authors themselves.
    """
    if not rows:
        return list(rows)

    def _default_staff(login: str, org_name: str | None) -> bool:
        if not org_name or org_name.lower() != "berriai":
            return False
        lowered = (login or "").lower()
        return lowered.endswith(("-berri", "-berriai")) or lowered == "berriai"

    associations = community_associations or frozenset({"CONTRIBUTOR", "FIRST_TIME_CONTRIBUTOR"})
    staff = staff_login or _default_staff
    get = getter or github_get_json

    indexed = list(rows)
    # Look at staff/maintainer PRs first: that is how community co-authors are otherwise dropped.
    def _priority(item: dict) -> tuple[int, int]:
        login = item.get("login") or ""
        excluded = _author_excluded(
            login,
            item.get("type") or "",
            item.get("author_association") or "",
            maintainers,
            org_members,
            org,
            community_associations=associations,
            staff_login=staff,
        )
        number = item.get("number") if isinstance(item.get("number"), int) else 0
        return (0 if excluded else 1, number or 0)

    seen: set[tuple[str, int]] = set()
    for item in indexed:
        login = (item.get("login") or "").strip()
        number = item.get("number")
        if login and isinstance(number, int):
            seen.add((login.casefold(), number))

    extra: list[dict] = []
    skipped = 0
    for item in sorted(indexed, key=_priority):
        if deadline is not None and time.monotonic() >= deadline:
            skipped += 1
            continue
        number = item.get("number")
        if not isinstance(number, int) or number <= 0:
            continue
        try:
            people = fetch_pr_coauthors(
                repository,
                number,
                token,
                pull=None,
                getter=get,
                list_pr_commits=True,
                deadline=deadline,
            )
        except Exception as error:
            logging.info("Could not load co-authors for %s#%s: %s", repository, number, error)
            continue
        author_login = (item.get("login") or "").strip().casefold()
        for person in people:
            login = (person.get("login") or "").strip()
            if not login or login.casefold() == author_login:
                continue
            key = (login.casefold(), number)
            if key in seen:
                continue
            seen.add(key)
            extra.append({
                "number": number,
                "title": item.get("title") or f"#{number}",
                "url": item.get("url") or "",
                "login": login,
                "type": person.get("type") or "User",
                "user_id": person.get("user_id"),
                "author_association": "",
                "closed_at": item.get("closed_at") or "",
                "is_coauthor": True,
            })
    if skipped:
        logging.info("Co-author enrichment stopped early; skipped %d remaining PRs", skipped)
    if extra:
        logging.info("Weekly merge summary: added %d co-author credit(s) across merged PRs", len(extra))
    return indexed + extra
