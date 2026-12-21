"""Credit GitHub co-authors on merged pull requests for the Friday list and roles."""

from __future__ import annotations

import logging
import math
import re
import time
from collections.abc import Callable, Sequence
from typing import Any
from urllib.parse import urlencode

from aria.core.api import GITHUB_API, TransientAPIError, github_get_json, github_graphql

DEFAULT_BASE_BRANCH = "main"
MAX_COAUTHORS_PER_PR = 8
MAX_RAW_COAUTHOR_TRAILERS_PER_PR = MAX_COAUTHORS_PER_PR * 2

_BACKPORT_BASE_PREFIXES: tuple[str, ...] = (
    "stable/",
    "rc/",
    "release/",
    "releases/",
    "backport/",
    "hotfix/",
)
_BACKPORT_BASE_EXACT: frozenset[str] = frozenset({"stable", "rc", "release"})

_CO_AUTHORED_BY = re.compile(
    r"^Co-authored-by:\s*(.+?)\s*<([^>\s]+)>\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_CHERRY_PICKED_FROM = re.compile(
    r"\(cherry[- ]picked\s+from\s+commit\s+[0-9a-f]{6,40}[^)]*\)",
    re.IGNORECASE,
)
_RETROACTIVE_CREDIT_PHRASE = re.compile(
    r"\b(?:"
    r"retroactive(?:ly)?\s+(?:co-?author(?:ed|ing|ship|s)?|credit(?:ed|ing|s)?|attribut(?:e|ed|ing|ion))"
    r"|(?:co-?author(?:ed|ship|s)?|credit(?:s)?)\s+retroactive(?:ly)?"
    r"|(?:bulk|backfill(?:ing)?)\s+(?:co-?author(?:ed|ship|s)?|credit(?:s)?|attribut(?:e|ion))"
    r"|co-?author\s+backfill"
    r")\b",
    re.IGNORECASE,
)
_NOREPLY_EMAIL = re.compile(
    r"^(?:(?P<id>\d+)\+)?(?P<login>[A-Za-z0-9](?:[A-Za-z0-9]|-(?=[A-Za-z0-9])){0,38})"
    r"@users\.noreply\.github\.com$",
    re.IGNORECASE,
)
_GITHUB_LOGIN = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9]|-(?=[A-Za-z0-9])){0,38}$")
_SHA = re.compile(r"^[0-9a-fA-F]{40}$")

COAUTHOR_GRAPHQL_BATCH_SIZE = 25
COAUTHOR_RATE_LIMIT_MAX_RETRIES = 4
COAUTHOR_RATE_LIMIT_BASE_DELAY = 2.0
COAUTHOR_RATE_LIMIT_MAX_DELAY = 60.0

# Known AI coding agents and automation accounts whose GitHub user type is "User"
# without a "[bot]" / "-bot" suffix. Matched by exact lowercased login only so
# human handles containing "ai" or "agent" (e.g. ryanh-ai, oss-agent-shin) are never excluded.
AI_AND_AUTOMATION_LOGINS: frozenset[str] = frozenset({
    "allcontributors",
    "claude",
    "codecov",
    "coderabbitai",
    "copilot",
    "copilot-swe-agent",
    "cursoragent",
    "dependabot",
    "dependabot-preview",
    "devin-ai-integration",
    "ellipsis-dev",
    "gemini-code-assist",
    "github-actions",
    "github-copilot",
    "greptile-apps",
    "linear-app",
    "mend-bolt-for-github",
    "mergify",
    "netlify",
    "pre-commit-ci",
    "renovate",
    "snyk-bot",
    "sourcery-ai",
    "sweep-ai",
    "vercel",
    "web-flow",
})

AI_AND_AUTOMATION_EMAILS: frozenset[str] = frozenset({
    "action@github.com",
    "claude@anthropic.com",
    "copilot@github.com",
    "cursoragent@cursor.com",
    "github-actions@github.com",
    "noreply@anthropic.com",
    "noreply@github.com",
})


def extract_base_ref(pr_or_item: object) -> str | None:
    """Return a PR's target branch name when present on a GraphQL node, REST PR, or row dict."""
    if not isinstance(pr_or_item, dict):
        return None
    for key in ("baseRefName", "base_ref"):
        val = pr_or_item.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    base = pr_or_item.get("base")
    if isinstance(base, dict):
        ref = base.get("ref")
        if isinstance(ref, str) and ref.strip():
            return ref.strip()
    pr_meta = pr_or_item.get("pull_request")
    if isinstance(pr_meta, dict):
        nested_base = pr_meta.get("base")
        if isinstance(nested_base, dict):
            ref = nested_base.get("ref")
            if isinstance(ref, str) and ref.strip():
                return ref.strip()
    return None


def is_backport_base_branch(base_ref: str | None) -> bool:
    """True when ``base_ref`` targets a release/backport branch such as ``stable/*`` or ``rc/*``."""
    ref = (base_ref or "").strip().lower()
    if not ref:
        return False
    return ref in _BACKPORT_BASE_EXACT or ref.startswith(_BACKPORT_BASE_PREFIXES)


def is_excluded_base_branch(
    base_ref: str | None,
    *,
    default_branch: str | None = DEFAULT_BASE_BRANCH,
) -> bool:
    """True when ``base_ref`` is explicitly present and is a backport branch or not ``default_branch``.

    Absent/empty ``base_ref`` returns False so GitHub REST ``/search/issues`` items
    (which omit ``base`` after server-side ``base:<default_branch>`` filtering) are not dropped.
    """
    ref = (base_ref or "").strip()
    if not ref:
        return False
    if is_backport_base_branch(ref):
        return True
    expected = (default_branch or "").strip()
    if expected and ref.lower() != expected.lower():
        return True
    return False


def is_cherry_pick_message(text: str | None) -> bool:
    """True when ``text`` contains a git cherry-pick provenance note."""
    if not isinstance(text, str) or not text:
        return False
    return _CHERRY_PICKED_FROM.search(text) is not None


def is_retroactive_credit_message(text: str | None) -> bool:
    """True when ``text`` explicitly declares bulk/retroactive co-author crediting."""
    if not isinstance(text, str) or not text:
        return False
    return _RETROACTIVE_CREDIT_PHRASE.search(text) is not None


def is_bulk_coauthor_trailers(
    trailers: Sequence[tuple[str, str]],
    *,
    max_coauthors: int = MAX_COAUTHORS_PER_PR,
) -> bool:
    """True when non-automation ``Co-authored-by`` trailers exceed the single-PR collaboration cap."""
    if max_coauthors <= 0 or not trailers:
        return False
    non_auto: list[tuple[str, str]] = [
        (name, email)
        for name, email in trailers
        if email and not is_automation_email(email)
    ]
    if len(non_auto) > max_coauthors * 2:
        return True
    distinct_identities: set[str] = set()
    for name, email in non_auto:
        login, _uid = login_from_noreply_email(email)
        if login:
            distinct_identities.add(login.casefold())
            continue
        norm_name = " ".join((name or "").strip().split()).casefold()
        distinct_identities.add(norm_name or email.strip().casefold())
    return len(distinct_identities) > max_coauthors


def is_bot_or_automation_login(login: str, user_type: str = "") -> bool:
    """True when ``login``/``user_type`` belongs to a GitHub bot or AI coding agent account."""
    if (user_type or "").lower() == "bot":
        return True
    lowered = (login or "").strip().lower()
    if not lowered:
        return True
    if lowered.endswith(("[bot]", "-bot")) or "[bot]" in lowered:
        return True
    return lowered in AI_AND_AUTOMATION_LOGINS


def is_automation_email(email: str) -> bool:
    """True when a commit/trailer email belongs to a known AI agent or automation identity."""
    normalized = (email or "").strip().casefold()
    if not normalized:
        return False
    if normalized in AI_AND_AUTOMATION_EMAILS or "[bot]@" in normalized:
        return True
    login, _uid = login_from_noreply_email(normalized)
    if login and is_bot_or_automation_login(login):
        return True
    return False

Getter = Callable[..., Any]
GraphQLCaller = Callable[..., Any]


class _CoAuthorRateLimitError(TransientAPIError):
    """Raised internally when GitHub rate limits persist after co-author lookup retries."""


def _is_rate_limit_error(error: Exception) -> bool:
    if isinstance(error, TransientAPIError):
        return True
    text = str(error)
    return "HTTP 403" in text or "HTTP 429" in text or "rate limit" in text.lower()


def _rate_limit_backoff_delay(
    error: Exception,
    attempt: int,
    *,
    deadline: float | None = None,
) -> float | None:
    if attempt >= COAUTHOR_RATE_LIMIT_MAX_RETRIES:
        return None
    retry_after = getattr(error, "retry_after", None)
    if isinstance(retry_after, (int, float)) and math.isfinite(retry_after) and retry_after > 0:
        if retry_after > COAUTHOR_RATE_LIMIT_MAX_DELAY:
            return None
        delay = max(0.5, float(retry_after))
    else:
        delay = min(COAUTHOR_RATE_LIMIT_MAX_DELAY, COAUTHOR_RATE_LIMIT_BASE_DELAY * (2 ** attempt))
    if deadline is not None:
        left = deadline - time.monotonic()
        if left <= delay + 1.0:
            return None
    return delay


def _graphql_errors_rate_limited(errors: Any) -> tuple[bool, list[str]]:
    if not isinstance(errors, list):
        return False, []
    rate_limited = False
    messages: list[str] = []
    for item in errors:
        if not isinstance(item, dict):
            continue
        err_type = str(item.get("type") or "").strip().upper()
        err_msg = str(item.get("message") or "").strip()
        if err_type == "RATE_LIMITED" or "rate limit" in err_msg.lower():
            rate_limited = True
        if err_msg:
            messages.append(err_msg[:200])
    return rate_limited, messages


def _build_coauthor_graphql_query(pr_numbers: list[int]) -> str:
    selections = " ".join(
        f"p{idx}: pullRequest(number: {int(num)}) {{ ...P }}"
        for idx, num in enumerate(pr_numbers)
    )
    return (
        f"query BatchPrCoauthors($owner: String!, $name: String!) {{ "
        f"repository(owner: $owner, name: $name) {{ {selections} }} }} "
        "fragment P on PullRequest { "
        "number title body baseRefName "
        "mergeCommit { ...C } "
        "commits(first: 50) { pageInfo { hasNextPage } nodes { commit { ...C } } } "
        "} "
        "fragment C on Commit { "
        "message "
        "authors(first: 10) { nodes { email user { login databaseId } } } "
        "committer { email user { login databaseId } } "
        "}"
    )


def _graphql_commit_email_users(commit: dict) -> dict[str, dict[str, Any]]:
    mapped: dict[str, dict[str, Any]] = {}
    if not isinstance(commit, dict):
        return mapped
    actors: list[dict] = []
    authors = commit.get("authors")
    if isinstance(authors, dict) and isinstance(authors.get("nodes"), list):
        actors.extend(node for node in authors["nodes"] if isinstance(node, dict))
    single_author = commit.get("author")
    if isinstance(single_author, dict):
        actors.append(single_author)
    committer = commit.get("committer")
    if isinstance(committer, dict):
        actors.append(committer)
    for actor in actors:
        email = actor.get("email") if isinstance(actor.get("email"), str) else ""
        user = actor.get("user") if isinstance(actor.get("user"), dict) else {}
        login = _valid_login(user.get("login") if isinstance(user.get("login"), str) else "")
        if not email or not login:
            continue
        raw_id = user.get("databaseId")
        user_id = raw_id if isinstance(raw_id, int) and raw_id > 0 else None
        if _is_bot_login(login, "User"):
            continue
        mapped[email.casefold()] = {
            "login": login,
            "user_id": user_id,
            "type": "User",
        }
    return mapped


def _collect_trailers_from_text(
    text: object,
    trailers: list[tuple[str, str]],
    seen_emails: set[str],
    *,
    cherry_picked_emails: set[str] | None = None,
    fresh_emails: set[str] | None = None,
) -> bool:
    """Append non-cherry-pick, non-retroactive trailers from ``text``.

    Returns True when ``text`` declares bulk/retroactive co-author crediting.
    """
    if not isinstance(text, str) or not text:
        return False
    if is_retroactive_credit_message(text):
        return True
    if "co-authored-by:" not in text.lower():
        return False
    if is_cherry_pick_message(text):
        if cherry_picked_emails is not None:
            for _name, email in _parse_raw_co_authored_by(text):
                cherry_picked_emails.add(email.casefold())
        return False
    for name, email in _parse_raw_co_authored_by(text):
        key = email.casefold()
        if fresh_emails is not None:
            fresh_emails.add(key)
        if key in seen_emails:
            continue
        seen_emails.add(key)
        trailers.append((name, email))
    return False


def _filter_cherry_pick_only_trailers(
    trailers: list[tuple[str, str]],
    cherry_picked_emails: set[str] | frozenset[str],
    fresh_commit_emails: set[str] | frozenset[str],
) -> list[tuple[str, str]]:
    drop = set(cherry_picked_emails) - set(fresh_commit_emails)
    if not drop:
        return trailers
    return [(name, email) for name, email in trailers if email.casefold() not in drop]


def _parse_graphql_pr_node(
    node: dict,
    *,
    default_branch: str | None = DEFAULT_BASE_BRANCH,
    max_coauthors: int | None = MAX_COAUTHORS_PER_PR,
) -> dict[str, Any]:
    """Extract only Co-authored-by trailers and needed email->user mappings, discarding raw bodies/messages."""
    base_ref = extract_base_ref(node)
    if is_excluded_base_branch(base_ref, default_branch=default_branch):
        return {
            "trailers": (),
            "email_users": {},
            "has_more_commits": False,
            "excluded_base": True,
            "skip_coauthors": True,
            "cherry_picked_emails": frozenset(),
            "fresh_commit_emails": frozenset(),
        }

    if is_retroactive_credit_message(node.get("title")):
        return {
            "trailers": (),
            "email_users": {},
            "has_more_commits": False,
            "excluded_base": False,
            "skip_coauthors": True,
            "cherry_picked_emails": frozenset(),
            "fresh_commit_emails": frozenset(),
        }

    trailers: list[tuple[str, str]] = []
    seen_emails: set[str] = set()
    email_users: dict[str, dict[str, Any]] = {}
    cherry_picked_emails: set[str] = set()
    fresh_commit_emails: set[str] = set()

    retroactive = _collect_trailers_from_text(
        node.get("body"),
        trailers,
        seen_emails,
        cherry_picked_emails=cherry_picked_emails,
    )
    merge_commit = node.get("mergeCommit")
    if not retroactive and isinstance(merge_commit, dict):
        if _collect_trailers_from_text(
            merge_commit.get("message"),
            trailers,
            seen_emails,
            cherry_picked_emails=cherry_picked_emails,
        ):
            retroactive = True
        else:
            email_users.update(_graphql_commit_email_users(merge_commit))
    commits_conn = node.get("commits")
    has_more_commits = False
    if not retroactive and isinstance(commits_conn, dict):
        page_info = commits_conn.get("pageInfo")
        if isinstance(page_info, dict):
            has_more_commits = bool(page_info.get("hasNextPage"))
        nodes = commits_conn.get("nodes")
        if isinstance(nodes, list):
            for entry in nodes:
                commit = entry.get("commit") if isinstance(entry, dict) else None
                if not isinstance(commit, dict):
                    continue
                if _collect_trailers_from_text(
                    commit.get("message"),
                    trailers,
                    seen_emails,
                    cherry_picked_emails=cherry_picked_emails,
                    fresh_emails=fresh_commit_emails,
                ):
                    retroactive = True
                    break
                email_users.update(_graphql_commit_email_users(commit))

    if retroactive:
        return {
            "trailers": (),
            "email_users": {},
            "has_more_commits": False,
            "excluded_base": False,
            "skip_coauthors": True,
            "cherry_picked_emails": frozenset(),
            "fresh_commit_emails": frozenset(),
        }

    trailers = _filter_cherry_pick_only_trailers(trailers, cherry_picked_emails, fresh_commit_emails)

    if max_coauthors is not None and is_bulk_coauthor_trailers(trailers, max_coauthors=max_coauthors):
        logging.info(
            "Skipping bulk co-author list on PR #%s (%d trailers exceeds cap %d)",
            node.get("number"),
            len(trailers),
            max_coauthors,
        )
        return {
            "trailers": (),
            "email_users": {},
            "has_more_commits": False,
            "excluded_base": False,
            "skip_coauthors": True,
            "cherry_picked_emails": frozenset(),
            "fresh_commit_emails": frozenset(),
        }

    # Prune commit author/committer email maps to only emails that actually appear in
    # unresolved trailers unless additional REST commit pages still need scanning.
    if not has_more_commits:
        needed_emails = {
            email.casefold()
            for _name, email in trailers
            if login_from_noreply_email(email)[0] is None
        }
        if needed_emails:
            email_users = {k: v for k, v in email_users.items() if k in needed_emails}
        else:
            email_users = {}
    return {
        "trailers": tuple(trailers),
        "email_users": email_users,
        "has_more_commits": has_more_commits,
        "excluded_base": False,
        "skip_coauthors": False,
        "cherry_picked_emails": frozenset(cherry_picked_emails),
        "fresh_commit_emails": frozenset(fresh_commit_emails),
    }


def _fetch_prs_coauthor_data_graphql(
    repository: str,
    pr_numbers: list[int],
    token: str | None,
    *,
    graphql_caller: GraphQLCaller | None = None,
    batch_size: int = COAUTHOR_GRAPHQL_BATCH_SIZE,
    timeout: float = 20.0,
    deadline: float | None = None,
    default_branch: str | None = DEFAULT_BASE_BRANCH,
    max_coauthors: int | None = MAX_COAUTHORS_PER_PR,
    sleep_fn=time.sleep,
) -> tuple[dict[int, dict[str, Any]], list[int], bool]:
    """Batch-fetch PR bodies, merge commits, and PR commits via GitHub GraphQL.

    Returns ``(parsed_by_number, rest_fallback_numbers, rate_limited)``.
    """
    if not repository or "/" not in repository or not pr_numbers:
        return {}, [], False
    if graphql_caller is None and not token:
        return {}, list(pr_numbers), False
    owner, repo_name = repository.split("/", 1)
    caller = graphql_caller or github_graphql
    step = max(1, min(int(batch_size), COAUTHOR_GRAPHQL_BATCH_SIZE))

    parsed: dict[int, dict[str, Any]] = {}
    fallback_numbers: list[int] = []
    rate_limited = False

    pending_batches: list[list[int]] = [
        pr_numbers[offset: offset + step]
        for offset in range(0, len(pr_numbers), step)
    ]

    while pending_batches:
        batch = pending_batches.pop(0)
        if deadline is not None and time.monotonic() >= deadline:
            fallback_numbers.extend(batch)
            for rest in pending_batches:
                fallback_numbers.extend(rest)
            break
        query = _build_coauthor_graphql_query(batch)
        variables = {"owner": owner, "name": repo_name}
        payload = None
        batch_rate_limited = False
        for attempt in range(COAUTHOR_RATE_LIMIT_MAX_RETRIES + 1):
            req_timeout = min(timeout, max(3.0, deadline - time.monotonic())) if deadline is not None else timeout
            try:
                if caller is github_graphql:
                    payload = caller(token, query, variables, timeout=req_timeout, attempts=1, max_retry_delay=0.0)
                else:
                    payload = caller(token, query, variables)
            except Exception as error:
                if _is_rate_limit_error(error):
                    delay = _rate_limit_backoff_delay(error, attempt, deadline=deadline)
                    if delay is not None:
                        logging.warning(
                            "Co-author GraphQL batch rate-limited (%d PRs, attempt %d/%d); waiting %.1fs: %s",
                            len(batch),
                            attempt + 1,
                            COAUTHOR_RATE_LIMIT_MAX_RETRIES,
                            delay,
                            error,
                        )
                        sleep_fn(delay)
                        continue
                    batch_rate_limited = True
                    logging.warning("Co-author GraphQL batch stopped on rate limit (%d PRs): %s", len(batch), error)
                else:
                    logging.warning("Co-author GraphQL batch failed (%d PRs): %s", len(batch), error)
                payload = None
                break

            gql_errors = payload.get("errors") if isinstance(payload, dict) else None
            gql_rl, err_msgs = _graphql_errors_rate_limited(gql_errors)
            if gql_rl:
                rl_err = TransientAPIError("; ".join(err_msgs) or "GraphQL RATE_LIMITED")
                delay = _rate_limit_backoff_delay(rl_err, attempt, deadline=deadline)
                if delay is not None:
                    logging.warning(
                        "Co-author GraphQL batch hit RATE_LIMITED (%d PRs, attempt %d/%d); waiting %.1fs",
                        len(batch),
                        attempt + 1,
                        COAUTHOR_RATE_LIMIT_MAX_RETRIES,
                        delay,
                    )
                    sleep_fn(delay)
                    continue
                batch_rate_limited = True
                logging.warning("Co-author GraphQL batch stopped on GraphQL RATE_LIMITED (%d PRs)", len(batch))
                payload = None
                break
            break

        if batch_rate_limited:
            rate_limited = True
            break

        repo_data = (
            payload.get("data", {}).get("repository")
            if isinstance(payload, dict) and isinstance(payload.get("data"), dict)
            else None
        )
        if not isinstance(repo_data, dict):
            if len(batch) > 1:
                mid = len(batch) // 2
                pending_batches.insert(0, batch[mid:])
                pending_batches.insert(0, batch[:mid])
            else:
                fallback_numbers.extend(batch)
            continue

        for idx, num in enumerate(batch):
            node = repo_data.get(f"p{idx}")
            if isinstance(node, dict):
                parsed[num] = _parse_graphql_pr_node(
                    node,
                    default_branch=default_branch,
                    max_coauthors=max_coauthors,
                )
            else:
                fallback_numbers.append(num)
        payload = None
        repo_data = None

    return parsed, fallback_numbers, rate_limited


def _parse_raw_co_authored_by(text: str | None) -> list[tuple[str, str]]:
    """Return unique ``(name, email)`` pairs from ``Co-authored-by`` trailers without message filtering."""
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


def parse_co_authored_by(text: str | None) -> list[tuple[str, str]]:
    """Return unique ``(name, email)`` pairs from ``Co-authored-by`` trailers.

    Cherry-picked commits (``(cherry picked from commit ...)``) and messages
    declaring retroactive bulk crediting return an empty list so prior
    contributors are not re-credited on backports or bulk attribution commits.
    """
    if not text or is_cherry_pick_message(text) or is_retroactive_credit_message(text):
        return []
    return _parse_raw_co_authored_by(text)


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
    return is_bot_or_automation_login(login, user_type)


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


def _call_getter(
    getter: Getter,
    url: str,
    token: str | None,
    *,
    raise_on_rate_limit: bool = False,
    deadline: float | None = None,
    sleep_fn=time.sleep,
) -> Any:
    for attempt in range(COAUTHOR_RATE_LIMIT_MAX_RETRIES + 1):
        try:
            try:
                return getter(url, token)
            except TypeError:
                return getter(url, token, pace=False)
        except Exception as error:
            if _is_rate_limit_error(error):
                delay = _rate_limit_backoff_delay(error, attempt, deadline=deadline)
                if delay is not None:
                    logging.warning(
                        "Co-author lookup rate-limited for %s (attempt %d/%d); waiting %.1fs: %s",
                        url,
                        attempt + 1,
                        COAUTHOR_RATE_LIMIT_MAX_RETRIES,
                        delay,
                        error,
                    )
                    sleep_fn(delay)
                    continue
                if raise_on_rate_limit:
                    raise _CoAuthorRateLimitError(
                        str(error),
                        retry_after=getattr(error, "retry_after", None),
                    ) from error
            logging.info("Co-author lookup failed for %s: %s", url, error)
            return None
    return None


def _scan_pr_commits_rest(
    repository: str,
    number: int,
    token: str | None,
    getter: Getter,
    *,
    trailers: list[tuple[str, str]],
    seen_emails: set[str],
    email_users: dict[str, dict[str, Any]],
    cherry_picked_emails: set[str] | None = None,
    fresh_commit_emails: set[str] | None = None,
    deadline: float | None = None,
    max_pages: int = 3,
    raise_on_rate_limit: bool = False,
    sleep_fn=time.sleep,
) -> bool:
    """Stream REST PR commit pages one page at a time without retaining raw commit payloads.

    Returns True when a commit message declares bulk/retroactive co-author crediting.
    """
    for page in range(1, max(1, max_pages) + 1):
        if deadline is not None and time.monotonic() >= deadline:
            break
        payload = _call_getter(
            getter,
            f"{GITHUB_API}/repos/{repository}/pulls/{number}/commits?per_page=100&page={page}",
            token,
            raise_on_rate_limit=raise_on_rate_limit,
            deadline=deadline,
            sleep_fn=sleep_fn,
        )
        if not isinstance(payload, list):
            break
        page_len = len(payload)
        for commit in payload:
            if not isinstance(commit, dict):
                continue
            commit_obj = commit.get("commit")
            if isinstance(commit_obj, dict):
                if _collect_trailers_from_text(
                    commit_obj.get("message"),
                    trailers,
                    seen_emails,
                    cherry_picked_emails=cherry_picked_emails,
                    fresh_emails=fresh_commit_emails,
                ):
                    return True
            email_users.update(_commit_email_users(commit))
        payload = None
        if page_len < 100:
            break
    return False


def _iter_pr_commits(
    repository: str,
    number: int,
    token: str | None,
    getter: Getter,
    *,
    deadline: float | None = None,
    max_pages: int = 3,
    raise_on_rate_limit: bool = False,
    sleep_fn=time.sleep,
) -> list[dict]:
    commits: list[dict] = []
    for page in range(1, max(1, max_pages) + 1):
        if deadline is not None and time.monotonic() >= deadline:
            break
        payload = _call_getter(
            getter,
            f"{GITHUB_API}/repos/{repository}/pulls/{number}/commits?per_page=100&page={page}",
            token,
            raise_on_rate_limit=raise_on_rate_limit,
            deadline=deadline,
            sleep_fn=sleep_fn,
        )
        if not isinstance(payload, list):
            break
        commits.extend(item for item in payload if isinstance(item, dict))
        if len(payload) < 100:
            break
    return commits


def _search_user_by_email(
    email: str,
    token: str | None,
    getter: Getter,
    *,
    raise_on_rate_limit: bool = False,
    deadline: float | None = None,
    sleep_fn=time.sleep,
) -> dict[str, Any] | None:
    params = urlencode({"q": f"{email} in:email", "per_page": 5})
    payload = _call_getter(
        getter,
        f"{GITHUB_API}/search/users?{params}",
        token,
        raise_on_rate_limit=raise_on_rate_limit,
        deadline=deadline,
        sleep_fn=sleep_fn,
    )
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


def _fetch_user(
    login: str,
    token: str | None,
    getter: Getter,
    *,
    raise_on_rate_limit: bool = False,
    deadline: float | None = None,
    sleep_fn=time.sleep,
) -> dict[str, Any] | None:
    payload = _call_getter(
        getter,
        f"{GITHUB_API}/users/{login}",
        token,
        raise_on_rate_limit=raise_on_rate_limit,
        deadline=deadline,
        sleep_fn=sleep_fn,
    )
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
    email_search_cache: dict[str, dict[str, Any] | None] | None = None,
    raise_on_rate_limit: bool = False,
    deadline: float | None = None,
    sleep_fn=time.sleep,
) -> dict[str, Any] | None:
    login, user_id = login_from_noreply_email(email)
    if login:
        return {"login": login, "user_id": user_id, "type": "User"}
    key = email.casefold()
    mapped = email_users.get(key)
    if mapped:
        return dict(mapped)
    if allow_search:
        if email_search_cache is not None and key in email_search_cache:
            cached = email_search_cache[key]
            return dict(cached) if cached is not None else None
        found = _search_user_by_email(
            email,
            token,
            getter,
            raise_on_rate_limit=raise_on_rate_limit,
            deadline=deadline,
            sleep_fn=sleep_fn,
        )
        if email_search_cache is not None:
            email_search_cache[key] = dict(found) if found is not None else None
        return found
    return None


def _resolve_trailers(
    trailers: list[tuple[str, str]],
    *,
    email_users: dict[str, dict[str, Any]],
    token: str | None,
    getter: Getter,
    deadline: float | None = None,
    email_search_cache: dict[str, dict[str, Any] | None] | None = None,
    user_cache: dict[str, dict[str, Any] | None] | None = None,
    raise_on_rate_limit: bool = False,
    max_coauthors: int | None = MAX_COAUTHORS_PER_PR,
    sleep_fn=time.sleep,
) -> list[dict[str, Any]]:
    if max_coauthors is not None and is_bulk_coauthor_trailers(trailers, max_coauthors=max_coauthors):
        logging.info(
            "Skipping bulk co-author trailer list (%d trailers exceeds cap %d)",
            len(trailers),
            max_coauthors,
        )
        return []
    resolved: list[dict[str, Any]] = []
    seen_logins: set[str] = set()
    for _name, email in trailers:
        if deadline is not None and time.monotonic() >= deadline:
            break
        if is_automation_email(email):
            continue
        person = _resolve_trailer(
            email,
            email_users=email_users,
            token=token,
            getter=getter,
            allow_search=True,
            email_search_cache=email_search_cache,
            raise_on_rate_limit=raise_on_rate_limit,
            deadline=deadline,
            sleep_fn=sleep_fn,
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
            if user_cache is not None and key in user_cache:
                profile = user_cache[key]
            else:
                profile = _fetch_user(
                    login,
                    token,
                    getter,
                    raise_on_rate_limit=raise_on_rate_limit,
                    deadline=deadline,
                    sleep_fn=sleep_fn,
                )
                if user_cache is not None:
                    user_cache[key] = dict(profile) if profile is not None else None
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
        if max_coauthors is not None and len(resolved) > max_coauthors:
            logging.info(
                "Skipping bulk co-author list (>%d distinct human co-authors resolved)",
                max_coauthors,
            )
            return []
    return resolved


def fetch_pr_coauthors(
    repository: str,
    number: int,
    token: str | None,
    *,
    pull: dict | None = None,
    getter: Getter | None = None,
    list_pr_commits: bool = True,
    deadline: float | None = None,
    email_search_cache: dict[str, dict[str, Any] | None] | None = None,
    user_cache: dict[str, dict[str, Any] | None] | None = None,
    raise_on_rate_limit: bool = False,
    default_branch: str | None = DEFAULT_BASE_BRANCH,
    max_coauthors: int | None = MAX_COAUTHORS_PER_PR,
    sleep_fn=time.sleep,
) -> list[dict[str, Any]]:
    """Return unique human co-authors ``{login, user_id, type}`` for one pull request.

    Trailers are read from the PR body, the squash-merge commit message, and
    commit messages on the PR. Logins come from GitHub noreply addresses, the
    linked commit author/committer, or ``/search/users`` by email. Unresolved
    and bot identities, non-default/backport PRs, cherry-picked commits, and
    bulk retroactive-credit lists are skipped.
    """
    if not repository or "/" not in repository or not isinstance(number, int) or number <= 0:
        return []
    if deadline is not None and time.monotonic() >= deadline:
        return []
    get = getter or github_get_json
    trailers: list[tuple[str, str]] = []
    seen_emails: set[str] = set()
    email_users: dict[str, dict[str, Any]] = {}
    cherry_picked_emails: set[str] = set()
    fresh_commit_emails: set[str] = set()

    loaded_pull = pull if isinstance(pull, dict) else None
    if loaded_pull is None:
        loaded_pull = _call_getter(
            get,
            f"{GITHUB_API}/repos/{repository}/pulls/{number}",
            token,
            raise_on_rate_limit=raise_on_rate_limit,
            deadline=deadline,
            sleep_fn=sleep_fn,
        )
        loaded_pull = loaded_pull if isinstance(loaded_pull, dict) else None
    merge_sha = None
    if loaded_pull:
        if is_excluded_base_branch(extract_base_ref(loaded_pull), default_branch=default_branch):
            return []
        if is_retroactive_credit_message(loaded_pull.get("title")):
            return []
        if _collect_trailers_from_text(
            loaded_pull.get("body"),
            trailers,
            seen_emails,
            cherry_picked_emails=cherry_picked_emails,
        ):
            return []
        merge_sha = loaded_pull.get("merge_commit_sha")
        loaded_pull = None

    if isinstance(merge_sha, str) and _SHA.fullmatch(merge_sha):
        if deadline is None or time.monotonic() < deadline:
            commit = _call_getter(
                get,
                f"{GITHUB_API}/repos/{repository}/commits/{merge_sha}",
                token,
                raise_on_rate_limit=raise_on_rate_limit,
                deadline=deadline,
                sleep_fn=sleep_fn,
            )
            if isinstance(commit, dict):
                commit_obj = commit.get("commit")
                if isinstance(commit_obj, dict):
                    if _collect_trailers_from_text(
                        commit_obj.get("message"),
                        trailers,
                        seen_emails,
                        cherry_picked_emails=cherry_picked_emails,
                    ):
                        return []
                email_users.update(_commit_email_users(commit))
            commit = None

    need_pr_commits = list_pr_commits or (
        bool(trailers) and any(login_from_noreply_email(email)[0] is None and email.casefold() not in email_users for _, email in trailers)
    )
    if need_pr_commits and (deadline is None or time.monotonic() < deadline):
        if _scan_pr_commits_rest(
            repository,
            number,
            token,
            get,
            trailers=trailers,
            seen_emails=seen_emails,
            email_users=email_users,
            cherry_picked_emails=cherry_picked_emails,
            fresh_commit_emails=fresh_commit_emails,
            deadline=deadline,
            raise_on_rate_limit=raise_on_rate_limit,
            sleep_fn=sleep_fn,
        ):
            return []

    trailers = _filter_cherry_pick_only_trailers(trailers, cherry_picked_emails, fresh_commit_emails)
    if not trailers:
        return []

    return _resolve_trailers(
        trailers,
        email_users=email_users,
        token=token,
        getter=get,
        deadline=deadline,
        email_search_cache=email_search_cache,
        user_cache=user_cache,
        raise_on_rate_limit=raise_on_rate_limit,
        max_coauthors=max_coauthors,
        sleep_fn=sleep_fn,
    )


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
    maintainers_lower: frozenset[str] | None = None,
    org_members_lower: frozenset[str] | None = None,
) -> bool:
    if not login or _is_bot_login(login, user_type):
        return True
    lowered = login.strip().lower()
    m_low = maintainers_lower if maintainers_lower is not None else frozenset(m.lower() for m in maintainers if m)
    if lowered in m_low:
        return True
    o_low = org_members_lower if org_members_lower is not None else frozenset(m.lower() for m in org_members if m)
    if o_low and lowered in o_low:
        return True
    if staff_login and staff_login(login, org):
        return True
    association = (author_association or "").strip().upper()
    if association and association not in community_associations:
        return True
    return False


def expand_rows_with_coauthors_with_status(
    rows: list[dict],
    repository: str,
    token: str | None,
    *,
    getter: Getter | None = None,
    graphql_caller: GraphQLCaller | None = None,
    maintainers: tuple[str, ...] | frozenset[str] = (),
    org_members: frozenset[str] | set[str] = frozenset(),
    org: str | None = "BerriAI",
    deadline: float | None = None,
    staff_login=None,
    community_associations: frozenset[str] | None = None,
    default_branch: str | None = DEFAULT_BASE_BRANCH,
    max_coauthors: int | None = MAX_COAUTHORS_PER_PR,
    sleep_fn=time.sleep,
) -> tuple[list[dict], bool]:
    """Append one row per resolvable co-author and return ``(rows, rate_limited)``.

    Co-author rows are marked ``is_coauthor=True`` so grouping can skip the PR
    author's ``author_association``. Existing maintainer/org/staff/bot
    exclusions still apply to the co-authors themselves.
    """
    if not rows:
        return list(rows), False

    def _default_staff(login: str, org_name: str | None) -> bool:
        if not org_name or org_name.lower() != "berriai":
            return False
        from aria.engagement.identity_graph import is_staff_login

        return is_staff_login(login)

    associations = community_associations or frozenset({"CONTRIBUTOR", "FIRST_TIME_CONTRIBUTOR"})
    staff = staff_login or _default_staff
    get = getter or github_get_json
    maintainers_lower = frozenset(m.lower() for m in maintainers if m)
    org_members_lower = frozenset(m.lower() for m in org_members if m)

    indexed = [
        item for item in rows
        if not is_excluded_base_branch(extract_base_ref(item), default_branch=default_branch)
    ]
    if not indexed:
        return [], False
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
            maintainers_lower=maintainers_lower,
            org_members_lower=org_members_lower,
        )
        number = item.get("number") if isinstance(item.get("number"), int) else 0
        return (0 if excluded else 1, number or 0)

    seen: set[tuple[str, int]] = set()
    for item in indexed:
        login = (item.get("login") or "").strip()
        number = item.get("number")
        if login and isinstance(number, int):
            seen.add((login.casefold(), number))

    prioritized = sorted(indexed, key=_priority)
    items_by_pr: dict[int, list[dict]] = {}
    unique_pr_numbers: list[int] = []
    for item in prioritized:
        number = item.get("number")
        if isinstance(number, int) and number > 0:
            if number not in items_by_pr:
                unique_pr_numbers.append(number)
                items_by_pr[number] = []
            items_by_pr[number].append(item)

    rate_limited = False
    use_graphql = graphql_caller is not None or (getter is None and bool(token))
    email_search_cache: dict[str, dict[str, Any] | None] = {}
    user_cache: dict[str, dict[str, Any] | None] = {}
    extra: list[dict] = []
    excluded_base_numbers: set[int] = set()
    skipped = 0

    def _record_coauthors(pr_items: list[dict], number: int, people: list[dict[str, Any]]) -> None:
        if not people:
            return
        for item in pr_items:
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
                    "merged_at": item.get("merged_at") or "",
                    "labels": item.get("labels") or (),
                    "is_coauthor": True,
                })

    def _resolve_gql_entry(number: int, gql_entry: dict[str, Any]) -> list[dict[str, Any]]:
        if gql_entry.get("skip_coauthors"):
            return []
        trailers = list(gql_entry.get("trailers") or ())
        seen_emails = {email.casefold() for _name, email in trailers}
        email_users = dict(gql_entry.get("email_users") or {})
        cherry_picked_emails = set(gql_entry.get("cherry_picked_emails") or ())
        fresh_commit_emails = set(gql_entry.get("fresh_commit_emails") or ())
        if gql_entry.get("has_more_commits") and (deadline is None or time.monotonic() < deadline):
            if _scan_pr_commits_rest(
                repository,
                number,
                token,
                get,
                trailers=trailers,
                seen_emails=seen_emails,
                email_users=email_users,
                cherry_picked_emails=cherry_picked_emails,
                fresh_commit_emails=fresh_commit_emails,
                deadline=deadline,
                raise_on_rate_limit=True,
                sleep_fn=sleep_fn,
            ):
                return []
        trailers = _filter_cherry_pick_only_trailers(trailers, cherry_picked_emails, fresh_commit_emails)
        if not trailers:
            return []
        return _resolve_trailers(
            trailers,
            email_users=email_users,
            token=token,
            getter=get,
            deadline=deadline,
            email_search_cache=email_search_cache,
            user_cache=user_cache,
            raise_on_rate_limit=True,
            max_coauthors=max_coauthors,
            sleep_fn=sleep_fn,
        )

    # Stream GraphQL in bounded batches so raw responses and per-PR email maps are freed
    # immediately instead of accumulating across all merged PRs in the weekly window.
    batch_step = COAUTHOR_GRAPHQL_BATCH_SIZE
    for offset in range(0, len(unique_pr_numbers), batch_step):
        batch_nums = unique_pr_numbers[offset: offset + batch_step]
        if deadline is not None and time.monotonic() >= deadline:
            skipped += sum(len(items_by_pr[n]) for n in batch_nums)
            continue

        batch_gql_data: dict[int, dict[str, Any]] = {}
        if use_graphql and not rate_limited:
            batch_gql_data, _fallback_nums, gql_rate_limited = _fetch_prs_coauthor_data_graphql(
                repository,
                batch_nums,
                token,
                graphql_caller=graphql_caller,
                batch_size=batch_step,
                deadline=deadline,
                default_branch=default_branch,
                max_coauthors=max_coauthors,
                sleep_fn=sleep_fn,
            )
            if gql_rate_limited:
                rate_limited = True

        for number in batch_nums:
            pr_items = items_by_pr[number]
            if deadline is not None and time.monotonic() >= deadline:
                skipped += len(pr_items)
                continue
            if any(is_retroactive_credit_message(item.get("title")) for item in pr_items):
                batch_gql_data.pop(number, None)
                continue
            try:
                gql_entry = batch_gql_data.pop(number, None)
                if gql_entry is not None:
                    if gql_entry.get("excluded_base"):
                        excluded_base_numbers.add(number)
                        continue
                    people = _resolve_gql_entry(number, gql_entry)
                elif rate_limited:
                    skipped += len(pr_items)
                    continue
                else:
                    people = fetch_pr_coauthors(
                        repository,
                        number,
                        token,
                        pull=None,
                        getter=get,
                        list_pr_commits=True,
                        deadline=deadline,
                        email_search_cache=email_search_cache,
                        user_cache=user_cache,
                        raise_on_rate_limit=True,
                        default_branch=default_branch,
                        max_coauthors=max_coauthors,
                        sleep_fn=sleep_fn,
                    )
            except _CoAuthorRateLimitError as error:
                logging.warning(
                    "Co-author enrichment hit GitHub rate limit on %s#%s: %s",
                    repository,
                    number,
                    error,
                )
                rate_limited = True
                skipped += len(pr_items)
                continue
            except Exception as error:
                logging.info("Could not load co-authors for %s#%s: %s", repository, number, error)
                continue
            _record_coauthors(pr_items, number, people)
        batch_gql_data.clear()

    if excluded_base_numbers:
        indexed = [item for item in indexed if item.get("number") not in excluded_base_numbers]
    if skipped:
        logging.warning(
            "Co-author enrichment stopped early; skipped %d remaining PRs (rate_limited=%s)",
            skipped,
            rate_limited,
        )
    if extra:
        logging.info("Weekly merge summary: added %d co-author credit(s) across merged PRs", len(extra))
    return indexed + extra, rate_limited


def expand_rows_with_coauthors(
    rows: list[dict],
    repository: str,
    token: str | None,
    *,
    getter: Getter | None = None,
    graphql_caller: GraphQLCaller | None = None,
    maintainers: tuple[str, ...] | frozenset[str] = (),
    org_members: frozenset[str] | set[str] = frozenset(),
    org: str | None = "BerriAI",
    deadline: float | None = None,
    staff_login=None,
    community_associations: frozenset[str] | None = None,
    default_branch: str | None = DEFAULT_BASE_BRANCH,
    max_coauthors: int | None = MAX_COAUTHORS_PER_PR,
    sleep_fn=time.sleep,
) -> list[dict]:
    """Append one row per resolvable co-author, even when the PR author is excluded."""
    expanded, _rate_limited = expand_rows_with_coauthors_with_status(
        rows,
        repository,
        token,
        getter=getter,
        graphql_caller=graphql_caller,
        maintainers=maintainers,
        org_members=org_members,
        org=org,
        deadline=deadline,
        staff_login=staff_login,
        community_associations=community_associations,
        default_branch=default_branch,
        max_coauthors=max_coauthors,
        sleep_fn=sleep_fn,
    )
    return expanded
