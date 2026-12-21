"""Part 2 GitHub history crawler & daily incremental sync for the Contributors DB.

Crawls BerriAI/litellm (or any configured repo) read-only via GitHub GraphQL
(plus cached user lookups) to store every outside contributor — PR authors,
merged-PR co-authors (``Co-authored-by`` trailers), PR reviewers, PR commenters,
and issue openers — even when they have no Discord account.

- Excludes bots and automation accounts.
- Flags staff and maintainers (``OWNER`` / ``MEMBER`` association or configured
  ``MAINTAINER_GITHUB_LOGINS``) via ``is_maintainer_or_staff=True`` without
  granting Discord roles.
- Persists resumable cursors in ``crawl_state`` so redeploys resume mid-backfill
  and skip the full-history crawl once completed.
- Runs an idempotent incremental sync on a configurable interval (default daily,
  ``CONTRIBUTOR_GITHUB_SYNC_SECONDS=86400``).
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta
import inspect
import json
import logging
import threading
import time
from typing import Any
from urllib.parse import quote

from aria.core.api import (
    GITHUB_API,
    TransientAPIError,
    github_get_json,
    github_graphql,
    github_rate_limit_status,
)
from aria.core.config import Config
from aria.core.insights import hash_member_id
from aria.core.schedule import UTC, iso, parse_time
from aria.core.store import Store
from aria.engagement.coauthors import (
    extract_base_ref,
    is_automation_email,
    is_bot_or_automation_login,
    is_bulk_coauthor_trailers,
    is_excluded_base_branch,
    is_retroactive_credit_message,
    login_from_noreply_email,
    parse_co_authored_by,
)
from aria.engagement.contributors import derive_activity_tier, target_guild_id
from aria.engagement.identity_graph import is_staff_login

log = logging.getLogger(__name__)

STAFF_ASSOCIATIONS = frozenset({"OWNER", "MEMBER", "COLLABORATOR"})
DEFAULT_PR_PAGE_SIZE = 25
DEFAULT_ISSUE_PAGE_SIZE = 50
DEFAULT_MIN_RATE_LIMIT_REMAINING = 100
DEFAULT_PAGE_PACE_SECONDS = 0.35
DEFAULT_OVERLAP_MINUTES = 5
DEFAULT_MAPPING_REFRESH_DEADLINE_SECONDS = 300.0
DEFAULT_MAPPING_REFRESH_INTERVAL_SECONDS = 86400
_CACHE_TTL_SECONDS = 30 * 86400

GraphQLCaller = Callable[[str, dict[str, Any], str | None], dict[str, Any]]
RestGetter = Callable[[str, str | None], Any]


_BACKFILL_PRS_QUERY = """
query CrawlRepoPullRequests($owner: String!, $name: String!, $first: Int!, $after: String, $orderField: IssueOrderField!, $orderDirection: OrderDirection!) {
  rateLimit {
    remaining
    resetAt
    cost
  }
  repository(owner: $owner, name: $name) {
    pullRequests(first: $first, after: $after, orderBy: {field: $orderField, direction: $orderDirection}) {
      pageInfo {
        hasNextPage
        endCursor
      }
      nodes {
        number
        title
        state
        url
        createdAt
        updatedAt
        mergedAt
        authorAssociation
        author {
          __typename
          login
          ... on User {
            databaseId
          }
        }
        commits(first: 50) {
          nodes {
            commit {
              oid
              message
              author {
                email
                name
                user {
                  login
                  databaseId
                }
              }
            }
          }
        }
        reviews(first: 50) {
          nodes {
            databaseId
            submittedAt
            createdAt
            authorAssociation
            author {
              __typename
              login
              ... on User {
                databaseId
              }
            }
          }
        }
        comments(first: 50) {
          nodes {
            databaseId
            createdAt
            authorAssociation
            author {
              __typename
              login
              ... on User {
                databaseId
              }
            }
          }
        }
      }
    }
  }
}
"""

_BACKFILL_ISSUES_QUERY = """
query CrawlRepoIssues($owner: String!, $name: String!, $first: Int!, $after: String, $orderField: IssueOrderField!, $orderDirection: OrderDirection!) {
  rateLimit {
    remaining
    resetAt
    cost
  }
  repository(owner: $owner, name: $name) {
    issues(first: $first, after: $after, orderBy: {field: $orderField, direction: $orderDirection}) {
      pageInfo {
        hasNextPage
        endCursor
      }
      nodes {
        number
        createdAt
        updatedAt
        authorAssociation
        author {
          __typename
          login
          ... on User {
            databaseId
          }
        }
      }
    }
  }
}
"""


def backfill_crawl_key(repository: str) -> str:
    return f"github_backfill:{(repository or '').strip().lower()}"


def incremental_crawl_key(repository: str) -> str:
    return f"github_incremental:{(repository or '').strip().lower()}"


def contributor_mapping_crawl_key(repository: str) -> str:
    return f"contributor_mapping_refresh:{(repository or '').strip().lower()}"


def _split_repo(repository: str) -> tuple[str, str]:
    owner, sep, name = (repository or "").strip().partition("/")
    if not sep or not owner or not name:
        raise ValueError(f"Invalid GitHub repository: {repository!r}")
    return owner, name


def _parse_cursor_blob(raw: str) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except ValueError:
        return {}


def _maintainer_set(config: Config) -> frozenset[str]:
    return frozenset(
        str(login).strip().lower()
        for login in (getattr(config, "maintainer_logins", ()) or ())
        if str(login).strip()
    )


def _extract_actor(node: Any) -> tuple[str, int | None, str] | None:
    """Return ``(login, database_id, typename)`` or ``None`` if missing/bot."""
    if not isinstance(node, dict):
        return None
    login = str(node.get("login") or "").strip()
    typename = str(node.get("__typename") or node.get("type") or "").strip()
    if not login or is_bot_or_automation_login(login, typename):
        return None
    raw_id = node.get("databaseId") if "databaseId" in node else node.get("id")
    gh_id = int(raw_id) if isinstance(raw_id, int) and not isinstance(raw_id, bool) and raw_id > 0 else None
    return login, gh_id, typename


def _is_staff_or_maintainer(
    login: str,
    author_association: str,
    maintainers: frozenset[str],
    *,
    org_members: frozenset[str] | set[str] | tuple[str, ...] = (),
    store: Store | None = None,
) -> bool:
    return is_staff_login(
        login,
        author_association,
        maintainer_logins=maintainers,
        org_members=org_members,
        store=store,
    )


def _load_org_members(config: Config) -> frozenset[str]:
    repo = (getattr(config, "github_repository", "") or "").strip()
    org = repo.split("/", 1)[0].strip() if "/" in repo else ""
    token = getattr(config, "effective_github_token", None)
    if not org or not token:
        return frozenset()
    from aria.engagement.weekly import fetch_org_public_members

    try:
        return fetch_org_public_members(org, token)
    except Exception:
        return frozenset()


def _normalize_pr_state(raw_state: str, merged_at: str) -> str:
    if merged_at:
        return "merged"
    cleaned = (raw_state or "").strip().lower()
    if cleaned in {"merged", "open", "closed"}:
        return cleaned
    return "open"


def _normalize_ts(raw: Any) -> str:
    text = str(raw or "").strip()
    if not text:
        return ""
    try:
        return iso(parse_time(text))
    except Exception:
        return text


def _read_cache(store: Store, cache_key: str, *, now: datetime) -> Any | None:
    entry = store.get_github_entity_cache(cache_key)
    if entry is None:
        return None
    payload, fetched_at = entry
    if fetched_at:
        try:
            age = (now - parse_time(fetched_at)).total_seconds()
            if age > _CACHE_TTL_SECONDS:
                return None
        except Exception:
            pass
    return payload


def _resolve_user_by_login_cached(
    store: Store,
    login: str,
    token: str | None,
    *,
    now: datetime,
    allow_rest_lookup: bool = True,
    rest_getter: RestGetter | None = None,
) -> tuple[str, int | None] | None:
    cleaned = (login or "").strip()
    if not cleaned or is_bot_or_automation_login(cleaned):
        return None
    existing = store.get_contributor_by_github_login(cleaned)
    if existing is not None and isinstance(existing.get("github_id"), int) and existing["github_id"] > 0:
        return str(existing["github_login"] or cleaned), int(existing["github_id"])

    ckey = f"user_login:{cleaned.lower()}"
    cached = _read_cache(store, ckey, now=now)
    if isinstance(cached, dict):
        if cached.get("not_found") or cached.get("is_bot"):
            return None
        c_login = str(cached.get("login") or cleaned).strip()
        c_id = cached.get("id")
        return c_login, (int(c_id) if isinstance(c_id, int) and c_id > 0 else None)

    if not allow_rest_lookup or (rest_getter is None and not token):
        return cleaned, None

    getter = rest_getter or (lambda url, tok: github_get_json(url, tok))
    try:
        payload = getter(f"{GITHUB_API}/users/{quote(cleaned, safe='')}", token)
    except TransientAPIError:
        return cleaned, None
    except RuntimeError:
        store.save_github_entity_cache(ckey, {"not_found": True}, iso(now))
        return None

    if not isinstance(payload, dict):
        return cleaned, None
    u_login = str(payload.get("login") or cleaned).strip()
    u_type = str(payload.get("type") or "").strip()
    if is_bot_or_automation_login(u_login, u_type):
        store.save_github_entity_cache(ckey, {"is_bot": True}, iso(now))
        return None
    u_id = payload.get("id")
    uid_int = int(u_id) if isinstance(u_id, int) and not isinstance(u_id, bool) and u_id > 0 else None
    store.save_github_entity_cache(ckey, {"login": u_login, "id": uid_int}, iso(now))
    return u_login, uid_int


def _resolve_coauthor_from_trailer(
    store: Store,
    name: str,
    email: str,
    *,
    commit_email_map: dict[str, tuple[str, int | None]],
    token: str | None,
    now: datetime,
    allow_rest_lookup: bool = True,
    rest_getter: RestGetter | None = None,
) -> tuple[str, int | None] | None:
    """Resolve one ``Co-authored-by: Name <email>`` trailer to ``(login, github_id)``."""
    email_key = (email or "").strip().casefold()
    if not email_key or is_automation_email(email_key):
        return None

    # 1. Exact email match against commit authors on the same PR.
    if email_key in commit_email_map:
        login, gh_id = commit_email_map[email_key]
        if not is_bot_or_automation_login(login):
            return login, gh_id

    # 2. GitHub noreply email (``12345+login@users.noreply.github.com`` or ``login@users.noreply.github.com``).
    noreply_login, noreply_id = login_from_noreply_email(email)
    if noreply_login:
        if is_bot_or_automation_login(noreply_login):
            return None
        if noreply_id is not None:
            return noreply_login, noreply_id
        return _resolve_user_by_login_cached(
            store,
            noreply_login,
            token,
            now=now,
            allow_rest_lookup=allow_rest_lookup,
            rest_getter=rest_getter,
        )

    # 3. Check sqlite github_entity_cache for previously resolved email.
    ckey = f"coauthor_email:{email_key}"
    cached = _read_cache(store, ckey, now=now)
    if isinstance(cached, dict):
        if cached.get("not_found") or cached.get("is_bot"):
            return None
        c_login = str(cached.get("login") or "").strip()
        c_id = cached.get("id")
        if c_login and not is_bot_or_automation_login(c_login):
            return c_login, (int(c_id) if isinstance(c_id, int) and c_id > 0 else None)
        return None

    if not allow_rest_lookup or (rest_getter is None and not token):
        return None

    # 4. Cached read-only user search by email (only when remaining rate limit is comfortable).
    if rest_getter is None:
        rem_left, _ = github_rate_limit_status()
        if rem_left is not None and rem_left < DEFAULT_MIN_RATE_LIMIT_REMAINING:
            return None

    getter = rest_getter or (lambda url, tok: github_get_json(url, tok))
    try:
        payload = getter(
            f"{GITHUB_API}/search/users?q={quote(email_key, safe='')}+in:email&per_page=2",
            token,
        )
    except (TransientAPIError, RuntimeError):
        return None

    items = payload.get("items") if isinstance(payload, dict) and isinstance(payload.get("items"), list) else []
    if len(items) == 1 and isinstance(items[0], dict):
        u_login = str(items[0].get("login") or "").strip()
        u_type = str(items[0].get("type") or "").strip()
        if u_login and not is_bot_or_automation_login(u_login, u_type):
            u_id = items[0].get("id")
            uid_int = int(u_id) if isinstance(u_id, int) and not isinstance(u_id, bool) and u_id > 0 else None
            store.save_github_entity_cache(ckey, {"login": u_login, "id": uid_int}, iso(now))
            return u_login, uid_int
        store.save_github_entity_cache(ckey, {"is_bot": True}, iso(now))
        return None

    store.save_github_entity_cache(ckey, {"not_found": True}, iso(now))
    return None


def _upsert_github_actor(
    store: Store,
    *,
    login: str,
    github_id: int | None,
    is_staff: bool,
    seen_at: str,
    now_iso: str,
) -> str:
    """Upsert a crawled GitHub contributor as ``github_only`` (preserving any existing Discord link)."""
    row = store.upsert_contributor_identity(
        discord_user_id=None,
        github_login=login,
        github_id=github_id,
        mapping_source="github_only",
        confidence=1.0,
        is_maintainer_or_staff=True if is_staff else None,
        seen_at=seen_at or now_iso,
        updated_at=now_iso,
    )
    return str(row["contributor_key"])


def recompute_contributor_metrics_from_local(
    config: Config,
    store: Store,
    contributor_key: str,
    *,
    now: datetime | None = None,
) -> dict[str, Any] | None:
    """Recompute and persist ``contributor_metrics`` from ``contributor_prs``, events, and Discord logs."""
    row = store.get_contributor(contributor_key)
    if row is None:
        return None
    moment = now or datetime.now(UTC)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    else:
        moment = moment.astimezone(UTC)
    now_iso = iso(moment)
    repo = config.github_repository
    ckey = str(row["contributor_key"])
    did = row.get("discord_user_id")
    gh_login = row.get("github_login")
    gh_id = row.get("github_id")

    pr_stats = store.contributor_pr_metrics(repo, ckey, now=moment)
    ev_stats = store.contributor_github_event_stats(repo, ckey, now=moment)
    existing = store.get_contributor_metrics(ckey, repo) or {}

    # Also union with legacy merged_pull_requests in case historical rows exist outside contributor_prs.
    local_pulls: list[dict[str, Any]] = []
    if isinstance(gh_id, int) and gh_id > 0:
        local_pulls = store.pulls_for_author(repo, gh_id, github_login=gh_login)
    elif gh_login:
        local_pulls = store.pulls_for_author_login(repo, gh_login)

    cutoff_30 = moment - timedelta(days=30)
    cutoff_90 = moment - timedelta(days=90)
    legacy_30 = 0
    legacy_90 = 0
    legacy_ts: list[str] = []
    for p in local_pulls:
        ts_str = str(p.get("merged_at") or "").strip()
        if ts_str:
            legacy_ts.append(ts_str)
            try:
                dt = parse_time(ts_str)
                if dt >= cutoff_90:
                    legacy_90 += 1
                    if dt >= cutoff_30:
                        legacy_30 += 1
            except Exception:
                pass

    merged_prs = max(int(pr_stats["merged_prs"]), len(local_pulls))
    open_prs = int(pr_stats["open_prs"])
    closed_unmerged = int(pr_stats["closed_unmerged_prs"])
    coauthored = max(
        int(pr_stats["coauthored_prs"]),
        store.coauthored_pr_count(repo, github_user_id=gh_id, github_login=gh_login),
    )
    issues_opened = max(int(ev_stats["issues_opened"]), int(existing.get("issues_opened") or 0) if ev_stats["issues_opened"] == 0 else 0)
    reviews_comments = max(
        int(ev_stats["reviews_comments"]),
        int(existing.get("reviews_comments") or 0) if ev_stats["reviews_comments"] == 0 else 0,
    )

    c30 = max(int(pr_stats["contributions_30d"]) + int(ev_stats["events_30d"]), legacy_30)
    c90 = max(int(pr_stats["contributions_90d"]) + int(ev_stats["events_90d"]), legacy_90, c30)

    first_candidates = [
        t
        for t in (
            pr_stats["first_contribution_at"],
            ev_stats["first_event_at"],
            *legacy_ts,
            str(existing.get("first_contribution_at") or ""),
        )
        if t
    ]
    last_candidates = [
        t
        for t in (
            pr_stats["last_contribution_at"],
            ev_stats["last_event_at"],
            *legacy_ts,
            str(existing.get("last_contribution_at") or ""),
        )
        if t
    ]
    first_contrib = min(first_candidates) if first_candidates else ""
    last_contrib = max(last_candidates) if last_candidates else ""

    gid = target_guild_id(config)
    end_day = moment.date().isoformat()
    start_30 = (moment.date() - timedelta(days=29)).isoformat()
    start_90 = (moment.date() - timedelta(days=89)).isoformat()
    m_hash = hash_member_id(gid, did) if did else ""
    dc_stats = (
        store.contributor_discord_activity_stats(
            did,
            guild_id=gid,
            start_day_30d=start_30,
            start_day_90d=start_90,
            end_day=end_day,
            member_hash=m_hash,
        )
        if did
        else {
            "discord_messages_30d": 0,
            "discord_messages_90d": 0,
            "discord_active_days_30d": 0,
            "discord_active_days_90d": 0,
        }
    )

    aria_reviewed = store.aria_reviewed_pr_count(
        repo,
        github_user_id=gh_id,
        github_login=gh_login,
        discord_user_id=did,
    )
    earned_roles = store.earned_roles_for_contributor(
        repo,
        discord_user_id=did,
        github_login=gh_login,
    )
    denom = merged_prs + closed_unmerged
    merge_rate = round(merged_prs / denom, 4) if denom > 0 else 0.0

    tier = derive_activity_tier(
        merged_prs=merged_prs,
        open_prs=open_prs,
        closed_unmerged_prs=closed_unmerged,
        issues_opened=issues_opened,
        reviews_comments=reviews_comments,
        contributions_30d=c30,
        contributions_90d=c90,
        discord_active_days_30d=dc_stats["discord_active_days_30d"],
        first_contribution_at=first_contrib,
        first_seen=str(row.get("first_seen") or ""),
        last_seen=str(row.get("last_seen") or ""),
        now=moment,
    )

    return store.upsert_contributor_metrics(
        ckey,
        repo,
        {
            "merged_prs": merged_prs,
            "open_prs": open_prs,
            "closed_unmerged_prs": closed_unmerged,
            "issues_opened": issues_opened,
            "reviews_comments": reviews_comments,
            "first_contribution_at": first_contrib,
            "last_contribution_at": last_contrib,
            "contributions_30d": c30,
            "contributions_90d": c90,
            "discord_messages_30d": dc_stats["discord_messages_30d"],
            "discord_messages_90d": dc_stats["discord_messages_90d"],
            "discord_active_days_30d": dc_stats["discord_active_days_30d"],
            "discord_active_days_90d": dc_stats["discord_active_days_90d"],
            "aria_reviewed_prs": aria_reviewed,
            "coauthored_prs": coauthored,
            "merge_rate": merge_rate,
            "earned_roles": earned_roles,
            "activity_tier": tier,
            "refreshed_at": now_iso,
        },
    )


def ingest_pull_request_node(
    config: Config,
    store: Store,
    pr_node: dict[str, Any],
    *,
    maintainers: frozenset[str],
    now: datetime,
    allow_rest_lookup: bool = True,
    rest_getter: RestGetter | None = None,
) -> set[str]:
    """Ingest one GraphQL PR node (author, co-authors on merged commits, reviewers, commenters).

    Returns the set of touched ``contributor_key`` values whose metrics should be recomputed.
    """
    touched: set[str] = set()
    if not isinstance(pr_node, dict):
        return touched
    pr_number = pr_node.get("number")
    if isinstance(pr_number, bool) or not isinstance(pr_number, int) or pr_number <= 0:
        return touched

    repo = config.github_repository
    now_iso = iso(now)
    title = str(pr_node.get("title") or "").strip()[:300]
    created_at = _normalize_ts(pr_node.get("createdAt"))
    merged_at = _normalize_ts(pr_node.get("mergedAt"))
    state = _normalize_pr_state(str(pr_node.get("state") or ""), merged_at)
    url = str(pr_node.get("url") or "").strip() or f"https://github.com/{repo}/pull/{pr_number}"
    eff_ts = merged_at or created_at or now_iso

    # Cache compact PR metadata in github_entity_cache.
    store.save_github_entity_cache(
        f"crawl_pr:{repo.lower()}:{pr_number}",
        {
            "number": pr_number,
            "state": state,
            "created_at": created_at,
            "merged_at": merged_at,
            "updated_at": _normalize_ts(pr_node.get("updatedAt")),
        },
        now_iso,
    )

    # 1. PR author
    primary_login_lower = ""
    author_actor = _extract_actor(pr_node.get("author"))
    if author_actor is not None:
        a_login, a_id, _ = author_actor
        primary_login_lower = a_login.lower()
        is_staff = _is_staff_or_maintainer(a_login, str(pr_node.get("authorAssociation") or ""), maintainers)
        ckey = _upsert_github_actor(
            store,
            login=a_login,
            github_id=a_id,
            is_staff=is_staff,
            seen_at=eff_ts,
            now_iso=now_iso,
        )
        store.upsert_contributor_pr(
            repository=repo,
            pr_number=pr_number,
            contributor_key=ckey,
            role="author",
            title=title,
            state=state,
            created_at=created_at,
            merged_at=merged_at,
            url=url,
        )
        touched.add(ckey)

    # 2. Co-authors from Co-authored-by trailers on merged PR commits (re-lands count).
    if (
        state == "merged"
        and not is_excluded_base_branch(extract_base_ref(pr_node))
        and not is_retroactive_credit_message(title)
        and not is_retroactive_credit_message(pr_node.get("body"))
    ):
        commits_conn = pr_node.get("commits")
        commit_nodes = commits_conn.get("nodes") if isinstance(commits_conn, dict) and isinstance(commits_conn.get("nodes"), list) else []
        commit_email_map: dict[str, tuple[str, int | None]] = {}
        raw_trailers: list[tuple[str, str]] = []
        seen_trailer_emails: set[str] = set()
        retroactive_commit = False
        for c_wrap in commit_nodes:
            commit = c_wrap.get("commit") if isinstance(c_wrap, dict) and isinstance(c_wrap.get("commit"), dict) else None
            if not commit:
                continue
            c_author = commit.get("author") if isinstance(commit.get("author"), dict) else {}
            c_email = str(c_author.get("email") or "").strip().casefold()
            c_user = c_author.get("user") if isinstance(c_author.get("user"), dict) else None
            if c_email and c_user:
                actor = _extract_actor(c_user)
                if actor is not None:
                    commit_email_map[c_email] = (actor[0], actor[1])
            msg = str(commit.get("message") or "")
            if is_retroactive_credit_message(msg):
                retroactive_commit = True
                break
            if "co-authored-by:" in msg.lower():
                for t_name, t_email in parse_co_authored_by(msg):
                    em_key = t_email.casefold()
                    if em_key not in seen_trailer_emails:
                        seen_trailer_emails.add(em_key)
                        raw_trailers.append((t_name, t_email))

        if retroactive_commit or is_bulk_coauthor_trailers(raw_trailers):
            raw_trailers = []

        seen_coauthors: set[str] = set()
        for t_name, t_email in raw_trailers:
            resolved = _resolve_coauthor_from_trailer(
                store,
                t_name,
                t_email,
                commit_email_map=commit_email_map,
                token=config.effective_github_token,
                now=now,
                allow_rest_lookup=allow_rest_lookup,
                rest_getter=rest_getter,
            )
            if resolved is None:
                continue
            co_login, co_id = resolved
            co_lower = co_login.lower()
            if co_lower == primary_login_lower or co_lower in seen_coauthors or is_bot_or_automation_login(co_login):
                continue
            seen_coauthors.add(co_lower)
            is_staff = _is_staff_or_maintainer(co_login, "", maintainers)
            co_key = _upsert_github_actor(
                store,
                login=co_login,
                github_id=co_id,
                is_staff=is_staff,
                seen_at=eff_ts,
                now_iso=now_iso,
            )
            store.upsert_contributor_pr(
                repository=repo,
                pr_number=pr_number,
                contributor_key=co_key,
                role="coauthor",
                title=title,
                state="merged",
                created_at=created_at,
                merged_at=merged_at,
                url=url,
            )
            touched.add(co_key)

    # 3. PR reviewers
    reviews_conn = pr_node.get("reviews")
    review_nodes = reviews_conn.get("nodes") if isinstance(reviews_conn, dict) and isinstance(reviews_conn.get("nodes"), list) else []
    for idx, rev in enumerate(review_nodes):
        if not isinstance(rev, dict):
            continue
        r_actor = _extract_actor(rev.get("author"))
        if r_actor is None:
            continue
        r_login, r_id, _ = r_actor
        r_ts = _normalize_ts(rev.get("submittedAt") or rev.get("createdAt")) or eff_ts
        r_staff = _is_staff_or_maintainer(r_login, str(rev.get("authorAssociation") or ""), maintainers)
        r_key = _upsert_github_actor(
            store,
            login=r_login,
            github_id=r_id,
            is_staff=r_staff,
            seen_at=r_ts,
            now_iso=now_iso,
        )
        rev_id = rev.get("databaseId")
        item_key = f"pr:{pr_number}:rev:{rev_id if rev_id else idx}"
        store.upsert_contributor_github_event(
            repository=repo,
            event_type="pr_review",
            item_key=item_key,
            contributor_key=r_key,
            created_at=r_ts,
        )
        touched.add(r_key)

    # 4. PR commenters
    comments_conn = pr_node.get("comments")
    comment_nodes = comments_conn.get("nodes") if isinstance(comments_conn, dict) and isinstance(comments_conn.get("nodes"), list) else []
    for idx, cmt in enumerate(comment_nodes):
        if not isinstance(cmt, dict):
            continue
        c_actor = _extract_actor(cmt.get("author"))
        if c_actor is None:
            continue
        c_login, c_id, _ = c_actor
        c_ts = _normalize_ts(cmt.get("createdAt")) or eff_ts
        c_staff = _is_staff_or_maintainer(c_login, str(cmt.get("authorAssociation") or ""), maintainers)
        c_key = _upsert_github_actor(
            store,
            login=c_login,
            github_id=c_id,
            is_staff=c_staff,
            seen_at=c_ts,
            now_iso=now_iso,
        )
        cmt_id = cmt.get("databaseId")
        item_key = f"pr:{pr_number}:cmt:{cmt_id if cmt_id else idx}"
        store.upsert_contributor_github_event(
            repository=repo,
            event_type="pr_comment",
            item_key=item_key,
            contributor_key=c_key,
            created_at=c_ts,
        )
        touched.add(c_key)

    return touched


def ingest_issue_node(
    config: Config,
    store: Store,
    issue_node: dict[str, Any],
    *,
    maintainers: frozenset[str],
    now: datetime,
) -> set[str]:
    """Ingest one GraphQL issue opener node."""
    touched: set[str] = set()
    if not isinstance(issue_node, dict):
        return touched
    issue_num = issue_node.get("number")
    if isinstance(issue_num, bool) or not isinstance(issue_num, int) or issue_num <= 0:
        return touched
    actor = _extract_actor(issue_node.get("author"))
    if actor is None:
        return touched
    login, gh_id, _ = actor
    now_iso = iso(now)
    created_at = _normalize_ts(issue_node.get("createdAt")) or now_iso
    is_staff = _is_staff_or_maintainer(login, str(issue_node.get("authorAssociation") or ""), maintainers)
    ckey = _upsert_github_actor(
        store,
        login=login,
        github_id=gh_id,
        is_staff=is_staff,
        seen_at=created_at,
        now_iso=now_iso,
    )
    store.upsert_contributor_github_event(
        repository=config.github_repository,
        event_type="issue",
        item_key=f"issue:{issue_num}",
        contributor_key=ckey,
        created_at=created_at,
    )
    touched.add(ckey)
    return touched


def _rate_limit_wait_seconds(data: dict[str, Any], *, min_remaining: int, now: datetime) -> float | None:
    """Return seconds to pause when GraphQL (or fallback REST) rate-limit remaining drops below safety floor."""
    rl = data.get("rateLimit") if isinstance(data, dict) and isinstance(data.get("rateLimit"), dict) else None
    if rl is not None:
        rem = rl.get("remaining")
        if isinstance(rem, int):
            if rem <= min_remaining:
                reset_raw = str(rl.get("resetAt") or "").strip()
                if reset_raw:
                    try:
                        delta = (parse_time(reset_raw) - now).total_seconds()
                        return max(5.0, min(3600.0, delta + 5.0))
                    except Exception:
                        pass
                return 60.0
            return None
    rem_hdr, reset_hdr = github_rate_limit_status()
    if rem_hdr is not None and rem_hdr <= min_remaining:
        if reset_hdr is not None:
            return max(5.0, min(3600.0, float(reset_hdr) - time.time() + 5.0))
        return 60.0
    return None


def _sleep_stoppable(seconds: float, stop_event: threading.Event | None) -> bool:
    """Sleep up to ``seconds``; return ``True`` if interrupted by ``stop_event``."""
    if seconds <= 0:
        return bool(stop_event and stop_event.is_set())
    if stop_event is not None:
        return stop_event.wait(seconds)
    time.sleep(seconds)
    return False


def _default_github_graphql_caller(
    query: str,
    variables: dict[str, Any],
    token: str | None,
) -> dict[str, Any]:
    """Invoke ``github_graphql`` with ``(token, query, variables)`` and unwrap ``data``."""
    payload = github_graphql(token, query, variables, timeout=30.0)
    if not isinstance(payload, dict):
        raise RuntimeError("GitHub GraphQL returned an unexpected response")
    errors = payload.get("errors")
    if isinstance(errors, list) and errors:
        msgs = [str(e.get("message") or "") for e in errors if isinstance(e, dict)]
        joined = "; ".join(m for m in msgs if m) or "GitHub GraphQL error"
        if any("rate limit" in m.lower() for m in msgs):
            raise TransientAPIError(f"GitHub GraphQL rate limited: {joined}", retry_after=60.0)
        if not isinstance(payload.get("data"), dict):
            raise RuntimeError(f"GitHub GraphQL failed: {joined}")
    inner = payload.get("data")
    if isinstance(inner, dict):
        return inner
    return payload


def run_github_history_backfill(
    config: Config,
    store: Store,
    *,
    now: datetime | None = None,
    max_pages: int = 5000,
    pr_page_size: int = DEFAULT_PR_PAGE_SIZE,
    issue_page_size: int = DEFAULT_ISSUE_PAGE_SIZE,
    min_remaining: int = DEFAULT_MIN_RATE_LIMIT_REMAINING,
    pace_seconds: float = DEFAULT_PAGE_PACE_SECONDS,
    stop_event: threading.Event | None = None,
    graphql_caller: GraphQLCaller | None = None,
    rest_getter: RestGetter | None = None,
    allow_rest_lookup: bool = True,
) -> dict[str, Any]:
    """Run or resume the one-time full-history GitHub backfill from ``crawl_state``.

    Safe to call on every boot: skips immediately once ``status == 'completed'``,
    persists cursor after every page so redeploys resume where they left off, and
    stops cleanly on rate-limit exhaustion or ``stop_event``.
    """
    repo = config.github_repository
    ckey = backfill_crawl_key(repo)
    existing = store.get_crawl_state(ckey)
    if existing is not None and existing.get("status") == "completed":
        return {
            "status": "completed",
            "skipped": True,
            "pages_fetched": 0,
            "items_processed": int(existing.get("items_processed") or 0),
        }

    token = config.effective_github_token
    if graphql_caller is None and not token:
        log.info("Skipping GitHub contributor history backfill: no GITHUB_TOKEN configured")
        return {"status": "skipped_no_token", "skipped": True, "pages_fetched": 0, "items_processed": 0}

    moment = now or datetime.now(UTC)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    else:
        moment = moment.astimezone(UTC)

    owner, name = _split_repo(repo)
    caller = graphql_caller or _default_github_graphql_caller
    maintainers = _maintainer_set(config)

    state_blob = _parse_cursor_blob(existing["cursor"]) if existing else {}
    phase = str(existing["phase"]) if existing and existing.get("phase") in {"prs", "issues"} else "prs"
    items_processed = int(existing["items_processed"]) if existing else 0
    started_at = str(state_blob.get("started_at") or (existing.get("last_synced_at") if existing else "") or iso(moment))
    state_blob["started_at"] = started_at

    pages_fetched = 0
    retry_after_seconds: float | None = None
    paused_reason = ""

    while pages_fetched < max(1, int(max_pages)):
        if stop_event is not None and stop_event.is_set():
            paused_reason = "stopped"
            break

        page_now = now or datetime.now(UTC)
        if page_now.tzinfo is None:
            page_now = page_now.replace(tzinfo=UTC)
        else:
            page_now = page_now.astimezone(UTC)

        if phase == "prs":
            variables = {
                "owner": owner,
                "name": name,
                "first": max(1, min(int(pr_page_size), 50)),
                "after": state_blob.get("pr_cursor") or None,
                "orderField": "CREATED_AT",
                "orderDirection": "ASC",
            }
            query = _BACKFILL_PRS_QUERY
        elif phase == "issues":
            variables = {
                "owner": owner,
                "name": name,
                "first": max(1, min(int(issue_page_size), 100)),
                "after": state_blob.get("issue_cursor") or None,
                "orderField": "CREATED_AT",
                "orderDirection": "ASC",
            }
            query = _BACKFILL_ISSUES_QUERY
        else:
            break

        try:
            data = caller(query, variables, token)
        except TransientAPIError as err:
            retry_after_seconds = float(err.retry_after) if err.retry_after is not None else 60.0
            paused_reason = "rate_limited"
            store.save_crawl_state(
                ckey,
                repo,
                phase=phase,
                cursor=json.dumps(state_blob),
                status="paused_rate_limit",
                items_processed=items_processed,
                last_synced_at=started_at,
                last_error=str(err),
                updated_at=iso(page_now),
            )
            log.warning(
                "GitHub contributor backfill paused on %s (%s); retry_after=%.0fs",
                phase,
                err,
                retry_after_seconds,
            )
            break
        except RuntimeError as err:
            paused_reason = "error"
            store.save_crawl_state(
                ckey,
                repo,
                phase=phase,
                cursor=json.dumps(state_blob),
                status="error",
                items_processed=items_processed,
                last_synced_at=started_at,
                last_error=str(err),
                updated_at=iso(page_now),
            )
            log.warning("GitHub contributor backfill error on %s: %s", phase, err)
            break

        pages_fetched += 1
        repo_data = data.get("repository") if isinstance(data, dict) and isinstance(data.get("repository"), dict) else {}
        conn = repo_data.get("pullRequests" if phase == "prs" else "issues")
        if not isinstance(conn, dict):
            paused_reason = "malformed_response"
            break
        nodes = conn.get("nodes") if isinstance(conn.get("nodes"), list) else []
        page_info = conn.get("pageInfo") if isinstance(conn.get("pageInfo"), dict) else {}
        has_next = bool(page_info.get("hasNextPage"))
        end_cursor = str(page_info.get("endCursor") or "")

        touched_keys: set[str] = set()
        for node in nodes:
            if not isinstance(node, dict):
                continue
            if phase == "prs":
                touched_keys.update(
                    ingest_pull_request_node(
                        config,
                        store,
                        node,
                        maintainers=maintainers,
                        now=page_now,
                        allow_rest_lookup=allow_rest_lookup,
                        rest_getter=rest_getter,
                    )
                )
            else:
                touched_keys.update(
                    ingest_issue_node(
                        config,
                        store,
                        node,
                        maintainers=maintainers,
                        now=page_now,
                    )
                )
            items_processed += 1

        for tkey in touched_keys:
            recompute_contributor_metrics_from_local(config, store, tkey, now=page_now)

        if phase == "prs":
            if has_next and end_cursor:
                state_blob["pr_cursor"] = end_cursor
            else:
                state_blob["pr_cursor"] = end_cursor
                phase = "issues"
        else:
            if has_next and end_cursor:
                state_blob["issue_cursor"] = end_cursor
            else:
                state_blob["issue_cursor"] = end_cursor
                phase = "done"

        status = "completed" if phase == "done" else "in_progress"
        store.save_crawl_state(
            ckey,
            repo,
            phase=phase,
            cursor=json.dumps(state_blob),
            status=status,
            items_processed=items_processed,
            last_synced_at=started_at,
            last_error="",
            updated_at=iso(page_now),
        )

        if phase == "done":
            # Seed incremental sync cursor from backfill start time so nothing updated during crawl is missed.
            inc_key = incremental_crawl_key(repo)
            if store.get_crawl_state(inc_key) is None:
                store.save_crawl_state(
                    inc_key,
                    repo,
                    phase="idle",
                    cursor="",
                    status="completed",
                    items_processed=0,
                    last_synced_at=started_at,
                    updated_at=iso(page_now),
                )
            log.info(
                "GitHub contributor full-history backfill completed for %s (%d items, %d pages)",
                repo,
                items_processed,
                pages_fetched,
            )
            break

        wait_s = _rate_limit_wait_seconds(data, min_remaining=min_remaining, now=page_now)
        if wait_s is not None:
            retry_after_seconds = wait_s
            paused_reason = "rate_limited"
            store.save_crawl_state(
                ckey,
                repo,
                phase=phase,
                cursor=json.dumps(state_blob),
                status="paused_rate_limit",
                items_processed=items_processed,
                last_synced_at=started_at,
                last_error=f"Rate limit remaining <= {min_remaining}; pausing {int(wait_s)}s",
                updated_at=iso(page_now),
            )
            break

        if _sleep_stoppable(pace_seconds, stop_event):
            paused_reason = "stopped"
            break

    final_state = store.get_crawl_state(ckey) or {}
    return {
        "status": str(final_state.get("status") or ("completed" if phase == "done" else "in_progress")),
        "phase": str(final_state.get("phase") or phase),
        "skipped": False,
        "pages_fetched": pages_fetched,
        "items_processed": items_processed,
        "paused_reason": paused_reason,
        "retry_after": retry_after_seconds,
    }


def run_github_incremental_sync(
    config: Config,
    store: Store,
    *,
    now: datetime | None = None,
    max_pages: int = 200,
    pr_page_size: int = DEFAULT_PR_PAGE_SIZE,
    issue_page_size: int = DEFAULT_ISSUE_PAGE_SIZE,
    min_remaining: int = DEFAULT_MIN_RATE_LIMIT_REMAINING,
    pace_seconds: float = DEFAULT_PAGE_PACE_SECONDS,
    stop_event: threading.Event | None = None,
    graphql_caller: GraphQLCaller | None = None,
    rest_getter: RestGetter | None = None,
    allow_rest_lookup: bool = True,
) -> dict[str, Any]:
    """Pull PRs, issues, reviews, and comments updated since the last sync cursor."""
    repo = config.github_repository
    token = config.effective_github_token
    if graphql_caller is None and not token:
        return {"status": "skipped_no_token", "pages_fetched": 0, "items_processed": 0}

    moment = now or datetime.now(UTC)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    else:
        moment = moment.astimezone(UTC)
    sync_started_iso = iso(moment)

    inc_key = incremental_crawl_key(repo)
    inc_state = store.get_crawl_state(inc_key)
    bf_state = store.get_crawl_state(backfill_crawl_key(repo))

    raw_since = (
        (inc_state.get("last_synced_at") if inc_state else "")
        or (bf_state.get("last_synced_at") if bf_state else "")
    )
    if raw_since:
        try:
            since_dt = parse_time(raw_since) - timedelta(minutes=DEFAULT_OVERLAP_MINUTES)
        except Exception:
            since_dt = moment - timedelta(days=1)
    else:
        since_dt = moment - timedelta(days=1)

    owner, name = _split_repo(repo)
    caller = graphql_caller or _default_github_graphql_caller
    maintainers = _maintainer_set(config)

    pages_fetched = 0
    items_processed = 0
    touched_all: set[str] = set()
    paused_reason = ""
    retry_after_seconds: float | None = None

    for phase in ("prs", "issues"):
        if paused_reason:
            break
        cursor: str | None = None
        while pages_fetched < max(1, int(max_pages)):
            if stop_event is not None and stop_event.is_set():
                paused_reason = "stopped"
                break
            variables = {
                "owner": owner,
                "name": name,
                "first": max(1, min(int(pr_page_size if phase == "prs" else issue_page_size), 100)),
                "after": cursor,
                "orderField": "UPDATED_AT",
                "orderDirection": "DESC",
            }
            query = _BACKFILL_PRS_QUERY if phase == "prs" else _BACKFILL_ISSUES_QUERY
            try:
                data = caller(query, variables, token)
            except TransientAPIError as err:
                paused_reason = "rate_limited"
                retry_after_seconds = float(err.retry_after) if err.retry_after is not None else 60.0
                log.warning("GitHub incremental sync paused on %s (%s)", phase, err)
                break
            except RuntimeError as err:
                paused_reason = "error"
                log.warning("GitHub incremental sync error on %s: %s", phase, err)
                break

            pages_fetched += 1
            repo_data = data.get("repository") if isinstance(data, dict) and isinstance(data.get("repository"), dict) else {}
            conn = repo_data.get("pullRequests" if phase == "prs" else "issues")
            if not isinstance(conn, dict):
                break
            nodes = conn.get("nodes") if isinstance(conn.get("nodes"), list) else []
            page_info = conn.get("pageInfo") if isinstance(conn.get("pageInfo"), dict) else {}

            reached_cutoff = False
            for node in nodes:
                if not isinstance(node, dict):
                    continue
                upd_raw = str(node.get("updatedAt") or node.get("createdAt") or "").strip()
                if upd_raw:
                    try:
                        if parse_time(upd_raw) < since_dt:
                            reached_cutoff = True
                            break
                    except Exception:
                        pass
                if phase == "prs":
                    touched_all.update(
                        ingest_pull_request_node(
                            config,
                            store,
                            node,
                            maintainers=maintainers,
                            now=moment,
                            allow_rest_lookup=allow_rest_lookup,
                            rest_getter=rest_getter,
                        )
                    )
                else:
                    touched_all.update(
                        ingest_issue_node(
                            config,
                            store,
                            node,
                            maintainers=maintainers,
                            now=moment,
                        )
                    )
                items_processed += 1

            if reached_cutoff or not page_info.get("hasNextPage") or not page_info.get("endCursor"):
                break
            cursor = str(page_info.get("endCursor"))

            wait_s = _rate_limit_wait_seconds(data, min_remaining=min_remaining, now=moment)
            if wait_s is not None:
                paused_reason = "rate_limited"
                retry_after_seconds = wait_s
                break
            if _sleep_stoppable(pace_seconds, stop_event):
                paused_reason = "stopped"
                break

    for tkey in touched_all:
        recompute_contributor_metrics_from_local(config, store, tkey, now=moment)

    if not paused_reason:
        store.save_crawl_state(
            inc_key,
            repo,
            phase="idle",
            cursor="",
            status="completed",
            items_processed=items_processed,
            last_synced_at=sync_started_iso,
            last_error="",
            updated_at=sync_started_iso,
        )
    else:
        store.save_crawl_state(
            inc_key,
            repo,
            phase="incremental",
            cursor="",
            status="paused_rate_limit" if paused_reason == "rate_limited" else paused_reason,
            items_processed=items_processed,
            last_synced_at=raw_since or "",
            last_error=paused_reason,
            updated_at=sync_started_iso,
        )

    return {
        "status": "completed" if not paused_reason else paused_reason,
        "pages_fetched": pages_fetched,
        "items_processed": items_processed,
        "contributors_updated": len(touched_all),
        "since": iso(since_dt),
        "last_synced_at": sync_started_iso if not paused_reason else (raw_since or ""),
        "retry_after": retry_after_seconds,
    }


def _supported_kwargs(fn: Any, candidate_kwargs: dict[str, Any]) -> dict[str, Any]:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return candidate_kwargs
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return candidate_kwargs
    return {k: v for k, v in candidate_kwargs.items() if k in sig.parameters}


def _mapping_refresh_has_run(state: dict[str, Any] | None) -> bool:
    if not isinstance(state, dict):
        return False
    return bool(str(state.get("last_synced_at") or "").strip())


def _mapping_refresh_is_due(
    state: dict[str, Any] | None,
    *,
    now: datetime,
    interval_seconds: int,
) -> bool:
    if not _mapping_refresh_has_run(state):
        return True
    last_iso = str((state or {}).get("last_synced_at") or "").strip()
    try:
        elapsed = (now - parse_time(last_iso)).total_seconds()
    except Exception:
        return True
    return elapsed >= float(interval_seconds)


def run_contributor_mapping_refresh(
    config: Config,
    store: Store,
    *,
    now: datetime | None = None,
    deadline_seconds: float = DEFAULT_MAPPING_REFRESH_DEADLINE_SECONDS,
    persist_crawl_state: bool = True,
    stop_event: threading.Event | None = None,
    guild: Any = None,
    loop: Any = None,
    org_members: frozenset[str] | set[str] | None = None,
    reason: str = "scheduled",
) -> dict[str, Any]:
    """Run ``links_backfill`` followed by ``backfill_contributors_from_history`` within a deadline."""
    from aria.engagement import contributors, links_backfill

    repo = config.github_repository
    moment = now or datetime.now(UTC)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    else:
        moment = moment.astimezone(UTC)
    now_iso = iso(moment)

    budget = max(0.05, float(deadline_seconds))
    t_start = time.monotonic()
    deadline = t_start + budget
    cancelled = threading.Event()
    outcome_lock = threading.Lock()
    outcome: dict[str, Any] = {
        "links_result": None,
        "history_result": None,
        "links_error": "",
        "history_error": "",
        "timed_out": False,
        "purged_invalid": 0,
    }

    def _worker() -> None:
        resolved_org_members = (
            frozenset(m.strip().lower() for m in org_members if isinstance(m, str) and m.strip())
            if org_members is not None
            else _load_org_members(config)
        )
        try:
            purged = contributors.purge_invalid_inferred_mappings(store, config, resolved_org_members)
            with outcome_lock:
                outcome["purged_invalid"] = int(purged or 0)
        except Exception:
            log.warning(
                "Contributor mapping refresh (%s): purge pass failed for %s",
                reason,
                repo,
                exc_info=True,
            )

        links_budget = min(
            float(links_backfill.LINKS_BACKFILL_DEADLINE_SECONDS),
            max(0.05, budget * 0.6),
        )
        try:
            links_kwargs = _supported_kwargs(
                links_backfill.run_links_backfill,
                {"deadline_seconds": links_budget},
            )
            links_res = links_backfill.run_links_backfill(config, store, **links_kwargs)
            with outcome_lock:
                outcome["links_result"] = links_res
                if links_res is not None and getattr(links_res, "timed_out", False):
                    outcome["timed_out"] = True
        except Exception as err:
            with outcome_lock:
                outcome["links_error"] = str(err) or type(err).__name__
            log.warning(
                "Contributor mapping refresh (%s): links backfill failed for %s: %s",
                reason,
                repo,
                err,
                exc_info=True,
            )

        if cancelled.is_set() or (stop_event is not None and stop_event.is_set()):
            return

        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            with outcome_lock:
                outcome["timed_out"] = True
            log.warning(
                "Contributor mapping refresh (%s): deadline reached before history backfill for %s",
                reason,
                repo,
            )
            return

        try:
            hist_candidates: dict[str, Any] = {
                "deadline_seconds": remaining,
                "org_members": resolved_org_members,
            }
            if now is not None:
                hist_candidates["now"] = moment
            if guild is not None:
                hist_candidates["guild"] = guild
            if loop is not None:
                hist_candidates["loop"] = loop
            hist_kwargs = _supported_kwargs(
                contributors.backfill_contributors_from_history,
                hist_candidates,
            )
            hist_res = contributors.backfill_contributors_from_history(
                config,
                store,
                **hist_kwargs,
            )
            with outcome_lock:
                outcome["history_result"] = hist_res
        except Exception as err:
            with outcome_lock:
                outcome["history_error"] = str(err) or type(err).__name__
            log.warning(
                "Contributor mapping refresh (%s): history backfill failed for %s: %s",
                reason,
                repo,
                err,
                exc_info=True,
            )

    worker = threading.Thread(
        target=_worker,
        name=f"contributor-mapping-refresh-{reason}",
        daemon=True,
    )
    worker.start()

    if stop_event is None:
        worker.join(timeout=budget)
    else:
        while worker.is_alive():
            remaining = deadline - time.monotonic()
            if remaining <= 0.0 or stop_event.is_set():
                break
            worker.join(timeout=min(0.25, remaining))

    stopped = bool(stop_event is not None and stop_event.is_set() and worker.is_alive())
    hard_timed_out = worker.is_alive() and not stopped
    if hard_timed_out or stopped:
        cancelled.set()

    with outcome_lock:
        links_res = outcome["links_result"]
        hist_res = outcome["history_result"] if isinstance(outcome["history_result"], dict) else {}
        links_error = str(outcome["links_error"] or "")
        history_error = str(outcome["history_error"] or "")
        timed_out = bool(outcome["timed_out"] or hard_timed_out)
        purged_invalid = int(outcome["purged_invalid"] or 0)

    elapsed = time.monotonic() - t_start
    messages_scanned = int(getattr(links_res, "messages_scanned", 0) or 0)
    links_recorded = int(getattr(links_res, "links_recorded", 0) or 0)
    users_scanned = int(hist_res.get("users_scanned") or 0)
    manual_synced = int(hist_res.get("manual_synced") or 0)
    inferred_accepted = int(hist_res.get("inferred_accepted") or 0)
    candidates_recorded = int(hist_res.get("candidates_recorded") or 0)
    contributors_updated = manual_synced + inferred_accepted

    errors = [e for e in (links_error, history_error) if e]
    if stopped:
        status = "stopped"
    elif hard_timed_out:
        status = "timed_out"
    elif history_error:
        status = "error"
    elif links_error:
        status = "completed_with_errors"
    else:
        status = "completed"

    if hard_timed_out:
        log.warning(
            "Contributor mapping refresh (%s) timed out after %.1fs for %s "
            "(messages_scanned=%d, links_recorded=%d, users_scanned=%d, contributors_updated=%d)",
            reason,
            elapsed,
            repo,
            messages_scanned,
            links_recorded,
            users_scanned,
            contributors_updated,
        )
    else:
        log.info(
            "Contributor mapping refresh (%s) finished for %s in %.1fs: "
            "status=%s, messages_scanned=%d, links_recorded=%d, "
            "users_scanned=%d, contributors_updated=%d (manual=%d, inferred=%d), candidates=%d",
            reason,
            repo,
            elapsed,
            status,
            messages_scanned,
            links_recorded,
            users_scanned,
            contributors_updated,
            manual_synced,
            inferred_accepted,
            candidates_recorded,
        )

    if persist_crawl_state and hasattr(store, "save_crawl_state") and not stopped:
        ckey = contributor_mapping_crawl_key(repo)
        synced_at = "" if status == "error" else now_iso
        try:
            store.save_crawl_state(
                ckey,
                repo,
                phase="mapping_refresh",
                cursor="",
                status=status,
                items_processed=links_recorded + contributors_updated,
                last_synced_at=synced_at,
                last_error="; ".join(errors)[:500],
                updated_at=now_iso,
            )
        except Exception:
            log.warning("Could not persist contributor mapping crawl_state for %s", repo, exc_info=True)

    return {
        "status": status,
        "purged_invalid": purged_invalid,
        "messages_scanned": messages_scanned,
        "links_recorded": links_recorded,
        "users_scanned": users_scanned,
        "manual_synced": manual_synced,
        "inferred_accepted": inferred_accepted,
        "contributors_updated": contributors_updated,
        "candidates_recorded": candidates_recorded,
        "timed_out": timed_out,
        "error": "; ".join(errors),
    }


def run_github_crawl_background_loop(
    config: Config,
    store: Store,
    stop_event: threading.Event,
) -> None:
    """Daemon-thread loop: completes one-time backfill (resumable), then runs daily incremental sync."""
    repo = config.github_repository
    if not config.effective_github_token:
        log.info("GitHub contributor crawler disabled: no GITHUB_TOKEN configured")
        return

    sync_interval = max(300, int(config.contributor_github_sync_seconds))
    mapping_interval = max(DEFAULT_MAPPING_REFRESH_INTERVAL_SECONDS, sync_interval)
    next_mapping_retry_at = 0.0
    log.info(
        "Starting background GitHub contributor crawler for %s (incremental sync every %ds)",
        repo,
        sync_interval,
    )

    def _run_mapping_refresh(reason: str) -> None:
        nonlocal next_mapping_retry_at
        try:
            map_res = run_contributor_mapping_refresh(
                config,
                store,
                deadline_seconds=DEFAULT_MAPPING_REFRESH_DEADLINE_SECONDS,
                persist_crawl_state=True,
                stop_event=stop_event,
                reason=reason,
            )
            if map_res.get("status") == "error":
                next_mapping_retry_at = time.monotonic() + 600.0
        except Exception:
            log.exception("Background contributor mapping refresh (%s) failed; crawl loop will continue", reason)
            next_mapping_retry_at = time.monotonic() + 600.0

    # Boot check: populate links + contributor history once if it has never completed.
    if not stop_event.is_set():
        boot_map_state = store.get_crawl_state(contributor_mapping_crawl_key(repo))
        if not _mapping_refresh_has_run(boot_map_state):
            _run_mapping_refresh("boot")

    while not stop_event.is_set():
        bf_state = store.get_crawl_state(backfill_crawl_key(repo))
        if bf_state is None or bf_state.get("status") != "completed":
            try:
                res = run_github_history_backfill(
                    config,
                    store,
                    max_pages=200,
                    stop_event=stop_event,
                )
            except Exception:
                log.exception("Background GitHub contributor backfill failed; will retry in 300s")
                if stop_event.wait(300.0):
                    return
                continue

            if res.get("status") == "completed":
                continue
            wait_s = float(res.get("retry_after") or 60.0)
            if res.get("paused_reason") == "stopped":
                return
            if stop_event.wait(max(10.0, min(3600.0, wait_s))):
                return
            continue

        # Backfill is complete — check if daily incremental sync is due.
        inc_state = store.get_crawl_state(incremental_crawl_key(repo))
        last_iso = (inc_state.get("last_synced_at") if inc_state else "") or ""
        wait_until_due = 0.0
        if last_iso:
            try:
                elapsed = (datetime.now(UTC) - parse_time(last_iso)).total_seconds()
                wait_until_due = max(0.0, sync_interval - elapsed)
            except Exception:
                wait_until_due = 0.0

        if wait_until_due > 1.0:
            map_state = store.get_crawl_state(contributor_mapping_crawl_key(repo))
            if (
                time.monotonic() >= next_mapping_retry_at
                and _mapping_refresh_is_due(map_state, now=datetime.now(UTC), interval_seconds=mapping_interval)
            ):
                _run_mapping_refresh("daily")
            if stop_event.wait(min(wait_until_due, 3600.0)):
                return
            continue

        try:
            res = run_github_incremental_sync(config, store, stop_event=stop_event)
            if res.get("status") == "rate_limited":
                wait_s = float(res.get("retry_after") or 300.0)
                if stop_event.wait(max(30.0, min(3600.0, wait_s))):
                    return
                continue
        except Exception:
            log.exception("Background GitHub contributor incremental sync failed; retrying in 600s")
            if stop_event.wait(600.0):
                return
            continue

        if not stop_event.is_set():
            map_state = store.get_crawl_state(contributor_mapping_crawl_key(repo))
            if (
                time.monotonic() >= next_mapping_retry_at
                and _mapping_refresh_is_due(map_state, now=datetime.now(UTC), interval_seconds=mapping_interval)
            ):
                _run_mapping_refresh("daily")

        if stop_event.wait(min(float(sync_interval), 3600.0)):
            return
