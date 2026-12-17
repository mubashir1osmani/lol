"""Contributor identity persistence, metrics refresh, and read surfaces (Part 1: Discord -> GitHub).

Coordinates:
- Incremental DFS identity inference when a Discord user posts a GitHub URL.
- One-off backfill over Aria's stored history (``pr_link_posters``,
  ``github_links``, ``github_discord_matches``, ``member_identity_notes``).
- Periodic metrics refresh combining local SQLite activity (merged PRs,
  co-authored PRs, Aria-reviewed PRs, earned roles, Discord messages/active days)
  with a single read-only GitHub GraphQL metrics query per mapped login.
- Read-only snapshots for the maintainer ``/contributor`` slash command and the
  dashboard Contributors tab.

Safety invariants:
- Never DMs users and never posts public Discord notifications.
- All GitHub lookups stay strictly read-only and rate-limit aware.
- Verified OAuth and manual mappings are never downgraded by inference.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
import logging
import re
import threading
import time
from collections.abc import Callable
from typing import Any

from aria.core.api import (
    TransientAPIError,
    discord_get_guild_member,
    discord_get_user,
    github_graphql,
    github_rate_limit_status,
)
from aria.core.config import Config, is_discord_id
from aria.core.insights import hash_member_id, target_guild_id
from aria.core.schedule import UTC, iso, parse_time
from aria.core.store import Store
from aria.engagement.identity_graph import (
    CachedGitHubEvidenceResolver,
    DEFAULT_ACCEPT_THRESHOLD,
    DEFAULT_MIN_CANDIDATE_SCORE,
    DiscordUserNode,
    InferenceResult,
    MessageNode,
    describe_evidence_signal,
    has_github_signal,
    infer_contributor_identity,
    is_non_identity_evidence,
    positive_evidence_weight,
)
from aria.engagement.roles import ROLE_KEYS
from aria.pr_review.reviews import discord_safe, redact_secrets

log = logging.getLogger(__name__)

VALID_ACTIVITY_TIERS = frozenset({"core", "active", "new", "dormant"})
VALID_MAPPING_SOURCES = frozenset({"verified_oauth", "manual", "inferred", "github_only", "unmapped"})
VALID_ROLE_FILTERS = frozenset(ROLE_KEYS)
DEFAULT_CONTRIBUTORS_LIMIT = 500
DEFAULT_CONTRIBUTORS_PAGE_SIZE = 50
MAX_CONTRIBUTORS_PAGE_SIZE = 1000
VALID_SORT_FIELDS = frozenset({
    "merged_prs",
    "contributions_30d",
    "last_contribution",
    "confidence",
    "tier",
    "discord_name",
    "github_login",
    "discord_messages_30d",
})
_TIER_RANK = {"core": 4, "active": 3, "new": 2, "dormant": 1}


def parse_role_filter(raw: str | None) -> tuple[str, ...]:
    """Validate and normalize a single or comma-separated ``role`` filter parameter."""
    cleaned = (raw or "").strip().lower()
    if not cleaned or cleaned == "all":
        return ()
    parts = [part.strip() for part in cleaned.split(",")]
    if any(not part for part in parts):
        raise ValueError(
            "role must be one of: all, contributor, oss_champion, agent_builder, provider_wizard"
        )
    out: list[str] = []
    for part in parts:
        if part not in VALID_ROLE_FILTERS:
            raise ValueError(
                "role must be one of: all, contributor, oss_champion, agent_builder, provider_wizard"
            )
        if part not in out:
            out.append(part)
    return tuple(out)


def _parse_int_query_param(
    raw: str | int | None,
    *,
    name: str,
    minimum: int,
    maximum: int | None = None,
) -> int | None:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    if isinstance(raw, bool):
        if maximum is not None:
            raise ValueError(f"{name} must be an integer between {minimum} and {maximum}")
        raise ValueError(f"{name} must be an integer >= {minimum}")
    try:
        val = int(raw)
    except (TypeError, ValueError) as err:
        if maximum is not None:
            raise ValueError(f"{name} must be an integer between {minimum} and {maximum}") from err
        raise ValueError(f"{name} must be an integer >= {minimum}") from err
    if val < minimum or (maximum is not None and val > maximum):
        if maximum is not None:
            raise ValueError(f"{name} must be an integer between {minimum} and {maximum}")
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return val


def resolve_contributors_pagination(
    *,
    page: str | int | None = None,
    page_size: str | int | None = None,
    limit: str | int | None = None,
    offset: str | int | None = None,
) -> tuple[int, int, int]:
    """Return ``(page, page_size, offset)`` supporting page/page_size and limit/offset.

    Preserves legacy ``limit=500`` when no pagination parameters are supplied, and
    defaults to ``page_size=50`` when ``page`` is supplied without ``page_size`` or ``limit``.
    """
    parsed_page = _parse_int_query_param(page, name="page", minimum=1)
    parsed_page_size = _parse_int_query_param(
        page_size, name="page_size", minimum=1, maximum=MAX_CONTRIBUTORS_PAGE_SIZE
    )
    parsed_limit = _parse_int_query_param(
        limit, name="limit", minimum=1, maximum=MAX_CONTRIBUTORS_PAGE_SIZE
    )
    parsed_offset = _parse_int_query_param(offset, name="offset", minimum=0)

    if parsed_page_size is not None:
        eff_page_size = parsed_page_size
    elif parsed_limit is not None:
        eff_page_size = parsed_limit
    elif parsed_page is not None:
        eff_page_size = DEFAULT_CONTRIBUTORS_PAGE_SIZE
    else:
        eff_page_size = DEFAULT_CONTRIBUTORS_LIMIT

    if parsed_page is not None:
        eff_page = parsed_page
        eff_offset = (eff_page - 1) * eff_page_size
    elif parsed_offset is not None:
        eff_offset = parsed_offset
        eff_page = (eff_offset // eff_page_size) + 1
    else:
        eff_page = 1
        eff_offset = 0

    return eff_page, eff_page_size, eff_offset


def _merge_earned_roles(*role_lists: object) -> list[str]:
    seen: list[str] = []
    for raw_list in role_lists:
        if not isinstance(raw_list, (list, tuple, set, frozenset)):
            continue
        for item in raw_list:
            rk = str(item or "").strip().lower()
            if rk and rk not in seen:
                seen.append(rk)
    canonical = [rk for rk in ROLE_KEYS if rk in seen]
    extras = [rk for rk in seen if rk not in ROLE_KEYS]
    return canonical + extras
_SAFE_LOGIN_RE = re.compile(r"^[A-Za-z0-9-]+$")
_MIN_GRAPHQL_REMAINING = 100
_METRICS_REFRESH_LOCK = threading.Lock()
_INCREMENTAL_INFER_LOCK = threading.Lock()
_INFLIGHT_DISCORD_USERS: set[str] = set()

_CONTRIBUTOR_METRICS_QUERY = """
query ContributorMetrics(
  $login: String!,
  $qMerged: String!,
  $qOpen: String!,
  $qClosedUnmerged: String!,
  $qIssues: String!,
  $qReviewed: String!,
  $qCommented: String!,
  $qRecent30: String!,
  $qRecent90: String!,
  $qAnyFirst: String!,
  $qAnyLast: String!
) {
  user(login: $login) {
    databaseId
    login
  }
  merged: search(query: $qMerged, type: ISSUE, first: 1) { issueCount }
  open: search(query: $qOpen, type: ISSUE, first: 1) { issueCount }
  closedUnmerged: search(query: $qClosedUnmerged, type: ISSUE, first: 1) { issueCount }
  issuesOpened: search(query: $qIssues, type: ISSUE, first: 1) { issueCount }
  reviewed: search(query: $qReviewed, type: ISSUE, first: 1) { issueCount }
  commented: search(query: $qCommented, type: ISSUE, first: 1) { issueCount }
  recent30: search(query: $qRecent30, type: ISSUE, first: 1) { issueCount }
  recent90: search(query: $qRecent90, type: ISSUE, first: 1) { issueCount }
  firstContrib: search(query: $qAnyFirst, type: ISSUE, first: 1) {
    nodes {
      ... on PullRequest { createdAt mergedAt }
      ... on Issue { createdAt }
    }
  }
  lastContrib: search(query: $qAnyLast, type: ISSUE, first: 1) {
    nodes {
      ... on PullRequest { createdAt updatedAt mergedAt }
      ... on Issue { createdAt updatedAt }
    }
  }
}
"""


def _safe_text(raw: object, *, limit: int = 160) -> str:
    text = discord_safe(redact_secrets(str(raw or "")))
    text = re.sub(r"[\x00-\x1f\x7f]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > limit:
        return text[: limit - 3].rstrip() + "..."
    return text


def derive_activity_tier(
    *,
    merged_prs: int = 0,
    open_prs: int = 0,
    closed_unmerged_prs: int = 0,
    issues_opened: int = 0,
    reviews_comments: int = 0,
    contributions_30d: int = 0,
    contributions_90d: int = 0,
    discord_active_days_30d: int = 0,
    first_contribution_at: str = "",
    first_seen: str = "",
    last_seen: str = "",
    now: datetime | None = None,
) -> str:
    """Derive contributor activity tier (``core``, ``active``, ``new``, or ``dormant``).

    Rules (evaluated top-down):
    1. ``core``: >=10 lifetime merged PRs, OR (>=5 merged PRs and >=3 contributions
       in 90d), OR (>=3 merged PRs and >=5 contributions in 30d).
    2. ``dormant``: prior GitHub contributions exist (>0), but 0 contributions in
       90d, 0 open PRs, and 0 Discord active days in 30d.
    3. ``new``: <=2 total lifetime authored PRs/issues and first observed activity
       (contribution or Discord first_seen) is within the last 30 days.
    4. ``active``: >=1 GitHub contribution in 90d, OR >=1 open PR, OR >=2 Discord
       active days in 30d.
    5. Fallback: ``dormant`` if last_seen is older than 90d, else ``new``.
    """
    moment = now or datetime.now(UTC)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    else:
        moment = moment.astimezone(UTC)

    if (
        merged_prs >= 10
        or (merged_prs >= 5 and contributions_90d >= 3)
        or (merged_prs >= 3 and contributions_30d >= 5)
    ):
        return "core"

    total_gh = merged_prs + closed_unmerged_prs + issues_opened + reviews_comments
    if total_gh > 0 and contributions_90d == 0 and open_prs == 0 and discord_active_days_30d == 0:
        return "dormant"

    anchor_raw = first_contribution_at or first_seen
    is_recent_first = False
    if anchor_raw:
        try:
            anchor_dt = parse_time(anchor_raw)
            is_recent_first = (moment - anchor_dt) <= timedelta(days=30)
        except Exception:
            is_recent_first = False

    if (merged_prs + open_prs + issues_opened) <= 2 and is_recent_first:
        return "new"

    if contributions_90d >= 1 or open_prs >= 1 or discord_active_days_30d >= 2:
        return "active"

    if last_seen:
        try:
            if (moment - parse_time(last_seen)) > timedelta(days=90):
                return "dormant"
        except Exception:
            pass
    return "new"


def _extract_member_names(member: Any) -> tuple[str, str]:
    """Extract sanitized ``(username, display_name)`` from a discord.py Member or REST dict."""
    if isinstance(member, dict):
        user = member.get("user") if isinstance(member.get("user"), dict) else member
        uname = _safe_text(user.get("username") or user.get("name") or "", limit=100)
        dname = _safe_text(
            member.get("nick") or user.get("global_name") or user.get("display_name") or "",
            limit=100,
        )
        return uname, dname
    uname = _safe_text(getattr(member, "name", "") or "", limit=100)
    dname = _safe_text(
        getattr(member, "nick", None)
        or getattr(member, "global_name", None)
        or getattr(member, "display_name", "")
        or "",
        limit=100,
    )
    return uname, dname


def resolve_discord_user_profile(
    config: Config | None,
    discord_user_id: str,
    *,
    guild: Any = None,
    loop: Any = None,
    allow_rest: bool = True,
    member_getter: Callable[[str, str, str], tuple[dict[str, Any] | None, bool]] | None = None,
    user_getter: Callable[[str, str], dict[str, Any] | None] | None = None,
) -> tuple[dict[str, Any] | None, bool]:
    """Read-only lookup of a Discord user's username, display name, and guild membership.

    Order:
    1. Gateway ``guild.get_member(int(uid))`` cache (instant, no REST).
    2. Gateway ``guild.fetch_member(int(uid))`` via ``loop`` if live.
    3. REST ``GET /guilds/{guild_id}/members/{user_id}`` with bot token.
    4. REST ``GET /users/{user_id}`` fallback for users who left the server.

    Returns ``(profile_dict, made_rest_call)`` where ``profile_dict`` has
    ``username``, ``display_name``, and ``left_server``, or ``None`` if every
    lookup failed. Never DMs or pings anyone.
    """
    uid = str(discord_user_id or "").strip()
    if not is_discord_id(uid):
        return None, False

    made_rest = False
    not_in_guild = False

    # 1. Gateway in-memory member cache.
    if guild is not None:
        get_member = getattr(guild, "get_member", None)
        if callable(get_member):
            try:
                cached = get_member(int(uid))
            except Exception:
                cached = None
            if cached is not None:
                uname, dname = _extract_member_names(cached)
                if uname or dname:
                    return {"username": uname, "display_name": dname, "left_server": False}, False

    if not allow_rest:
        return None, False

    # 2. Gateway fetch_member on live event loop.
    if guild is not None and loop is not None:
        fetch_member = getattr(guild, "fetch_member", None)
        if callable(fetch_member):
            try:
                coro = fetch_member(int(uid))
                fut = asyncio.run_coroutine_threadsafe(coro, loop)
                fetched = fut.result(timeout=10.0)
                made_rest = True
                if fetched is not None:
                    uname, dname = _extract_member_names(fetched)
                    if uname or dname:
                        return {"username": uname, "display_name": dname, "left_server": False}, True
            except Exception as err:
                made_rest = True
                if getattr(err, "status", None) == 404 or type(err).__name__ == "NotFound":
                    not_in_guild = True

    token = str(getattr(config, "discord_token", "") or "").strip() if config is not None else ""
    gid = target_guild_id(config) if config is not None else ""
    get_guild_member_fn = member_getter or discord_get_guild_member
    get_user_fn = user_getter or discord_get_user

    # 3. REST GET /guilds/{guild_id}/members/{user_id}.
    if not not_in_guild and (member_getter is not None or (token and is_discord_id(gid))):
        made_rest = True
        member_data, missing_in_guild = get_guild_member_fn(gid, uid, token)
        if member_data is not None:
            uname, dname = _extract_member_names(member_data)
            if uname or dname:
                return {"username": uname, "display_name": dname, "left_server": False}, True
        if missing_in_guild:
            not_in_guild = True

    # 4. REST GET /users/{user_id} fallback (e.g. left server).
    if user_getter is not None or token:
        made_rest = True
        user_data = get_user_fn(uid, token)
        if user_data is not None:
            uname, dname = _extract_member_names(user_data)
            if uname or dname:
                return {
                    "username": uname,
                    "display_name": dname,
                    "left_server": bool(not_in_guild),
                }, True

    return None, made_rest


def resolve_missing_discord_names(
    config: Config | None,
    store: Store | None,
    *,
    guild: Any = None,
    loop: Any = None,
    max_users: int = 50,
    pace_seconds: float = 0.15,
    deadline_seconds: float = 45.0,
    allow_rest: bool = True,
    member_getter: Callable[[str, str, str], tuple[dict[str, Any] | None, bool]] | None = None,
    user_getter: Callable[[str, str], dict[str, Any] | None] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, int]:
    """Bounded, rate-limit-paced pass to fill missing Discord usernames & display names."""
    if store is None:
        return {"resolved": 0, "left_server": 0, "failed": 0, "rate_limited": 0}
    missing = store.list_discord_ids_missing_names(limit=max_users)
    if not missing:
        return {"resolved": 0, "left_server": 0, "failed": 0, "rate_limited": 0}

    deadline = time.monotonic() + max(1.0, float(deadline_seconds))
    resolved = 0
    left_server = 0
    failed = 0
    rate_limited = 0
    rest_calls = 0

    for uid in missing:
        if time.monotonic() >= deadline:
            break
        try:
            profile, made_rest = resolve_discord_user_profile(
                config,
                uid,
                guild=guild,
                loop=loop,
                allow_rest=allow_rest,
                member_getter=member_getter,
                user_getter=user_getter,
            )
        except TransientAPIError as err:
            rate_limited += 1
            log.info("Stopping Discord name backfill pass on transient error/rate limit: %s", err)
            break
        except Exception:
            failed += 1
            log.debug("Discord profile lookup failed for %s", uid, exc_info=True)
            continue

        if profile is not None:
            store.update_contributor_discord_profile(
                uid,
                username=profile["username"],
                display_name=profile["display_name"],
                left_server=bool(profile["left_server"]),
            )
            resolved += 1
            if profile["left_server"]:
                left_server += 1
        else:
            failed += 1

        if made_rest:
            rest_calls += 1
            if pace_seconds > 0 and rest_calls < len(missing) and time.monotonic() < deadline:
                sleep_fn(min(float(pace_seconds), max(0.0, deadline - time.monotonic())))

    return {
        "resolved": resolved,
        "left_server": left_server,
        "failed": failed,
        "rate_limited": rate_limited,
    }


def _stored_messages_for_discord_user(
    store: Store,
    repository: str,
    discord_user_id: str,
) -> list[MessageNode]:
    """Build MessageNode list from Aria's locally stored ``pr_link_posters`` history."""
    rows = store.pr_link_posters_for_discord(repository, discord_user_id)
    messages: list[MessageNode] = []
    seen_mids: set[str] = set()
    for row in rows:
        mid = str(row.get("message_id") or "").strip()
        if not mid or mid in seen_mids:
            continue
        seen_mids.add(mid)
        text = str(row.get("message_text") or "").strip()
        pr_num = row.get("pr_number")
        is_synthetic = bool(
            str(row.get("source") or "").strip().lower() == "review_thread"
            or row.get("from_review_thread")
        )
        if repository and isinstance(pr_num, int) and pr_num > 0 and f"/pull/{pr_num}" not in text.lower():
            text = f"{text} https://github.com/{repository}/pull/{pr_num}".strip()
            is_synthetic = True
        messages.append(MessageNode(
            message_id=mid,
            content=text,
            timestamp=str(row.get("ts") or ""),
            is_reply=False,
            synthetic_pr_link=is_synthetic,
        ))
    return messages


def purge_invalid_inferred_mappings(
    store: Store | None,
    config: Config | None = None,
    org_members: set[str] | frozenset[str] | tuple[str, ...] = frozenset(),
) -> int:
    """Purge invalid ``inferred`` staff or weak-evidence mappings and log the result."""
    if store is None or not hasattr(store, "purge_invalid_inferred_contributors"):
        return 0
    maintainers = getattr(config, "maintainer_logins", ()) or () if config is not None else ()
    repo = getattr(config, "github_repository", None) if config is not None else None
    purged = store.purge_invalid_inferred_contributors(
        maintainer_logins=maintainers,
        org_members=org_members or frozenset(),
        repository=repo,
    )
    log.info("Purged %d invalid inferred contributor mapping(s)", purged)
    return purged


def infer_and_persist_for_discord_user(
    config: Config,
    store: Store,
    discord_user: DiscordUserNode,
    messages: list[MessageNode],
    *,
    resolver: Any = None,
    org_members: set[str] | frozenset[str] = frozenset(),
    allow_network: bool = True,
    now: datetime | None = None,
    guild: Any = None,
    loop: Any = None,
    member_getter: Callable[[str, str, str], tuple[dict[str, Any] | None, bool]] | None = None,
    user_getter: Callable[[str, str], dict[str, Any] | None] | None = None,
) -> InferenceResult | None:
    """Run DFS identity inference for one Discord user and persist accepted/candidate mappings.

    Never overwrites or downgrades an existing ``verified_oauth`` or ``manual`` mapping.
    """
    uid = discord_user.discord_user_id
    if not is_discord_id(uid):
        return None
    if store.is_non_user_discord_id(uid):
        return None
    has_profile_names = bool(
        (discord_user.username or "").strip()
        or (discord_user.display_name or "").strip()
        or (discord_user.nick or "").strip()
    )
    if not has_profile_names and uid not in store.known_discord_author_ids():
        return None
    resolved_left_server: bool | None = None
    if not has_profile_names:
        try:
            prof, _ = resolve_discord_user_profile(
                config,
                uid,
                guild=guild,
                loop=loop,
                allow_rest=allow_network,
                member_getter=member_getter,
                user_getter=user_getter,
            )
        except TransientAPIError:
            prof = None
        if prof is not None:
            discord_user = DiscordUserNode(
                discord_user_id=uid,
                username=prof["username"],
                display_name=prof["display_name"],
                nick=discord_user.nick,
            )
            resolved_left_server = bool(prof["left_server"])
            has_profile_names = bool(prof["username"] or prof["display_name"])
    moment = now or datetime.now(UTC)
    now_iso = iso(moment)

    existing = store.get_contributor_by_discord(uid)
    if existing is not None and existing.get("mapping_source") in {"verified_oauth", "manual"}:
        # Refresh username/display_name & last_seen only; never downgrade verified/manual.
        store.upsert_contributor_identity(
            discord_user_id=uid,
            discord_username=discord_user.username,
            discord_display_name=discord_user.display_name or discord_user.nick,
            mapping_source="unmapped",
            seen_at=now_iso,
            updated_at=now_iso,
        )
        return None

    # Merge incoming messages with stored history for this user (deduped by message_id).
    combined_by_id: dict[str, MessageNode] = {}
    for stored_msg in _stored_messages_for_discord_user(store, config.github_repository, uid):
        combined_by_id[stored_msg.message_id] = stored_msg
    for msg in messages:
        if msg.message_id:
            prev = combined_by_id.get(msg.message_id)
            if prev is not None and prev.synthetic_pr_link and not msg.synthetic_pr_link:
                msg = MessageNode(
                    message_id=msg.message_id,
                    content=msg.content,
                    channel_id=msg.channel_id,
                    timestamp=msg.timestamp,
                    is_reply=msg.is_reply,
                    embeds=msg.embeds,
                    message_url=msg.message_url,
                    synthetic_pr_link=True,
                )
            combined_by_id[msg.message_id] = msg
    all_messages = list(combined_by_id.values())
    if not all_messages:
        return None

    ev_resolver = resolver or CachedGitHubEvidenceResolver(
        store=store,
        github_token=config.effective_github_token,
        tracked_repository=config.github_repository,
        allow_network=allow_network,
    )
    threshold = float(getattr(config, "contributor_infer_threshold", DEFAULT_ACCEPT_THRESHOLD) or DEFAULT_ACCEPT_THRESHOLD)

    result = infer_contributor_identity(
        discord_user,
        all_messages,
        resolver=ev_resolver,
        tracked_repository=config.github_repository,
        maintainer_logins=config.maintainer_logins,
        org_members=org_members,
        store=store,
        accept_threshold=threshold,
        min_candidate_score=DEFAULT_MIN_CANDIDATE_SCORE,
    )

    display_name = discord_user.display_name or discord_user.nick
    if result.accepted_login and positive_evidence_weight(result.accepted_evidence) > 0.0:
        store.upsert_contributor_identity(
            discord_user_id=uid,
            discord_username=discord_user.username,
            discord_display_name=display_name,
            discord_left_server=resolved_left_server,
            github_login=result.accepted_login,
            github_id=result.accepted_github_id,
            mapping_source="inferred",
            confidence=result.accepted_score,
            evidence=list(result.accepted_evidence),
            seen_at=now_iso,
            updated_at=now_iso,
        )
    elif has_profile_names or existing is not None:
        store.upsert_contributor_identity(
            discord_user_id=uid,
            discord_username=discord_user.username,
            discord_display_name=display_name,
            discord_left_server=resolved_left_server,
            mapping_source="unmapped",
            seen_at=now_iso,
            updated_at=now_iso,
        )

    # Persist only non-trivial candidates with strictly positive evidence weight.
    accepted_low = (result.accepted_login or "").lower()
    for cand in result.candidates:
        if cand.score <= 0.0 or positive_evidence_weight(cand.evidence) <= 0.0:
            continue
        cand_status = "accepted" if accepted_low and cand.github_login.lower() == accepted_low else "pending"
        store.upsert_contributor_candidate(
            discord_user_id=uid,
            github_login=cand.github_login,
            github_id=cand.github_id,
            score=cand.score,
            status=cand_status,
            evidence=list(cand.evidence),
            discord_username=discord_user.username,
            discord_display_name=display_name,
            discord_left_server=resolved_left_server,
            updated_at=now_iso,
        )

    return result


def process_discord_message_for_identity(
    config: Config,
    store: Store | None,
    *,
    guild_id: str,
    discord_user_id: str,
    username: str = "",
    display_name: str = "",
    nick: str = "",
    message_id: str,
    channel_id: str = "",
    content: str = "",
    embeds: list[dict[str, Any]] | None = None,
    is_reply: bool = False,
    created_at: datetime | None = None,
    background: bool = True,
    resolver: Any = None,
    org_members: set[str] | frozenset[str] = frozenset(),
    allow_network: bool = True,
) -> bool:
    """Record Discord daily activity and trigger incremental DFS inference if a GitHub signal is present."""
    if store is None or not is_discord_id(discord_user_id) or not is_discord_id(guild_id):
        return False
    cid_str = str(channel_id or "").strip()
    mid_str = str(message_id or "").strip()
    if discord_user_id in {guild_id, cid_str, mid_str} or store.is_non_user_discord_id(discord_user_id):
        return False
    moment = created_at or datetime.now(UTC)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    else:
        moment = moment.astimezone(UTC)

    safe_username = _safe_text(username, limit=100)
    safe_display = _safe_text(display_name or nick, limit=100)
    store.record_contributor_discord_activity(
        guild_id,
        discord_user_id,
        day=moment.date().isoformat(),
        username=safe_username,
        display_name=safe_display,
        seen_at=iso(moment),
    )

    if not has_github_signal(content, embeds):
        return False

    msg_url = (
        f"https://discord.com/channels/{guild_id}/{cid_str}/{mid_str}"
        if is_discord_id(guild_id) and is_discord_id(cid_str) and is_discord_id(mid_str)
        else ""
    )
    user_node = DiscordUserNode(
        discord_user_id=discord_user_id,
        username=safe_username,
        display_name=safe_display,
        nick=_safe_text(nick, limit=100),
    )
    msg_node = MessageNode(
        message_id=mid_str,
        content=content or "",
        channel_id=cid_str,
        timestamp=iso(moment),
        is_reply=bool(is_reply),
        embeds=tuple(dict(e) for e in (embeds or ()) if isinstance(e, dict)),
        message_url=msg_url,
    )

    def _run() -> None:
        try:
            infer_and_persist_for_discord_user(
                config,
                store,
                user_node,
                [msg_node],
                resolver=resolver,
                org_members=org_members,
                allow_network=allow_network,
                now=moment,
            )
        except Exception:
            log.warning("Incremental contributor inference failed for discord_id=%s", discord_user_id, exc_info=True)
        finally:
            with _INCREMENTAL_INFER_LOCK:
                _INFLIGHT_DISCORD_USERS.discard(discord_user_id)

    with _INCREMENTAL_INFER_LOCK:
        if discord_user_id in _INFLIGHT_DISCORD_USERS:
            return False
        _INFLIGHT_DISCORD_USERS.add(discord_user_id)

    if background:
        threading.Thread(
            target=_run,
            name=f"contrib-infer-{discord_user_id}",
            daemon=True,
        ).start()
    else:
        _run()
    return True


def ensure_contributor_discord_profile(
    config: Config | None,
    store: Store | None,
    discord_user_id: str,
    *,
    guild: Any = None,
    loop: Any = None,
    allow_rest: bool = True,
    member_getter: Callable[[str, str, str], tuple[dict[str, Any] | None, bool]] | None = None,
    user_getter: Callable[[str, str], dict[str, Any] | None] | None = None,
) -> bool:
    """Resolve and store Discord username/display_name/left_server for one newly created row if missing."""
    if store is None or not is_discord_id(discord_user_id):
        return False
    row = store.get_contributor_by_discord(discord_user_id)
    if row is not None and (row.get("discord_username") or row.get("discord_display_name")):
        return False
    try:
        profile, _ = resolve_discord_user_profile(
            config,
            discord_user_id,
            guild=guild,
            loop=loop,
            allow_rest=allow_rest,
            member_getter=member_getter,
            user_getter=user_getter,
        )
    except (TransientAPIError, RuntimeError, ValueError):
        return False
    if profile is None:
        return False
    return store.update_contributor_discord_profile(
        discord_user_id,
        username=profile["username"],
        display_name=profile["display_name"],
        left_server=bool(profile["left_server"]),
    )


def backfill_contributors_from_history(
    config: Config,
    store: Store,
    *,
    resolver: Any = None,
    org_members: set[str] | frozenset[str] = frozenset(),
    allow_network: bool = True,
    max_users: int = 500,
    now: datetime | None = None,
    guild: Any = None,
    loop: Any = None,
    member_getter: Callable[[str, str, str], tuple[dict[str, Any] | None, bool]] | None = None,
    user_getter: Callable[[str, str], dict[str, Any] | None] | None = None,
    deadline_seconds: float | None = None,
) -> dict[str, int]:
    """One-off backfill of contributor identities from stored DB history and config map."""
    moment = now or datetime.now(UTC)
    now_iso = iso(moment)
    deadline = (
        time.monotonic() + max(0.0, float(deadline_seconds))
        if deadline_seconds is not None
        else None
    )

    # 0. Purge any invalid inferred staff / weak-evidence mappings before rescanning.
    purged_invalid = purge_invalid_inferred_mappings(store, config, org_members)

    # 1. Seed any manual config.github_discord_map entries (never overrides verified_oauth).
    manual_synced = 0
    for login, did in (config.github_discord_map or {}).items():
        if deadline is not None and time.monotonic() >= deadline:
            break
        if is_discord_id(did) and not store.is_non_user_discord_id(did) and _SAFE_LOGIN_RE.fullmatch(login or ""):
            store.upsert_contributor_identity(
                discord_user_id=did,
                github_login=login,
                mapping_source="manual",
                confidence=1.0,
                evidence=[{"signal": "manual_config_map", "score": 1.0, "source": "GITHUB_DISCORD_MAP"}],
                seen_at=now_iso,
                updated_at=now_iso,
            )
            ensure_contributor_discord_profile(
                config,
                store,
                did,
                guild=guild,
                loop=loop,
                allow_rest=allow_network,
                member_getter=member_getter,
                user_getter=user_getter,
            )
            manual_synced += 1

    # 2. Group stored pr_link_posters messages by discord_id (guarded to real authors only) and run DFS.
    known_authors = store.known_discord_author_ids()
    guild_id_str = str(config.discord_guild_id or "").strip()
    rows = store.all_pr_link_posters(config.github_repository)
    by_user: dict[str, list[MessageNode]] = {}
    for row in rows:
        did = str(row.get("discord_id") or "").strip()
        mid = str(row.get("message_id") or "").strip()
        if (
            not is_discord_id(did)
            or did == mid
            or (guild_id_str and did == guild_id_str)
            or store.is_non_user_discord_id(did)
            or did not in known_authors
        ):
            continue
        text = str(row.get("message_text") or "").strip()
        pr_num = row.get("pr_number")
        is_synthetic = bool(
            str(row.get("source") or "").strip().lower() == "review_thread"
            or row.get("from_review_thread")
        )
        if config.github_repository and isinstance(pr_num, int) and pr_num > 0 and f"/pull/{pr_num}" not in text.lower():
            text = f"{text} https://github.com/{config.github_repository}/pull/{pr_num}".strip()
            is_synthetic = True
        by_user.setdefault(did, []).append(MessageNode(
            message_id=mid,
            content=text,
            timestamp=str(row.get("ts") or ""),
            synthetic_pr_link=is_synthetic,
        ))

    ev_resolver = resolver or CachedGitHubEvidenceResolver(
        store=store,
        github_token=config.effective_github_token,
        tracked_repository=config.github_repository,
        allow_network=allow_network,
    )

    scanned = 0
    inferred_accepted = 0
    candidates_found = 0
    for did, msgs in list(by_user.items())[: max(1, int(max_users))]:
        if deadline is not None and time.monotonic() >= deadline:
            break
        existing = store.get_contributor_by_discord(did)
        if existing is not None and existing.get("mapping_source") in {"verified_oauth", "manual"}:
            continue
        user_node = DiscordUserNode(
            discord_user_id=did,
            username=str(existing.get("discord_username") or "") if existing else "",
            display_name=str(existing.get("discord_display_name") or "") if existing else "",
        )
        res = infer_and_persist_for_discord_user(
            config,
            store,
            user_node,
            msgs,
            resolver=ev_resolver,
            org_members=org_members,
            allow_network=allow_network,
            now=moment,
            guild=guild,
            loop=loop,
            member_getter=member_getter,
            user_getter=user_getter,
        )
        scanned += 1
        if res is not None:
            if res.accepted_login:
                inferred_accepted += 1
            candidates_found += len(res.candidates)

    return {
        "manual_synced": manual_synced,
        "users_scanned": scanned,
        "inferred_accepted": inferred_accepted,
        "candidates_recorded": candidates_found,
        "purged_invalid": purged_invalid,
    }


def fetch_github_contributor_metrics(
    repository: str,
    github_login: str,
    token: str | None,
    *,
    now: datetime | None = None,
    graphql_fn=None,
) -> dict[str, Any]:
    """Fetch read-only contributor metrics on ``repository`` via one GitHub GraphQL query."""
    clean = (github_login or "").strip()
    if not _SAFE_LOGIN_RE.fullmatch(clean):
        raise ValueError("Invalid GitHub login")
    moment = now or datetime.now(UTC)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    else:
        moment = moment.astimezone(UTC)

    since_30 = (moment - timedelta(days=30)).date().isoformat()
    since_90 = (moment - timedelta(days=90)).date().isoformat()
    variables = {
        "login": clean,
        "qMerged": f"repo:{repository} is:pr is:merged author:{clean}",
        "qOpen": f"repo:{repository} is:pr is:open author:{clean}",
        "qClosedUnmerged": f"repo:{repository} is:pr is:closed is:unmerged author:{clean}",
        "qIssues": f"repo:{repository} is:issue author:{clean}",
        "qReviewed": f"repo:{repository} is:pr reviewed-by:{clean}",
        "qCommented": f"repo:{repository} commenter:{clean}",
        "qRecent30": f"repo:{repository} involves:{clean} updated:>={since_30}",
        "qRecent90": f"repo:{repository} involves:{clean} updated:>={since_90}",
        "qAnyFirst": f"repo:{repository} author:{clean} sort:created-asc",
        "qAnyLast": f"repo:{repository} author:{clean} sort:updated-desc",
    }
    call_graphql = graphql_fn or github_graphql
    payload = call_graphql(token, _CONTRIBUTOR_METRICS_QUERY, variables)
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, dict):
        raise TransientAPIError("GitHub GraphQL contributor metrics query returned no data")

    def _count(key: str) -> int:
        section = data.get(key)
        if isinstance(section, dict) and isinstance(section.get("issueCount"), int):
            return max(0, int(section["issueCount"]))
        return 0

    def _node_ts(key: str, *, prefer_latest: bool) -> str:
        section = data.get(key)
        nodes = section.get("nodes") if isinstance(section, dict) else None
        if not isinstance(nodes, list) or not nodes or not isinstance(nodes[0], dict):
            return ""
        node = nodes[0]
        if prefer_latest:
            for field in ("mergedAt", "updatedAt", "createdAt"):
                val = str(node.get(field) or "").strip()
                if val:
                    return val
        else:
            for field in ("createdAt", "mergedAt"):
                val = str(node.get(field) or "").strip()
                if val:
                    return val
        return ""

    user_obj = data.get("user") if isinstance(data.get("user"), dict) else {}
    raw_id = user_obj.get("databaseId")
    github_id = int(raw_id) if isinstance(raw_id, int) and raw_id > 0 else None

    return {
        "github_id": github_id,
        "github_login": str(user_obj.get("login") or clean),
        "merged_prs": _count("merged"),
        "open_prs": _count("open"),
        "closed_unmerged_prs": _count("closedUnmerged"),
        "issues_opened": _count("issuesOpened"),
        "reviews_comments": _count("reviewed") + _count("commented"),
        "contributions_30d": _count("recent30"),
        "contributions_90d": _count("recent90"),
        "first_contribution_at": _node_ts("firstContrib", prefer_latest=False),
        "last_contribution_at": _node_ts("lastContrib", prefer_latest=True),
    }


def refresh_single_contributor_metrics(
    config: Config,
    store: Store,
    contributor: dict[str, Any],
    *,
    now: datetime | None = None,
    allow_github: bool = True,
    github_metrics_fetcher: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute and persist ``contributor_metrics`` for one contributor row."""
    moment = now or datetime.now(UTC)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    else:
        moment = moment.astimezone(UTC)
    now_iso = iso(moment)
    repo = config.github_repository
    ckey = str(contributor["contributor_key"])
    did = contributor.get("discord_user_id")
    gh_login = contributor.get("github_login")
    gh_id = contributor.get("github_id")

    # Local merged PRs from SQLite (match by both github_id and github_login so co-authored
    # and login-only rows are always counted in 30d/90d metrics).
    local_pulls: list[dict[str, Any]] = []
    if isinstance(gh_id, int) and gh_id > 0:
        local_pulls = store.pulls_for_author(repo, gh_id, github_login=gh_login)
    elif gh_login:
        local_pulls = store.pulls_for_author_login(repo, gh_login)

    local_merged = len(local_pulls)
    cached_count = store.get_author_merged_count(repo, gh_login) if gh_login else None
    if cached_count is not None:
        local_merged = max(local_merged, int(cached_count.get("total_count") or 0))

    cutoff_30 = moment - timedelta(days=30)
    cutoff_90 = moment - timedelta(days=90)
    local_30 = 0
    local_90 = 0
    pull_timestamps: list[str] = []
    for p in local_pulls:
        ts_str = str(p.get("merged_at") or "").strip()
        if ts_str:
            pull_timestamps.append(ts_str)
            try:
                dt = parse_time(ts_str)
                if dt >= cutoff_90:
                    local_90 += 1
                    if dt >= cutoff_30:
                        local_30 += 1
            except Exception:
                pass

    remote: dict[str, Any] = {}
    if allow_github and gh_login and (github_metrics_fetcher is not None or config.effective_github_token):
        rem_left, _ = github_rate_limit_status()
        if rem_left is None or rem_left >= _MIN_GRAPHQL_REMAINING:
            fetcher = github_metrics_fetcher or fetch_github_contributor_metrics
            try:
                remote = fetcher(repo, gh_login, config.effective_github_token, now=moment)
            except (TransientAPIError, RuntimeError, ValueError) as err:
                log.debug("GitHub metrics fetch skipped for %s: %s", gh_login, err)
                remote = {}

    # Backfill stable numeric github_id if remote resolved it and we didn't have it yet.
    resolved_gh_id = remote.get("github_id") if isinstance(remote.get("github_id"), int) else None
    if resolved_gh_id and resolved_gh_id > 0 and gh_id is None and gh_login:
        updated = store.upsert_contributor_identity(
            discord_user_id=did,
            discord_username=str(contributor.get("discord_username") or ""),
            discord_display_name=str(contributor.get("discord_display_name") or ""),
            github_login=gh_login,
            github_id=resolved_gh_id,
            mapping_source=str(contributor.get("mapping_source") or "inferred"),
            confidence=float(contributor.get("confidence") or 0.0),
            evidence=list(contributor.get("evidence") or []),
            seen_at=str(contributor.get("last_seen") or now_iso),
            updated_at=now_iso,
        )
        ckey = str(updated["contributor_key"])
        gh_id = resolved_gh_id

    existing_metrics = store.get_contributor_metrics(ckey, repo) or {}
    pr_table_stats = store.contributor_pr_metrics(repo, ckey, now=moment)
    ev_table_stats = store.contributor_github_event_stats(repo, ckey, now=moment)
    merged_prs = max(
        local_merged,
        int(pr_table_stats["merged_prs"]),
        int(remote.get("merged_prs") or 0),
        int(existing_metrics.get("merged_prs") or 0) if not remote else 0,
    )
    open_prs = max(
        int(pr_table_stats["open_prs"]),
        int(remote.get("open_prs") if remote else existing_metrics.get("open_prs") or 0),
    )
    closed_unmerged_prs = max(
        int(pr_table_stats["closed_unmerged_prs"]),
        int(remote.get("closed_unmerged_prs") if remote else existing_metrics.get("closed_unmerged_prs") or 0),
    )
    issues_opened = max(
        int(ev_table_stats["issues_opened"]),
        int(remote.get("issues_opened") if remote else existing_metrics.get("issues_opened") or 0),
    )
    reviews_comments = max(
        int(ev_table_stats["reviews_comments"]),
        int(remote.get("reviews_comments") if remote else existing_metrics.get("reviews_comments") or 0),
    )
    contributions_30d = max(
        local_30,
        int(pr_table_stats["contributions_30d"]) + int(ev_table_stats["events_30d"]),
        int(remote.get("contributions_30d") or 0),
    )
    contributions_90d = max(
        local_90,
        int(pr_table_stats["contributions_90d"]) + int(ev_table_stats["events_90d"]),
        contributions_30d,
        int(remote.get("contributions_90d") or 0),
    )

    first_candidates = [
        t
        for t in (
            *pull_timestamps,
            pr_table_stats["first_contribution_at"],
            ev_table_stats["first_event_at"],
            str(remote.get("first_contribution_at") or ""),
            str(existing_metrics.get("first_contribution_at") or ""),
        )
        if t
    ]
    last_candidates = [
        t
        for t in (
            *pull_timestamps,
            pr_table_stats["last_contribution_at"],
            ev_table_stats["last_event_at"],
            str(remote.get("last_contribution_at") or ""),
            str(existing_metrics.get("last_contribution_at") or ""),
        )
        if t
    ]
    first_contrib = min(first_candidates) if first_candidates else ""
    last_contrib = max(last_candidates) if last_candidates else ""

    total_gh_any = merged_prs + open_prs + closed_unmerged_prs + issues_opened + reviews_comments
    if last_contrib and total_gh_any > 0:
        try:
            last_dt = parse_time(last_contrib)
            if last_dt >= cutoff_30:
                contributions_30d = max(contributions_30d, 1)
            if last_dt >= cutoff_90:
                contributions_90d = max(contributions_90d, 1)
        except Exception:
            pass
    contributions_90d = max(contributions_90d, contributions_30d)

    # Discord 30d/90d messages & active days (daily log + insights_active_members).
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
    coauthored = max(
        int(pr_table_stats["coauthored_prs"]),
        store.coauthored_pr_count(
            repo,
            github_user_id=gh_id,
            github_login=gh_login,
        ),
    )
    earned_roles = store.earned_roles_for_contributor(
        repo,
        discord_user_id=did,
        github_login=gh_login,
    )
    denom = merged_prs + closed_unmerged_prs
    merge_rate = round(merged_prs / float(denom), 3) if denom > 0 else 0.0

    tier = derive_activity_tier(
        merged_prs=merged_prs,
        open_prs=open_prs,
        closed_unmerged_prs=closed_unmerged_prs,
        issues_opened=issues_opened,
        reviews_comments=reviews_comments,
        contributions_30d=contributions_30d,
        contributions_90d=contributions_90d,
        discord_active_days_30d=dc_stats["discord_active_days_30d"],
        first_contribution_at=first_contrib,
        first_seen=str(contributor.get("first_seen") or ""),
        last_seen=str(contributor.get("last_seen") or ""),
        now=moment,
    )

    return store.upsert_contributor_metrics(
        ckey,
        repo,
        {
            "merged_prs": merged_prs,
            "open_prs": open_prs,
            "closed_unmerged_prs": closed_unmerged_prs,
            "issues_opened": issues_opened,
            "reviews_comments": reviews_comments,
            "first_contribution_at": first_contrib,
            "last_contribution_at": last_contrib,
            "contributions_30d": contributions_30d,
            "contributions_90d": contributions_90d,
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


def refresh_contributor_metrics(
    config: Config,
    store: Store | None,
    *,
    max_contributors: int = 200,
    allow_github: bool = True,
    github_metrics_fetcher: Callable[..., dict[str, Any]] | None = None,
    now: datetime | None = None,
    deadline_seconds: float = 120.0,
    guild: Any = None,
    loop: Any = None,
    resolve_names: bool = True,
    max_name_lookups: int = 50,
    pace_seconds: float = 0.15,
    member_getter: Callable[[str, str, str], tuple[dict[str, Any] | None, bool]] | None = None,
    user_getter: Callable[[str, str], dict[str, Any] | None] | None = None,
) -> dict[str, int]:
    """Refresh stored metrics and fill missing Discord names (bounded per tick and rate-limit aware)."""
    if store is None:
        return {"refreshed": 0, "skipped": 0, "names_resolved": 0, "names_left_server": 0, "names_failed": 0}
    if not _METRICS_REFRESH_LOCK.acquire(blocking=False):
        return {"refreshed": 0, "skipped": 0, "names_resolved": 0, "names_left_server": 0, "names_failed": 0}
    t_start = time.monotonic()
    deadline = t_start + max(1.0, float(deadline_seconds))
    refreshed = 0
    skipped = 0
    name_stats = {"resolved": 0, "left_server": 0, "failed": 0, "rate_limited": 0}
    try:
        if resolve_names and time.monotonic() < deadline:
            name_budget = min(45.0, max(1.0, (deadline - time.monotonic()) * 0.4))
            try:
                name_stats = resolve_missing_discord_names(
                    config,
                    store,
                    guild=guild,
                    loop=loop,
                    max_users=max_name_lookups,
                    pace_seconds=pace_seconds,
                    deadline_seconds=name_budget,
                    allow_rest=bool(
                        member_getter is not None
                        or user_getter is not None
                        or (config is not None and config.discord_token)
                    ),
                    member_getter=member_getter,
                    user_getter=user_getter,
                )
            except Exception:
                log.warning("Discord name backfill pass failed", exc_info=True)

        rows = store.list_contributors_for_refresh(repository=config.github_repository, limit=max_contributors)
        for row in rows:
            if time.monotonic() >= deadline:
                skipped += 1
                continue
            try:
                refresh_single_contributor_metrics(
                    config,
                    store,
                    row,
                    now=now,
                    allow_github=allow_github,
                    github_metrics_fetcher=github_metrics_fetcher,
                )
                refreshed += 1
            except Exception:
                skipped += 1
                log.warning(
                    "Contributor metrics refresh failed for %s",
                    row.get("contributor_key"),
                    exc_info=True,
                )
        return {
            "refreshed": refreshed,
            "skipped": skipped,
            "names_resolved": name_stats["resolved"],
            "names_left_server": name_stats["left_server"],
            "names_failed": name_stats["failed"],
        }
    finally:
        _METRICS_REFRESH_LOCK.release()


def _default_metrics(repository: str) -> dict[str, Any]:
    return {
        "repository": repository.lower(),
        "merged_prs": 0,
        "open_prs": 0,
        "closed_unmerged_prs": 0,
        "issues_opened": 0,
        "reviews_comments": 0,
        "first_contribution_at": "",
        "last_contribution_at": "",
        "contributions_30d": 0,
        "contributions_90d": 0,
        "discord_messages_30d": 0,
        "discord_messages_90d": 0,
        "discord_active_days_30d": 0,
        "discord_active_days_90d": 0,
        "aria_reviewed_prs": 0,
        "coauthored_prs": 0,
        "merge_rate": 0.0,
        "earned_roles": [],
        "activity_tier": "new",
        "refreshed_at": "",
    }


def _sanitize_evidence_list(raw_list: object) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not isinstance(raw_list, list):
        return out
    for item in raw_list[:20]:
        if not isinstance(item, dict) or is_non_identity_evidence(item):
            continue
        sig = _safe_text(item.get("signal") or "evidence", limit=60)
        raw_score = item.get("score")
        if isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool):
            score = round(float(raw_score), 4)
        elif sig in {"verified_oauth", "manual_config_map", "manual_override"}:
            score = 1.0
        else:
            score = 0.0
        # Drop zero-weight evidence rows from the drawer.
        if abs(score) < 1e-6:
            continue
        path_vals = item.get("path")
        clean_path = [
            _safe_text(p, limit=80)
            for p in (path_vals if isinstance(path_vals, list) else [])
            if _safe_text(p, limit=80)
        ]
        mods_vals = item.get("modifiers")
        clean_mods = [
            _safe_text(m, limit=40)
            for m in (mods_vals if isinstance(mods_vals, list) else [])
            if _safe_text(m, limit=40)
        ]
        raw_url = _safe_text(item.get("url") or "", limit=180)
        raw_msg_url = _safe_text(item.get("message_url") or "", limit=180)
        if not raw_msg_url and raw_url.startswith("https://discord.com/channels/"):
            raw_msg_url = raw_url
        desc = _safe_text(
            item.get("description") or describe_evidence_signal(sig, url=raw_url),
            limit=160,
        )
        out.append({
            "signal": sig,
            "description": desc,
            "score": score,
            "depth": int(item.get("depth") or 0),
            "path": clean_path,
            "url": raw_url,
            "message_url": raw_msg_url,
            "snippet": _safe_text(item.get("snippet") or item.get("detail") or "", limit=160),
            "modifiers": clean_mods,
        })
    return out


def build_contributors_snapshot(
    store: Store,
    *,
    repository: str = "BerriAI/litellm",
    view: str = "all",
    tier: str = "",
    source: str = "",
    link: str = "",
    role: str = "",
    query: str = "",
    sort_by: str = "merged_prs",
    order: str = "desc",
    limit: str | int | None = None,
    offset: str | int | None = None,
    page: str | int | None = None,
    page_size: str | int | None = None,
) -> dict[str, Any]:
    """Assemble the sanitized Contributors payload for the internal API and dashboard tab."""
    repo = (repository or "BerriAI/litellm").strip()
    view_clean = (view or "all").strip().lower()
    if view_clean not in {"all", "mapped", "candidates"}:
        raise ValueError("view must be one of: all, mapped, candidates")
    tier_clean = (tier or "").strip().lower()
    if tier_clean and tier_clean not in VALID_ACTIVITY_TIERS:
        raise ValueError("tier must be one of: core, active, new, dormant")
    source_clean = (source or "").strip().lower()
    if source_clean and source_clean not in VALID_MAPPING_SOURCES and source_clean != "discord_mapped":
        raise ValueError("source must be one of: verified_oauth, manual, inferred, github_only, unmapped, discord_mapped")
    link_clean = (link or "").strip().lower()
    if link_clean and link_clean not in {"all", "discord_mapped", "github_only"}:
        raise ValueError("link must be one of: all, discord_mapped, github_only")
    if link_clean == "all":
        link_clean = ""
    role_filters = parse_role_filter(role)
    sort_clean = (sort_by or "merged_prs").strip().lower()
    if sort_clean not in VALID_SORT_FIELDS:
        raise ValueError(f"sort must be one of: {', '.join(sorted(VALID_SORT_FIELDS))}")
    order_clean = (order or "desc").strip().lower()
    if order_clean not in {"asc", "desc"}:
        raise ValueError("order must be asc or desc")
    needle = (query or "").strip().lower()
    eff_page, eff_page_size, eff_offset = resolve_contributors_pagination(
        page=page,
        page_size=page_size,
        limit=limit,
        offset=offset,
    )

    raw_rows = store.list_contributors(repository=repo, limit=5000)
    raw_candidates = store.list_contributor_candidates(status="pending", limit=500)
    role_grants_by_discord, role_snapshots_by_login = store.list_earned_roles_maps(repo)

    by_tier = {"core": 0, "active": 0, "new": 0, "dormant": 0}
    by_source = {
        "verified_oauth": 0,
        "manual": 0,
        "inferred": 0,
        "github_only": 0,
        "unmapped": 0,
    }
    by_role = {rk: 0 for rk in ROLE_KEYS}
    mapped_count = 0
    discord_mapped_count = 0
    github_only_count = 0
    active_30d_count = 0

    normalized_rows: list[dict[str, Any]] = []
    for row in raw_rows:
        m = row.get("metrics") or _default_metrics(repo)
        src = str(row.get("mapping_source") or "unmapped")
        gh_login = row.get("github_login")
        clean_ev = _sanitize_evidence_list(row.get("evidence"))
        conf_val = round(float(row.get("confidence") or 0.0), 4)
        # Never expose an unexplained 'inferred' mapping with zero positive evidence.
        if src == "inferred" and positive_evidence_weight(clean_ev) <= 0.0:
            if gh_login and int(m.get("merged_prs") or 0) > 0:
                src = "github_only"
                conf_val = 1.0
            else:
                src = "unmapped"
                gh_login = None
                conf_val = 0.0
        if src in by_source:
            by_source[src] += 1
        if gh_login:
            mapped_count += 1
        if src in {"verified_oauth", "manual", "inferred"} and row.get("discord_user_id"):
            discord_mapped_count += 1
        elif src == "github_only":
            github_only_count += 1
        t_val = str(m.get("activity_tier") or "new")
        if t_val in by_tier:
            by_tier[t_val] += 1
        if (
            int(m.get("contributions_30d") or 0) > 0
            or int(m.get("discord_messages_30d") or 0) > 0
            or int(m.get("discord_active_days_30d") or 0) > 0
        ):
            active_30d_count += 1

        discord_username = _safe_text(row.get("discord_username") or "", limit=80)
        discord_display_name = _safe_text(row.get("discord_display_name") or "", limit=80)
        safe_login = _safe_text(gh_login or "", limit=80) if gh_login else None
        effective_did = None if src == "github_only" else row.get("discord_user_id")
        earned_roles = _merge_earned_roles(
            m.get("earned_roles"),
            role_grants_by_discord.get(str(effective_did), ()) if effective_did else (),
            role_snapshots_by_login.get(safe_login.lower(), ()) if safe_login else (),
        )
        for rk in earned_roles:
            if rk in by_role:
                by_role[rk] += 1
        item = {
            "contributor_key": str(row["contributor_key"]),
            "discord_user_id": effective_did,
            "discord_username": "" if src == "github_only" else discord_username,
            "discord_display_name": "" if src == "github_only" else discord_display_name,
            "discord_left_server": False if src == "github_only" else bool(row.get("discord_left_server")),
            "github_login": safe_login,
            "github_id": row.get("github_id") if safe_login else None,
            "github_url": f"https://github.com/{safe_login}" if safe_login else "",
            "mapping_source": src,
            "confidence": conf_val,
            "evidence": clean_ev,
            "is_maintainer_or_staff": bool(row.get("is_maintainer_or_staff")),
            "first_seen": str(row.get("first_seen") or ""),
            "last_seen": str(row.get("last_seen") or ""),
            "updated_at": str(row.get("updated_at") or ""),
            "metrics": {
                "merged_prs": int(m.get("merged_prs") or 0),
                "open_prs": int(m.get("open_prs") or 0),
                "closed_unmerged_prs": int(m.get("closed_unmerged_prs") or 0),
                "issues_opened": int(m.get("issues_opened") or 0),
                "reviews_comments": int(m.get("reviews_comments") or 0),
                "first_contribution_at": str(m.get("first_contribution_at") or ""),
                "last_contribution_at": str(m.get("last_contribution_at") or ""),
                "contributions_30d": int(m.get("contributions_30d") or 0),
                "contributions_90d": int(m.get("contributions_90d") or 0),
                "discord_messages_30d": int(m.get("discord_messages_30d") or 0),
                "discord_messages_90d": int(m.get("discord_messages_90d") or 0),
                "discord_active_days_30d": int(m.get("discord_active_days_30d") or 0),
                "discord_active_days_90d": int(m.get("discord_active_days_90d") or 0),
                "aria_reviewed_prs": int(m.get("aria_reviewed_prs") or 0),
                "coauthored_prs": int(m.get("coauthored_prs") or 0),
                "merge_rate": round(float(m.get("merge_rate") or 0.0), 3),
                "earned_roles": earned_roles,
                "activity_tier": t_val,
                "refreshed_at": str(m.get("refreshed_at") or ""),
            },
        }
        normalized_rows.append(item)

    filtered: list[dict[str, Any]] = []
    for item in normalized_rows:
        if view_clean == "mapped" and not item["github_login"]:
            continue
        if tier_clean and item["metrics"]["activity_tier"] != tier_clean:
            continue
        is_discord_mapped = bool(item["discord_user_id"]) and item["mapping_source"] in {
            "verified_oauth",
            "manual",
            "inferred",
        }
        if link_clean == "discord_mapped" and not is_discord_mapped:
            continue
        if link_clean == "github_only" and item["mapping_source"] != "github_only":
            continue
        if source_clean == "discord_mapped":
            if not is_discord_mapped:
                continue
        elif source_clean and item["mapping_source"] != source_clean:
            continue
        if role_filters:
            item_roles = {r.lower() for r in item["metrics"]["earned_roles"]}
            if not any(rf in item_roles for rf in role_filters):
                continue
        if needle:
            haystack = " ".join([
                str(item.get("discord_user_id") or ""),
                item["discord_username"],
                item["discord_display_name"],
                str(item.get("github_login") or ""),
                item["mapping_source"],
                item["metrics"]["activity_tier"],
            ]).lower()
            if needle not in haystack:
                continue
        filtered.append(item)

    def _sort_key(item: dict[str, Any]) -> Any:
        m = item["metrics"]
        if sort_clean == "merged_prs":
            return (m["merged_prs"], m["contributions_30d"], item["confidence"])
        if sort_clean == "contributions_30d":
            return (m["contributions_30d"], m["discord_messages_30d"], m["merged_prs"])
        if sort_clean == "discord_messages_30d":
            return (m["discord_messages_30d"], m["discord_active_days_30d"], m["merged_prs"])
        if sort_clean == "last_contribution":
            return (m["last_contribution_at"], item["last_seen"])
        if sort_clean == "confidence":
            return (item["confidence"], m["merged_prs"])
        if sort_clean == "tier":
            return (_TIER_RANK.get(m["activity_tier"], 0), m["merged_prs"])
        if sort_clean == "discord_name":
            return (item["discord_display_name"] or item["discord_username"] or str(item.get("discord_user_id") or "")).lower()
        if sort_clean == "github_login":
            return (item["github_login"] or "").lower()
        return m["merged_prs"]

    # Deterministic tie-breaker so pagination across pages never shifts rows.
    filtered.sort(key=lambda item: item["contributor_key"])
    filtered.sort(key=_sort_key, reverse=(order_clean == "desc"))

    total_matching = len(filtered)
    page_rows = filtered[eff_offset : eff_offset + eff_page_size]
    total_pages = (total_matching + eff_page_size - 1) // eff_page_size if total_matching > 0 else 0
    has_more = (eff_offset + len(page_rows)) < total_matching

    valid_candidates_total = 0
    candidates_out: list[dict[str, Any]] = []
    for cand in raw_candidates:
        c_uid = str(cand.get("discord_user_id") or "").strip()
        if not is_discord_id(c_uid) or store.is_non_user_discord_id(c_uid):
            continue
        c_score = round(float(cand.get("score") or 0.0), 4)
        clean_ev = _sanitize_evidence_list(cand.get("evidence"))
        if c_score <= 0.0 or positive_evidence_weight(clean_ev) <= 0.0:
            continue
        valid_candidates_total += 1
        c_login = _safe_text(cand.get("github_login") or "", limit=80)
        c_uname = _safe_text(cand.get("discord_username") or "", limit=80)
        c_dname = _safe_text(cand.get("discord_display_name") or "", limit=80)
        if needle:
            c_hay = f"{c_uid} {c_uname} {c_dname} {c_login}".lower()
            if needle not in c_hay:
                continue
        candidates_out.append({
            "discord_user_id": c_uid,
            "discord_username": c_uname,
            "discord_display_name": c_dname,
            "discord_left_server": bool(cand.get("discord_left_server")),
            "github_login": c_login,
            "github_id": cand.get("github_id"),
            "github_url": f"https://github.com/{c_login}" if c_login else "",
            "score": c_score,
            "status": str(cand.get("status") or "pending"),
            "evidence": clean_ev,
            "updated_at": str(cand.get("updated_at") or ""),
        })

    return {
        "available": True,
        "repository": repo,
        "detail": "",
        "summary": {
            "total": len(normalized_rows),
            "mapped": mapped_count,
            "discord_mapped": discord_mapped_count,
            "github_only": github_only_count,
            "active_30d": active_30d_count,
            "low_confidence_candidates": valid_candidates_total,
            "by_tier": by_tier,
            "by_source": by_source,
            "by_role": by_role,
        },
        "total": total_matching,
        "page": eff_page,
        "page_size": eff_page_size,
        "total_pages": total_pages,
        "has_more": has_more,
        "contributors": page_rows,
        "candidates": candidates_out[:500],
    }


def build_contributor_prs_payload(
    store: Store,
    *,
    repository: str = "BerriAI/litellm",
    contributor_key: str,
    limit: int = 10,
    offset: int = 0,
) -> dict[str, Any]:
    """Assemble a sanitized, paginated PR list payload for one contributor."""
    repo = (repository or "BerriAI/litellm").strip()
    key = (contributor_key or "").strip()
    if not key:
        raise ValueError("key query parameter is required")
    bounded = max(1, min(int(limit), 100))
    off = max(0, int(offset))
    raw_prs, total = store.list_contributor_prs(repo, key, limit=bounded, offset=off)
    prs_out: list[dict[str, Any]] = []
    for pr in raw_prs:
        num = int(pr["pr_number"])
        raw_url = str(pr.get("url") or "").strip()
        safe_url = raw_url if raw_url.startswith("https://github.com/") else f"https://github.com/{repo}/pull/{num}"
        prs_out.append({
            "pr_number": num,
            "role": "coauthor" if str(pr.get("role") or "") == "coauthor" else "author",
            "title": _safe_text(pr.get("title") or "", limit=180),
            "state": str(pr.get("state") or "open").lower(),
            "created_at": str(pr.get("created_at") or ""),
            "merged_at": str(pr.get("merged_at") or ""),
            "url": safe_url,
        })
    return {
        "repository": repo,
        "contributor_key": key,
        "total": total,
        "offset": off,
        "limit": bounded,
        "has_more": (off + len(prs_out)) < total,
        "prs": prs_out,
    }


def format_contributor_lookup(
    store: Store,
    repository: str,
    query: str,
) -> str:
    """Format an ephemeral maintainer-only ``/contributor lookup`` summary."""
    cleaned = _safe_text(query, limit=80)
    if not cleaned:
        return "Provide a Discord user ID, @mention, Discord username, or GitHub login."
    row = store.lookup_contributor(query)
    if row is None:
        # Check if there are pending candidates for that Discord ID.
        did_match = re.fullmatch(r"(?:<@!?)?([1-9][0-9]{0,19})>?", (query or "").strip())
        if did_match:
            cands = store.list_contributor_candidates(discord_user_id=did_match.group(1), limit=5)
            if cands:
                lines = [f"**No accepted mapping for Discord `{did_match.group(1)}`** — pending candidates:"]
                for c in cands:
                    lines.append(
                        f"- `{_safe_text(c['github_login'], limit=40)}` (score={c['score']:.2f}, status={c['status']})"
                    )
                return "\n".join(lines)
        return f"No contributor record found for `{cleaned}`."

    metrics = store.get_contributor_metrics(row["contributor_key"], repository) or _default_metrics(repository)
    dc_label = _safe_text(
        row["discord_display_name"] or row["discord_username"] or (row["discord_user_id"] or "GitHub-only"),
        limit=60,
    )
    gh_label = (
        f"`{_safe_text(row['github_login'], limit=40)}`"
        + (f" (id `{row['github_id']}`)" if row.get("github_id") else "")
        + (" [staff/maintainer]" if row.get("is_maintainer_or_staff") else "")
        if row.get("github_login")
        else "_unmapped_"
    )
    lines = [
        f"**Contributor:** {dc_label}" + (f" (`{row['discord_user_id']}`)" if row.get("discord_user_id") else ""),
        f"- **GitHub:** {gh_label}",
        f"- **Mapping:** `{row['mapping_source']}` (confidence **{row['confidence']:.2f}**)",
        f"- **Tier:** `{metrics['activity_tier']}` | **Merged PRs:** {metrics['merged_prs']} | **Open:** {metrics['open_prs']} | **Closed unmerged:** {metrics['closed_unmerged_prs']} | **Merge rate:** {metrics['merge_rate'] * 100:.0f}%",
        f"- **Issues / Reviews+Comments:** {metrics['issues_opened']} issues, {metrics['reviews_comments']} reviews/comments",
        f"- **GitHub activity:** {metrics['contributions_30d']} (30d) / {metrics['contributions_90d']} (90d) | **Aria reviewed:** {metrics['aria_reviewed_prs']} PRs",
        f"- **Discord activity:** {metrics['discord_messages_30d']} msgs ({metrics['discord_active_days_30d']}d) in 30d / {metrics['discord_messages_90d']} msgs ({metrics['discord_active_days_90d']}d) in 90d",
    ]
    if metrics["first_contribution_at"] or metrics["last_contribution_at"]:
        lines.append(
            f"- **First / Last contribution:** {metrics['first_contribution_at'][:10] or '-'} / {metrics['last_contribution_at'][:10] or '-'}"
        )

    prs, pr_total = store.list_contributor_prs(repository, row["contributor_key"], limit=8, offset=0)
    if prs:
        lines.append(f"**Pull Requests ({pr_total}):**")
        for pr in prs[:8]:
            num = int(pr["pr_number"])
            raw_url = str(pr.get("url") or "").strip()
            safe_url = raw_url if raw_url.startswith("https://github.com/") else f"https://github.com/{repository}/pull/{num}"
            title = _safe_text(pr.get("title") or "(no title)", limit=65)
            state = str(pr.get("state") or "open").lower()
            role_tag = "coauthored" if str(pr.get("role") or "") == "coauthor" else "authored"
            date_part = (str(pr.get("merged_at") or pr.get("created_at") or ""))[:10]
            meta = f"{state} {date_part}".strip() if date_part else state
            lines.append(f"- [#{num}](<{safe_url}>) {title} ({meta}, {role_tag})")
        if pr_total > len(prs):
            lines.append(f"- _...and {pr_total - len(prs)} more_")

    evidence = _sanitize_evidence_list(row.get("evidence"))
    if evidence:
        lines.append("**Evidence:**")
        for ev in evidence[:5]:
            detail = f" — {ev['snippet'][:80]}" if ev["snippet"] else (f" ({ev['url']})" if ev["url"] else "")
            lines.append(f"- `{ev['signal']}` ({ev['score']:+.2f}){detail}")

    if row.get("discord_user_id"):
        pending = [
            c for c in store.list_contributor_candidates(
                discord_user_id=row["discord_user_id"],
                status="pending",
                limit=5,
            )
            if float(c.get("score") or 0.0) > 0.0
            and positive_evidence_weight(_sanitize_evidence_list(c.get("evidence"))) > 0.0
        ]
        if pending:
            lines.append("**Other pending candidates:**")
            for c in pending[:3]:
                lines.append(f"- `{_safe_text(c['github_login'], limit=40)}` (score={c['score']:.2f})")

    return "\n".join(lines)[:1950]


def format_low_confidence_candidates(
    store: Store,
    *,
    max_score: float = DEFAULT_ACCEPT_THRESHOLD,
    limit: int = 15,
) -> str:
    """Format an ephemeral maintainer-only list of low-confidence candidates."""
    raw_cands = store.list_contributor_candidates(status="pending", max_score=max_score, limit=limit)
    cands: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    for c in raw_cands:
        ev = _sanitize_evidence_list(c.get("evidence"))
        if float(c.get("score") or 0.0) > 0.0 and positive_evidence_weight(ev) > 0.0:
            cands.append((c, ev))
    if not cands:
        return f"No pending low-confidence candidates (score <= {max_score:.2f})."
    lines = [f"**Pending low-confidence candidates (score <= {max_score:.2f}):**"]
    for c, ev in cands:
        who = _safe_text(c["discord_display_name"] or c["discord_username"] or c["discord_user_id"], limit=40)
        login = _safe_text(c["github_login"], limit=40)
        top_desc = ev[0]["description"] if ev else "Inferred identity signal"
        lines.append(f"- `{c['discord_user_id']}` ({who}) -> `{login}` | score **{c['score']:.2f}** ({top_desc})")
    return "\n".join(lines)[:1950]
