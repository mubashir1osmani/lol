"""Record merged pull requests and grant the Discord roles they earn."""

import logging
import re
from datetime import datetime

from .api import (
    TransientAPIError,
    add_member_role,
    fetch_guild_member,
    fetch_pull_files,
    post_issue_comment,
    post_message,
    remove_member_role,
)
from .config import Config
from .present import announcement_text, invite_comment
from .roles import ROLE_KEYS, DEFAULT_ROLE_NAMES, MergedPull, earned_role_keys
from .schedule import UTC, iso, parse_time
from .store import Store

_LOGIN = re.compile(r"[A-Za-z0-9-]+(?:\[bot\])?")
_ROLE_ORDER = {key: index for index, key in enumerate(ROLE_KEYS)}


def _is_bot(user: dict) -> bool:
    login = user.get("login") if isinstance(user, dict) else ""
    return bool(user.get("type") == "Bot" or (isinstance(login, str) and login.endswith("[bot]")))


def _label_names(pull: dict) -> list[str]:
    names = []
    for label in pull.get("labels") or []:
        if isinstance(label, dict) and isinstance(label.get("name"), str):
            names.append(label["name"])
        elif isinstance(label, str):
            names.append(label)
    return names


def _models(rows: list[dict]) -> list[MergedPull]:
    models = []
    for row in rows:
        models.append(MergedPull(
            number=int(row["number"]),
            merged_at=parse_time(row["merged_at"]),
            labels=tuple(row["labels"]),
            files=tuple(row["files"]),
        ))
    return models


def assign_role(
    config: Config,
    discord_id: str,
    role_key: str,
    *,
    github_login: str | None = None,
    match_method: str | None = None,
    match_confidence: float | None = None,
    match_evidence: str | None = None,
) -> bool:
    """Give one role. Missing permissions and role hierarchy are logged, not raised."""
    role_id = config.role_ids.get(role_key, "")
    role_name = config.role_names.get(role_key) or DEFAULT_ROLE_NAMES.get(role_key, role_key)
    if not role_id:
        logging.error("No Discord role id configured for %s", role_key)
        return False
    try:
        add_member_role(config.discord_guild_id or "", discord_id, role_id, config.discord_token)
    except RuntimeError as error:
        message = str(error)
        if "HTTP 403" in message or "HTTP 404" in message:
            logging.error(
                "Could not assign Discord role %s (%s) to user %s: %s. "
                "The bot needs Manage Roles, and its role must be above %s in the server role list. "
                "A 404 means the member or the role is not in this server.",
                role_name, role_id, discord_id, message, role_name,
            )
            return False
        raise
    conf_str = f"{match_confidence:.2f}" if isinstance(match_confidence, (int, float)) else "unknown"
    ev_str = (match_evidence or "").strip() or "none"
    logging.info(
        "Granted Discord role %s (%s) to discord_id=%s github_login=%s method=%s confidence=%s evidence=%s",
        role_name,
        role_id,
        discord_id,
        github_login or "unknown",
        match_method or "unknown",
        conf_str,
        ev_str,
    )
    return True


def revoke_role(config: Config, discord_id: str, role_key: str) -> bool:
    """Remove one contributor role from a Discord member. Returns True if removed or already absent."""
    role_id = config.role_ids.get(role_key, "")
    role_name = config.role_names.get(role_key) or DEFAULT_ROLE_NAMES.get(role_key, role_key)
    if not role_id:
        return False
    try:
        remove_member_role(config.discord_guild_id or "", discord_id, role_id, config.discord_token)
    except TransientAPIError:
        raise
    except RuntimeError as error:
        message = str(error)
        if "HTTP 404" in message:
            logging.info("Discord role %s (%s) already absent on discord_id=%s (HTTP 404)", role_name, role_id, discord_id)
            return True
        if "HTTP 403" in message:
            logging.error(
                "Could not remove Discord role %s (%s) from discord_id=%s: %s. "
                "The bot needs Manage Roles above %s.",
                role_name, role_id, discord_id, message, role_name,
            )
            return False
        raise
    logging.info("Revoked Discord role %s (%s) from discord_id=%s", role_name, role_id, discord_id)
    return True


def revoke_contributor_roles(
    config: Config,
    store: Store,
    discord_id: str,
) -> tuple[list[str], list[str]]:
    """Remove all bot-configured contributor roles in Discord and delete role_grants rows."""
    removed_roles: list[str] = []
    for key in ROLE_KEYS:
        if not config.role_ids.get(key):
            continue
        if revoke_role(config, discord_id, key):
            removed_roles.append(key)
    deleted_grants = store.delete_grants_for_discord(discord_id)
    return removed_roles, deleted_grants


def _resolve_grant_log_meta(
    config: Config,
    store: Store,
    discord_id: str,
    rows: list[dict],
    *,
    github_login: str | None = None,
    match_method: str | None = None,
    match_confidence: float | None = None,
    match_evidence: str | None = None,
) -> tuple[str, str, float | None, str]:
    login = (github_login or "").strip()
    method = (match_method or "").strip()
    confidence = match_confidence
    evidence = (match_evidence or "").strip()
    if not login and rows:
        login = str(rows[-1].get("github_login") or "").strip()
    if not method or confidence is None or not login or not evidence:
        if hasattr(store, "link_for_discord"):
            link = store.link_for_discord(discord_id)
            if link:
                login = login or str(link.get("github_login") or "")
                method = method or "link_store"
                if confidence is None:
                    confidence = 1.0
                evidence = evidence or f"oauth_link:{login}"
    if not method or confidence is None or not login or not evidence:
        if hasattr(store, "confirmed_match_for_discord"):
            match = store.confirmed_match_for_discord(discord_id)
            if match:
                login = login or str(match.get("github_login") or "")
                method = method or str(match.get("method") or "")
                if confidence is None and match.get("confidence") is not None:
                    confidence = float(match["confidence"])
                evidence = evidence or str(match.get("evidence") or "").strip()
    if not method or not evidence:
        manual = getattr(config, "github_discord_map", None) or {}
        for map_login, map_uid in manual.items():
            if str(map_uid) == str(discord_id):
                login = login or str(map_login)
                method = method or "config_map"
                if confidence is None:
                    confidence = 1.0
                evidence = evidence or f"config_map:{map_login}"
                break
    return login or "unknown", method or "unknown", confidence, evidence or "none"


def apply_roles(
    config: Config,
    store: Store,
    discord_id: str,
    github_user_id: int,
    *,
    pr_number: int | None = None,
    shoutout: bool = False,
    announce: bool = True,
    mark_announced: bool = True,
    lifetime_merged_count: int | None = None,
    github_login: str | None = None,
    match_method: str | None = None,
    match_confidence: float | None = None,
    match_evidence: str | None = None,
    present_member_ids: frozenset[str] | set[str] | None = None,
    member_role_ids: frozenset[str] | set[str] | tuple[str, ...] | None = None,
    member_fetcher=None,
    already_held_out: list[str] | None = None,
) -> list[str]:
    """Grant any newly earned roles and optionally post one announcement when something is new.

    Checks the member's live Discord roles before granting: if the member already
    holds a role on Discord (for example after a DB wipe on deploy), records it as
    ``already_held`` with ``announced_at`` set (no Discord API call, no ``grant_role``
    span, not counted in returned ``newly_granted``, and no announcement eligibility).

    Returns the list of role keys newly granted during this call.
    """
    from .tracing import log_decision, record_span_event, tool_span

    if not config.contributor_roles_enabled:
        return []
    if present_member_ids is not None and discord_id not in present_member_ids:
        log_decision(
            "role_grant_skipped",
            "Skipping role grant for discord_id=%s github_login=%s: member is not currently in the guild",
            discord_id,
            github_login or "unknown",
            attributes={
                "grant.discord_id": str(discord_id),
                "grant.github_login": str(github_login or "unknown"),
                "grant.skip_reason": "member_not_in_guild",
            },
            level=logging.WARNING,
        )
        return []
    rows = store.pulls_for_author(config.github_repository, github_user_id)
    effective_count = lifetime_merged_count
    if effective_count is None and rows:
        cached = store.get_author_merged_count(config.github_repository, rows[-1]["github_login"])
        if cached is not None:
            effective_count = int(cached["total_count"])
    earned = earned_role_keys(_models(rows), lifetime_merged_count=effective_count)
    already = store.grant_keys(discord_id)
    now = iso(datetime.now(UTC))
    log_login, log_method, log_confidence, log_evidence = _resolve_grant_log_meta(
        config,
        store,
        discord_id,
        rows,
        github_login=github_login,
        match_method=match_method,
        match_confidence=match_confidence,
        match_evidence=match_evidence,
    )
    evidence_list = [part.strip() for part in (log_evidence or "").split(";") if part.strip()]

    missing_in_db = [key for key in earned if key not in already]
    live_role_ids: frozenset[str] | None = None
    if missing_in_db:
        if member_role_ids is not None:
            live_role_ids = frozenset(str(rid) for rid in member_role_ids if rid)
        elif config.discord_guild_id and config.discord_token:
            fetcher = member_fetcher or fetch_guild_member
            try:
                live_member = fetcher(config.discord_guild_id, discord_id, config.discord_token)
            except TransientAPIError:
                if member_fetcher is not None:
                    raise
                logging.warning(
                    "Transient error fetching live Discord roles for discord_id=%s; proceeding without live role cache",
                    discord_id,
                )
            except RuntimeError as error:
                logging.warning(
                    "Could not fetch live Discord roles for discord_id=%s (%s); proceeding without live role cache",
                    discord_id,
                    error,
                )
            else:
                if live_member is None:
                    log_decision(
                        "role_grant_skipped",
                        "Skipping role grant for discord_id=%s github_login=%s: member not found in guild (HTTP 404)",
                        discord_id,
                        log_login or "unknown",
                        attributes={
                            "grant.discord_id": str(discord_id),
                            "grant.github_login": str(log_login or "unknown"),
                            "grant.skip_reason": "member_not_in_guild",
                        },
                        level=logging.WARNING,
                    )
                    return []
                raw_roles = live_member.get("roles") if isinstance(live_member, dict) else None
                if isinstance(raw_roles, (list, tuple, set, frozenset)):
                    live_role_ids = frozenset(str(rid) for rid in raw_roles if rid)

    # A role Discord refused to add is left unannounced. Skipping the merge
    # shoutout too lets the next attempt post one combined message.
    assignment_blocked = False
    newly_granted: list[str] = []
    for key in earned:
        if key in already:
            continue
        name = config.role_names.get(key) or DEFAULT_ROLE_NAMES[key]
        role_id = config.role_ids.get(key, "")
        if live_role_ids is not None and role_id and role_id in live_role_ids:
            store.record_grant(
                discord_id,
                key,
                name,
                now,
                announced_at=now,
                source="already_held",
            )
            if already_held_out is not None:
                already_held_out.append(key)
            log_decision(
                "role_already_held",
                "Role already_held on Discord; backfilled DB row without API call: "
                "discord_id=%s role=%s role_id=%s github_login=%s",
                discord_id,
                key,
                role_id,
                log_login or "unknown",
                attributes={
                    "grant.discord_id": str(discord_id),
                    "grant.github_login": str(log_login or "unknown"),
                    "grant.role_key": key,
                    "grant.role_name": name,
                    "grant.role_id": role_id,
                    "grant.outcome": "already_held",
                },
            )
            continue
        with tool_span(
            "grant_role",
            input_value={
                "discord_id": str(discord_id),
                "github_login": str(log_login or "unknown"),
                "role_key": key,
                "role_name": name,
                "role_id": role_id,
                "method": str(log_method or "unknown"),
                "confidence": round(float(log_confidence), 4) if isinstance(log_confidence, (int, float)) else None,
                "evidence": evidence_list,
            },
            attributes={
                "grant.discord_id": str(discord_id),
                "grant.github_login": str(log_login or "unknown"),
                "grant.role_key": key,
                "grant.role_name": name,
                "grant.role_id": role_id,
                "grant.method": str(log_method or "unknown"),
                "grant.confidence": round(float(log_confidence), 4) if isinstance(log_confidence, (int, float)) else None,
                "grant.evidence": evidence_list,
                "grant.announce_enabled": bool(config.roles_announce_enabled),
            },
        ) as gspan:
            if not assign_role(
                config,
                discord_id,
                key,
                github_login=log_login,
                match_method=log_method,
                match_confidence=log_confidence,
                match_evidence=log_evidence,
            ):
                assignment_blocked = True
                gspan.set_attribute("grant.outcome", "blocked")
                gspan.set_output({"granted": False, "reason": "discord_assignment_blocked"})
                continue
            recorded_ok = store.record_grant(discord_id, key, name, now)
            if recorded_ok:
                newly_granted.append(key)
            grant_event_attrs = {
                "grant.discord_id": str(discord_id),
                "grant.github_login": str(log_login or "unknown"),
                "grant.role_key": key,
                "grant.role_name": name,
                "grant.role_id": role_id,
                "grant.method": str(log_method or "unknown"),
                "grant.confidence": round(float(log_confidence), 4) if isinstance(log_confidence, (int, float)) else None,
                "grant.evidence": evidence_list,
            }
            if recorded_ok:
                gspan.add_event("role_granted", grant_event_attrs)
            gspan.set_attribute("grant.outcome", "granted" if recorded_ok else "already_recorded")
            gspan.set_output({
                "granted": bool(recorded_ok),
                "discord_id": str(discord_id),
                "github_login": str(log_login or "unknown"),
                "role_key": key,
                "role_name": name,
                "role_id": role_id,
                "method": str(log_method or "unknown"),
                "confidence": round(float(log_confidence), 4) if isinstance(log_confidence, (int, float)) else None,
                "evidence": evidence_list,
                "announce_enabled": bool(config.roles_announce_enabled),
            })
        if recorded_ok:
            record_span_event("role_granted", grant_event_attrs)
    if not config.roles_announce_enabled:
        pending_keys = [grant["role_key"] for grant in store.unannounced_grants(discord_id)]
        to_mark = list(dict.fromkeys([*newly_granted, *pending_keys]))
        if to_mark:
            store.mark_grants_announced(discord_id, to_mark, now)
        if shoutout and pr_number:
            recorded = store.get_pull(config.github_repository, pr_number)
            if recorded and not recorded["shoutout_at"]:
                store.mark_shoutout(config.github_repository, pr_number, now)
        if announce and newly_granted:
            logging.info(
                "Role announcements disabled (ROLES_ANNOUNCE_ENABLED=false); granted %d roles silently",
                len(newly_granted),
            )
        return newly_granted
    if not announce:
        if newly_granted and mark_announced:
            store.mark_grants_announced(discord_id, newly_granted, now)
        return newly_granted
    pending = store.unannounced_grants(discord_id)
    pending.sort(key=lambda grant: _ROLE_ORDER.get(grant["role_key"], len(ROLE_KEYS)))
    if assignment_blocked and not pending:
        return newly_granted
    recorded = store.get_pull(config.github_repository, pr_number) if pr_number else None
    want_shoutout = bool(
        shoutout and config.merge_shoutouts_enabled and pr_number
        and recorded and not recorded["shoutout_at"]
    )
    if not pending and not want_shoutout:
        return newly_granted
    channel_id = config.role_announcements_channel_id
    names = [grant["role_name"] for grant in pending]
    if not channel_id:
        logging.warning(
            "ROLE_ANNOUNCEMENTS_CHANNEL_ID is unset; not announcing roles for discord user %s",
            discord_id,
        )
        return newly_granted
    content = announcement_text(discord_id, names, pr_number if want_shoutout else None)
    try:
        post_message(channel_id, config.discord_token, {
            "content": content,
            "allowed_mentions": {"parse": [], "users": [discord_id]},
        })
    except TransientAPIError:
        raise
    except RuntimeError as error:
        logging.error(
            "Could not post a role announcement in channel %s: %s. "
            "The bot needs View Channel and Send Messages there.",
            channel_id, error,
        )
        return newly_granted
    if pending:
        store.mark_grants_announced(discord_id, [grant["role_key"] for grant in pending], now)
    if want_shoutout and pr_number:
        store.mark_shoutout(config.github_repository, pr_number, now)
    return newly_granted


ROLE_ANNOUNCEMENT_CHUNK_LIMIT = 1900


def _utf16_len(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


def announce_pending_role_grants(
    config: Config,
    store: Store,
    *,
    now: datetime | None = None,
    limit: int = ROLE_ANNOUNCEMENT_CHUNK_LIMIT,
    post=None,
) -> int:
    """Post all unannounced role grants batched into one message (chunked if needed).

    Posts nothing when there are no unannounced grants. Marks each chunk's grants
    as announced immediately after that chunk succeeds so retries never duplicate.
    Returns the number of chunks posted.
    """
    rows = store.all_unannounced_grants()
    if not config.roles_announce_enabled:
        if rows:
            announced_at = iso(now or datetime.now(UTC))
            by_user: dict[str, list[str]] = {}
            for row in rows:
                by_user.setdefault(str(row["discord_id"]), []).append(str(row["role_key"]))
            for uid, keys in by_user.items():
                store.mark_grants_announced(uid, keys, announced_at)
            logging.info(
                "Role announcements disabled (ROLES_ANNOUNCE_ENABLED=false); granted %d roles silently",
                len(rows),
            )
        return 0
    if not rows:
        return 0
    channel_id = config.role_announcements_channel_id
    if not channel_id:
        logging.warning(
            "ROLE_ANNOUNCEMENTS_CHANNEL_ID is unset; %d role grant(s) left unannounced",
            len(rows),
        )
        return 0

    grouped: dict[str, list[dict]] = {}
    for row in rows:
        uid = str(row["discord_id"])
        grouped.setdefault(uid, []).append(row)

    entries: list[tuple[str, list[str], str]] = []
    for uid, grants in grouped.items():
        grants.sort(key=lambda grant: _ROLE_ORDER.get(grant["role_key"], len(ROLE_KEYS)))
        names = [grant["role_name"] for grant in grants]
        keys = [grant["role_key"] for grant in grants]
        entries.append((uid, keys, announcement_text(uid, names)))

    chunks: list[tuple[str, list[tuple[str, list[str]]]]] = []
    current_lines: list[str] = []
    current_items: list[tuple[str, list[str]]] = []
    current_len = 0

    for uid, keys, line in entries:
        line_len = _utf16_len(line)
        sep_len = 1 if current_lines else 0
        if current_lines and (
            current_len + sep_len + line_len > limit or len(current_items) >= 100
        ):
            chunks.append(("\n".join(current_lines), current_items))
            current_lines = [line]
            current_items = [(uid, keys)]
            current_len = line_len
        else:
            current_lines.append(line)
            current_items.append((uid, keys))
            current_len += sep_len + line_len
    if current_lines:
        chunks.append(("\n".join(current_lines), current_items))

    sender = post or post_message
    announced_at = iso(now or datetime.now(UTC))
    posted_chunks = 0
    for content, items in chunks:
        users = [uid for uid, _keys in items]
        try:
            sender(channel_id, config.discord_token, {
                "content": content,
                "allowed_mentions": {"parse": [], "users": users},
            })
        except TransientAPIError:
            raise
        except RuntimeError as error:
            logging.error(
                "Could not post batched role announcement in channel %s: %s. "
                "The bot needs View Channel and Send Messages there.",
                channel_id,
                error,
            )
            return posted_chunks
        for uid, keys in items:
            store.mark_grants_announced(uid, keys, announced_at)
        posted_chunks += 1
    return posted_chunks


def _maybe_invite(config: Config, store: Store, login: str, github_user_id: int, number: int) -> str:
    """Return ``retry`` when the caller should answer the webhook with HTTP 500."""
    if not config.pr_comment_invites_enabled or not config.discord_invite_url:
        return "skip"
    if store.link_for_github_user(github_user_id):
        return "skip"
    if not config.github_token:
        logging.error(
            "PR comment invites are enabled but GITHUB_TOKEN is unset; not commenting on #%s",
            number,
        )
        return "skip"
    if not store.claim_invite(config.github_repository, number):
        return "skip"
    try:
        post_issue_comment(
            config.github_repository,
            number,
            config.github_token,
            invite_comment(login, config.discord_invite_url),
        )
    except TransientAPIError as error:
        store.release_invite(config.github_repository, number)
        logging.warning("Invite comment on #%s deferred: %s", number, error)
        return "retry"
    except RuntimeError as error:
        store.release_invite(config.github_repository, number)
        logging.error(
            "Could not comment on #%s: %s. The token needs permission to write issue comments.",
            number, error,
        )
        return "skip"
    store.finish_invite(config.github_repository, number, iso(datetime.now(UTC)))
    return "ok"


def handle_github_event(config: Config, store: Store, event: str, payload: dict) -> int:
    """Handle one signed GitHub webhook. Returns the HTTP status to send back."""
    if event == "ping" or event != "pull_request":
        return 200
    pull = payload.get("pull_request")
    repository = payload.get("repository") if isinstance(payload.get("repository"), dict) else {}
    full_name = repository.get("full_name") if isinstance(repository, dict) else None
    if not isinstance(pull, dict) or not isinstance(full_name, str):
        return 400
    if full_name.lower() != config.github_repository.lower():
        logging.info("Ignoring pull_request webhook for %s", full_name)
        return 200
    number = pull.get("number")
    if not isinstance(number, int) or number <= 0:
        return 400
    if payload.get("action") != "closed" or pull.get("merged") is not True:
        return 200
    user = pull.get("user") if isinstance(pull.get("user"), dict) else {}
    login = user.get("login")
    user_id = user.get("id")
    if not isinstance(login, str) or not _LOGIN.fullmatch(login) or not isinstance(user_id, int) or user_id <= 0:
        logging.error("Merged PR #%s has no usable author; ignoring", number)
        return 200
    if _is_bot(user):
        logging.info("Ignoring merged PR #%s from bot %s", number, login)
        return 200
    existing = store.get_pull(config.github_repository, number)
    if existing:
        return _finish_known_pull(
            config, store, existing["github_login"], int(existing["github_user_id"]), number,
        )
    raw_merged_at = pull.get("merged_at")
    try:
        merged_at = iso(parse_time(raw_merged_at if isinstance(raw_merged_at, str) else ""))
    except (TypeError, ValueError):
        logging.error("Merged PR #%s has no usable merged_at; ignoring", number)
        return 200
    try:
        files = fetch_pull_files(config.github_repository, number, config.effective_github_token)
    except TransientAPIError as error:
        logging.warning("File list for #%s deferred: %s", number, error)
        return 500
    except RuntimeError as error:
        logging.error("File list for #%s failed: %s", number, error)
        return 500
    title = pull.get("title") if isinstance(pull.get("title"), str) else ""
    store.upsert_pull(
        repository=config.github_repository,
        number=number,
        github_user_id=user_id,
        github_login=login,
        merged_at=merged_at,
        title=title,
        labels=_label_names(pull),
        files=files,
    )
    return _finish_known_pull(config, store, login, user_id, number)


def _finish_known_pull(config: Config, store: Store, login: str, user_id: int, number: int) -> int:
    link = store.link_for_github_user(user_id)
    if link:
        apply_roles(
            config, store, link["discord_id"], user_id,
            pr_number=number, shoutout=True,
        )
    if _maybe_invite(config, store, login, user_id, number) == "retry":
        return 500
    return 200
