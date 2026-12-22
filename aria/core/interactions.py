"""Discord slash commands for linking GitHub and showing pull requests."""

import logging
import secrets
import threading
from datetime import datetime, timedelta

from aria.core.api import (
    TransientAPIError,
    edit_original_interaction,
    fetch_open_pulls_for_author,
    fetch_pull_request,
    fetch_pull_reviews,
    post_interaction_followup,
)
from aria.core.config import Config, is_discord_id
from aria.integrations.discord_verify import (
    format_grandfather_summary,
    grandfather_verified_role,
    is_server_admin,
    post_verify_panel,
)
from aria.integrations.oauth import authorize_url
from aria.integrations.pr_board import format_pr_board_summary
from aria.engagement.present import my_prs_text, review_status
from aria.pr_review.lesson_ab_job import handle_lesson_command
from aria.pr_review.pr_link import extract_pr_numbers_for_link, resolve_and_record_pr_links
from aria.pr_review.review_feedback import handle_feedback_command
from aria.pr_review.review_job import handle_review_command
from aria.engagement.roles import DEFAULT_ROLE_NAMES, MergedPull, earned_role_keys
from aria.core.schedule import UTC, iso, parse_time
from aria.core.store import Store

OAUTH_SLASH_COMMANDS = [
    {
        "name": "link-github",
        "description": "Link your GitHub account to earn LiteLLM contributor roles",
        "type": 1,
        "dm_permission": False,
    },
    {
        "name": "unlink-github",
        "description": "Unlink your GitHub account from Discord",
        "type": 1,
        "dm_permission": False,
    },
]

ROLE_BASE_SLASH_COMMANDS = [
    {
        "name": "my-prs",
        "description": "Show your open LiteLLM PRs, merged count, and roles",
        "type": 1,
        "dm_permission": False,
    },
]

SLASH_COMMANDS = [*OAUTH_SLASH_COMMANDS, *ROLE_BASE_SLASH_COMMANDS]

_PERM_ADMINISTRATOR = 1 << 3
_PERM_MANAGE_GUILD = 1 << 5
_PERM_MANAGE_MESSAGES = 1 << 13
_PERM_MODERATE_MEMBERS = 1 << 40
_MOD_PERMISSION_MASK = (
    _PERM_ADMINISTRATOR
    | _PERM_MANAGE_GUILD
    | _PERM_MANAGE_MESSAGES
    | _PERM_MODERATE_MEMBERS
)

ROLES_BACKFILL_SLASH_COMMANDS = [
    {
        "name": "roles-backfill",
        "description": "Run the resumable historical contributor roles backfill",
        "type": 1,
        "dm_permission": False,
        "default_member_permissions": str(_PERM_MANAGE_MESSAGES),
    },
    {
        "name": "roles-export",
        "description": "Export eligible contributors, qualifying roles, and Discord match status as CSV",
        "type": 1,
        "dm_permission": False,
        "default_member_permissions": str(_PERM_MANAGE_MESSAGES),
        "options": [
            {
                "type": 3,
                "name": "role",
                "description": "Role filter (defaults to oss_champion)",
                "required": False,
                "choices": [
                    {"name": "OSS Champion", "value": "oss_champion"},
                    {"name": "All eligible contributors", "value": "all"},
                    {"name": "Contributor", "value": "contributor"},
                    {"name": "Agent Builder", "value": "agent_builder"},
                    {"name": "Provider Wizard", "value": "provider_wizard"},
                ],
            },
        ],
    },
]

LINKS_BACKFILL_SLASH_COMMANDS = [
    {
        "name": "links-backfill",
        "description": "Backfill PR-link posters from review threads and Discord message search",
        "type": 1,
        "dm_permission": False,
        "default_member_permissions": str(_PERM_MANAGE_MESSAGES),
    },
]

CONTRIBUTOR_SLASH_COMMANDS = [
    {
        "name": "contributor",
        "description": "Maintainer-only contributor lookup, candidates, refresh, and monthly Top Contributors card",
        "type": 1,
        "dm_permission": False,
        "default_member_permissions": str(_PERM_MANAGE_MESSAGES),
        "options": [
            {
                "type": 3,
                "name": "action",
                "description": "lookup (default), candidates, refresh, or card (monthly Top Contributors PNG)",
                "required": False,
                "choices": [
                    {"name": "Lookup contributor", "value": "lookup"},
                    {"name": "List low-confidence candidates", "value": "candidates"},
                    {"name": "Refresh backfill and metrics", "value": "refresh"},
                    {"name": "Monthly Top Contributors card", "value": "card"},
                ],
            },
            {
                "type": 3,
                "name": "query",
                "description": "Discord user ID, @mention, Discord username, or GitHub login (for lookup)",
                "required": False,
            },
            {
                "type": 10,
                "name": "max_confidence",
                "description": "Upper score threshold for candidates (default 0.70)",
                "required": False,
            },
            {
                "type": 3,
                "name": "month",
                "description": "UTC month YYYY-MM for card (defaults to current UTC month)",
                "required": False,
            },
            {
                "type": 4,
                "name": "n",
                "description": "Number of contributors on the card (1-12, default 8)",
                "required": False,
            },
            {
                "type": 3,
                "name": "size",
                "description": "Card aspect ratio: portrait (1080x1350, default) or story (1080x1920)",
                "required": False,
                "choices": [
                    {"name": "Portrait (1080x1350)", "value": "portrait"},
                    {"name": "Story (1080x1920)", "value": "story"},
                ],
            },
        ],
    },
]


def role_slash_commands(config: Config) -> list[dict]:
    """Slash commands to register when contributor roles are enabled.

    /link-github and /unlink-github stay hidden unless GitHub OAuth is configured.
    """
    if not config.contributor_roles_enabled:
        return []
    commands = list(ROLE_BASE_SLASH_COMMANDS) + list(ROLES_BACKFILL_SLASH_COMMANDS)
    if config.github_oauth_enabled:
        return list(OAUTH_SLASH_COMMANDS) + commands
    return commands

# Registered whenever MERGED_WEEKLY_ENABLED=true and DISCORD_GUILD_ID is set.
MERGED_SLASH_COMMANDS = [
    {
        "name": "merged-this-week",
        "description": "Preview community pull requests merged in the last 7 days",
        "type": 1,
        "dm_permission": False,
        "default_member_permissions": str(_PERM_MANAGE_MESSAGES),
    },
]

# Registered whenever PR_BOARD_PROJECT_ID (or PR_BOARD_OWNER + PR_BOARD_NUMBER) and DISCORD_GUILD_ID are set.
PR_BOARD_SLASH_COMMANDS = [
    {
        "name": "pr-board",
        "description": "Show the contributor PR backlog board link and counts per status",
        "type": 1,
        "dm_permission": False,
        "default_member_permissions": str(_PERM_MANAGE_MESSAGES),
    },
]

PR_LINK_SLASH_COMMANDS = [
    {
        "name": "link-pr",
        "description": "Post a clickable GitHub PR link and add it to the Todo board",
        "type": 1,
        "dm_permission": False,
        "options": [
            {
                "type": 3,
                "name": "pr",
                "description": "PR number (e.g. 59495 or #59495) or GitHub PR URL",
                "required": True,
            },
        ],
    },
]

REVIEW_SLASH_COMMANDS = [
    {
        "name": "review-pr",
        "description": "Pre-review a LiteLLM pull request in a thread",
        "type": 1,
        "dm_permission": False,
        "options": [
            {
                "type": 3,
                "name": "url",
                "description": "https://github.com/BerriAI/litellm/pull/123",
                "required": True,
            },
        ],
    },
    {
        "name": "recheck",
        "description": "Re-check the pull request this thread is tracking",
        "type": 1,
        "dm_permission": False,
    },
]

_EPHEMERAL = 64
_SUPPRESS_EMBEDS = 4


def _ephemeral(content: str) -> dict:
    return {
        "type": 4,
        "data": {"content": content, "flags": _EPHEMERAL, "allowed_mentions": {"parse": []}},
    }


def is_server_moderator(payload: dict) -> bool:
    """True when the invoker has administrator, manage_guild, manage_messages, or moderate_members."""
    member = payload.get("member") or {}
    raw = member.get("permissions")
    if raw is None:
        return False
    if hasattr(raw, "value"):
        raw = raw.value
    try:
        bits = int(raw)
    except (TypeError, ValueError):
        return False
    return bool(bits & _MOD_PERMISSION_MASK)


def handle_interaction(config: Config, store: Store, payload: dict) -> dict:
    if payload.get("type") == 1:
        return {"type": 1}
    if payload.get("type") != 2:
        return _ephemeral("that interaction isn't supported.")
    if payload.get("guild_id") != config.discord_guild_id:
        return _ephemeral("run this in the litellm discord server.")
    if config.discord_application_id and str(payload.get("application_id") or "") != config.discord_application_id:
        return _ephemeral("this command isn't for this bot.")
    user = (payload.get("member") or {}).get("user") or {}
    discord_id = user.get("id")
    if not is_discord_id(discord_id):
        return _ephemeral("couldn't tell who ran that command.")
    name = (payload.get("data") or {}).get("name")
    app_id = str(payload.get("application_id") or config.discord_application_id or "")
    if name == "link-github":
        if not config.github_oauth_enabled:
            return _ephemeral(
                "github account linking is disabled on this bot; contributor roles are assigned automatically."
            )
        return _link(config, store, discord_id)
    if name == "unlink-github":
        if not config.github_oauth_enabled:
            return _ephemeral(
                "github account linking is disabled on this bot; contributor roles are assigned automatically."
            )
        return _unlink(store, discord_id)
    if name == "my-prs":
        return _my_prs(config, store, discord_id, payload.get("token"), app_id)
    if name == "roles-backfill":
        if not is_server_moderator(payload):
            return _ephemeral("only mods can run this")
        if not config.contributor_roles_enabled:
            return _ephemeral("contributor roles are off on this bot.")
        return _roles_backfill(
            config,
            store,
            payload.get("token"),
            app_id,
            guild=payload.get("_guild"),
            loop=payload.get("_loop"),
        )
    if name == "roles-export":
        if not is_server_moderator(payload):
            return _ephemeral("only mods can run this")
        if not config.contributor_roles_enabled:
            return _ephemeral("contributor roles are off on this bot.")
        role_filter = "oss_champion"
        for opt in (payload.get("data") or {}).get("options") or ():
            if isinstance(opt, dict) and opt.get("name") == "role" and isinstance(opt.get("value"), str):
                role_filter = opt["value"].strip().lower() or "oss_champion"
        return _roles_export(
            config,
            store,
            payload.get("token"),
            app_id,
            role_key=role_filter,
        )
    if name == "links-backfill":
        if not is_server_moderator(payload):
            return _ephemeral("only mods can run this")
        return _links_backfill(
            config,
            store,
            payload.get("token"),
            app_id,
        )
    if name == "contributor":
        if not is_server_moderator(payload):
            return _ephemeral("only mods can run this")
        return _contributor_command(config, store, payload, app_id)
    if name == "merged-this-week":
        if not is_server_moderator(payload):
            return _ephemeral("only mods can run this")
        return _merged_preview(
            config,
            store,
            payload.get("token"),
            application_id=app_id,
            channel_id=str(payload.get("channel_id") or ""),
            guild=payload.get("_guild"),
            loop=payload.get("_loop"),
        )
    if name == "pr-board":
        if not is_server_moderator(payload):
            return _ephemeral("only mods can run this")
        return _ephemeral(format_pr_board_summary(config, store))
    if name == "link-pr":
        return _link_pr(config, store, payload, discord_id, app_id)
    if name == "post-verify-panel":
        if not is_server_admin(payload):
            return _ephemeral("only server admins can run this.")
        return _post_verify_panel_command(config, payload)
    if name == "grandfather-verified-role":
        if not is_server_admin(payload):
            return _ephemeral("only server admins can run this.")
        return _grandfather_verified_role_command(config, payload, app_id)
    if name in {"review-pr", "recheck"}:
        if not config.pr_review_enabled:
            return _ephemeral("pr pre-review is off on this bot.")
        return handle_review_command(config, store, payload)
    if name == "aria-feedback":
        if not config.pr_review_enabled:
            return _ephemeral("pr pre-review is off on this bot.")
        return handle_feedback_command(config, store, payload)
    if name == "lesson":
        if not config.pr_review_enabled:
            return _ephemeral("pr pre-review is off on this bot.")
        return handle_lesson_command(config, store, payload)
    return _ephemeral("unknown command.")


def _post_verify_panel_command(config: Config, payload: dict) -> dict:
    if not config.discord_verify_url:
        return _ephemeral(
            "member verification isn't configured yet. Set DISCORD_VERIFY_URL or DISCORD_OAUTH_REDIRECT_URI first."
        )
    channel_id = str(payload.get("channel_id") or "").strip()
    if not is_discord_id(channel_id):
        return _ephemeral("couldn't tell which channel to post in.")
    try:
        post_verify_panel(
            config,
            channel_id,
            guild=payload.get("_guild"),
            loop=payload.get("_loop"),
        )
    except Exception:
        logging.exception("Could not post verification panel in channel %s", channel_id)
        return _ephemeral(
            "couldn't post the verification panel in this channel. Check that Aria has Send Messages and Embed Links permissions here."
        )
    return _ephemeral("posted the verification panel in this channel.")


def _grandfather_verified_role_command(config: Config, payload: dict, application_id: str) -> dict:
    if not config.discord_verified_role_id:
        return _ephemeral(
            "verified role grandfathering isn't configured yet. Set DISCORD_VERIFIED_ROLE_ID first."
        )
    dry_run = True
    for opt in (payload.get("data") or {}).get("options") or ():
        if isinstance(opt, dict) and opt.get("name") == "dry_run" and isinstance(opt.get("value"), bool):
            dry_run = opt["value"]
    interaction_token = payload.get("token")
    if not isinstance(interaction_token, str) or not interaction_token:
        return _ephemeral("couldn't open that reply. try /grandfather-verified-role again.")
    app_id = application_id or (config.discord_application_id or "")
    threading.Thread(
        target=_finish_grandfather_verified_role,
        args=(config, interaction_token, app_id, dry_run),
        name="grandfather-verified-role",
        daemon=True,
    ).start()
    return {"type": 5, "data": {"flags": _EPHEMERAL}}


def _finish_grandfather_verified_role(
    config: Config,
    interaction_token: str,
    application_id: str,
    dry_run: bool,
) -> None:
    try:
        result = grandfather_verified_role(config, dry_run=dry_run)
        content = format_grandfather_summary(result)
    except Exception:
        logging.exception("Could not run /grandfather-verified-role")
        content = (
            "couldn't finish grandfathering the Verified role. "
            "Check that Server Members Intent is enabled and Aria has Manage Roles above the Verified role."
        )
    try:
        edit_original_interaction(
            application_id,
            interaction_token,
            {"content": content, "allowed_mentions": {"parse": []}},
        )
    except Exception:
        logging.exception("Could not send /grandfather-verified-role reply")


def _merged_preview(
    config: Config,
    store: Store,
    interaction_token: object,
    *,
    application_id: str = "",
    channel_id: str = "",
    guild=None,
    loop=None,
) -> dict:
    """Defer immediately, then send an ephemeral preview without marking the week posted."""
    if not isinstance(interaction_token, str) or not interaction_token:
        return _ephemeral("couldn't open that reply. try /merged-this-week again.")
    app_id = application_id or (config.discord_application_id or "")
    threading.Thread(
        target=_finish_merged_preview,
        args=(config, store, interaction_token, app_id),
        kwargs={"channel_id": channel_id, "guild": guild, "loop": loop},
        name="merged-this-week",
        daemon=True,
    ).start()
    return {"type": 5, "data": {"flags": _EPHEMERAL}}


def _finish_merged_preview(
    config: Config,
    store: Store,
    interaction_token: str,
    application_id: str,
    *,
    channel_id: str = "",
    guild=None,
    loop=None,
    now: datetime | None = None,
) -> None:
    from aria.engagement.weekly import WeeklyFetchError, build_weekly_report, chunk_mention_user_ids

    moment = now or datetime.now(UTC)
    try:
        report = build_weekly_report(config, store, moment, guild=guild, loop=loop, pace=False)
        chunks = list(report.chunks)
        if report.matched_count == 0 and report.diagnostics is not None and chunks:
            diag_line = report.diagnostics.summary_line()
            candidate = f"{chunks[-1]}\n\n{diag_line}"
            if len(candidate) <= 1900:
                chunks[-1] = candidate
    except WeeklyFetchError as error:
        logging.warning("Weekly merge preview GitHub fetch failed: %s", error)
        if error.rate_limited:
            chunks = [
                "github search rate limit hit while loading this week's merges. "
                "set GITHUB_TOKEN or try again in a minute."
            ]
        else:
            chunks = ["couldn't load this week's merges from github. try again in a minute."]
    except Exception:
        logging.exception("Could not build the weekly merge preview")
        chunks = ["couldn't load this week's merges. try again in a minute."]

    if not chunks:
        chunks = ["no discord-matched community pull requests merged in the last 7 days."]
    try:
        edit_original_interaction(application_id, interaction_token, {
            "content": chunks[0],
            "flags": _EPHEMERAL | _SUPPRESS_EMBEDS,
            "allowed_mentions": {"parse": [], "users": chunk_mention_user_ids(chunks[0])},
        })
        for chunk in chunks[1:]:
            post_interaction_followup(application_id, interaction_token, {
                "content": chunk,
                "flags": _EPHEMERAL | _SUPPRESS_EMBEDS,
                "allowed_mentions": {"parse": [], "users": chunk_mention_user_ids(chunk)},
            })
    except Exception:
        logging.exception("Could not send the /merged-this-week follow-up")


def _link(config: Config, store: Store, discord_id: str) -> dict:
    state = secrets.token_urlsafe(32)
    now = datetime.now(UTC)
    store.put_oauth_state(state, discord_id, iso(now + timedelta(minutes=10)), iso(now))
    url = authorize_url(
        config.github_oauth_client_id or "",
        config.github_oauth_redirect_uri or "",
        state,
    )
    return _ephemeral(
        "connect github so merged litellm prs can earn you roles:\n"
        f"{url}\n"
        "this link expires in 10 minutes and only works for you."
    )


def _unlink(store: Store, discord_id: str) -> dict:
    if store.unlink(discord_id):
        return _ephemeral("unlinked. roles you already earned stay on your discord account.")
    return _ephemeral("your github isn't linked. run /link-github first.")


def _link_pr(
    config: Config,
    store: Store,
    payload: dict,
    discord_id: str,
    application_id: str,
) -> dict:
    raw_pr = ""
    for opt in (payload.get("data") or {}).get("options") or ():
        if isinstance(opt, dict) and opt.get("name") == "pr" and opt.get("value") is not None:
            raw_pr = str(opt["value"]).strip()
            break
    numbers = extract_pr_numbers_for_link(raw_pr, config.github_repository, allow_plain_int=True)
    if not numbers:
        return _ephemeral("pass a pr number like #59495 or a github pull request url.")
    interaction_token = payload.get("token")
    if not isinstance(interaction_token, str) or not interaction_token:
        return _ephemeral("couldn't open that reply. try /link-pr again.")
    channel_id = str(payload.get("channel_id") or "")
    interaction_id = str(payload.get("id") or "")
    app_id = application_id or (config.discord_application_id or "")
    threading.Thread(
        target=_finish_link_pr,
        args=(config, store, interaction_token, app_id, numbers),
        kwargs={
            "discord_id": discord_id,
            "interaction_id": interaction_id,
            "channel_id": channel_id,
            "raw_input": raw_pr,
        },
        name="link-pr",
        daemon=True,
    ).start()
    return {"type": 5, "data": {}}


def _finish_link_pr(
    config: Config,
    store: Store,
    interaction_token: str,
    application_id: str,
    numbers: list[int],
    *,
    discord_id: str,
    interaction_id: str = "",
    channel_id: str = "",
    raw_input: str = "",
    pr_fetcher=None,
) -> None:
    try:
        content, _results = resolve_and_record_pr_links(
            config,
            store,
            numbers,
            discord_id=discord_id,
            message_id=interaction_id,
            channel_id=channel_id,
            message_text=f"/link-pr {raw_input}".strip(),
            source="slash_link_pr",
            pr_fetcher=pr_fetcher,
        )
    except Exception:
        logging.exception("/link-pr failed")
        content = "couldn't look up that pull request right now. try again in a bit."
    try:
        edit_original_interaction(application_id, interaction_token, {
            "content": content or "couldn't look up that pull request.",
            "allowed_mentions": {"parse": []},
        })
    except Exception:
        logging.exception("Could not send the /link-pr follow-up")


def _roles_backfill(
    config: Config,
    store: Store,
    interaction_token: object,
    application_id: str,
    *,
    guild=None,
    loop=None,
) -> dict:
    if not isinstance(interaction_token, str) or not interaction_token:
        return _ephemeral("couldn't open that reply. try /roles-backfill again.")
    threading.Thread(
        target=_finish_roles_backfill,
        args=(config, store, interaction_token, application_id, guild, loop),
        name="roles-backfill",
        daemon=True,
    ).start()
    return {"type": 5, "data": {"flags": _EPHEMERAL}}


def _finish_roles_backfill(
    config: Config,
    store: Store,
    interaction_token: str,
    application_id: str,
    guild=None,
    loop=None,
) -> None:
    from aria.engagement.roles_sync import (
        format_backfill_result,
        run_roles_backfill,
        run_roles_backfill_background,
    )

    result = None
    try:
        result = run_roles_backfill(config, store, guild=guild, loop=loop)
        content = format_backfill_result(result)
        if result is not None and not result.completed:
            content += "\n- Continuing automatically in the background until complete (progress persists across restarts)."
    except Exception:
        logging.exception("/roles-backfill failed")
        content = "contributor roles backfill hit an unexpected error. check logs and try again."
    try:
        edit_original_interaction(application_id, interaction_token, {
            "content": content,
            "flags": _EPHEMERAL,
            "allowed_mentions": {"parse": []},
        })
    except Exception:
        logging.exception("Could not send the /roles-backfill follow-up")
    if result is not None and not result.completed:
        try:
            run_roles_backfill_background(config, store, guild=guild, loop=loop)
        except Exception:
            logging.exception("Background continuation after /roles-backfill failed")


def _roles_export(
    config: Config,
    store: Store,
    interaction_token: object,
    application_id: str,
    *,
    role_key: str = "oss_champion",
) -> dict:
    if not isinstance(interaction_token, str) or not interaction_token:
        return _ephemeral("couldn't open that reply. try /roles-export again.")
    threading.Thread(
        target=_finish_roles_export,
        args=(config, store, interaction_token, application_id, role_key),
        name="roles-export",
        daemon=True,
    ).start()
    return {"type": 5, "data": {"flags": _EPHEMERAL}}


def _finish_roles_export(
    config: Config,
    store: Store,
    interaction_token: str,
    application_id: str,
    role_key: str = "oss_champion",
) -> None:
    from aria.engagement.roles_sync import format_roles_export_reply

    files: list[tuple[str, bytes, str]] | None = None
    try:
        content, csv_bytes, filename = format_roles_export_reply(config, store, role_key=role_key)
        files = [(filename, csv_bytes, "text/csv; charset=utf-8")]
    except Exception:
        logging.exception("/roles-export failed")
        content = "couldn't export contributor roles right now. check logs and try again."
    try:
        edit_original_interaction(
            application_id,
            interaction_token,
            {
                "content": content,
                "flags": _EPHEMERAL,
                "allowed_mentions": {"parse": []},
            },
            files=files,
        )
    except Exception:
        logging.exception("Could not send the /roles-export follow-up")


def _links_backfill(
    config: Config,
    store: Store,
    interaction_token: object,
    application_id: str,
) -> dict:
    if not isinstance(interaction_token, str) or not interaction_token:
        return _ephemeral("couldn't open that reply. try /links-backfill again.")
    threading.Thread(
        target=_finish_links_backfill,
        args=(config, store, interaction_token, application_id),
        name="links-backfill",
        daemon=True,
    ).start()
    return {"type": 5, "data": {"flags": _EPHEMERAL}}


def _finish_links_backfill(
    config: Config,
    store: Store,
    interaction_token: str,
    application_id: str,
) -> None:
    from aria.engagement.links_backfill import format_links_backfill_result, run_links_backfill

    try:
        result = run_links_backfill(config, store)
        content = format_links_backfill_result(result)
    except Exception:
        logging.exception("/links-backfill failed")
        content = "pr links backfill hit an unexpected error. check logs and try again."
    try:
        edit_original_interaction(application_id, interaction_token, {
            "content": content,
            "flags": _EPHEMERAL,
            "allowed_mentions": {"parse": []},
        })
    except Exception:
        logging.exception("Could not send the /links-backfill follow-up")


def _contributor_command(
    config: Config,
    store: Store,
    payload: dict,
    application_id: str,
) -> dict:
    from aria.engagement.card import (
        DEFAULT_CARD_LIMIT,
        parse_card_limit,
        parse_card_month,
        parse_card_size,
    )
    from aria.engagement.contributors import (
        format_contributor_lookup,
        format_low_confidence_candidates,
    )

    action = "lookup"
    query = ""
    max_conf = config.contributor_infer_threshold
    month_raw: str | None = None
    limit_raw: object = None
    size_raw: str | None = None

    raw_options = list((payload.get("data") or {}).get("options") or ())
    # Support both flat options (action="card", month=...) and Discord subcommand shape (type=1, name="card").
    flat_options: list[dict] = []
    for opt in raw_options:
        if not isinstance(opt, dict):
            continue
        if opt.get("type") == 1 and isinstance(opt.get("name"), str):
            action = opt["name"].strip().lower()
            for sub in opt.get("options") or ():
                if isinstance(sub, dict):
                    flat_options.append(sub)
        else:
            flat_options.append(opt)

    for opt in flat_options:
        opt_name = opt.get("name")
        opt_val = opt.get("value")
        if opt_name == "action" and isinstance(opt_val, str) and opt_val.strip():
            action = opt_val.strip().lower()
        elif opt_name == "query" and isinstance(opt_val, str):
            query = opt_val.strip()
        elif opt_name == "max_confidence" and isinstance(opt_val, (int, float)) and not isinstance(opt_val, bool):
            max_conf = max(0.0, min(1.0, float(opt_val)))
        elif opt_name == "month" and isinstance(opt_val, str):
            month_raw = opt_val.strip()
        elif opt_name == "n" and not isinstance(opt_val, bool):
            limit_raw = opt_val
        elif opt_name == "size" and isinstance(opt_val, str):
            size_raw = opt_val.strip()

    if action == "card":
        effective_month = month_raw or (query if query else None)
        try:
            month_str, _start, _end, _label = parse_card_month(effective_month)
            limit_val = parse_card_limit(limit_raw, default=DEFAULT_CARD_LIMIT)
            size_name, _dims = parse_card_size(size_raw)
        except ValueError as err:
            return _ephemeral(f"Invalid card option: {err}")
        token = payload.get("token")
        if not isinstance(token, str) or not token:
            return _ephemeral("couldn't open that reply. try /contributor action:card again.")
        threading.Thread(
            target=_finish_contributor_card,
            args=(config, store, token, application_id),
            kwargs={"month": month_str, "limit": limit_val, "size": size_name},
            name="contributor-card",
            daemon=True,
        ).start()
        return {"type": 5, "data": {"flags": _EPHEMERAL}}

    if action == "candidates":
        return _ephemeral(format_low_confidence_candidates(store, max_score=max_conf))
    if action == "refresh":
        token = payload.get("token")
        if not isinstance(token, str) or not token:
            return _ephemeral("couldn't open that reply. try /contributor refresh again.")
        threading.Thread(
            target=_finish_contributor_refresh,
            args=(config, store, token, application_id),
            name="contributor-refresh",
            daemon=True,
        ).start()
        return {"type": 5, "data": {"flags": _EPHEMERAL}}
    if not query:
        return _ephemeral(
            "Provide `query` (Discord ID, @mention, Discord username, or GitHub login), "
            "run `/contributor action:candidates`, or run `/contributor action:card [month:YYYY-MM]`."
        )
    return _ephemeral(format_contributor_lookup(store, config.github_repository, query))


def _finish_contributor_card(
    config: Config,
    store: Store,
    interaction_token: str,
    application_id: str,
    *,
    month: str,
    limit: int = 8,
    size: str = "portrait",
) -> None:
    from aria.engagement.card import generate_monthly_contributors_card
    from aria.pr_review.reviews import discord_safe, redact_secrets

    files: list[tuple[str, bytes, str]] | None = None
    try:
        data, png_bytes, filename = generate_monthly_contributors_card(
            store,
            repository=config.github_repository,
            month=month,
            limit=limit,
            size=size,
            role_names=config.role_names,
        )
        if data.contributors:
            raw_content = (
                f"LiteLLM Top Contributors · {data.month_label} "
                f"(top {len(data.contributors)}, {data.total_merged_prs} merged PRs across "
                f"{data.total_contributors} contributors)"
            )
        else:
            raw_content = (
                f"LiteLLM Top Contributors · {data.month_label} "
                "(no merged human PRs recorded for this month)"
            )
        content = discord_safe(redact_secrets(raw_content))
        files = [(filename, png_bytes, "image/png")]
    except Exception:
        logging.exception("/contributor card failed for month=%s", month)
        content = "couldn't render the monthly contributor card right now. check logs and try again."
    try:
        edit_original_interaction(
            application_id,
            interaction_token,
            {
                "content": content,
                "flags": _EPHEMERAL,
                "allowed_mentions": {"parse": []},
            },
            files=files,
        )
    except Exception:
        logging.exception("Could not send the /contributor card follow-up")


def _finish_contributor_refresh(
    config: Config,
    store: Store,
    interaction_token: str,
    application_id: str,
) -> None:
    from aria.engagement.contributors import (
        backfill_contributors_from_history,
        purge_invalid_inferred_mappings,
        refresh_contributor_metrics,
    )
    from aria.engagement.weekly import fetch_org_public_members

    try:
        repo = (config.github_repository or "").strip()
        org = repo.split("/", 1)[0].strip() if "/" in repo else ""
        org_members = (
            fetch_org_public_members(org, config.effective_github_token)
            if org and config.effective_github_token
            else frozenset()
        )
        purged = purge_invalid_inferred_mappings(store, config, org_members)
        bf = backfill_contributors_from_history(config, store, org_members=org_members)
        mr = refresh_contributor_metrics(config, store)
        names_resolved = int(mr.get("names_resolved") or 0)
        names_left = int(mr.get("names_left_server") or 0)
        names_part = (
            f" ({names_left} left server)" if names_left > 0 else ""
        )
        purged_total = purged + int(bf.get("purged_invalid") or 0)
        purged_line = (
            f"- Purged invalid inferred mappings: **{purged_total}**\n"
            if purged_total > 0
            else ""
        )
        content = (
            f"**Contributor identity & metrics refresh finished**\n"
            f"{purged_line}"
            f"- History backfill: scanned **{bf['users_scanned']}** users, "
            f"accepted **{bf['inferred_accepted']}** inferred mappings, "
            f"recorded **{bf['candidates_recorded']}** candidates\n"
            f"- Discord names resolved: **{names_resolved}**{names_part}\n"
            f"- Metrics refreshed: **{mr['refreshed']}** contributors (skipped: {mr['skipped']})"
        )
    except Exception:
        logging.exception("/contributor refresh failed")
        content = "contributor refresh hit an unexpected error. check logs and try again."
    try:
        edit_original_interaction(application_id, interaction_token, {
            "content": content,
            "flags": _EPHEMERAL,
            "allowed_mentions": {"parse": []},
        })
    except Exception:
        logging.exception("Could not send the /contributor refresh follow-up")


def _resolved_identity_for_discord(config: Config, store: Store, discord_id: str) -> dict | None:
    link = store.link_for_discord(discord_id)
    if link:
        return link
    if hasattr(store, "get_contributor_by_discord"):
        contrib = store.get_contributor_by_discord(discord_id)
        if contrib and contrib.get("github_login") and contrib.get("mapping_source") in {"verified_oauth", "manual", "inferred"}:
            return {
                "discord_id": discord_id,
                "github_login": contrib["github_login"],
                "github_user_id": contrib.get("github_id"),
            }
    matched = store.confirmed_match_for_discord(discord_id)
    if matched:
        return {
            "discord_id": discord_id,
            "github_login": matched["github_login"],
            "github_user_id": matched.get("github_user_id"),
        }
    for login, mapped_id in (config.github_discord_map or {}).items():
        if mapped_id == discord_id:
            return {"discord_id": discord_id, "github_login": login, "github_user_id": None}
    return None


def _my_prs(
    config: Config,
    store: Store,
    discord_id: str,
    interaction_token: object,
    application_id: str = "",
) -> dict:
    link = _resolved_identity_for_discord(config, store, discord_id)
    if not link:
        if config.github_oauth_enabled:
            return _ephemeral("your github isn't linked yet. run /link-github to connect it.")
        return _ephemeral("couldn't match your discord account to a merged litellm github contributor yet.")
    if not isinstance(interaction_token, str):
        return _ephemeral("couldn't open that reply. try /my-prs again.")
    resolved_app_id = application_id or (config.discord_application_id or "")
    threading.Thread(
        target=_finish_my_prs,
        args=(config, store, link, interaction_token, resolved_app_id),
        name="my-prs",
        daemon=True,
    ).start()
    return {"type": 5, "data": {"flags": _EPHEMERAL}}


def _finish_my_prs(
    config: Config,
    store: Store,
    link: dict,
    interaction_token: str,
    application_id: str = "",
) -> None:
    try:
        content = my_prs_content(config, store, link)
    except Exception:
        logging.exception("my-prs failed for discord user %s", link.get("discord_id"))
        content = "couldn't load your prs just now. try again in a minute."
    try:
        edit_original_interaction(application_id or (config.discord_application_id or ""), interaction_token, {
            "content": content,
            "allowed_mentions": {"parse": []},
        })
    except Exception:
        logging.exception("Could not send the /my-prs follow-up")


def my_prs_content(config: Config, store: Store, link: dict) -> str:
    github_user_id = link.get("github_user_id")
    if isinstance(github_user_id, int) and github_user_id > 0:
        rows = store.pulls_for_author(config.github_repository, github_user_id)
    else:
        rows = store.pulls_for_author_login(config.github_repository, link["github_login"])
    models = [
        MergedPull(int(row["number"]), parse_time(row["merged_at"]), tuple(row["labels"]), tuple(row["files"]))
        for row in rows
    ]
    cached_count = store.get_author_merged_count(config.github_repository, link["github_login"])
    lifetime_count = int(cached_count["total_count"]) if cached_count is not None else None
    names = [
        config.role_names.get(key) or DEFAULT_ROLE_NAMES[key]
        for key in earned_role_keys(models, lifetime_merged_count=lifetime_count)
    ]
    open_prs: list[dict] = []
    open_total = None
    open_error = False
    try:
        items, open_total = fetch_open_pulls_for_author(
            config.github_repository, link["github_login"], config.effective_github_token,
        )
        for item in items[:8]:
            open_prs.append(_with_review(config, item))
    except (TransientAPIError, RuntimeError, ValueError):
        logging.warning("Open PR lookup failed for %s", link["github_login"])
        open_error = True
    merged_display_count = max(len(rows), lifetime_count or 0)
    return my_prs_text(
        link["github_login"], open_prs, open_total, merged_display_count, names, open_error=open_error,
    )


def _with_review(config: Config, item: dict) -> dict:
    try:
        pull = fetch_pull_request(config.github_repository, item["number"], config.effective_github_token)
        reviews = fetch_pull_reviews(config.github_repository, item["number"], config.effective_github_token)
        status = review_status(pull, reviews)
        title = pull.get("title") if isinstance(pull.get("title"), str) else item["title"]
    except (TransientAPIError, RuntimeError, ValueError):
        logging.warning("Review status for #%s is unavailable", item["number"])
        status = "review status unknown"
        title = item["title"]
    return {"number": item["number"], "title": title, "review_status": status}
