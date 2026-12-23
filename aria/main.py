import argparse
import json
import logging
import os
import signal
import threading
import time
import uuid

from aria.core.api import (
    fetch_channel,
    post_message,
    register_guild_commands,
)
from aria.engagement.backfill import backfill_merged_pulls
from aria.core.config import get_config, is_discord_id, load_dotenv
from aria.core.gateway import start_gateway, stop_gateway
from aria.core.interactions import (
    CONTRIBUTOR_SLASH_COMMANDS,
    LINKS_BACKFILL_SLASH_COMMANDS,
    MERGED_SLASH_COMMANDS,
    PR_BOARD_SLASH_COMMANDS,
    REVIEW_SLASH_COMMANDS,
    role_slash_commands,
)
from aria.integrations.discord_verify import verify_slash_commands
from aria.engagement.poller import poll_once, preview_roundup
from aria.integrations.pr_board import sync_pr_board
from aria.pr_review.lesson_ab_job import (
    LESSON_SLASH_COMMANDS,
    launch_scheduled_judge_calibration_background,
    launch_scheduled_lesson_ab_background,
)
from aria.pr_review.lesson_distiller import (
    lessons_enabled,
    log_weekly_lesson_digest_if_due,
    run_lesson_cycle,
    seed_candidate_lessons,
)
from aria.pr_review.review_feedback import (
    DEFAULT_FEEDBACK_POLL_SECONDS,
    FEEDBACK_SLASH_COMMANDS,
    flush_feedback_queue,
    is_lens_feedback_configured,
    poll_github_maintainer_feedback,
)
from aria.pr_review.review_job import poll_review_channels, recover_pending_reviews
from aria.pr_review.review_outcomes import (
    outcome_learning_enabled,
    poll_interval_seconds as outcome_poll_interval_seconds,
    poll_review_outcomes,
)
from aria.engagement.roles_sync import (
    has_pending_backfill,
    log_roles_daily_boot_status,
    rehydrate_grants_from_discord,
    run_daily_roles_if_due,
    run_roles_backfill_background,
)
from aria.core.internal_api import start_internal_api_if_configured, stop_internal_api_server
from aria.core.store import Store
from aria.core.server import start_http_server, stop_http_server
from aria.core.signatures import ed25519_public_key_ok
from aria.core.state import save_state
from aria.core.async_loop import shutdown_shared_loop
from aria.core.tracing import configure_litellm_tracing, disable_openai_agents_tracing, shutdown_tracing
from aria.engagement.weekly import (
    log_weekly_boot_status,
    post_weekly_if_due,
    run_weekly_repost_once,
    should_run_weekly_repost_once,
    weekly_repost_marker_path,
    weekly_schedule_status,
)


def moderator_channel(channel_id: str, token: str) -> dict:
    if not is_discord_id(channel_id):
        raise ValueError("The test channel must be a Discord channel ID")
    if not token:
        raise ValueError("Missing required environment variable: DISCORD_BOT_TOKEN")
    channel = fetch_channel(channel_id, token)
    if (
        channel.get("name") not in {"moderator-only", "moderators-only"}
        or channel.get("type") != 0
        or not is_discord_id(channel.get("guild_id"))
    ):
        raise ValueError("The test destination must be the #moderator-only or #moderators-only text channel")
    return channel


def send_test_message(channel_id: str, token: str) -> str:
    """Send one delivery test, without touching production config or state."""
    channel = moderator_channel(channel_id, token)
    receipt = post_message(channel_id, token, {
        "content": (
            "🧪 **LiteLLM contributor bot test**\n\n"
            "This is a delivery test for the contributor thank-you bot. "
            "No PRs are scanned or marked as thanked by this test."
        ),
        "allowed_mentions": {"parse": []},
        "nonce": uuid.uuid4().hex[:24],
        "enforce_nonce": True,
    })
    return f"https://discord.com/channels/{channel['guild_id']}/{channel_id}/{receipt['id']}"


def run_preview(config, channel_id=None):
    channel = moderator_channel(channel_id, config.discord_token) if channel_id else None
    report = preview_roundup(config)
    report_path = config.state_file + ".preview-report.json"
    save_state(report_path, report)
    if channel:
        payloads = [{"content": f"**Moderator preview (no pings)**\n{report['start']} to {report['end']}\n"
                     "Combines Discord PRs and new release-note contributors. Production history is unchanged.",
                     "nonce": uuid.uuid4().hex[:24], "enforce_nonce": True}] + report["messages"]
        if not report["contributors"]:
            payloads[0]["content"] += "\nNo eligible contributors in this window."
        candidate_rows = []
        for person in report["contributors"]:
            if person["discord_id"]:
                continue
            ids = sorted({evidence["discord_id"] for evidence in person["candidates"]}, key=int)
            if ids:
                suffix = f" (+{len(ids) - 15} more in the report)" if len(ids) > 15 else ""
                candidate_rows.append(f"- {person['github_login']}: " + ", ".join(f"<@{uid}> (`{uid}`)" for uid in ids[:15]) + suffix)
        if candidate_rows:
            heading = ("**Possible Discord matches - NOT confirmed (no pings)**\n"
                       "These members shared the PR links; they may not be the authors. "
                       "Confirm identity before adding a GITHUB_DISCORD_MAP entry.\n")
            content = heading
            for row in candidate_rows:
                if len((content + row).encode('utf-16-le')) // 2 > 1900:
                    payloads.append({"content": content})
                    content = heading
                content += row + "\n"
            payloads.append({"content": content})
        for payload in payloads:
            receipt = post_message(channel_id, config.discord_token,
                                   {**payload, "allowed_mentions": {"parse": [], "users": []}})
            print(f"Preview sent: https://discord.com/channels/{channel['guild_id']}/{channel_id}/{receipt['id']}")
        print(f"Contributor list and candidate Discord matches: {report_path}")
    else:
        print(json.dumps(report, indent=2))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="LiteLLM contributor thank-you bot")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--test-channel-id",
        metavar="ID",
        help="Send one unpinged test to #moderators-only and exit (only needs DISCORD_BOT_TOKEN)",
    )
    mode.add_argument("--preview", action="store_true", help="Print this week's preview and candidate Discord IDs; never post")
    mode.add_argument("--preview-channel-id", metavar="ID", help="Send a no-ping weekly preview to #moderator-only")
    mode.add_argument("--once", action="store_true", help="Collect once; publish only if the Friday roundup is due and enabled")
    mode.add_argument(
        "--backfill-merged-prs",
        action="store_true",
        help="Scan historical merged PRs and grant contributor roles to linked Discord users",
    )
    mode.add_argument(
        "--post-weekly-now",
        action="store_true",
        help="Post this week's contributor summary to ANNOUNCEMENTS_CHANNEL_ID right now and exit",
    )
    args = parser.parse_args(argv)
    load_dotenv()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S%z",
    )
    disable_openai_agents_tracing()
    configure_litellm_tracing()
    if args.test_channel_id is not None:
        url = send_test_message(args.test_channel_id, os.environ.get("DISCORD_BOT_TOKEN", "").strip())
        print(f"Test message sent: {url}")
        return

    config = get_config()
    if args.preview or args.preview_channel_id:
        run_preview(config, args.preview_channel_id)
        return
    if args.backfill_merged_prs:
        run_backfill(config)
        return
    if args.post_weekly_now:
        store = Store(config.roles_db_path)
        try:
            posted = post_weekly_if_due(config, store, force=True, via="cli")
        finally:
            store.close()
        if posted is None:
            raise SystemExit("Weekly summary was not posted (0 matched contributors or missing destination channel)")
        print("Weekly summary posted.")
        return
    if args.once:
        poll_once(config)
        if config.pr_review_enabled or config.pr_board_enabled or config.contributor_roles_enabled:
            store = Store(config.roles_db_path)
            try:
                _seed_lessons_on_startup(store)
                if config.pr_review_enabled:
                    poll_review_channels(config, store)
                if config.pr_board_enabled:
                    sync_pr_board(config, store)
                if config.contributor_roles_enabled:
                    run_daily_roles_if_due(config, store)
            finally:
                store.close()
        return
    server = start_contributor_roles(config)
    store = getattr(server, "store", None) if server is not None else None
    internal_api = start_internal_api_if_configured(config, store)
    if store is None and internal_api is not None:
        store = internal_api.store
    owned_store = None
    if store is None and config.weekly_repost_once:
        owned_store = Store(config.roles_db_path)
        store = owned_store
    _seed_lessons_on_startup(store)
    gateway = start_gateway(config, store)
    if internal_api is not None and gateway is not None and hasattr(gateway, "resolve_channel_name"):
        internal_api.set_channel_resolver(gateway.resolve_channel_name)
    stop_event = threading.Event()

    def stop(_signal_number: int, _frame: object) -> None:
        logging.info("Shutting down")
        stop_event.set()

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        _run_loop(config, stop_event, store, gateway)
    finally:
        stop_gateway(gateway)
        if internal_api is not None:
            stop_internal_api_server(internal_api)
        if server is not None:
            stop_http_server(server)
        if owned_store is not None:
            owned_store.close()
        shutdown_shared_loop()
        shutdown_tracing()


def _seed_lessons_on_startup(store: Store | None) -> None:
    """Seed candidate lessons idempotently on boot without failing startup."""
    if store is None or not lessons_enabled():
        return
    try:
        inserted = seed_candidate_lessons(store)
        if inserted:
            logging.info("Seeded %d candidate lesson(s) into SQLite", len(inserted))
    except Exception:
        logging.warning("Could not seed candidate lessons on startup", exc_info=True)


def run_backfill(config) -> None:
    if not config.effective_github_token:
        raise SystemExit("GITHUB_TOKEN or GITHUB_ACTOR_TOKEN is required for --backfill-merged-prs")
    backfill_merged_pulls(config)


def _gateway_available() -> bool:
    try:
        import importlib.util
        return importlib.util.find_spec("discord") is not None
    except Exception:
        return False


def start_contributor_roles(config):
    """Listen for GitHub webhooks and, when configured, Discord HTTP interactions.

    A Render web service sets PORT, so /health is served even while features are off.
    A failure here does not stop the weekly summary loop.
    """
    features = (
        config.contributor_roles_enabled
        or config.pr_review_enabled
        or config.pr_board_enabled
        or (config.merged_weekly_enabled and bool(config.discord_guild_id))
    )
    if not features and not os.environ.get("PORT", "").strip():
        return None
    server = None
    try:
        server = start_http_server(config)
    except OSError as error:
        logging.error("Contributor HTTP server failed to start: %s", error)
    commands = []
    if config.contributor_roles_enabled:
        commands.extend(role_slash_commands(config))
    if config.pr_review_enabled:
        commands.extend(REVIEW_SLASH_COMMANDS)
        if is_lens_feedback_configured():
            commands.extend(FEEDBACK_SLASH_COMMANDS)
            if lessons_enabled():
                commands.extend(LESSON_SLASH_COMMANDS)
    if config.merged_weekly_enabled and config.discord_guild_id:
        commands.extend(MERGED_SLASH_COMMANDS)
    if (config.contributor_roles_enabled or config.merged_weekly_enabled) and config.discord_guild_id:
        commands.extend(LINKS_BACKFILL_SLASH_COMMANDS)
    if config.discord_guild_id:
        commands.extend(CONTRIBUTOR_SLASH_COMMANDS)
    if config.pr_board_enabled and config.discord_guild_id:
        commands.extend(PR_BOARD_SLASH_COMMANDS)
    commands.extend(verify_slash_commands(config))
    # When discord.py is installed, gateway.py syncs guild commands via CommandTree on
    # connect. Skip the duplicate REST PUT here so startup does not trigger a Discord 429.
    if features and commands and config.discord_application_id and config.discord_guild_id and not _gateway_available():
        try:
            register_guild_commands(
                config.discord_application_id,
                config.discord_guild_id,
                config.discord_token,
                commands,
            )
            logging.info(
                "Registered slash commands in guild %s: %s",
                config.discord_guild_id,
                ", ".join(command["name"] for command in commands),
            )
        except Exception:
            logging.exception(
                "Could not register slash commands. Check DISCORD_APPLICATION_ID, "
                "that the bot invite includes applications.commands, and that the bot is in the server."
            )
    elif features and commands and not (config.discord_application_id and config.discord_guild_id) and not _gateway_available():
        logging.warning(
            "Skipping REST slash-command registration: DISCORD_APPLICATION_ID or DISCORD_GUILD_ID is unset"
        )
    if features and config.discord_public_key and not ed25519_public_key_ok(config.discord_public_key):
        logging.error(
            "DISCORD_PUBLIC_KEY is not a valid Ed25519 point. "
            "Discord interactions will be rejected until it is corrected."
        )
    if features and not config.effective_github_token:
        logging.warning(
            "GITHUB_TOKEN and GITHUB_ACTOR_TOKEN are unset. GitHub reads may hit anonymous 60/hr rate limits."
        )
    if config.pr_review_enabled:
        logging.info(
            "PR review agent is on for %s using %s. It only posts in Discord.",
            "all channels" if config.review_watch_all_channels else ", ".join(config.review_channel_ids),
            config.review_model,
        )
        if not config.kg_enabled:
            logging.info("LiteLLM codebase knowledge graph is disabled (KG_ENABLED=false).")
        else:
            logging.info(
                "LiteLLM codebase knowledge graph enabled (mode=%s, path=%s, refresh every %dh).",
                config.kg_build_mode,
                config.kg_db_path,
                config.kg_refresh_hours,
            )
    if config.e2e_sandbox_enabled:
        if not config.render_api_key:
            logging.warning(
                "E2E_SANDBOX_ENABLED=true but RENDER_API_KEY is unset; E2E PR sandbox testing is disabled."
            )
        else:
            logging.info(
                "E2E PR sandbox testing is on (plan=%s, max_concurrent=%d, snapshot=%s at %s UTC, sweep every %ds).",
                config.e2e_sandbox_plan,
                config.e2e_max_concurrent,
                config.e2e_snapshot_name,
                config.e2e_snapshot_time,
                config.e2e_sweep_interval_seconds,
            )
    repro_mode = (
        f"repro={config.support_repro_backend} (render_key={'set' if config.render_api_key else 'unset'}, max_runs={config.support_repro_max_runs})"
        if config.support_repro_enabled
        else "repro=disabled"
    )
    if config.support_agent_channel_ids:
        logging.info(
            "Support agent is on for allowlisted channels %s (KB refresh every %dh, %s).",
            ", ".join(config.support_agent_channel_ids),
            config.support_kb_refresh_hours,
            repro_mode,
        )
    elif config.support_agent_exclude_channel_ids:
        logging.info(
            "Support agent is on for all readable guild channels/threads except %s (KB refresh every %dh, %s).",
            ", ".join(config.support_agent_exclude_channel_ids),
            config.support_kb_refresh_hours,
            repro_mode,
        )
    else:
        logging.info(
            "Support agent is on for all readable guild channels/threads (KB refresh every %dh, %s).",
            config.support_kb_refresh_hours,
            repro_mode,
        )
    if config.spam_moderation_enabled:
        from aria.core.spam_moderation import resolve_spam_moderation_model

        logging.info(
            "Discord spam moderation is on (model=%s, max_warnings=%d, min_confidence=%.2f).",
            resolve_spam_moderation_model(config),
            config.spam_moderation_max_warnings,
            config.spam_moderation_min_confidence,
        )
    else:
        logging.info("Discord spam moderation is disabled (SPAM_MODERATION_ENABLED=false).")
    if config.contributor_roles_enabled:
        if not config.roles_announce_enabled:
            logging.info("Role announcements disabled (ROLES_ANNOUNCE_ENABLED=false); roles will be granted silently")
        elif not config.role_announcements_channel_id:
            logging.warning("ROLE_ANNOUNCEMENTS_CHANNEL_ID is unset; new roles will be granted without a #shipped post")
    return server


def _run_loop(config, stop_event: threading.Event, store=None, gateway=None) -> None:
    from aria.pr_review.e2e_sandbox import run_nightly_snapshot_if_due, sweep_leftover_sandboxes
    from aria.pr_review.kg_builder import refresh_knowledge_graph
    from aria.pr_review.pr_review_agent import poll_review_thread_commits, poll_review_thread_lifecycle
    from aria.support.support_agent import refresh_knowledge_base

    reviews = bool(config.pr_review_enabled and store is not None)
    kg_refresh_active = bool(config.pr_review_enabled and config.kg_enabled)
    e2e_active = bool(config.e2e_sandbox_active and store is not None)
    support_kb = store is not None
    weekly_watchdog = bool(config.merged_weekly_enabled and store is not None)
    weekly_repost_pending = bool(config.weekly_repost_once and store is not None)
    roles_daily = bool(config.contributor_roles_enabled and store is not None)
    pr_board_sync = False
    if not config.pr_board_enabled:
        logging.info(
            "Contributor PR board is disabled "
            "(set PR_BOARD_PROJECT_ID or PR_BOARD_OWNER + PR_BOARD_NUMBER to enable)."
        )
    elif not config.github_actor_token:
        logging.warning(
            "Contributor PR board is enabled but GITHUB_ACTOR_TOKEN is unset "
            "(requires 'project' scope); board sync is paused."
        )
    elif store is None:
        logging.error(
            "Contributor PR board is enabled but the HTTP server did not start, "
            "so board sync will not run"
        )
    else:
        pr_board_sync = True
        logging.info(
            "Contributor PR board sync active for %s (every %ds).",
            config.github_repository,
            config.pr_board_sync_seconds,
        )
    if config.contributor_roles_enabled:
        if store is None:
            logging.error(
                "Contributor roles are enabled but the HTTP server/store did not start, "
                "so daily contributor role runs will not execute"
            )
        else:
            log_roles_daily_boot_status(config, store)
    if config.merged_weekly_enabled:
        if store is not None:
            log_weekly_boot_status(config, store)
        else:
            logging.info("Weekly contributor summary: %s", weekly_schedule_status(config, store))
    if config.announcements_enabled:
        logging.info(
            "Legacy roundup poller (ANNOUNCEMENTS_ENABLED) is retired; "
            "weekly posts run only via the Friday %s %s summary scheduler.",
            config.merged_time, config.merged_timezone,
        )
    if not reviews and not support_kb and not weekly_watchdog and not weekly_repost_pending and not pr_board_sync and not roles_daily:
        if not config.announcements_enabled:
            logging.info("Automatic announcements are paused (ANNOUNCEMENTS_ENABLED=false).")
        stop_event.wait()
        return
    if config.pr_review_enabled and not reviews:
        logging.error("PR pre-review is enabled but the HTTP server did not start, so channel reviews will not run")
    if reviews and config.review_boot_recovery:
        try:
            # Resume only started-but-unposted reviews persisted in SQLite (no broad channel backfill).
            recover_pending_reviews(config, store, scan_channels=False)
        except Exception:
            logging.exception("Boot PR review recovery failed")
    first_tick = True
    next_board_sync = 0.0
    next_lifecycle_poll = 0.0
    next_commit_poll = 0.0
    next_feedback_poll = 0.0
    next_outcome_poll = 0.0
    next_kb_refresh = 0.0
    next_kg_refresh = 0.0
    next_e2e_sweep = 0.0
    next_contributor_metrics_refresh = 0.0
    boot_backfill_started = False
    github_crawl_started = False
    boot_weekly_repost_started = False
    grants_rehydrated = False
    while not stop_event.is_set():
        gateway_live = gateway is not None and gateway.connected.is_set()
        guild, loop = (
            gateway.current_guild_and_loop(config)
            if gateway is not None and hasattr(gateway, "current_guild_and_loop")
            else (None, None)
        )
        if reviews and gateway is None:
            try:
                poll_review_channels(config, store)
            except Exception:
                logging.exception("PR review poll failed")
        if reviews and time.monotonic() >= next_lifecycle_poll:
            next_lifecycle_poll = time.monotonic() + float(config.review_lifecycle_poll_seconds)
            try:
                poll_review_thread_lifecycle(config, store)
            except Exception:
                logging.exception("PR review thread lifecycle poll failed")
        if reviews and time.monotonic() >= next_commit_poll:
            next_commit_poll = time.monotonic() + float(config.review_commit_poll_seconds)
            try:
                poll_review_thread_commits(config, store)
            except Exception:
                logging.exception("PR review thread commit recheck poll failed")
        if reviews and time.monotonic() >= next_feedback_poll:
            next_feedback_poll = time.monotonic() + float(DEFAULT_FEEDBACK_POLL_SECONDS)
            try:
                if is_lens_feedback_configured():
                    poll_github_maintainer_feedback(config, store)
                    flush_feedback_queue(store, config=config)
            except Exception:
                logging.exception("PR review feedback poll/flush failed")
            try:
                run_lesson_cycle(config, store)
            except Exception:
                logging.exception("PR review lesson distillation cycle failed")
            try:
                launch_scheduled_judge_calibration_background(config, store)
            except Exception:
                logging.exception("PR review scheduled judge calibration launch failed")
            try:
                launch_scheduled_lesson_ab_background(config, store)
            except Exception:
                logging.exception("PR review scheduled lesson A/B launch failed")
            try:
                log_weekly_lesson_digest_if_due(store)
            except Exception:
                logging.exception("PR review weekly lesson digest failed")
        if reviews and time.monotonic() >= next_outcome_poll:
            next_outcome_poll = time.monotonic() + outcome_poll_interval_seconds()
            try:
                if outcome_learning_enabled() and is_lens_feedback_configured():
                    poll_review_outcomes(config, store)
            except Exception:
                logging.exception("PR review outcome learning poll failed")
        if support_kb and time.monotonic() >= next_kb_refresh:
            next_kb_refresh = time.monotonic() + 3600.0
            try:
                refresh_knowledge_base(config, store)
            except Exception:
                logging.exception("Support KB refresh failed")
        if kg_refresh_active and time.monotonic() >= next_kg_refresh:
            kg_interval = (
                3600.0
                if config.kg_build_mode == "local"
                else float(config.kg_refresh_hours) * 3600.0
            )
            next_kg_refresh = time.monotonic() + kg_interval
            try:
                refresh_knowledge_graph(config, background=True)
            except Exception:
                logging.exception("LiteLLM knowledge graph refresh scheduling failed")
        # Give a freshly started gateway one brief cycle to connect and use its
        # cached guild member list; thereafter run a 60s watchdog regardless so
        # a dead gateway or stopped tasks.loop can never silence scheduled jobs.
        if not (first_tick and gateway is not None and not gateway_live):
            repost_launched = False
            if weekly_repost_pending and not boot_weekly_repost_started:
                boot_weekly_repost_started = True
                if should_run_weekly_repost_once(config, store):
                    repost_launched = True
                    threading.Thread(
                        target=_run_boot_weekly_repost,
                        args=(config, store, guild, loop),
                        name="weekly-repost-once",
                        daemon=True,
                    ).start()
                else:
                    logging.info(
                        "Weekly one-shot repost for %s already completed (marker exists at %s); skipping",
                        config.weekly_repost_once,
                        weekly_repost_marker_path(config, store, config.weekly_repost_once),
                    )
            if weekly_watchdog and not repost_launched:
                try:
                    post_weekly_if_due(config, store, guild=guild, loop=loop)
                except Exception:
                    logging.exception("Weekly merge summary watchdog check failed")
            if roles_daily:
                if not grants_rehydrated:
                    try:
                        if rehydrate_grants_from_discord(config, store, guild=guild, loop=loop) is not None:
                            grants_rehydrated = True
                    except Exception:
                        logging.exception("Boot contributor role grant rehydration failed")
                if not boot_backfill_started and has_pending_backfill(config, store):
                    boot_backfill_started = True
                    logging.info(
                        "Starting resumable background contributor roles backfill "
                        "(ROLES_BACKFILL_ON_BOOT=%s)",
                        config.roles_backfill_on_boot,
                    )
                    threading.Thread(
                        target=_run_boot_backfill,
                        args=(config, store, guild, loop),
                        name="roles-boot-backfill",
                        daemon=True,
                    ).start()
                try:
                    run_daily_roles_if_due(config, store, guild=guild, loop=loop)
                except Exception:
                    logging.exception("Daily contributor roles watchdog check failed")
        if pr_board_sync and time.monotonic() >= next_board_sync:
            next_board_sync = time.monotonic() + float(config.pr_board_sync_seconds)
            try:
                sync_pr_board(config, store)
            except Exception:
                logging.exception("Contributor PR board sync failed")
        if store is not None and not github_crawl_started and config.effective_github_token:
            github_crawl_started = True
            from aria.engagement.github_crawl import run_github_crawl_background_loop

            threading.Thread(
                target=run_github_crawl_background_loop,
                args=(config, store, stop_event),
                name="contributor-github-crawl",
                daemon=True,
            ).start()
        if store is not None and time.monotonic() >= next_contributor_metrics_refresh:
            next_contributor_metrics_refresh = time.monotonic() + float(config.contributor_metrics_refresh_seconds)
            try:
                from aria.engagement.contributors import refresh_contributor_metrics

                refresh_contributor_metrics(config, store, guild=guild, loop=loop)
            except Exception:
                logging.exception("Contributor metrics refresh failed")
        if e2e_active:
            if time.monotonic() >= next_e2e_sweep:
                next_e2e_sweep = time.monotonic() + float(config.e2e_sweep_interval_seconds)
                try:
                    sweep_leftover_sandboxes(config)
                except Exception:
                    logging.exception("E2E leftover sandbox sweep failed")
            try:
                run_nightly_snapshot_if_due(config, store, background=True)
            except Exception:
                logging.exception("E2E nightly snapshot check failed")
        delay = float(config.poll_interval_seconds)
        if reviews:
            delay = min(delay, max(1.0, next_commit_poll - time.monotonic()))
        if weekly_watchdog or weekly_repost_pending or roles_daily or e2e_active:
            delay = min(delay, 60.0)
        if pr_board_sync:
            delay = min(delay, max(1.0, next_board_sync - time.monotonic()))
        first_tick = False
        stop_event.wait(delay)


def _run_boot_backfill(config, store, guild=None, loop=None, stop_event: threading.Event | None = None) -> None:
    try:
        run_roles_backfill_background(
            config,
            store,
            guild=guild,
            loop=loop,
            stop_event=stop_event,
        )
    except Exception:
        logging.exception("Boot contributor roles backfill failed")


def _run_boot_weekly_repost(config, store, guild=None, loop=None) -> None:
    try:
        run_weekly_repost_once(
            config,
            store,
            guild=guild,
            loop=loop,
            once_per_boot=True,
        )
    except Exception:
        logging.exception("Boot one-shot weekly repost failed")
