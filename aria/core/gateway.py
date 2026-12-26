"""Discord gateway so the bot shows online and receives messages and slash commands.

discord.py is imported lazily. Without it the process keeps using REST and stays
offline. GitHub webhooks and OAuth stay on the HTTP server. Leave the
Interactions Endpoint URL empty to deliver slash commands here. If that URL is
set, Discord sends interactions to HTTP instead, and that handler still works.

Guild slash commands are registered on a discord.py CommandTree and synced to
the guild on connect, so they show up in channels and in threads. An empty tree
is never synced, because that would wipe commands already registered over REST.
"""

import asyncio
import logging
import threading
from typing import Literal

from aria.core.config import Config, is_discord_id
from aria.core.insights import (
    record_channel_update_event,
    record_gateway_ready,
    record_member_count_snapshot,
    record_member_join_event,
    record_member_remove_event,
    record_message_event,
    target_guild_id,
)
from aria.engagement.engagement_agent import run_daily_roles, run_weekly_summary
from aria.core.interactions import (
    CONTRIBUTOR_SLASH_COMMANDS,
    LINKS_BACKFILL_SLASH_COMMANDS,
    MERGED_SLASH_COMMANDS,
    PR_BOARD_SLASH_COMMANDS,
    PR_LINK_SLASH_COMMANDS,
    REVIEW_SLASH_COMMANDS,
    handle_interaction,
    role_slash_commands,
)
from aria.integrations.discord_verify import (
    GRANDFATHER_SLASH_COMMANDS,
    VERIFY_PANEL_SLASH_COMMANDS,
    assign_unverified_role_on_join,
    record_verification_join_event,
    record_verification_leave_event,
    verify_slash_commands,
)
from aria.engagement.contributors import process_discord_message_for_identity
from aria.engagement.links_backfill import record_pr_links_from_message
from aria.engagement.matcher import record_recent_poster
from aria.core.message_router import (
    is_review_channel_allowed,
    record_channel_message,
    route_and_dispatch_message,
)
from aria.pr_review.pr_link import handle_pr_link_request, is_pr_link_request
from aria.pr_review.pr_review_agent import handle_thread_followup
from aria.pr_review.release_watch import handle_release_watch_request, is_release_watch_request
from aria.pr_review.review_job import is_thread_review_request
from aria.pr_review.lesson_ab_job import LESSON_SLASH_COMMANDS
from aria.pr_review.lesson_distiller import lessons_enabled
from aria.pr_review.review_feedback import (
    FEEDBACK_SLASH_COMMANDS,
    handle_reaction_feedback,
    is_lens_feedback_configured,
)
from aria.engagement.roles_sync import log_roles_daily_boot_status, rehydrate_grants_from_discord
from aria.core.spam_moderation import moderate_discord_message
from aria.core.store import Store
from aria.support.support_agent import is_support_channel_allowed
from aria.engagement.weekly import log_weekly_boot_status, run_weekly_repost_once


DEFAULT_BOT_STATUS_TEXT = "skedaddling 🏃‍♂️"
ROTATING_BOT_STATUSES = (
    DEFAULT_BOT_STATUS_TEXT,
    "squinting at diffs 👀",
    "herding pull requests 🐑",
    "cheering on contributors 🎉",
    "chasing green checks ✅",
)
BOT_STATUS_ROTATE_MINUTES = 15
THREAD_CHANNEL_TYPES = {10, 11, 12}

# Interaction channel objects for threads omit fields discord.py's Thread
# constructor requires. Filling them is what lets a slash command in a thread
# finish parsing instead of being dropped before our handler runs.
_THREAD_STUB_METADATA = {
    "archived": False,
    "auto_archive_duration": 1440,
    "archive_timestamp": "2020-01-01T00:00:00.000000+00:00",
}
_patched = False


class Gateway:
    def __init__(self):
        self.connected = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self.client = None
        self._commands_synced = False
        self._weekly_task = None
        self._status_task = None
        self._insights_task = None
        self._members_intent_override: bool | None = None

    def start(self, config: Config, store: Store | None) -> None:
        self._thread = threading.Thread(
            target=self._run,
            args=(config, store),
            name="discord-gateway",
            daemon=True,
        )
        self._thread.start()

    def current_guild_and_loop(self, config: Config):
        """Return ``(guild, loop)`` when the gateway is connected, else ``(None, None)``."""
        if not self.connected.is_set():
            return None, None
        client, loop = self.client, self.loop
        if client is None or loop is None or not loop.is_running():
            return None, None
        guild = None
        if config.discord_guild_id and hasattr(client, "get_guild"):
            try:
                guild = client.get_guild(int(config.discord_guild_id))
            except (TypeError, ValueError):
                guild = None
        return guild, loop

    def resolve_channel_name(self, guild_id: str, channel_id: str) -> str | None:
        """Resolve a live channel or thread name from the gateway cache, if connected."""
        if not self.connected.is_set():
            return None
        client = self.client
        if client is None or not hasattr(client, "get_guild"):
            return None
        try:
            guild = client.get_guild(int(guild_id))
            if guild is None:
                return None
            channel = guild.get_channel(int(channel_id)) if hasattr(guild, "get_channel") else None
            if channel is None and hasattr(guild, "get_thread"):
                channel = guild.get_thread(int(channel_id))
        except (TypeError, ValueError):
            return None
        name = getattr(channel, "name", None) if channel is not None else None
        return str(name) if name else None

    def stop(self) -> None:
        self._stop.set()
        client, loop = self.client, self.loop
        if client is not None and loop is not None and loop.is_running():
            future = asyncio.run_coroutine_threadsafe(client.close(), loop)
            try:
                future.result(timeout=3)
            except Exception:
                logging.warning("Discord gateway close timed out")
        if self._thread is not None:
            self._thread.join(timeout=3)

    def _run(self, config: Config, store: Store | None) -> None:
        try:
            discord = _load_discord()
        except ImportError:
            logging.warning(
                "discord.py is not installed, so the bot stays offline and uses REST. "
                "pip install -r requirements.txt to show it online."
            )
            return
        privileged_error = getattr(discord, "PrivilegedIntentsRequired", None)
        self._members_intent_override = None
        backoff = 5.0
        while not self._stop.is_set():
            had_connected = False
            effective_members = (
                bool(config.discord_members_intent)
                if self._members_intent_override is None
                else bool(self._members_intent_override)
            )
            try:
                had_connected = asyncio.run(self._serve(discord, config, store))
            except Exception as err:
                if (
                    privileged_error is not None
                    and isinstance(err, privileged_error)
                    and effective_members
                ):
                    logging.warning(
                        "Discord rejected privileged Server Members Intent (%s); "
                        "retrying gateway with members intent disabled. "
                        "Member joins and leaves will show as unavailable.",
                        err,
                    )
                    self._members_intent_override = False
                    backoff = 1.0
                else:
                    logging.exception("Discord gateway stopped unexpectedly")
            finally:
                self.connected.clear()
                self.client = None
                self.loop = None
                self._weekly_task = None
                self._status_task = None
                self._insights_task = None
            if self._stop.is_set():
                return
            if had_connected:
                backoff = 5.0
            logging.warning(
                "Discord gateway session ended unexpectedly; reconnecting in %.0fs",
                backoff,
            )
            if self._stop.wait(backoff):
                return
            backoff = min(backoff * 2.0, 60.0)

    async def _serve(self, discord, config: Config, store: Store | None) -> bool:
        install_gateway_patches(discord)
        effective_members = (
            bool(config.discord_members_intent)
            if self._members_intent_override is None
            else bool(self._members_intent_override)
        )
        intents = build_intents(discord, members=effective_members)
        # Bound discord.py's in-memory message cache (default is 1000 full Message objects)
        # to reduce steady-state RAM on 512 MiB workers.
        client = discord.Client(intents=intents, max_messages=100)
        self.client = client
        self._commands_synced = False
        had_connected = False
        tree = _bind_command_tree(discord, client, config, store)

        @client.event
        async def on_ready():
            nonlocal had_connected
            had_connected = True
            text = status_texts(config)[0]
            await client.change_presence(
                status=discord.Status.online,
                activity=status_activity(discord, text),
            )
            self.connected.set()
            guild_info = ""
            if config.discord_guild_id and hasattr(client, "get_guild"):
                try:
                    ready_guild = client.get_guild(int(config.discord_guild_id))
                except (TypeError, ValueError):
                    ready_guild = None
                if ready_guild is not None:
                    guild_info = (
                        f", guild={config.discord_guild_id} "
                        f"cached_members={len(getattr(ready_guild, 'members', ()) or ())}"
                        f"/{getattr(ready_guild, 'member_count', '?')} "
                        f"chunked={getattr(ready_guild, 'chunked', False)}"
                    )
            logging.info(
                "Discord gateway connected as %s, status %s, members_intent=%s%s",
                client.user,
                text,
                effective_members,
                guild_info,
            )
            if config.discord_unverified_role_id and not effective_members:
                logging.warning(
                    "DISCORD_UNVERIFIED_ROLE_ID is configured, but Server Members Intent is disabled; "
                    "on_member_join will not fire until Server Members Intent is enabled in the Discord "
                    "Developer Portal and DISCORD_MEMBERS_INTENT is not false."
                )
            insights_guild = None
            insights_gid = target_guild_id(config)
            if hasattr(client, "get_guild"):
                try:
                    insights_guild = client.get_guild(int(insights_gid))
                except (TypeError, ValueError):
                    insights_guild = None
            try:
                await asyncio.to_thread(
                    record_gateway_ready,
                    config,
                    store,
                    guild=insights_guild,
                    members_intent=effective_members,
                    guild_messages_intent=bool(getattr(intents, "guild_messages", True)),
                    guilds_intent=bool(getattr(intents, "guilds", True)),
                )
            except Exception:
                logging.exception("Could not initialize Discord insights on gateway ready")
            if self._weekly_task is None or not self._weekly_task.is_running():
                self._weekly_task = _start_weekly_task(discord, client, config, store)
            if self._status_task is None or not self._status_task.is_running():
                self._status_task = _start_status_rotation_task(discord, client, config)
            if self._insights_task is None or not self._insights_task.is_running():
                self._insights_task = _start_insights_snapshot_task(client, config, store)
            if self._commands_synced or self._stop.is_set():
                return

            async def _sync_commands() -> None:
                try:
                    synced = await sync_guild_commands(tree, discord, config)
                except Exception:
                    logging.exception(
                        "Could not sync slash commands to guild %s. "
                        "Commands registered over REST stay in place.",
                        config.discord_guild_id,
                    )
                    return
                if synced:
                    self._commands_synced = True

            asyncio.create_task(_sync_commands())

        @client.event
        async def on_disconnect():
            self.connected.clear()

        @client.event
        async def on_member_join(member):
            if self._stop.is_set():
                return
            if store is not None:
                try:
                    await asyncio.to_thread(record_member_join_event, config, store, member)
                except Exception:
                    logging.exception("Could not record member join for insights")
            unverified_result = None
            if config.discord_unverified_role_id:
                try:
                    unverified_result = await asyncio.to_thread(assign_unverified_role_on_join, config, member)
                except Exception:
                    logging.exception("Could not assign Unverified role on member join")
            if store is not None:
                try:
                    await asyncio.to_thread(
                        record_verification_join_event,
                        config,
                        store,
                        member,
                        unverified_result=unverified_result,
                    )
                except Exception:
                    logging.exception("Could not record member join for verification funnel")

        @client.event
        async def on_raw_member_remove(payload):
            if self._stop.is_set() or store is None:
                return
            guild_id = getattr(payload, "guild_id", None)
            if guild_id is None:
                return
            member_count = None
            if hasattr(client, "get_guild"):
                try:
                    guild = client.get_guild(int(guild_id))
                    raw_count = getattr(guild, "member_count", None) if guild is not None else None
                    if not isinstance(raw_count, bool) and isinstance(raw_count, int) and raw_count >= 0:
                        member_count = raw_count
                except (TypeError, ValueError):
                    member_count = None
            try:
                await asyncio.to_thread(
                    record_member_remove_event,
                    config,
                    store,
                    guild_id=str(guild_id),
                    user=getattr(payload, "user", None),
                    member_count=member_count,
                )
            except Exception:
                logging.exception("Could not record member leave for insights")
            try:
                await asyncio.to_thread(
                    record_verification_leave_event,
                    config,
                    store,
                    guild_id=str(guild_id),
                    user=getattr(payload, "user", None),
                )
            except Exception:
                logging.exception("Could not record member leave for verification funnel")

        @client.event
        async def on_guild_channel_create(channel):
            if self._stop.is_set() or store is None:
                return
            try:
                await asyncio.to_thread(record_channel_update_event, config, store, channel)
            except Exception:
                logging.exception("Could not record created channel name for insights")

        @client.event
        async def on_guild_channel_update(_before, after):
            if self._stop.is_set() or store is None:
                return
            try:
                await asyncio.to_thread(record_channel_update_event, config, store, after)
            except Exception:
                logging.exception("Could not record updated channel name for insights")

        @client.event
        async def on_message(message):
            if self._stop.is_set() or message.guild is None:
                return
            bot_uid = str(client.user.id) if getattr(client, "user", None) and getattr(client.user, "id", None) else None
            try:
                payload = _message_payload(message, loop=self.loop, bot_user_id=bot_uid)
            except Exception:
                logging.exception("Could not read a Discord message")
                return
            channel_name = getattr(message.channel, "name", "") or ""
            payload["channel_name"] = channel_name
            channel_type = channel_type_value(getattr(message.channel, "type", None))
            if message.author.bot or getattr(message, "webhook_id", None):
                if channel_type in {0, 5} or channel_type in THREAD_CHANNEL_TYPES:
                    record_channel_message(payload["channel_id"], payload)
                return
            if await _maybe_moderate_message(config, store, message):
                return
            if channel_type in {0, 5} or channel_type in THREAD_CHANNEL_TYPES:
                record_channel_message(payload["channel_id"], payload)
            record_recent_poster(str(message.guild.id), str(message.author.id))
            if store is not None:
                try:
                    record_message_event(config, store, message)
                except Exception:
                    logging.exception("Could not record message stats for insights")
                try:
                    store.note_member_activity(str(message.author.id), str(message.id))
                except Exception:
                    logging.exception("Could not update member identity activity marker")
                try:
                    raw_embeds = [
                        {"url": getattr(embed, "url", "") or ""}
                        for embed in (getattr(message, "embeds", None) or ())
                    ]
                    record_pr_links_from_message(
                        store,
                        config.github_repository,
                        discord_id=str(message.author.id),
                        message_id=str(message.id),
                        content=getattr(message, "content", "") or "",
                        ts=getattr(message, "created_at", None),
                        embeds=raw_embeds,
                        channel_id=str(payload.get("channel_id") or ""),
                    )
                except Exception:
                    logging.exception("Could not record PR link poster from message")
                try:
                    raw_embeds = [
                        {
                            "url": getattr(embed, "url", "") or "",
                            "title": getattr(embed, "title", "") or "",
                            "description": getattr(embed, "description", "") or "",
                        }
                        for embed in (getattr(message, "embeds", None) or ())
                    ]
                    process_discord_message_for_identity(
                        config,
                        store,
                        guild_id=str(message.guild.id),
                        discord_user_id=str(message.author.id),
                        username=str(getattr(message.author, "name", "") or ""),
                        display_name=str(
                            getattr(message.author, "global_name", None)
                            or getattr(message.author, "display_name", "")
                            or ""
                        ),
                        nick=str(getattr(message.author, "nick", "") or ""),
                        message_id=str(message.id),
                        channel_id=str(payload.get("channel_id") or ""),
                        content=getattr(message, "content", "") or "",
                        embeds=raw_embeds,
                        is_reply=bool(getattr(message, "reference", None)),
                        created_at=getattr(message, "created_at", None),
                        background=True,
                    )
                except Exception:
                    logging.exception("Could not record contributor identity signal from message")
            is_thread = channel_type in THREAD_CHANNEL_TYPES
            if not is_thread and store is not None:
                is_thread = await asyncio.to_thread(message_is_thread, message, store)
            payload["is_thread"] = bool(is_thread)
            await asyncio.to_thread(
                _dispatch_gateway_message,
                config,
                store,
                payload,
                is_thread=is_thread,
                channel_type=channel_type,
            )

        @client.event
        async def on_raw_reaction_add(payload):
            if self._stop.is_set() or store is None or not config.pr_review_enabled:
                return
            if getattr(payload, "guild_id", None) is None:
                return
            member = getattr(payload, "member", None)
            if member is not None and getattr(member, "bot", False):
                return
            bot_uid = (
                str(client.user.id)
                if getattr(client, "user", None) and getattr(client.user, "id", None)
                else None
            )
            guild = None
            if hasattr(client, "get_guild"):
                try:
                    guild = client.get_guild(int(payload.guild_id))
                except (TypeError, ValueError):
                    guild = None
            role_ids = [
                str(getattr(role, "id", role))
                for role in (getattr(member, "roles", None) or ())
                if getattr(role, "id", role) is not None
            ]
            emoji_obj = getattr(payload, "emoji", None)
            emoji_name = str(getattr(emoji_obj, "name", None) or emoji_obj or "")
            event = {
                "guild_id": str(payload.guild_id),
                "channel_id": str(getattr(payload, "channel_id", "") or ""),
                "message_id": str(getattr(payload, "message_id", "") or ""),
                "user_id": str(getattr(payload, "user_id", "") or ""),
                "user_bot": bool(getattr(member, "bot", False)) if member is not None else False,
                "username": str(getattr(member, "name", "") or "") if member is not None else "",
                "role_ids": role_ids,
                "emoji": emoji_name,
                "bot_user_id": bot_uid,
                "_guild": guild,
            }
            _start_worker(handle_reaction_feedback, (config, store, event), "review-reaction-feedback")

        @client.event
        async def on_interaction(interaction):
            # The command tree answers commands it knows. This covers a command
            # that arrived before the tree had it, or a REST-only command.
            if interaction.type != discord.InteractionType.application_command:
                return
            data = interaction.data or {}
            name = data.get("name") if isinstance(data, dict) else None
            if tree_handles(tree, name, interaction.guild_id):
                return
            await _dispatch_command(discord, interaction, config, store, client=client)

        self.loop = asyncio.get_running_loop()
        if self._stop.is_set():
            return had_connected
        try:
            await client.start(config.discord_token)
        finally:
            for task in (self._weekly_task, self._status_task, self._insights_task):
                if task is not None and task.is_running():
                    task.cancel()
        return had_connected


def status_texts(config: Config) -> tuple[str, ...]:
    """Custom status line(s) for Discord presence. First entry is used on connect."""
    primary = (getattr(config, "bot_status_text", "") or DEFAULT_BOT_STATUS_TEXT).strip()[:128]
    if not getattr(config, "bot_status_rotate", False):
        return (primary,)
    seen = {primary}
    ordered = [primary]
    for candidate in ROTATING_BOT_STATUSES:
        if candidate not in seen:
            seen.add(candidate)
            ordered.append(candidate)
    return tuple(ordered)


def status_activity(discord, text: str):
    """Build a Discord CustomActivity for the bot's presence."""
    return discord.CustomActivity(name=text)


def _start_status_rotation_task(discord, client, config: Config):
    """Optionally rotate through fun custom statuses when BOT_STATUS_ROTATE=true."""
    statuses = status_texts(config)
    if len(statuses) <= 1:
        return None
    from discord.ext import tasks

    index = {"value": 0}

    @tasks.loop(minutes=BOT_STATUS_ROTATE_MINUTES)
    async def rotate_status():
        try:
            index["value"] = (index["value"] + 1) % len(statuses)
            text = statuses[index["value"]]
            await client.change_presence(
                status=discord.Status.online,
                activity=status_activity(discord, text),
            )
        except Exception:
            logging.exception("Discord status rotation tick failed")

    @rotate_status.before_loop
    async def wait_until_ready():
        await client.wait_until_ready()

    try:
        rotate_status.start()
        return rotate_status
    except Exception:
        logging.exception("Could not start Discord status rotation")
        return None


def _start_insights_snapshot_task(client, config: Config, store: Store | None):
    """Take hourly member-count snapshots so every UTC day records a guild count."""
    if store is None:
        return None
    try:
        from discord.ext import tasks
    except ImportError:
        return None

    gid = target_guild_id(config)

    @tasks.loop(minutes=60)
    async def snapshot_member_count():
        guild = None
        if hasattr(client, "get_guild"):
            try:
                guild = client.get_guild(int(gid))
            except (TypeError, ValueError):
                guild = None
        if guild is None:
            return
        try:
            await asyncio.to_thread(record_member_count_snapshot, store, gid, guild)
        except Exception:
            logging.exception("Discord insights member-count snapshot tick failed")

    @snapshot_member_count.before_loop
    async def wait_until_ready():
        await client.wait_until_ready()

    try:
        snapshot_member_count.start()
        return snapshot_member_count
    except Exception:
        logging.exception("Could not start Discord insights snapshot task")
        return None


def _start_weekly_task(discord, client, config, store):
    """Check every 60s so Render restarts before or after scheduled runs never miss or double-post."""
    roles_daily = bool(config.contributor_roles_enabled)
    weekly_repost = bool(config.weekly_repost_once)
    if store is None or (not config.merged_weekly_enabled and not roles_daily and not weekly_repost):
        return None
    from discord.ext import tasks

    @tasks.loop(seconds=60)
    async def merged_weekly_post():
        guild = None
        if config.discord_guild_id and hasattr(client, "get_guild"):
            try:
                guild = client.get_guild(int(config.discord_guild_id))
            except (TypeError, ValueError):
                guild = None
        loop = asyncio.get_running_loop()
        if config.merged_weekly_enabled:
            try:
                await asyncio.to_thread(run_weekly_summary, config, store, guild=guild, loop=loop)
            except Exception:
                logging.exception("Weekly merge summary check failed; will retry on next tick")
        if roles_daily:
            try:
                await asyncio.to_thread(run_daily_roles, config, store, guild=guild, loop=loop)
            except Exception:
                logging.exception("Daily contributor roles check failed; will retry on next tick")

    @merged_weekly_post.before_loop
    async def wait_until_ready():
        await client.wait_until_ready()
        guild = None
        if config.discord_guild_id and hasattr(client, "get_guild"):
            try:
                guild = client.get_guild(int(config.discord_guild_id))
            except (TypeError, ValueError):
                guild = None
        loop = asyncio.get_running_loop()
        if config.merged_weekly_enabled:
            await asyncio.to_thread(log_weekly_boot_status, config, store, guild=guild)
        if weekly_repost:
            try:
                await asyncio.to_thread(
                    run_weekly_repost_once,
                    config,
                    store,
                    guild=guild,
                    loop=loop,
                    once_per_boot=True,
                )
            except Exception:
                logging.exception("Boot one-shot weekly repost failed")
        if roles_daily:
            await asyncio.to_thread(log_roles_daily_boot_status, config, store)
            try:
                await asyncio.to_thread(rehydrate_grants_from_discord, config, store, guild=guild, loop=loop)
            except Exception:
                logging.exception("Boot contributor role grant rehydration failed")

    @merged_weekly_post.error
    async def on_weekly_error(error):
        logging.error(
            "Weekly merge summary task hit an unhandled error: %s",
            error,
            exc_info=(type(error), error, error.__traceback__),
        )

    @merged_weekly_post.after_loop
    async def on_weekly_after_loop():
        if not merged_weekly_post.is_being_cancelled():
            logging.warning(
                "Weekly merge summary gateway loop stopped unexpectedly; "
                "main loop fallback watchdog remains active"
            )

    try:
        merged_weekly_post.start()
        return merged_weekly_post
    except Exception:
        logging.exception("Could not start the weekly merge summary")
        return None


def _load_discord():
    import discord
    return discord


def _start_worker(target, args, name: str) -> None:
    import contextvars
    from aria.core.tracing import capture_otel_context, ensure_otel_context

    ctx = contextvars.copy_context()
    otel_ctx = capture_otel_context()

    def run():
        try:
            def _run_with_otel() -> None:
                with ensure_otel_context(otel_ctx, force=True):
                    target(*args)

            ctx.run(_run_with_otel)
        except Exception:
            logging.exception("%s failed", name)

    threading.Thread(target=run, name=name, daemon=True).start()


def build_intents(discord, *, members: bool):
    """Guilds, guild emojis/stickers, guild messages, guild reactions, and message content. Members only when requested."""
    intents = discord.Intents.none()
    intents.guilds = True
    intents.emojis_and_stickers = True
    intents.guild_messages = True
    intents.guild_reactions = True
    intents.message_content = True
    if members:
        intents.members = True
    return intents


def channel_type_value(channel_type) -> int | None:
    if channel_type is None:
        return None
    value = getattr(channel_type, "value", channel_type)
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def thread_payload(data: dict) -> dict:
    """Partial thread channel from an interaction, plus the fields Thread() indexes.

    Discord's interaction channel object is partial. discord.py 2.7 still reads
    owner_id, message_count, member_count, and thread_metadata, and raises
    KeyError when they are missing. That aborts interaction parsing, so a slash
    command used inside a thread never reaches the bot.
    """
    filled = dict(data)
    filled.setdefault("owner_id", 0)
    filled.setdefault("message_count", 0)
    filled.setdefault("member_count", 0)
    if not filled.get("parent_id"):
        filled["parent_id"] = filled.get("id", 0)
    filled.setdefault("name", "thread")
    meta = dict(filled["thread_metadata"]) if isinstance(filled.get("thread_metadata"), dict) else {}
    meta.setdefault("archived", False)
    meta.setdefault("auto_archive_duration", _THREAD_STUB_METADATA["auto_archive_duration"])
    meta.setdefault("archive_timestamp", _THREAD_STUB_METADATA["archive_timestamp"])
    filled["thread_metadata"] = meta
    return filled


def install_gateway_patches(discord) -> None:
    """Remember raw channel ids, and let partial threads build."""
    global _patched
    if _patched:
        return
    _patched = True
    original_thread = discord.Thread._from_data

    def _thread_from_data(self, data):
        return original_thread(self, thread_payload(data))

    discord.Thread._from_data = _thread_from_data
    original_interaction = discord.Interaction._from_data

    def _interaction_from_data(self, data):
        raw_channel = data.get("channel") or {}
        channel_id = data.get("channel_id") or raw_channel.get("id")
        parent = raw_channel.get("parent_id")
        # Interaction is a slotted class, so this cannot grow new attributes.
        # extras is created before _from_data. Interaction.channel_id is None
        # when the thread is uncached and the partial channel cannot be built.
        self.extras["litellm_channel_id"] = str(channel_id) if channel_id else ""
        self.extras["litellm_parent_id"] = str(parent) if parent else None
        self.extras["litellm_channel_type"] = raw_channel.get("type")
        try:
            return original_interaction(self, data)
        except Exception:
            logging.exception(
                "Discord interaction in channel %s (type %s) failed to parse",
                self.extras.get("litellm_channel_id"),
                self.extras.get("litellm_channel_type"),
            )
            raise

    discord.Interaction._from_data = _interaction_from_data


def commands_for_guild(config: Config) -> list[dict]:
    """Slash commands the gateway syncs to the guild. Empty means do not sync."""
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
        commands.extend(PR_LINK_SLASH_COMMANDS)
    if config.pr_board_enabled and config.discord_guild_id:
        commands.extend(PR_BOARD_SLASH_COMMANDS)
    commands.extend(verify_slash_commands(config))
    return commands


def should_sync_guild_commands(config: Config) -> bool:
    """Guild sync replaces the guild command list. Never sync an empty one."""
    return bool(config.discord_guild_id) and bool(commands_for_guild(config))


def tree_handles(tree, name: str | None, guild_id) -> bool:
    if tree is None or not name:
        return False
    try:
        guild_key = int(guild_id) if guild_id else None
    except (TypeError, ValueError):
        guild_key = None
    guild_commands = getattr(tree, "_guild_commands", {})
    if guild_key and name in guild_commands.get(guild_key, {}):
        return True
    return name in getattr(tree, "_global_commands", {})


def interaction_place(interaction) -> dict:
    """Thread id, parent id, and channel type for a slash command.

    Prefer the raw gateway channel id. discord.py's ``channel_id`` property
    returns None when the channel object was not cached and could not be built,
    which is the usual case for a thread the bot created over REST.
    """
    extras = getattr(interaction, "extras", None)
    extras = extras if isinstance(extras, dict) else {}
    raw_id = str(extras.get("litellm_channel_id") or getattr(interaction, "_litellm_channel_id", "") or "")
    raw_parent = extras.get("litellm_parent_id")
    if raw_parent is None:
        raw_parent = getattr(interaction, "_litellm_parent_id", None)
    parent_id = str(raw_parent) if raw_parent else None
    raw_type = extras.get("litellm_channel_type")
    if raw_type is None:
        raw_type = getattr(interaction, "_litellm_channel_type", None)
    channel_type = channel_type_value(raw_type)
    channel = getattr(interaction, "channel", None)
    resolved_id = ""
    if channel is not None:
        resolved_id = str(getattr(channel, "id", "") or "")
        parent = getattr(channel, "parent_id", None)
        if parent and not parent_id:
            parent_id = str(parent)
        if channel_type is None:
            channel_type = channel_type_value(getattr(channel, "type", None))
    property_id = ""
    try:
        prop = interaction.channel_id
    except Exception:
        prop = None
    if prop:
        property_id = str(prop)
    channel_id = raw_id or resolved_id or property_id
    if channel_type in THREAD_CHANNEL_TYPES and raw_id:
        # The command was used in the thread. Do not substitute the parent channel.
        channel_id = raw_id
    return {
        "channel_id": channel_id,
        "parent_id": parent_id,
        "channel_type": 0 if channel_type is None else channel_type,
    }


def message_channel_id(message) -> str:
    raw = getattr(message, "_litellm_channel_id", None)
    if raw:
        return str(raw)
    channel = getattr(message, "channel", None)
    if channel is not None and getattr(channel, "id", None):
        return str(channel.id)
    if getattr(message, "channel_id", None):
        return str(message.channel_id)
    return ""


def message_is_thread(message, store: Store | None) -> bool:
    """True for a real thread, or for any channel id that is a stored review thread.

    An uncached thread arrives as a partial channel with no type. Its id is still
    the thread id, and that id does not need to be in REVIEW_CHANNEL_IDS.
    """
    if channel_type_value(getattr(getattr(message, "channel", None), "type", None)) in THREAD_CHANNEL_TYPES:
        return True
    channel_id = message_channel_id(message)
    if store is None or not channel_id:
        return False
    return store.review_thread_by_discord(channel_id) is not None


async def _maybe_moderate_message(
    config: Config,
    store: Store | None,
    message,
) -> bool:
    """Run real-time spam moderation on ``message``; return True when flagged and handled."""
    if not getattr(config, "spam_moderation_enabled", True):
        return False
    try:
        outcome = await moderate_discord_message(config, store, message)
    except Exception:
        logging.exception(
            "Spam moderation check failed for message %s",
            getattr(message, "id", ""),
        )
        return False
    return bool(outcome.flagged)


def _is_review_thread(
    config: Config,
    store: Store | None,
    channel_id: str,
    *,
    parent_id: str | None = None,
    channel_type: int | None = None,
) -> bool:
    if not config.pr_review_enabled:
        return False
    if store is not None and is_discord_id(channel_id) and store.review_thread_by_discord(channel_id) is not None:
        return True
    if parent_id and str(parent_id) in config.review_channel_ids:
        return True
    if channel_type is not None and channel_type not in THREAD_CHANNEL_TYPES:
        return True
    return False


def _dispatch_gateway_message(
    config: Config,
    store: Store | None,
    payload: dict,
    *,
    is_thread: bool,
    channel_type: int | None,
    worker_starter=None,
) -> str | None:
    """Dispatch a guild gateway message to review follow-up or the unified message router."""
    starter = worker_starter or _start_worker
    author = payload.get("author") or {}
    if author.get("bot") or payload.get("webhook_id") or not payload.get("guild_id"):
        return None
    channel_id = str(payload.get("channel_id") or "")
    if not channel_id:
        return None
    payload.setdefault("is_thread", bool(is_thread))
    if is_thread or channel_type in {0, 5}:
        record_channel_message(channel_id, payload)
        if is_pr_link_request(config, payload):
            starter(handle_pr_link_request, (config, store, payload), "pr-link")
            return "pr-link"
    parent_id = str(payload.get("parent_id") or "") or None
    if is_thread:
        if _is_review_thread(
            config,
            store,
            channel_id,
            parent_id=parent_id,
            channel_type=channel_type,
        ):
            if store is None:
                return None
            starter(handle_thread_followup, (config, store, payload), "review-followup")
            return "review-followup"
        if is_release_watch_request(config, payload, in_review_thread=False):
            if store is None:
                return None
            starter(handle_release_watch_request, (config, store, payload), "release-watch")
            return "release-watch"
        # Non-review threads go to the router when support covers them, or when PR review covers them
        # (e.g. REVIEW_WATCH_ALL_CHANNELS) and the message is a review ask, so it is handled in-thread
        # instead of dropped.
        if is_support_channel_allowed(config, channel_id, parent_id=parent_id) or (
            is_review_channel_allowed(config, parent_id or channel_id)
            and is_thread_review_request(config, payload)
        ):
            starter(route_and_dispatch_message, (config, store, channel_id, payload), "message-router")
            return "message-router"
        return None
    if channel_type not in {0, 5}:
        return None
    in_review_channel = is_review_channel_allowed(config, channel_id)
    in_support_channel = is_support_channel_allowed(config, channel_id)
    if not in_review_channel and not in_support_channel:
        return None
    if in_review_channel and store is not None and payload.get("id"):
        try:
            store.advance_review_cursor(channel_id, str(payload["id"]))
        except Exception:
            logging.debug("Could not advance review cursor for channel %s", channel_id, exc_info=True)
    starter(route_and_dispatch_message, (config, store, channel_id, payload), "message-router")
    return "message-router"


def _message_payload(message, *, loop=None, bot_user_id: str | None = None) -> dict:
    author = message.author
    channel = getattr(message, "channel", None)
    channel_type = channel_type_value(getattr(channel, "type", None)) if channel is not None else None
    ref = getattr(message, "reference", None)
    payload = {
        "id": str(message.id),
        "type": 19 if ref else 0,
        "content": message.content or "",
        "webhook_id": str(message.webhook_id) if message.webhook_id else None,
        "author": {
            "id": str(author.id),
            "bot": bool(author.bot),
            "username": str(getattr(author, "name", "") or ""),
        },
        "channel_id": message_channel_id(message),
    }
    if channel_type is not None:
        payload["channel_type"] = channel_type
    if ref is not None:
        ref_info: dict[str, object] = {}
        if getattr(ref, "message_id", None):
            ref_info["message_id"] = str(ref.message_id)
        if getattr(ref, "channel_id", None):
            ref_info["channel_id"] = str(ref.channel_id)
        resolved = getattr(ref, "resolved", None)
        ref_author = getattr(resolved, "author", None) if resolved is not None else None
        if ref_author is not None and getattr(ref_author, "id", None):
            ref_info["author_id"] = str(ref_author.id)
            ref_info["author_bot"] = bool(getattr(ref_author, "bot", False))
        ref_content = getattr(resolved, "content", None) if resolved is not None else None
        if isinstance(ref_content, str) and ref_content.strip():
            ref_msg: dict[str, object] = {"content": ref_content}
            if ref_author is not None and getattr(ref_author, "id", None):
                ref_msg["author"] = {
                    "id": str(ref_author.id),
                    "bot": bool(getattr(ref_author, "bot", False)),
                }
            payload["referenced_message"] = ref_msg
        payload["message_reference"] = ref_info
    parent_id = getattr(channel, "parent_id", None) if channel is not None else None
    if parent_id:
        payload["parent_id"] = str(parent_id)
    mentions = []
    for mentioned in getattr(message, "mentions", None) or ():
        uid = getattr(mentioned, "id", None)
        if uid is None:
            continue
        mentions.append({
            "id": str(uid),
            "bot": bool(getattr(mentioned, "bot", False)),
            "username": str(getattr(mentioned, "name", "") or ""),
            "global_name": str(getattr(mentioned, "global_name", "") or ""),
        })
    if mentions:
        payload["mentions"] = mentions
    if bot_user_id:
        payload["bot_user_id"] = str(bot_user_id)
    author_roles = getattr(author, "roles", None)
    if author_roles:
        role_ids = [
            str(getattr(role, "id", role))
            for role in author_roles
            if getattr(role, "id", role) is not None
        ]
        if role_ids:
            payload["member"] = {"roles": role_ids}
    guild = getattr(message, "guild", None)
    if guild is not None:
        guild_id = getattr(guild, "id", None)
        if guild_id is not None:
            payload["guild_id"] = str(guild_id)
        payload["_guild"] = guild
    if loop is not None:
        payload["_loop"] = loop
    return payload


def _interaction_payload(interaction, *, guild=None, loop=None) -> dict:
    data = interaction.data or {}
    options = []
    for option in data.get("options") or []:
        if isinstance(option, dict):
            options.append({"name": option.get("name"), "value": option.get("value")})
        else:
            # discord.py app commands pass resolved options on the namespace.
            name = getattr(option, "name", None)
            value = getattr(option, "value", None)
            if name:
                options.append({"name": name, "value": value})
    # A tree callback's interaction.data options are the raw dicts. Also copy
    # a resolved namespace so /review-pr still sees the url parameter.
    namespace = getattr(interaction, "namespace", None)
    if namespace is not None and not options:
        for name, value in getattr(namespace, "__dict__", {}).items():
            if name.startswith("_") or value is None:
                continue
            options.append({"name": name, "value": value})
    place = interaction_place(interaction)
    user_payload: dict = {"id": str(interaction.user.id)}
    username = getattr(interaction.user, "name", None)
    if username:
        user_payload["username"] = str(username)
    member_payload: dict = {"user": user_payload}
    user_roles = getattr(interaction.user, "roles", None)
    if user_roles:
        role_ids = [
            str(getattr(role, "id", role))
            for role in user_roles
            if getattr(role, "id", role) is not None
        ]
        if role_ids:
            member_payload["roles"] = role_ids
    perms = getattr(interaction, "permissions", None)
    if perms is None:
        perms = getattr(interaction.user, "guild_permissions", None)
    if perms is not None:
        raw_value = getattr(perms, "value", perms)
        try:
            member_payload["permissions"] = str(int(raw_value))
        except (TypeError, ValueError):
            pass
    payload = {
        "id": str(getattr(interaction, "id", "") or ""),
        "type": 2,
        "guild_id": str(interaction.guild_id or ""),
        "application_id": str(interaction.application_id or ""),
        "channel_id": place["channel_id"],
        "token": interaction.token,
        "member": member_payload,
        "data": {"name": data.get("name"), "options": options},
        "channel": {"id": place["channel_id"], "type": place["channel_type"]},
    }
    if place["parent_id"]:
        payload["channel"]["parent_id"] = place["parent_id"]
    message = getattr(interaction, "message", None)
    message_id = getattr(message, "id", None) if message is not None else None
    if message_id:
        payload["message"] = {"id": str(message_id)}
    resolved_guild = guild if guild is not None else getattr(interaction, "guild", None)
    if resolved_guild is not None:
        payload["_guild"] = resolved_guild
    if loop is not None:
        payload["_loop"] = loop
    return payload


_DEFERRED_COMMAND_EPHEMERAL = {
    "merged-this-week": True,
    "my-prs": True,
    "roles-backfill": True,
    "roles-export": True,
    "links-backfill": True,
    "link-pr": False,
    "aria-feedback": True,
    "lesson": True,
    "grandfather-verified-role": True,
}


def _is_unknown_interaction(error: Exception) -> bool:
    return getattr(error, "code", None) == 10062


async def _dispatch_command(discord, interaction, config: Config, store: Store | None, *, client=None) -> None:
    data_raw = getattr(interaction, "data", None) or {}
    cmd_name = data_raw.get("name") if isinstance(data_raw, dict) else ""
    try:
        # Defer long-running commands as the very first await so nothing on the
        # event loop (SQLite, HTTP, worker launch) can push past Discord's 3s window.
        if cmd_name in _DEFERRED_COMMAND_EPHEMERAL and not interaction.response.is_done():
            await interaction.response.defer(ephemeral=_DEFERRED_COMMAND_EPHEMERAL[cmd_name])

        if store is None:
            if interaction.response.is_done():
                await interaction.followup.send("this bot isn't ready for commands yet.", ephemeral=True)
            else:
                await interaction.response.send_message("this bot isn't ready for commands yet.", ephemeral=True)
            return

        guild = getattr(interaction, "guild", None)
        if guild is None and client is not None and getattr(interaction, "guild_id", None) and hasattr(client, "get_guild"):
            try:
                guild = client.get_guild(int(interaction.guild_id))
            except (TypeError, ValueError):
                guild = None

        payload = _interaction_payload(interaction, guild=guild, loop=asyncio.get_running_loop())
        response = await asyncio.to_thread(handle_interaction, config, store, payload)
        data = response.get("data") or {}
        content = data.get("content") or "ok"
        ephemeral = bool(data.get("flags", 0) & 64)
        if response.get("type") == 5:
            if not interaction.response.is_done():
                await interaction.response.defer(ephemeral=ephemeral)
            return
        if interaction.response.is_done():
            await interaction.followup.send(content, ephemeral=ephemeral)
            return
        await interaction.response.send_message(content, ephemeral=ephemeral)
    except Exception as error:
        if _is_unknown_interaction(error):
            logging.warning("Interaction expired before acknowledgement (Discord 10062) for /%s", cmd_name or "unknown")
            return
        logging.exception("Slash command failed")
        try:
            if interaction.response.is_done():
                await interaction.followup.send("couldn't run that command. try again in a bit.", ephemeral=True)
            else:
                await interaction.response.send_message(
                    "couldn't run that command. try again in a bit.", ephemeral=True,
                )
        except Exception as send_error:
            if _is_unknown_interaction(send_error):
                logging.warning("Interaction expired before error reply (Discord 10062) for /%s", cmd_name or "unknown")
            else:
                logging.exception("Could not send the slash-command error")


def _bind_command_tree(discord, client, config: Config, store: Store | None):
    """Register guild commands on the client's tree. Sync happens on ready."""
    if not should_sync_guild_commands(config):
        return None
    tree = discord.app_commands.CommandTree(client)
    guild = discord.Object(id=int(config.discord_guild_id))
    app = discord.app_commands

    def add(spec: dict, callback):
        wrapped = app.allowed_contexts(guilds=True, dms=False, private_channels=False)(callback)
        tree.command(name=spec["name"], description=spec["description"], guild=guild)(wrapped)

    if config.contributor_roles_enabled:
        for spec in role_slash_commands(config):
            if spec["name"] == "roles-export":
                async def roles_export(
                    interaction,
                    role: Literal["oss_champion", "all", "contributor", "agent_builder", "provider_wizard"] | None = None,
                ):
                    await _dispatch_command(discord, interaction, config, store, client=client)

                described_export = app.describe(role="Role filter (defaults to oss_champion)")(roles_export)
                restricted_export = app.default_permissions(manage_messages=True)(described_export)
                add(spec, restricted_export)
                continue

            async def callback(interaction):
                await _dispatch_command(discord, interaction, config, store, client=client)

            callback.__name__ = spec["name"].replace("-", "_")
            if spec.get("default_member_permissions"):
                callback = app.default_permissions(manage_messages=True)(callback)
            add(spec, callback)
    if config.pr_review_enabled:
        recheck_spec = next(spec for spec in REVIEW_SLASH_COMMANDS if spec["name"] == "recheck")
        review_spec = next(spec for spec in REVIEW_SLASH_COMMANDS if spec["name"] == "review-pr")

        async def recheck(interaction):
            await _dispatch_command(discord, interaction, config, store, client=client)

        add(recheck_spec, recheck)

        async def review_pr(interaction, url: str):
            await _dispatch_command(discord, interaction, config, store, client=client)

        described = app.describe(url=review_spec["options"][0]["description"])(review_pr)
        add(review_spec, described)

        if is_lens_feedback_configured():
            feedback_spec = FEEDBACK_SLASH_COMMANDS[0]

            async def aria_feedback(
                interaction,
                verdict: Literal["good", "correction"] | None = None,
                correction: str | None = None,
                pr_number: int | None = None,
                kind: Literal["pr_review", "recheck", "followup", "planner"] | None = None,
                action: Literal["submit", "backfill"] | None = None,
            ):
                await _dispatch_command(discord, interaction, config, store, client=client)

            described_fb = app.describe(
                verdict="good (Aria's review was good) or correction (provide corrected review)",
                correction="Maintainer's corrected review text",
                pr_number="Pull request number (defaults to this review thread's PR)",
                kind="Dataset case kind (pr_review, recheck, followup, planner)",
                action="submit (default) or backfill (import historical maintainer signals for lessons)",
            )(aria_feedback)
            add(feedback_spec, described_fb)
            if lessons_enabled():
                lesson_spec = LESSON_SLASH_COMMANDS[0]

                async def lesson(
                    interaction,
                    action: Literal["ab", "approve", "list", "retire"],
                    id: str | None = None,
                ):
                    await _dispatch_command(discord, interaction, config, store, client=client)

                described_lesson = app.describe(
                    action="Action to perform: ab, approve, list, or retire",
                    id="Lesson ID (required for ab, approve, or retire)",
                )(lesson)
                add(lesson_spec, described_lesson)
    if config.merged_weekly_enabled and config.discord_guild_id:
        spec = MERGED_SLASH_COMMANDS[0]

        async def merged_this_week(interaction):
            await _dispatch_command(discord, interaction, config, store, client=client)

        restricted = app.default_permissions(manage_messages=True)(merged_this_week)
        add(spec, restricted)
    if (config.contributor_roles_enabled or config.merged_weekly_enabled) and config.discord_guild_id:
        spec = LINKS_BACKFILL_SLASH_COMMANDS[0]

        async def links_backfill(interaction):
            await _dispatch_command(discord, interaction, config, store, client=client)

        restricted_links = app.default_permissions(manage_messages=True)(links_backfill)
        add(spec, restricted_links)
    if config.discord_guild_id:
        spec = CONTRIBUTOR_SLASH_COMMANDS[0]

        async def contributor(
            interaction,
            action: Literal["lookup", "candidates", "refresh", "card"] | None = None,
            query: str | None = None,
            max_confidence: float | None = None,
            month: str | None = None,
            n: int | None = None,
            size: Literal["portrait", "story"] | None = None,
        ):
            await _dispatch_command(discord, interaction, config, store, client=client)

        describe = getattr(app, "describe", None)
        if callable(describe):
            described_contrib = describe(
                action="lookup (default), candidates, refresh, or card (monthly Top Contributors PNG)",
                query="Discord user ID, @mention, Discord username, or GitHub login (for lookup)",
                max_confidence="Upper score threshold for candidates (default 0.70)",
                month="UTC month YYYY-MM for card (defaults to current UTC month)",
                n="Number of contributors on the card (1-12, default 8)",
                size="Card aspect ratio: portrait (1080x1350, default) or story (1080x1920)",
            )(contributor)
        else:
            described_contrib = contributor
        restricted_contrib = app.default_permissions(manage_messages=True)(described_contrib)
        add(spec, restricted_contrib)

        link_pr_spec = PR_LINK_SLASH_COMMANDS[0]

        async def link_pr(interaction, pr: str):
            await _dispatch_command(discord, interaction, config, store, client=client)

        if callable(describe):
            described_link_pr = describe(
                pr=link_pr_spec["options"][0]["description"],
            )(link_pr)
        else:
            described_link_pr = link_pr
        add(link_pr_spec, described_link_pr)
    if config.pr_board_enabled and config.discord_guild_id:
        spec = PR_BOARD_SLASH_COMMANDS[0]

        async def pr_board(interaction):
            await _dispatch_command(discord, interaction, config, store, client=client)

        restricted_board = app.default_permissions(manage_messages=True)(pr_board)
        add(spec, restricted_board)
    if config.discord_verify_panel_enabled:
        spec = VERIFY_PANEL_SLASH_COMMANDS[0]

        async def post_verify_panel_cmd(interaction):
            await _dispatch_command(discord, interaction, config, store, client=client)

        restricted_panel = app.default_permissions(administrator=True)(post_verify_panel_cmd)
        add(spec, restricted_panel)
    if config.discord_grandfather_enabled:
        spec = GRANDFATHER_SLASH_COMMANDS[0]

        async def grandfather_verified_role_cmd(interaction, dry_run: bool = True):
            await _dispatch_command(discord, interaction, config, store, client=client)

        describe = getattr(app, "describe", None)
        if callable(describe):
            described_gf = describe(
                dry_run="Preview counts without assigning roles (defaults to true)",
            )(grandfather_verified_role_cmd)
        else:
            described_gf = grandfather_verified_role_cmd
        restricted_gf = app.default_permissions(administrator=True)(described_gf)
        add(spec, restricted_gf)
    return tree


async def sync_guild_commands(tree, discord, config: Config):
    """Upload the tree to one guild so commands appear immediately, including in threads."""
    if tree is None or not should_sync_guild_commands(config):
        return []
    guild = discord.Object(id=int(config.discord_guild_id))
    synced = await tree.sync(guild=guild)
    names = ", ".join(getattr(command, "name", str(command)) for command in synced) or "(none)"
    logging.info(
        "Synced %s slash commands to guild %s (%s). They are available in channels and threads.",
        len(synced), config.discord_guild_id, names,
    )
    return synced


def start_gateway(config: Config, store: Store | None) -> Gateway:
    gateway = Gateway()
    gateway.start(config, store)
    return gateway


def stop_gateway(gateway: Gateway | None) -> None:
    if gateway is not None:
        gateway.stop()
