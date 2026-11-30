"""Offline stdlib-only unit tests for Discord Server Insights (worker + client)."""

from __future__ import annotations

import http.client
import io
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest import mock
from urllib.error import HTTPError, URLError

from aria.core.config import Config
from aria.core.gateway import Gateway
from aria.core.insights import (
    DEFAULT_INSIGHTS_GUILD_ID,
    build_insights_snapshot,
    hash_member_id,
    parse_insights_days,
    record_channel_update_event,
    record_gateway_ready,
    record_member_count_snapshot,
    record_member_join_event,
    record_member_remove_event,
    record_message_event,
    target_guild_id,
)
from aria.core.internal_api import (
    dispatch_internal_request,
    start_internal_api_server,
    stop_internal_api_server,
)
from aria.core.store import Store
from dashboard.server.insights import (
    load_insights_from_store,
    load_insights_from_worker,
    unavailable_insights,
)
from dashboard.server.worker_client import WorkerApiClient, WorkerApiError, WorkerApiSettings

_TOKEN = "internal-insights-token-12345"
_REPO = "BerriAI/litellm"
_GUILD_ID = DEFAULT_INSIGHTS_GUILD_ID
_NOW = datetime(2026, 11, 30, 15, 0, tzinfo=timezone.utc)


def _cfg(
    *,
    guild_id: str | None = None,
    members_intent: bool = False,
    token: str | None = _TOKEN,
) -> Config:
    return Config(
        discord_token="fake-discord-token",
        contributions_channel_id="111111111111111111",
        announcements_channel_id="222222222222222222",
        github_repository=_REPO,
        discord_guild_id=guild_id,
        discord_members_intent=members_intent,
        internal_api_token=token,
        internal_api_port=0,
    )


def _fake_message(
    *,
    guild_id: str = _GUILD_ID,
    channel_id: str = "1391835163780186154",
    channel_name: str = "general",
    channel_type: int = 0,
    parent: object | None = None,
    author_id: str = "900000000000000001",
    is_bot: bool = False,
    webhook_id: str | None = None,
    content: str = "SUPER_SECRET_CONTENT_MUST_NEVER_BE_STORED",
    created_at: datetime = _NOW,
    member_count: int | None = 4820,
) -> SimpleNamespace:
    guild = SimpleNamespace(id=int(guild_id), name="LiteLLM", member_count=member_count)
    channel = SimpleNamespace(
        id=int(channel_id),
        name=channel_name,
        type=channel_type,
        parent=parent,
        parent_id=getattr(parent, "id", None),
    )
    author = SimpleNamespace(id=int(author_id), bot=is_bot, name="contributor")
    return SimpleNamespace(
        id=555555555555555555,
        guild=guild,
        channel=channel,
        channel_id=int(channel_id),
        author=author,
        webhook_id=webhook_id,
        content=content,
        created_at=created_at,
    )


class InsightsAggregationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = Store(":memory:")
        self.addCleanup(self.store.close)

    def test_target_guild_id_defaults_to_litellm_and_respects_config(self) -> None:
        self.assertEqual(target_guild_id(None), "1123360753068540065")
        self.assertEqual(target_guild_id(_cfg(guild_id=None)), "1123360753068540065")
        self.assertEqual(target_guild_id(_cfg(guild_id="999999999999999999")), "999999999999999999")

    def test_parse_insights_days_validation(self) -> None:
        self.assertEqual(parse_insights_days(None), 30)
        self.assertEqual(parse_insights_days(""), 30)
        self.assertEqual(parse_insights_days("7"), 7)
        self.assertEqual(parse_insights_days("90"), 90)
        self.assertEqual(parse_insights_days(30), 30)
        for bad in ("0", "-1", "91", "abc", True, 0, 91):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_insights_days(bad)

    def test_message_recording_filters_bots_never_stores_content_and_hashes_users(self) -> None:
        cfg = _cfg(guild_id=_GUILD_ID, members_intent=True)
        secret_content = "PRIVATE_MESSAGE_BODY_XYZ_987654"
        user_a = "900000000000000001"
        user_b = "900000000000000002"

        # Two messages from user_a, one from user_b (in a thread under #support)
        self.assertTrue(
            record_message_event(
                cfg,
                self.store,
                _fake_message(
                    channel_id="1001",
                    channel_name="general @everyone",
                    author_id=user_a,
                    content=secret_content,
                    created_at=_NOW,
                ),
                now=_NOW,
            )
        )
        self.assertTrue(
            record_message_event(
                cfg,
                self.store,
                _fake_message(
                    channel_id="1001",
                    channel_name="general @everyone",
                    author_id=user_a,
                    content=secret_content,
                    created_at=_NOW,
                ),
                now=_NOW,
            )
        )
        parent_support = SimpleNamespace(id=1002, name="support")
        self.assertTrue(
            record_message_event(
                cfg,
                self.store,
                _fake_message(
                    channel_id="9999",
                    channel_name="my-bug-thread",
                    channel_type=11,
                    parent=parent_support,
                    author_id=user_b,
                    content=secret_content,
                    created_at=_NOW,
                ),
                now=_NOW,
            )
        )

        # Bot, webhook, and wrong guild messages are ignored
        self.assertFalse(
            record_message_event(cfg, self.store, _fake_message(is_bot=True), now=_NOW)
        )
        self.assertFalse(
            record_message_event(cfg, self.store, _fake_message(webhook_id="777"), now=_NOW)
        )
        self.assertFalse(
            record_message_event(
                cfg, self.store, _fake_message(guild_id="555555555555555555"), now=_NOW
            )
        )

        # Verify no message content or raw Discord user ID was persisted in any insights table
        for table in (
            "insights_daily",
            "insights_channel_daily",
            "insights_channels",
            "insights_active_members",
            "insights_meta",
        ):
            rows = self.store._conn.execute(f"SELECT * FROM {table}").fetchall()
            dumped = json.dumps([dict(r) for r in rows])
            self.assertNotIn(secret_content, dumped)
            self.assertNotIn(user_a, dumped)
            self.assertNotIn(user_b, dumped)

        active_hashes = {
            row["member_hash"]
            for row in self.store._conn.execute("SELECT member_hash FROM insights_active_members").fetchall()
        }
        self.assertEqual(
            active_hashes,
            {hash_member_id(_GUILD_ID, user_a), hash_member_id(_GUILD_ID, user_b)},
        )

        snap = build_insights_snapshot(
            self.store,
            guild_id=_GUILD_ID,
            days=7,
            now=_NOW,
            default_members_intent=True,
        )
        self.assertEqual(len(snap["daily"]), 7)
        today_point = snap["daily"][-1]
        self.assertEqual(today_point["date"], "2026-11-30")
        self.assertEqual(today_point["messages"], 3)
        self.assertEqual(today_point["active_members"], 2)
        self.assertEqual(today_point["member_count"], 4820)
        self.assertEqual(snap["totals"]["messages"], 3)
        self.assertEqual(snap["totals"]["unique_active_members"], 2)
        self.assertEqual(snap["totals"]["peak_daily_active_members"], 2)

        # Top channels resolved & sanitized; thread attributed to parent #support
        self.assertEqual(len(snap["top_channels"]), 2)
        self.assertEqual(snap["top_channels"][0]["channel_id"], "1001")
        self.assertNotIn("@everyone", snap["top_channels"][0]["channel_name"])
        self.assertEqual(snap["top_channels"][0]["messages"], 2)
        self.assertEqual(snap["top_channels"][1]["channel_id"], "1002")
        self.assertEqual(snap["top_channels"][1]["channel_name"], "support")
        self.assertEqual(snap["top_channels"][1]["messages"], 1)

    def test_joins_leaves_snapshots_and_bot_filtering(self) -> None:
        cfg = _cfg(guild_id=_GUILD_ID, members_intent=True)
        day1 = _NOW - timedelta(days=2)
        day2 = _NOW - timedelta(days=1)

        guild_d1 = SimpleNamespace(
            id=int(_GUILD_ID),
            name="LiteLLM Community",
            member_count=1000,
            channels=[SimpleNamespace(id=1001, name="general")],
        )
        record_gateway_ready(cfg, self.store, guild=guild_d1, members_intent=True, now=day1)

        human_member = SimpleNamespace(id=42, bot=False, guild=SimpleNamespace(id=int(_GUILD_ID), member_count=1005))
        bot_member = SimpleNamespace(id=99, bot=True, guild=SimpleNamespace(id=int(_GUILD_ID), member_count=1006))
        self.assertTrue(record_member_join_event(cfg, self.store, human_member, now=day2))
        self.assertFalse(record_member_join_event(cfg, self.store, bot_member, now=day2))

        self.assertTrue(
            record_member_remove_event(
                cfg,
                self.store,
                guild_id=_GUILD_ID,
                user=SimpleNamespace(id=43, bot=False),
                member_count=1004,
                now=_NOW,
            )
        )
        self.assertFalse(
            record_member_remove_event(
                cfg,
                self.store,
                guild_id=_GUILD_ID,
                user=SimpleNamespace(id=44, bot=True),
                member_count=1003,
                now=_NOW,
            )
        )
        record_member_count_snapshot(
            self.store,
            _GUILD_ID,
            SimpleNamespace(id=int(_GUILD_ID), member_count=1010),
            now=_NOW,
        )
        record_channel_update_event(
            cfg,
            self.store,
            SimpleNamespace(id=1001, name="general-chat", guild=guild_d1),
            now=_NOW,
        )

        snap = build_insights_snapshot(
            self.store,
            guild_id=_GUILD_ID,
            days=7,
            now=_NOW,
            default_members_intent=True,
        )
        self.assertEqual(snap["guild_name"], "LiteLLM Community")
        self.assertEqual(snap["metrics"]["member_joins"], "available")
        self.assertEqual(snap["metrics"]["member_leaves"], "available")
        self.assertEqual(snap["warnings"], [])
        self.assertEqual(snap["totals"]["joins"], 1)
        self.assertEqual(snap["totals"]["leaves"], 1)
        self.assertEqual(snap["totals"]["net_members"], 0)
        self.assertEqual(snap["totals"]["latest_member_count"], 1010)
        self.assertEqual(snap["totals"]["member_count_change"], 10)

    def test_missing_members_intent_degrades_gracefully_and_logs_warning(self) -> None:
        cfg = _cfg(guild_id=_GUILD_ID, members_intent=False)
        guild = SimpleNamespace(
            id=int(_GUILD_ID),
            name="LiteLLM",
            member_count=2500,
            channels=[SimpleNamespace(id=2001, name="announcements")],
        )
        with self.assertLogs("aria.core.insights", level="WARNING") as logs:
            record_gateway_ready(cfg, self.store, guild=guild, members_intent=False, now=_NOW)
        self.assertTrue(any("DISCORD_MEMBERS_INTENT" in line for line in logs.output))

        record_message_event(
            cfg,
            self.store,
            _fake_message(channel_id="2001", channel_name="announcements", created_at=_NOW),
            now=_NOW,
        )
        snap = build_insights_snapshot(self.store, guild_id=_GUILD_ID, days=7, now=_NOW)
        self.assertTrue(snap["available"])
        self.assertFalse(snap["intents"]["members"])
        self.assertEqual(snap["metrics"]["member_joins"], "unavailable")
        self.assertEqual(snap["metrics"]["member_leaves"], "unavailable")
        self.assertEqual(snap["metrics"]["member_count"], "available")
        self.assertEqual(snap["metrics"]["messages"], "available")
        self.assertEqual(snap["metrics"]["active_members"], "available")
        self.assertEqual(snap["metrics"]["top_channels"], "available")
        self.assertIsNone(snap["totals"]["joins"])
        self.assertIsNone(snap["totals"]["leaves"])
        self.assertIsNone(snap["totals"]["net_members"])
        self.assertEqual(snap["totals"]["messages"], 1)
        self.assertEqual(snap["totals"]["latest_member_count"], 2500)
        self.assertTrue(all(pt["joins"] is None and pt["leaves"] is None for pt in snap["daily"]))
        self.assertTrue(any("DISCORD_MEMBERS_INTENT" in w for w in snap["warnings"]))

    def test_top_channels_capped_at_10_and_live_resolver_overrides_names(self) -> None:
        cfg = _cfg(guild_id=_GUILD_ID, members_intent=True)
        for i in range(12):
            cid = str(3000 + i)
            for _ in range(i + 1):
                record_message_event(
                    cfg,
                    self.store,
                    _fake_message(
                        channel_id=cid,
                        channel_name=f"chan-{i}",
                        author_id=str(9000 + i),
                        created_at=_NOW,
                    ),
                    now=_NOW,
                )

        def resolver(_gid: str, cid: str) -> str | None:
            if cid == "3011":
                return "renamed-top-channel sk-abcdefghijklmnopqrstuvwxyz"
            return None

        snap = build_insights_snapshot(
            self.store,
            guild_id=_GUILD_ID,
            days=30,
            now=_NOW,
            default_members_intent=True,
            channel_resolver=resolver,
        )
        self.assertEqual(len(snap["top_channels"]), 10)
        self.assertEqual(snap["top_channels"][0]["channel_id"], "3011")
        self.assertIn("renamed-top-channel", snap["top_channels"][0]["channel_name"])
        self.assertNotIn("sk-abcdefghijklmnopqrstuvwxyz", snap["top_channels"][0]["channel_name"])
        self.assertEqual(snap["top_channels"][0]["messages"], 12)
        self.assertEqual(snap["top_channels"][-1]["channel_id"], "3002")
        self.assertEqual(snap["top_channels"][-1]["messages"], 3)


class GatewayPrivilegedIntentFallbackTests(unittest.TestCase):
    def test_gateway_retries_without_members_intent_on_privileged_intent_error(self) -> None:
        class FakePrivilegedError(Exception):
            pass

        fake_discord = SimpleNamespace(PrivilegedIntentsRequired=FakePrivilegedError)
        gateway = Gateway()
        seen_members_flags: list[bool] = []

        async def fake_serve(_discord, config, _store):
            effective = (
                bool(config.discord_members_intent)
                if gateway._members_intent_override is None
                else bool(gateway._members_intent_override)
            )
            seen_members_flags.append(effective)
            if effective:
                raise FakePrivilegedError("Server Members intent not enabled")
            gateway._stop.set()
            return True

        cfg = _cfg(guild_id=_GUILD_ID, members_intent=True)
        with (
            mock.patch("aria.core.gateway._load_discord", return_value=fake_discord),
            mock.patch.object(gateway, "_serve", side_effect=fake_serve),
            self.assertLogs(level="WARNING") as logs,
        ):
            gateway._run(cfg, None)

        self.assertEqual(seen_members_flags, [True, False])
        self.assertTrue(any("Server Members Intent" in line for line in logs.output))


class InternalApiInsightsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = Store(":memory:")
        self.addCleanup(self.store.close)
        self.now = lambda: _NOW

    def _call(
        self,
        method: str,
        target: str,
        *,
        auth: str | None = f"Bearer {_TOKEN}",
        default_guild_id: str = _GUILD_ID,
        default_members_intent: bool = True,
        channel_resolver=None,
    ) -> tuple[int, dict]:
        return dispatch_internal_request(
            self.store,
            _REPO,
            _TOKEN,
            method=method,
            target=target,
            authorization=auth,
            now=self.now,
            default_guild_id=default_guild_id,
            default_members_intent=default_members_intent,
            channel_resolver=channel_resolver,
        )

    def test_insights_auth_method_and_query_validation(self) -> None:
        self.assertEqual(self._call("GET", "/internal/insights", auth=None)[0], 401)
        self.assertEqual(self._call("GET", "/internal/insights", auth="Bearer wrong")[0], 401)
        self.assertEqual(self._call("POST", "/internal/insights")[0], 405)

        for bad in (
            "/internal/insights?days=0",
            "/internal/insights?days=91",
            "/internal/insights?days=-5",
            "/internal/insights?days=abc",
            "/internal/insights?days=7&days=30",
            "/internal/insights?guild_id=not-an-id",
        ):
            with self.subTest(target=bad):
                self.assertEqual(self._call("GET", bad)[0], 400)

        status_default, body_default = self._call("GET", "/internal/insights")
        self.assertEqual(status_default, 200)
        self.assertEqual(body_default["days"], 30)
        self.assertEqual(len(body_default["daily"]), 30)
        self.assertEqual(body_default["guild_id"], _GUILD_ID)

        status_90, body_90 = self._call("GET", "/internal/insights?days=90")
        self.assertEqual(status_90, 200)
        self.assertEqual(body_90["days"], 90)
        self.assertEqual(len(body_90["daily"]), 90)

    def test_live_server_and_worker_client_insights_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = Store(f"{tmpdir}/roles.db")
            self.addCleanup(store.close)
            cfg = _cfg(guild_id=_GUILD_ID, members_intent=True)
            now_utc = datetime.now(timezone.utc)
            record_gateway_ready(
                cfg,
                store,
                guild=SimpleNamespace(
                    id=int(_GUILD_ID),
                    name="LiteLLM",
                    member_count=5120,
                    channels=[SimpleNamespace(id=4001, name="pr-reviews")],
                ),
                members_intent=True,
                now=now_utc,
            )
            record_message_event(
                cfg,
                store,
                _fake_message(channel_id="4001", channel_name="pr-reviews", created_at=now_utc),
                now=now_utc,
            )
            record_member_join_event(
                cfg,
                store,
                SimpleNamespace(id=700, bot=False, guild=SimpleNamespace(id=int(_GUILD_ID), member_count=5121)),
                now=now_utc,
            )

            server = start_internal_api_server(
                cfg,
                store=store,
                host="127.0.0.1",
                port=0,
                prefer_aiohttp=False,
            )
            self.addCleanup(stop_internal_api_server, server)
            server.set_channel_resolver(lambda _gid, cid: "pr-reviews-live" if cid == "4001" else None)

            # Unauthenticated request returns 401
            conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5)
            conn.request("GET", "/internal/insights?days=7")
            resp = conn.getresponse()
            resp.read()
            self.assertEqual(resp.status, 401)
            conn.close()

            client = WorkerApiClient(WorkerApiSettings(f"http://127.0.0.1:{server.port}", _TOKEN))
            payload = load_insights_from_worker(client, days=7)
            self.assertTrue(payload["available"])
            self.assertEqual(payload["days"], 7)
            self.assertEqual(len(payload["daily"]), 7)
            self.assertEqual(payload["totals"]["messages"], 1)
            self.assertEqual(payload["totals"]["joins"], 1)
            self.assertEqual(payload["totals"]["latest_member_count"], 5121)
            self.assertEqual(payload["top_channels"][0]["channel_name"], "pr-reviews-live")

            # Direct store loader works identically offline
            direct = load_insights_from_store(store, days=7, guild_id=_GUILD_ID, default_members_intent=True)
            self.assertEqual(direct["totals"]["messages"], 1)

            # Unavailable helper shape
            unavail = unavailable_insights("Worker down @everyone", days=30)
            self.assertFalse(unavail["available"])
            self.assertNotIn("@everyone", unavail["detail"])
            self.assertEqual(unavail["metrics"]["member_joins"], "unavailable")

    def test_worker_client_fetch_insights_validates_days_and_redacts_errors(self) -> None:
        client = WorkerApiClient(
            WorkerApiSettings("http://lol-lm61:10000", _TOKEN),
            opener=lambda req, timeout=8.0: (_ for _ in ()).throw(URLError(f"boom {_TOKEN}")),
        )
        with self.assertRaises(ValueError):
            client.fetch_insights(days=0)
        with self.assertRaises(ValueError):
            client.fetch_insights(days=91)
        with self.assertRaises(WorkerApiError) as ctx:
            client.fetch_insights(days=30)
        self.assertNotIn(_TOKEN, str(ctx.exception))

        auth_client = WorkerApiClient(
            WorkerApiSettings("http://lol-lm61:10000", _TOKEN),
            opener=lambda req, timeout=8.0: (_ for _ in ()).throw(
                HTTPError(req.full_url, 401, "Unauthorized", {}, io.BytesIO(f"bad {_TOKEN}".encode()))
            ),
        )
        with self.assertRaises(WorkerApiError) as ctx_401:
            auth_client.fetch_insights(days=7)
        self.assertNotIn(_TOKEN, str(ctx_401.exception))


if __name__ == "__main__":
    unittest.main()
