"""Offline stdlib-only unit tests for Discord OAuth2 member verification."""

from __future__ import annotations

import asyncio
import io
import json
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest import mock
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlsplit

from aria.core.api import TransientAPIError
from aria.core.config import get_config
from aria.core.gateway import Gateway, build_intents, commands_for_guild
from aria.core.interactions import handle_interaction
from aria.core.internal_api import dispatch_internal_request
from aria.core.store import Store
from aria.integrations.discord_verify import (
    assign_unverified_role_on_join,
    assign_verified_role,
    build_verify_panel_message,
    format_grandfather_summary,
    grandfather_verified_role,
    is_server_admin,
    remove_unverified_role,
    select_verify_panel_emojis,
    verify_slash_commands,
)
from dashboard.server.auth import (
    configured_verify_ingest_secret,
    is_verify_ingest_configured,
    verify_ingest_bearer_header,
)
from dashboard.server.discord_oauth import (
    STATE_TTL_SECONDS,
    DiscordOAuthClient,
    DiscordOAuthError,
    build_discord_authorize_url,
    create_oauth_state,
    load_discord_verify_settings,
    validate_discord_user_for_verification,
    verify_oauth_state,
)
from dashboard.server.verified_members import (
    csv_safe_cell,
    ingest_verified_member_to_store,
    ingest_verified_member_to_worker,
    load_verified_members_from_store,
    load_verified_members_from_worker,
    parse_verified_member_ingest_payload,
    parse_verified_members_query,
    render_verified_members_csv,
)
from dashboard.server.worker_client import WorkerApiClient, WorkerApiSettings

_INTERNAL_TOKEN = "internal-secret-token-98765"
_REPO = "BerriAI/litellm"


def _base_bot_env(**extra: str) -> dict[str, str]:
    env = {
        "DISCORD_BOT_TOKEN": "bot-secret-token-value",
        "OSS_CONTRIBUTIONS_CHANNEL_ID": "111111111111111111",
        "ANNOUNCEMENTS_CHANNEL_ID": "222222222222222222",
    }
    env.update(extra)
    return env


def _base_verify_env(**extra: str) -> dict[str, str]:
    env = {
        "DISCORD_CLIENT_ID": "123456789012345678",
        "DISCORD_CLIENT_SECRET": "discord-client-secret-xyz",
        "DISCORD_OAUTH_REDIRECT_URI": "https://aria-dashboard.onrender.com/auth/discord/callback",
        "DISCORD_GUILD_ID": "999888777666555444",
        "DISCORD_VERIFIED_ROLE_ID": "444555666777888999",
        "DISCORD_BOT_TOKEN": "discord-bot-token-secret",
        "DISCORD_VERIFY_STATE_SECRET": "verify-hmac-state-secret-123",
    }
    env.update(extra)
    return env


class _FakeHTTPResponse:
    def __init__(self, payload: object = b"", *, status: int = 200) -> None:
        self.status = status
        if isinstance(payload, bytes):
            self._raw = payload
        else:
            self._raw = json.dumps(payload).encode("utf-8")

    def read(self, limit: int = -1) -> bytes:
        return self._raw if limit < 0 else self._raw[:limit]

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *_args: object) -> None:
        return None


class VerifiedMembersStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = Store(":memory:")
        self.addCleanup(self.store.close)

    def test_schema_has_no_oauth_token_columns(self) -> None:
        cols = {
            row[1]
            for row in self.store._conn.execute("PRAGMA table_info(verified_members)").fetchall()
        }
        self.assertEqual(
            cols,
            {
                "discord_user_id",
                "discord_username",
                "discord_global_name",
                "email",
                "email_verified",
                "guild_id",
                "role_assigned_at",
                "verified_at",
                "updated_at",
            },
        )
        self.assertNotIn("access_token", cols)
        self.assertNotIn("refresh_token", cols)

    def test_upsert_dedupe_and_role_assigned_preservation(self) -> None:
        first = self.store.upsert_verified_member(
            "100000000000000001",
            discord_username="alice",
            discord_global_name="Alice A",
            email="alice@gmail.com",
            email_verified=True,
            guild_id="999888777666555444",
            verified_at="2026-12-01T10:00:00+00:00",
            updated_at="2026-12-01T10:00:00+00:00",
        )
        self.assertEqual(first["discord_user_id"], "100000000000000001")
        self.assertTrue(first["email_verified"])
        self.assertIsNone(first["role_assigned_at"])

        assigned = self.store.mark_verified_member_role_assigned(
            "100000000000000001",
            "2026-12-01T10:00:05+00:00",
        )
        assert assigned is not None
        self.assertEqual(assigned["role_assigned_at"], "2026-12-01T10:00:05+00:00")

        # Re-verifying updates profile/email but keeps original verified_at and existing role_assigned_at
        updated = self.store.upsert_verified_member(
            "100000000000000001",
            discord_username="alice_new",
            discord_global_name="Alice Updated",
            email="alice.new@gmail.com",
            email_verified=True,
            guild_id="999888777666555444",
            verified_at="2026-12-10T12:00:00+00:00",
            updated_at="2026-12-10T12:00:00+00:00",
        )
        self.assertEqual(self.store.count_verified_members(), 1)
        self.assertEqual(updated["discord_username"], "alice_new")
        self.assertEqual(updated["email"], "alice.new@gmail.com")
        self.assertEqual(updated["verified_at"], "2026-12-01T10:00:00+00:00")
        self.assertEqual(updated["role_assigned_at"], "2026-12-01T10:00:05+00:00")
        self.assertEqual(updated["updated_at"], "2026-12-10T12:00:00+00:00")

    def test_search_and_github_identity_joins_without_duplicates(self) -> None:
        # User 1: linked via github_links
        self.store.link_account("100000000000000001", "alice-gh", 42, "2026-11-01T00:00:00+00:00")
        self.store.upsert_verified_member(
            "100000000000000001",
            discord_username="alice",
            discord_global_name="Alice",
            email="alice@gmail.com",
            email_verified=True,
            guild_id="999888777666555444",
            role_assigned_at="2026-12-01T01:00:00+00:00",
            verified_at="2026-12-01T01:00:00+00:00",
        )

        # User 2: matched via multiple github_discord_matches rows -> must NOT duplicate
        self.store.save_confirmed_match(
            "bob-low",
            "100000000000000002",
            method="heuristic",
            confidence=0.65,
            matched_at="2026-11-02T00:00:00+00:00",
        )
        self.store.save_confirmed_match(
            "bob-best",
            "100000000000000002",
            method="heuristic",
            confidence=0.92,
            matched_at="2026-11-03T00:00:00+00:00",
        )
        self.store.upsert_verified_member(
            "100000000000000002",
            discord_username="bobby",
            discord_global_name="Bob Builder",
            email="bob@example.org",
            email_verified=False,
            guild_id="999888777666555444",
            verified_at="2026-12-02T01:00:00+00:00",
        )

        # User 3: matched via contributors table
        self.store.upsert_contributor_identity(
            discord_user_id="100000000000000003",
            discord_username="carol",
            github_login="carol-dev",
            mapping_source="manual",
            confidence=1.0,
            seen_at="2026-11-04T00:00:00+00:00",
        )
        self.store.upsert_verified_member(
            "100000000000000003",
            discord_username="carol",
            discord_global_name="Carol C",
            email="carol@proton.me",
            email_verified=True,
            guild_id="999888777666555444",
            role_assigned_at="2026-12-03T01:00:00+00:00",
            verified_at="2026-12-03T01:00:00+00:00",
        )

        all_rows = self.store.list_verified_members()
        self.assertEqual(len(all_rows), 3)
        by_id = {row["discord_user_id"]: row for row in all_rows}
        self.assertEqual(by_id["100000000000000001"]["github_login"], "alice-gh")
        self.assertEqual(by_id["100000000000000002"]["github_login"], "bob-best")
        self.assertEqual(by_id["100000000000000003"]["github_login"], "carol-dev")

        # Search by GitHub handle, email, and username
        self.assertEqual(len(self.store.list_verified_members(query="alice-gh")), 1)
        self.assertEqual(len(self.store.list_verified_members(query="proton.me")), 1)
        self.assertEqual(len(self.store.list_verified_members(query="Bob Builder")), 1)
        self.assertEqual(self.store.count_verified_members(query="bob-best"), 1)

        summary = self.store.verified_members_summary()
        self.assertEqual(
            summary,
            {"total": 3, "email_verified": 2, "role_assigned": 2, "github_linked": 3},
        )

    def test_validation_rejects_bad_ids_and_emails(self) -> None:
        with self.assertRaises(ValueError):
            self.store.upsert_verified_member("not-a-snowflake", email="a@b.com")
        with self.assertRaises(ValueError):
            self.store.upsert_verified_member("100000000000000001", email="not-an-email")


class DiscordOAuthHelpersTests(unittest.TestCase):
    def test_settings_fail_closed_when_incomplete(self) -> None:
        self.assertIsNone(load_discord_verify_settings({}))
        for missing_key in (
            "DISCORD_CLIENT_ID",
            "DISCORD_CLIENT_SECRET",
            "DISCORD_OAUTH_REDIRECT_URI",
            "DISCORD_GUILD_ID",
            "DISCORD_VERIFIED_ROLE_ID",
            "DISCORD_BOT_TOKEN",
            "DISCORD_VERIFY_STATE_SECRET",
        ):
            env = _base_verify_env()
            env.pop(missing_key)
            with self.subTest(missing=missing_key):
                self.assertIsNone(load_discord_verify_settings(env))

    def test_settings_fallbacks_and_worker_mode(self) -> None:
        env = _base_verify_env()
        env.pop("DISCORD_VERIFY_STATE_SECRET")
        env["DASHBOARD_SESSION_SECRET"] = "fallback-session-secret"
        settings = load_discord_verify_settings(env)
        assert settings is not None
        self.assertEqual(settings.state_secret, "fallback-session-secret")
        self.assertTrue(settings.require_verified_email)
        self.assertNotIn("discord-client-secret-xyz", repr(settings))
        self.assertNotIn("discord-bot-token-secret", repr(settings))

        # Fallback to DASHBOARD_PASSWORD and worker-delegated bot token
        env2 = _base_verify_env(REQUIRE_VERIFIED_EMAIL="false")
        env2.pop("DISCORD_VERIFY_STATE_SECRET")
        env2.pop("DISCORD_BOT_TOKEN")
        env2["DASHBOARD_PASSWORD"] = "dash-pass-fallback"
        self.assertIsNone(load_discord_verify_settings(env2, has_worker=False))
        settings2 = load_discord_verify_settings(env2, has_worker=True)
        assert settings2 is not None
        self.assertEqual(settings2.state_secret, "dash-pass-fallback")
        self.assertFalse(settings2.require_verified_email)

        # Fallback to INTERNAL_API_TOKEN on standalone aria-verify (no DASHBOARD_PASSWORD / DISCORD_BOT_TOKEN)
        env3 = _base_verify_env()
        env3.pop("DISCORD_VERIFY_STATE_SECRET")
        env3.pop("DISCORD_BOT_TOKEN")
        env3["INTERNAL_API_TOKEN"] = "internal-worker-token-xyz"
        self.assertIsNone(load_discord_verify_settings(env3, has_worker=False))
        settings3 = load_discord_verify_settings(env3, has_worker=True)
        assert settings3 is not None
        self.assertEqual(settings3.state_secret, "internal-worker-token-xyz")
        self.assertTrue(settings3.require_verified_email)

    def test_oauth_state_roundtrip_and_rejections(self) -> None:
        secret = "state-secret-key"
        now = 1_760_000_000.0
        state = create_oauth_state(secret, now=now, ttl_seconds=STATE_TTL_SECONDS)
        self.assertTrue(verify_oauth_state(state, state, secret, now=now + 30))
        self.assertFalse(verify_oauth_state(state, "different-cookie", secret, now=now + 30))
        self.assertFalse(verify_oauth_state(state, state, "wrong-secret", now=now + 30))
        self.assertFalse(verify_oauth_state(state, state, secret, now=now + STATE_TTL_SECONDS + 1))
        self.assertFalse(verify_oauth_state(state[:-1] + ("0" if state[-1] != "0" else "1"), state, secret, now=now + 10))
        self.assertFalse(verify_oauth_state("", state, secret, now=now + 10))
        self.assertFalse(verify_oauth_state(state, None, secret, now=now + 10))

    def test_authorize_url_uses_identify_email_and_consent(self) -> None:
        settings = load_discord_verify_settings(_base_verify_env())
        assert settings is not None
        url = build_discord_authorize_url(settings, "v1.123.abc.sig")
        parts = urlsplit(url)
        self.assertEqual(parts.scheme, "https")
        self.assertEqual(parts.netloc, "discord.com")
        self.assertEqual(parts.path, "/oauth2/authorize")
        qs = parse_qs(parts.query)
        self.assertEqual(qs["client_id"], [settings.client_id])
        self.assertEqual(qs["redirect_uri"], [settings.redirect_uri])
        self.assertEqual(qs["response_type"], ["code"])
        self.assertEqual(qs["scope"], ["identify email"])
        self.assertEqual(qs["state"], ["v1.123.abc.sig"])
        self.assertEqual(qs["prompt"], ["consent"])

    def test_discord_oauth_client_exchange_fetch_and_role_assignment(self) -> None:
        settings = load_discord_verify_settings(_base_verify_env())
        assert settings is not None
        calls: list[tuple[str, str]] = []

        def opener(req, timeout=10.0):
            calls.append((req.get_method(), req.full_url))
            if req.full_url.endswith("/oauth2/token"):
                return _FakeHTTPResponse({
                    "access_token": "ephemeral-access-tok",
                    "refresh_token": "should-be-discarded",
                    "token_type": "Bearer",
                })
            if req.full_url.endswith("/users/@me"):
                self.assertEqual(req.get_header("Authorization"), "Bearer ephemeral-access-tok")
                return _FakeHTTPResponse({
                    "id": "100000000000000099",
                    "username": "newmember",
                    "global_name": "New Member",
                    "email": "personal@gmail.com",
                    "verified": True,
                })
            if "/roles/" in req.full_url:
                self.assertEqual(req.get_header("Authorization"), f"Bot {settings.bot_token}")
                return _FakeHTTPResponse(b"", status=204)
            raise AssertionError(f"Unexpected URL: {req.full_url}")

        client = DiscordOAuthClient(opener=opener)
        tok = client.exchange_code(settings, "oauth-code-12345")
        self.assertEqual(tok, "ephemeral-access-tok")
        user = client.fetch_user(tok)
        self.assertEqual(user["email"], "personal@gmail.com")
        self.assertTrue(user["verified"])
        role_res = client.assign_role(
            settings.guild_id, user["id"], settings.verified_role_id, settings.bot_token
        )
        self.assertEqual(role_res["status"], "assigned")
        self.assertEqual(len(calls), 3)

    def test_discord_oauth_client_role_404_and_403_and_network_errors(self) -> None:
        settings = load_discord_verify_settings(_base_verify_env())
        assert settings is not None

        def opener_404(req, timeout=10.0):
            raise HTTPError(req.full_url, 404, "Not Found", {}, io.BytesIO(b'{"code":10007}'))

        res_404 = DiscordOAuthClient(opener=opener_404).assign_role(
            settings.guild_id, "100000000000000099", settings.verified_role_id, settings.bot_token
        )
        self.assertEqual(res_404["status"], "not_in_guild")
        self.assertEqual(res_404["http_status"], 404)

        def opener_403(req, timeout=10.0):
            raise HTTPError(req.full_url, 403, "Forbidden", {}, io.BytesIO(b'{"code":50013}'))

        res_403 = DiscordOAuthClient(opener=opener_403).assign_role(
            settings.guild_id, "100000000000000099", settings.verified_role_id, settings.bot_token
        )
        self.assertEqual(res_403["status"], "error")
        self.assertEqual(res_403["http_status"], 403)

        def opener_net(req, timeout=10.0):
            raise URLError("connection refused")

        with self.assertRaises(DiscordOAuthError):
            DiscordOAuthClient(opener=opener_net).exchange_code(settings, "oauth-code-12345")

    def test_user_validation_email_rules(self) -> None:
        ok, err = validate_discord_user_for_verification(
            {"id": "100000000000000001", "username": "u", "global_name": "U", "email": "u@gmail.com", "verified": True}
        )
        self.assertIsNone(err)
        assert ok is not None
        self.assertEqual(ok["email"], "u@gmail.com")

        _, err_missing = validate_discord_user_for_verification(
            {"id": "100000000000000001", "username": "u", "email": "", "verified": False}
        )
        self.assertEqual(err_missing, "missing_email")

        _, err_unverified = validate_discord_user_for_verification(
            {"id": "100000000000000001", "username": "u", "email": "u@gmail.com", "verified": False},
            require_verified_email=True,
        )
        self.assertEqual(err_unverified, "unverified_email")

        ok_unverified, err_allowed = validate_discord_user_for_verification(
            {"id": "100000000000000001", "username": "u", "email": "u@gmail.com", "verified": False},
            require_verified_email=False,
        )
        self.assertIsNone(err_allowed)
        assert ok_unverified is not None


class InternalApiAndCsvTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = Store(":memory:")
        self.addCleanup(self.store.close)
        self.now = lambda: datetime(2026, 12, 21, 15, 0, tzinfo=timezone.utc)
        self.config = get_config(_base_bot_env(
            DISCORD_GUILD_ID="999888777666555444",
            DISCORD_VERIFIED_ROLE_ID="444555666777888999",
            DISCORD_OAUTH_REDIRECT_URI="https://aria-dashboard.onrender.com/auth/discord/callback",
        ))

    def _call(
        self,
        method: str,
        target: str,
        *,
        body: bytes = b"",
        auth: str | None = f"Bearer {_INTERNAL_TOKEN}",
    ) -> tuple[int, dict]:
        return dispatch_internal_request(
            self.store,
            _REPO,
            _INTERNAL_TOKEN,
            method=method,
            target=target,
            authorization=auth,
            body=body,
            now=self.now,
            config=self.config,
            default_guild_id=self.config.discord_guild_id or "",
        )

    def test_internal_api_auth_upsert_list_and_token_rejection(self) -> None:
        status, _ = self._call("GET", "/internal/verified-members", auth=None)
        self.assertEqual(status, 401)

        # Reject OAuth tokens in body
        bad_body = json.dumps({
            "discord_user_id": "100000000000000001",
            "email": "a@gmail.com",
            "access_token": "leak",
        }).encode("utf-8")
        status, payload = self._call("PUT", "/internal/verified-members", body=bad_body)
        self.assertEqual(status, 400)
        self.assertIn("OAuth tokens", payload["error"])

        # Upsert with worker-side role assignment
        good_body = json.dumps({
            "discord_user_id": "100000000000000001",
            "discord_username": "alice",
            "discord_global_name": "Alice",
            "email": "alice@gmail.com",
            "email_verified": True,
            "assign_role": True,
        }).encode("utf-8")
        with mock.patch(
            "aria.integrations.discord_verify.assign_verified_role",
            return_value={"status": "assigned", "http_status": 204, "detail": ""},
        ) as assign_mock:
            status, payload = self._call("PUT", "/internal/verified-members", body=good_body)
        self.assertEqual(status, 200)
        assign_mock.assert_called_once()
        self.assertEqual(payload["role_assignment"]["status"], "assigned")
        self.assertEqual(payload["member"]["role_assigned_at"], "2026-12-21T15:00:00+00:00")

        # List and get single
        status, listed = self._call("GET", "/internal/verified-members?q=alice")
        self.assertEqual(status, 200)
        self.assertEqual(listed["total"], 1)
        self.assertEqual(listed["members"][0]["email"], "alice@gmail.com")

        status, single = self._call("GET", "/internal/verified-members/100000000000000001")
        self.assertEqual(status, 200)
        self.assertEqual(single["member"]["discord_username"], "alice")

    def test_worker_client_roundtrip_and_csv_formula_escaping(self) -> None:
        self.store.upsert_verified_member(
            "100000000000000010",
            discord_username="=CMD('calc')",
            discord_global_name="+Evil\nName",
            email="user@example.com",
            email_verified=True,
            guild_id="999888777666555444",
            verified_at="2026-12-21T10:00:00+00:00",
        )
        self.store.upsert_verified_member(
            "100000000000000011",
            discord_username="-dash",
            discord_global_name="@mention_formula",
            email="safe@gmail.com",
            email_verified=True,
            guild_id="999888777666555444",
            verified_at="2026-12-21T11:00:00+00:00",
        )

        def fake_opener(req, timeout=8.0):
            target = req.full_url.removeprefix("http://worker:10000")
            status, payload = self._call(
                req.get_method(),
                target,
                body=req.data or b"",
                auth=req.get_header("Authorization"),
            )
            return _FakeHTTPResponse(payload, status=status)

        client = WorkerApiClient(
            WorkerApiSettings(base_url="http://worker:10000", token=_INTERNAL_TOKEN),
            opener=fake_opener,
        )
        loaded = load_verified_members_from_worker(client, q="", limit=100, offset=0)
        self.assertTrue(loaded["available"])
        self.assertEqual(loaded["total"], 2)

        csv_text = render_verified_members_csv(loaded["members"])
        self.assertIn("'=CMD('calc')", csv_text)
        self.assertIn("'+EvilName", csv_text)
        self.assertIn("'-dash", csv_text)
        self.assertIn("'@mention_formula", csv_text)
        self.assertEqual(csv_safe_cell("+Evil\nName"), "'+Evil Name")
        self.assertEqual(csv_safe_cell("=1+1"), "'=1+1")
        self.assertEqual(csv_safe_cell("+SUM(A1:A2)"), "'+SUM(A1:A2)")
        self.assertEqual(csv_safe_cell("-10"), "'-10")
        self.assertEqual(csv_safe_cell("@cmd"), "'@cmd")
        self.assertEqual(csv_safe_cell("normal@gmail.com"), "normal@gmail.com")

        # Local store loader & query parser
        parsed = parse_verified_members_query(q="safe", limit="50", offset="0")
        local_loaded = load_verified_members_from_store(self.store, **parsed)
        self.assertEqual(local_loaded["filtered_total"], 1)


class DiscordBotVerifyCommandsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = Store(":memory:")
        self.addCleanup(self.store.close)

    def test_config_derives_verify_url_and_hides_commands_when_unset(self) -> None:
        unconfigured = get_config(_base_bot_env(DISCORD_GUILD_ID="999888777666555444"))
        self.assertIsNone(unconfigured.discord_verified_role_id)
        self.assertIsNone(unconfigured.discord_verify_url)
        self.assertEqual(verify_slash_commands(unconfigured), [])
        self.assertNotIn("post-verify-panel", [c["name"] for c in commands_for_guild(unconfigured)])
        self.assertNotIn("grandfather-verified-role", [c["name"] for c in commands_for_guild(unconfigured)])

        derived = get_config(_base_bot_env(
            DISCORD_GUILD_ID="999888777666555444",
            DISCORD_VERIFIED_ROLE_ID="444555666777888999",
            DISCORD_OAUTH_REDIRECT_URI="https://aria-dashboard.onrender.com/auth/discord/callback",
        ))
        self.assertEqual(derived.discord_verify_url, "https://aria-dashboard.onrender.com/auth/discord/verify")
        names = [c["name"] for c in commands_for_guild(derived)]
        self.assertIn("post-verify-panel", names)
        self.assertIn("grandfather-verified-role", names)

    def test_verify_panel_message_and_admin_slash_command(self) -> None:
        expected_title = "Verify to join the LiteLLM Discord"
        expected_description = (
            "Welcome to the LiteLLM community! Click **Verify** below to complete a quick "
            "one-step verification and unlock the rest of the server."
        )
        panel = build_verify_panel_message("https://aria-dashboard.onrender.com/auth/discord/verify")
        self.assertEqual(panel["allowed_mentions"], {"parse": []})
        embed = panel["embeds"][0]
        self.assertEqual(embed["title"], expected_title)
        self.assertEqual(embed["description"], expected_description)
        self.assertTrue(embed["title"].isascii())
        self.assertTrue(embed["description"].isascii())
        combined_text = f"{embed['title']} {embed['description']}".lower()
        self.assertNotIn("what this shares", combined_text)
        self.assertNotIn("email", combined_text)
        self.assertNotIn("spam-free", combined_text)
        self.assertNotIn("authorizing via discord shares", combined_text)
        self.assertNotIn("fields", embed)
        self.assertNotIn("\U0001f685", embed["title"])
        self.assertNotIn("<:", f"{embed['title']} {embed['description']}")
        self.assertNotIn("<a:", f"{embed['title']} {embed['description']}")
        button = panel["components"][0]["components"][0]
        self.assertEqual(button["type"], 2)
        self.assertEqual(button["style"], 5)
        self.assertEqual(button["label"], "Verify")
        self.assertEqual(button["url"], "https://aria-dashboard.onrender.com/auth/discord/verify")
        self.assertNotIn("emoji", button)

        cfg = get_config(_base_bot_env(
            DISCORD_GUILD_ID="999888777666555444",
            DISCORD_VERIFIED_ROLE_ID="444555666777888999",
            DISCORD_VERIFY_URL="https://aria-dashboard.onrender.com/auth/discord/verify",
        ))

        # Non-admin (including message-only mod 1<<13) is rejected
        for perms in ("0", str(1 << 13)):
            self.assertFalse(is_server_admin({"member": {"permissions": perms}}))
            denied = handle_interaction(
                cfg,
                self.store,
                {
                    "type": 2,
                    "guild_id": "999888777666555444",
                    "channel_id": "555666777888999000",
                    "member": {"user": {"id": "100000000000000001"}, "permissions": perms},
                    "data": {"name": "post-verify-panel"},
                },
            )
            self.assertIn("only server admins", denied["data"]["content"])

        # Admin succeeds and posts panel with plain embed text and LiteLLM emoji only on Verify button
        fake_guild = SimpleNamespace(
            id=999888777666555444,
            emojis=[
                SimpleNamespace(name="random_cat", id=111111111111111111, animated=False),
                SimpleNamespace(name="litellm_logo", id=222222222222222222, animated=False),
                SimpleNamespace(name="berri_spark", id=333333333333333333, animated=True),
                SimpleNamespace(name="train_fast", id=444444444444444444, animated=False),
            ],
        )
        with mock.patch(
            "aria.integrations.discord_verify.post_message",
            return_value={"id": "777", "channel_id": "555666777888999000"},
        ) as post_mock:
            ok = handle_interaction(
                cfg,
                self.store,
                {
                    "type": 2,
                    "guild_id": "999888777666555444",
                    "channel_id": "555666777888999000",
                    "member": {"user": {"id": "100000000000000001"}, "permissions": str(1 << 3)},
                    "data": {"name": "post-verify-panel"},
                    "_guild": fake_guild,
                },
            )
        post_mock.assert_called_once()
        self.assertEqual(post_mock.call_args.args[0], "555666777888999000")
        posted_payload = post_mock.call_args.args[2]
        posted_embed = posted_payload["embeds"][0]
        self.assertEqual(posted_embed["title"], expected_title)
        self.assertEqual(posted_embed["description"], expected_description)
        self.assertTrue(posted_embed["title"].isascii())
        self.assertTrue(posted_embed["description"].isascii())
        posted_embed_text = f"{posted_embed['title']} {posted_embed['description']}"
        self.assertNotIn("<:", posted_embed_text)
        self.assertNotIn("<a:", posted_embed_text)
        self.assertNotIn("litellm_logo", posted_embed_text)
        self.assertNotIn("berri_spark", posted_embed_text)
        self.assertNotIn("train_fast", posted_embed_text)
        self.assertNotIn("random_cat", posted_embed_text)
        self.assertNotIn("what this shares", posted_embed["description"].lower())
        posted_button = posted_payload["components"][0]["components"][0]
        self.assertEqual(posted_button["label"], "Verify")
        self.assertEqual(
            posted_button["emoji"],
            {"id": "222222222222222222", "name": "litellm_logo", "animated": False},
        )
        self.assertIn("posted the verification panel", ok["data"]["content"])

    def test_verify_panel_emoji_priority_and_fallbacks(self) -> None:
        url = "https://aria-dashboard.onrender.com/auth/discord/verify"
        expected_title = "Verify to join the LiteLLM Discord"
        expected_description = (
            "Welcome to the LiteLLM community! Click **Verify** below to complete a quick "
            "one-step verification and unlock the rest of the server."
        )

        # Prioritizes litellm > berri > train > aria > verify/verified, skips unavailable/invalid, caps at 3
        guild_full = SimpleNamespace(
            emojis=[
                SimpleNamespace(name="shipit", id=100000000000000001, animated=False),
                SimpleNamespace(name="verified_check", id=100000000000000002, animated=False),
                SimpleNamespace(name="aria_bot", id=100000000000000003, animated=False),
                SimpleNamespace(name="litellm_locked", id=100000000000000004, animated=False, available=False),
                SimpleNamespace(name="bad name!", id=100000000000000005, animated=False),
                SimpleNamespace(name="BerriHeart", id=100000000000000006, animated=True),
                SimpleNamespace(name="LiteLLM_Train", id=100000000000000007, animated=False),
            ]
        )
        picked = select_verify_panel_emojis(guild_full, limit=3)
        self.assertEqual(
            [str(e) for e in picked],
            [
                "<:LiteLLM_Train:100000000000000007>",
                "<a:BerriHeart:100000000000000006>",
                "<:aria_bot:100000000000000003>",
            ],
        )

        # Generic guild custom emojis do not appear in embed or on Verify button
        guild_generic = SimpleNamespace(
            emojis=[
                SimpleNamespace(name="party", id=200000000000000001, animated=False),
                SimpleNamespace(name="wave", id=200000000000000002, animated=False),
            ]
        )
        generic_panel = build_verify_panel_message(url, guild=guild_generic)
        self.assertEqual(generic_panel["embeds"][0]["title"], expected_title)
        self.assertEqual(generic_panel["embeds"][0]["description"], expected_description)
        self.assertTrue(generic_panel["embeds"][0]["title"].isascii())
        self.assertTrue(generic_panel["embeds"][0]["description"].isascii())
        self.assertNotIn("<:", generic_panel["embeds"][0]["title"])
        self.assertNotIn("<:", generic_panel["embeds"][0]["description"])
        self.assertNotIn("emoji", generic_panel["components"][0]["components"][0])
        self.assertEqual(generic_panel["components"][0]["components"][0]["label"], "Verify")

        # Empty guild.emojis keeps embed plain text (no Unicode fallback emoji) and omits button emoji
        guild_empty = SimpleNamespace(emojis=[])
        empty_panel = build_verify_panel_message(url, guild=guild_empty)
        self.assertEqual(empty_panel["embeds"][0]["title"], expected_title)
        self.assertEqual(empty_panel["embeds"][0]["description"], expected_description)
        self.assertTrue(empty_panel["embeds"][0]["title"].isascii())
        self.assertTrue(empty_panel["embeds"][0]["description"].isascii())
        self.assertNotIn("\U0001f685", empty_panel["embeds"][0]["title"])
        self.assertNotIn("<:", empty_panel["embeds"][0]["title"])
        self.assertNotIn("<:", empty_panel["embeds"][0]["description"])
        self.assertNotIn("emoji", empty_panel["components"][0]["components"][0])

        # Lazy fetch_emojis fallback when guild.emojis cache is empty puts emoji only on Verify button
        async def _fetch_emojis():
            return [SimpleNamespace(name="verify_litellm", id=300000000000000001, animated=False)]

        guild_lazy = SimpleNamespace(id=999888777666555444, emojis=(), fetch_emojis=_fetch_emojis)
        cfg = get_config(_base_bot_env(
            DISCORD_GUILD_ID="999888777666555444",
            DISCORD_VERIFIED_ROLE_ID="444555666777888999",
            DISCORD_VERIFY_URL=url,
        ))
        with mock.patch(
            "aria.integrations.discord_verify.post_message",
            return_value={"id": "778", "channel_id": "555666777888999000"},
        ) as post_mock:
            handle_interaction(
                cfg,
                self.store,
                {
                    "type": 2,
                    "guild_id": "999888777666555444",
                    "channel_id": "555666777888999000",
                    "member": {"user": {"id": "100000000000000001"}, "permissions": str(1 << 3)},
                    "data": {"name": "post-verify-panel"},
                    "_guild": guild_lazy,
                },
            )
        lazy_payload = post_mock.call_args.args[2]
        self.assertEqual(lazy_payload["embeds"][0]["title"], expected_title)
        self.assertEqual(lazy_payload["embeds"][0]["description"], expected_description)
        self.assertTrue(lazy_payload["embeds"][0]["title"].isascii())
        self.assertTrue(lazy_payload["embeds"][0]["description"].isascii())
        self.assertNotIn("<:", lazy_payload["embeds"][0]["title"])
        self.assertNotIn("<:", lazy_payload["embeds"][0]["description"])
        self.assertEqual(
            lazy_payload["components"][0]["components"][0]["emoji"],
            {"id": "300000000000000001", "name": "verify_litellm", "animated": False},
        )

    def test_grandfather_dry_run_and_apply_with_pacing_and_retries(self) -> None:
        cfg = get_config(_base_bot_env(
            DISCORD_GUILD_ID="999888777666555444",
            DISCORD_VERIFIED_ROLE_ID="444555666777888999",
        ))
        members = [
            {"user": {"id": "100000000000000001", "bot": True}, "roles": []},
            {"user": {"id": "100000000000000002", "bot": False}, "roles": ["444555666777888999"]},
            {"user": {"id": "100000000000000003", "bot": False}, "roles": []},
            {"user": {"id": "100000000000000004", "bot": False}, "roles": []},
            {"user": {"id": "100000000000000005", "bot": False}, "roles": []},
        ]
        add_calls: list[str] = []
        sleeps: list[float] = []

        # Dry run touches zero roles
        dry_res = grandfather_verified_role(
            cfg,
            dry_run=True,
            fetch_members_fn=lambda g, t: members,
            add_role_fn=lambda g, u, r, t: add_calls.append(u),
            sleep_fn=sleeps.append,
        )
        self.assertEqual(add_calls, [])
        self.assertEqual(dry_res["scanned"], 5)
        self.assertEqual(dry_res["bots_skipped"], 1)
        self.assertEqual(dry_res["already_verified"], 1)
        self.assertEqual(dry_res["eligible"], 3)
        self.assertEqual(dry_res["granted"], 0)
        summary_dry = format_grandfather_summary(dry_res)
        self.assertIn("dry run", summary_dry.lower())
        self.assertIn("No roles were modified", summary_dry)

        # Apply mode with transient retry on user 4 and 404 on user 5
        attempts_for_4 = {"n": 0}

        def fake_add(g: str, u: str, r: str, t: str) -> None:
            add_calls.append(u)
            if u == "100000000000000004" and attempts_for_4["n"] == 0:
                attempts_for_4["n"] += 1
                raise TransientAPIError("rate limited", retry_after=0.5)
            if u == "100000000000000005":
                err = RuntimeError("discord.com returned HTTP 404")
                raise err

        live_res = grandfather_verified_role(
            cfg,
            dry_run=False,
            fetch_members_fn=lambda g, t: members,
            add_role_fn=fake_add,
            sleep_fn=sleeps.append,
            pace_seconds=0.25,
        )
        self.assertEqual(live_res["granted"], 2)
        self.assertEqual(live_res["not_found"], 1)
        self.assertEqual(live_res["failed"], 0)
        self.assertIn(0.25, sleeps)
        self.assertIn(0.5, sleeps)
        summary_live = format_grandfather_summary(live_res)
        self.assertIn("Granted Verified role: 2/3", summary_live)

    def test_assign_verified_role_classifies_404_and_403(self) -> None:
        res_ok = assign_verified_role(
            "999888777666555444",
            "100000000000000001",
            "444555666777888999",
            "bot-token",
            add_role_fn=lambda g, u, r, t: None,
        )
        self.assertEqual(res_ok["status"], "assigned")

        def raise_404(g, u, r, t):
            raise RuntimeError("discord.com returned HTTP 404")

        res_404 = assign_verified_role(
            "999888777666555444",
            "100000000000000001",
            "444555666777888999",
            "bot-token",
            add_role_fn=raise_404,
        )
        self.assertEqual(res_404["status"], "not_in_guild")

        def raise_403(g, u, r, t):
            raise RuntimeError("discord.com returned HTTP 403")

        res_403 = assign_verified_role(
            "999888777666555444",
            "100000000000000001",
            "444555666777888999",
            "bot-token",
            add_role_fn=raise_403,
        )
        self.assertEqual(res_403["status"], "error")
        self.assertEqual(res_403["http_status"], 403)


class UnverifiedRoleTests(unittest.TestCase):
    GUILD_ID = "999888777666555444"
    VERIFIED_ROLE_ID = "444555666777888999"
    UNVERIFIED_ROLE_ID = "555666777888999111"

    def setUp(self) -> None:
        self.store = Store(":memory:")
        self.addCleanup(self.store.close)
        self.now = lambda: datetime(2026, 12, 24, 15, 0, tzinfo=timezone.utc)

    def test_config_and_members_intent_default_for_unverified_role(self) -> None:
        # Unset -> None and discord_members_intent remains False (100% unchanged)
        unset_cfg = get_config(_base_bot_env(
            DISCORD_GUILD_ID=self.GUILD_ID,
            DISCORD_VERIFIED_ROLE_ID=self.VERIFIED_ROLE_ID,
        ))
        self.assertIsNone(unset_cfg.discord_unverified_role_id)
        self.assertFalse(unset_cfg.discord_members_intent)

        # Empty string -> treated as unset
        empty_cfg = get_config(_base_bot_env(
            DISCORD_GUILD_ID=self.GUILD_ID,
            DISCORD_VERIFIED_ROLE_ID=self.VERIFIED_ROLE_ID,
            DISCORD_UNVERIFIED_ROLE_ID="   ",
        ))
        self.assertIsNone(empty_cfg.discord_unverified_role_id)
        self.assertFalse(empty_cfg.discord_members_intent)

        # Set -> enables discord_members_intent by default so on_member_join fires
        set_cfg = get_config(_base_bot_env(
            DISCORD_GUILD_ID=self.GUILD_ID,
            DISCORD_VERIFIED_ROLE_ID=self.VERIFIED_ROLE_ID,
            DISCORD_UNVERIFIED_ROLE_ID=self.UNVERIFIED_ROLE_ID,
        ))
        self.assertEqual(set_cfg.discord_unverified_role_id, self.UNVERIFIED_ROLE_ID)
        self.assertTrue(set_cfg.discord_members_intent)

        # Verify build_intents enables intents.members when discord_members_intent is True
        class _FakeIntents:
            def __init__(self) -> None:
                self.guilds = False
                self.emojis_and_stickers = False
                self.guild_messages = False
                self.guild_reactions = False
                self.message_content = False
                self.members = False

            @classmethod
            def none(cls) -> _FakeIntents:
                return cls()

        fake_discord = SimpleNamespace(Intents=_FakeIntents)
        intents_on = build_intents(fake_discord, members=set_cfg.discord_members_intent)
        self.assertTrue(intents_on.members)
        intents_off = build_intents(fake_discord, members=unset_cfg.discord_members_intent)
        self.assertFalse(intents_off.members)

        # Explicit DISCORD_MEMBERS_INTENT=false is still respected
        explicit_false = get_config(_base_bot_env(
            DISCORD_GUILD_ID=self.GUILD_ID,
            DISCORD_VERIFIED_ROLE_ID=self.VERIFIED_ROLE_ID,
            DISCORD_UNVERIFIED_ROLE_ID=self.UNVERIFIED_ROLE_ID,
            DISCORD_MEMBERS_INTENT="false",
        ))
        self.assertFalse(explicit_false.discord_members_intent)

        # Invalid or duplicate role ID rejected
        with self.assertRaises(ValueError):
            get_config(_base_bot_env(DISCORD_UNVERIFIED_ROLE_ID="not-a-snowflake"))
        with self.assertRaises(ValueError):
            get_config(_base_bot_env(
                DISCORD_VERIFIED_ROLE_ID=self.VERIFIED_ROLE_ID,
                DISCORD_UNVERIFIED_ROLE_ID=self.VERIFIED_ROLE_ID,
            ))

        # Dashboard OAuth settings parse optional DISCORD_UNVERIFIED_ROLE_ID
        s_unset = load_discord_verify_settings(_base_verify_env())
        assert s_unset is not None
        self.assertIsNone(s_unset.unverified_role_id)

        s_set = load_discord_verify_settings(
            _base_verify_env(DISCORD_UNVERIFIED_ROLE_ID=self.UNVERIFIED_ROLE_ID)
        )
        assert s_set is not None
        self.assertEqual(s_set.unverified_role_id, self.UNVERIFIED_ROLE_ID)

        s_same = load_discord_verify_settings(
            _base_verify_env(DISCORD_UNVERIFIED_ROLE_ID="444555666777888999")
        )
        assert s_same is not None
        self.assertIsNone(s_same.unverified_role_id)

    def test_unverified_role_unset_is_noop_on_join_and_verify(self) -> None:
        cfg = get_config(_base_bot_env(
            DISCORD_GUILD_ID=self.GUILD_ID,
            DISCORD_VERIFIED_ROLE_ID=self.VERIFIED_ROLE_ID,
        ))
        added: list[tuple[str, str, str]] = []
        removed: list[tuple[str, str, str]] = []

        new_member = SimpleNamespace(
            id=100000000000000050,
            bot=False,
            guild=SimpleNamespace(id=int(self.GUILD_ID)),
            roles=[],
        )
        join_res = assign_unverified_role_on_join(
            cfg,
            new_member,
            add_role_fn=lambda g, u, r, t: added.append((g, u, r)),
        )
        self.assertEqual(join_res["status"], "disabled")
        self.assertEqual(added, [])

        verify_res = assign_verified_role(
            self.GUILD_ID,
            "100000000000000050",
            self.VERIFIED_ROLE_ID,
            cfg.discord_token,
            unverified_role_id=cfg.discord_unverified_role_id,
            add_role_fn=lambda g, u, r, t: added.append((g, u, r)),
            remove_role_fn=lambda g, u, r, t: removed.append((g, u, r)),
        )
        self.assertEqual(verify_res, {"status": "assigned", "http_status": 204, "detail": ""})
        self.assertEqual(added, [(self.GUILD_ID, "100000000000000050", self.VERIFIED_ROLE_ID)])
        self.assertEqual(removed, [])

    def test_on_member_join_assigns_unverified_and_skips_bots_verified_and_wrong_guild(self) -> None:
        cfg = get_config(_base_bot_env(
            DISCORD_GUILD_ID=self.GUILD_ID,
            DISCORD_VERIFIED_ROLE_ID=self.VERIFIED_ROLE_ID,
            DISCORD_UNVERIFIED_ROLE_ID=self.UNVERIFIED_ROLE_ID,
        ))
        added: list[tuple[str, str, str]] = []

        def record_add(g: str, u: str, r: str, t: str) -> None:
            added.append((g, u, r))

        # 1. Non-bot new member without Verified -> assigns Unverified
        human = SimpleNamespace(
            id=100000000000000060,
            bot=False,
            guild=SimpleNamespace(id=int(self.GUILD_ID)),
            roles=[SimpleNamespace(id=int(self.GUILD_ID))],  # @everyone
        )
        res_human = assign_unverified_role_on_join(cfg, human, add_role_fn=record_add)
        self.assertEqual(res_human["status"], "assigned")
        self.assertEqual(added, [(self.GUILD_ID, "100000000000000060", self.UNVERIFIED_ROLE_ID)])

        # 2. Bot member -> skipped
        bot_member = SimpleNamespace(
            id=100000000000000061,
            bot=True,
            guild=SimpleNamespace(id=int(self.GUILD_ID)),
            roles=[],
        )
        res_bot = assign_unverified_role_on_join(cfg, bot_member, add_role_fn=record_add)
        self.assertEqual(res_bot, {"status": "skipped", "reason": "bot"})

        # 3. Member who already has Verified -> skipped
        already_verified = SimpleNamespace(
            id=100000000000000062,
            bot=False,
            guild=SimpleNamespace(id=int(self.GUILD_ID)),
            roles=[SimpleNamespace(id=int(self.VERIFIED_ROLE_ID))],
        )
        res_verified = assign_unverified_role_on_join(cfg, already_verified, add_role_fn=record_add)
        self.assertEqual(res_verified, {"status": "skipped", "reason": "already_verified"})

        # 4. Member who already has Unverified -> skipped
        already_unverified = SimpleNamespace(
            id=100000000000000063,
            bot=False,
            guild=SimpleNamespace(id=int(self.GUILD_ID)),
            roles=[SimpleNamespace(id=int(self.UNVERIFIED_ROLE_ID))],
        )
        res_unverified = assign_unverified_role_on_join(cfg, already_unverified, add_role_fn=record_add)
        self.assertEqual(res_unverified, {"status": "skipped", "reason": "already_unverified"})

        # 5. Member from a different guild -> skipped
        other_guild = SimpleNamespace(
            id=100000000000000064,
            bot=False,
            guild=SimpleNamespace(id=111222333444555666),
            roles=[],
        )
        res_other = assign_unverified_role_on_join(cfg, other_guild, add_role_fn=record_add)
        self.assertEqual(res_other, {"status": "skipped", "reason": "wrong_guild"})

        # Still only the single human member got assigned
        self.assertEqual(len(added), 1)

        # 6. Discord HTTP 403 / 404 / transient errors handled gracefully without crashing
        def raise_403(g: str, u: str, r: str, t: str) -> None:
            raise RuntimeError("discord.com returned HTTP 403")

        res_403 = assign_unverified_role_on_join(cfg, human, add_role_fn=raise_403)
        self.assertEqual(res_403["status"], "error")
        self.assertEqual(res_403["http_status"], 403)

        def raise_404(g: str, u: str, r: str, t: str) -> None:
            raise RuntimeError("discord.com returned HTTP 404")

        res_404 = assign_unverified_role_on_join(cfg, human, add_role_fn=raise_404)
        self.assertEqual(res_404["status"], "not_in_guild")
        self.assertEqual(res_404["http_status"], 404)

        def raise_transient(g: str, u: str, r: str, t: str) -> None:
            raise TransientAPIError("rate limited", retry_after=1.0)

        res_transient = assign_unverified_role_on_join(cfg, human, add_role_fn=raise_transient)
        self.assertEqual(res_transient["status"], "error")
        self.assertEqual(res_transient["http_status"], 503)

    def test_verify_assigns_verified_and_removes_unverified_tolerating_404_and_errors(self) -> None:
        calls: list[tuple[str, str, str, str]] = []

        # Happy path: adds Verified then removes Unverified
        res = assign_verified_role(
            self.GUILD_ID,
            "100000000000000070",
            self.VERIFIED_ROLE_ID,
            "bot-token",
            unverified_role_id=self.UNVERIFIED_ROLE_ID,
            add_role_fn=lambda g, u, r, t: calls.append(("add", g, u, r)),
            remove_role_fn=lambda g, u, r, t: calls.append(("remove", g, u, r)),
        )
        self.assertEqual(res["status"], "assigned")
        self.assertEqual(res["http_status"], 204)
        self.assertEqual(res["unverified_role_removal"]["status"], "removed")
        self.assertEqual(
            calls,
            [
                ("add", self.GUILD_ID, "100000000000000070", self.VERIFIED_ROLE_ID),
                ("remove", self.GUILD_ID, "100000000000000070", self.UNVERIFIED_ROLE_ID),
            ],
        )

        # Unverified role absent (404) -> ignored gracefully, verification still succeeds
        res_404 = assign_verified_role(
            self.GUILD_ID,
            "100000000000000071",
            self.VERIFIED_ROLE_ID,
            "bot-token",
            unverified_role_id=self.UNVERIFIED_ROLE_ID,
            add_role_fn=lambda g, u, r, t: None,
            remove_role_fn=lambda g, u, r, t: (_ for _ in ()).throw(RuntimeError("discord.com returned HTTP 404")),
        )
        self.assertEqual(res_404["status"], "assigned")
        self.assertEqual(res_404["unverified_role_removal"]["status"], "not_present")

        # Unverified removal fails with 403 -> logged, verification still succeeds
        with self.assertLogs(level="WARNING") as logs:
            res_403 = assign_verified_role(
                self.GUILD_ID,
                "100000000000000072",
                self.VERIFIED_ROLE_ID,
                "bot-token",
                unverified_role_id=self.UNVERIFIED_ROLE_ID,
                add_role_fn=lambda g, u, r, t: None,
                remove_role_fn=lambda g, u, r, t: (_ for _ in ()).throw(RuntimeError("discord.com returned HTTP 403")),
            )
        self.assertEqual(res_403["status"], "assigned")
        self.assertEqual(res_403["unverified_role_removal"]["status"], "error")
        self.assertEqual(res_403["unverified_role_removal"]["http_status"], 403)
        self.assertTrue(any("Unverified role" in line for line in logs.output))

        # If Verified assignment fails (e.g. 404), Unverified is NOT removed
        removed_on_fail: list[str] = []
        res_add_fail = assign_verified_role(
            self.GUILD_ID,
            "100000000000000073",
            self.VERIFIED_ROLE_ID,
            "bot-token",
            unverified_role_id=self.UNVERIFIED_ROLE_ID,
            add_role_fn=lambda g, u, r, t: (_ for _ in ()).throw(RuntimeError("discord.com returned HTTP 404")),
            remove_role_fn=lambda g, u, r, t: removed_on_fail.append(u),
        )
        self.assertEqual(res_add_fail["status"], "not_in_guild")
        self.assertEqual(removed_on_fail, [])

        # remove_unverified_role with None is a skipped no-op
        self.assertEqual(
            remove_unverified_role(self.GUILD_ID, "100000000000000070", None, "bot-token")["status"],
            "skipped",
        )

    def test_internal_api_verified_members_removes_unverified_when_configured(self) -> None:
        cfg_with_unverified = get_config(_base_bot_env(
            DISCORD_GUILD_ID=self.GUILD_ID,
            DISCORD_VERIFIED_ROLE_ID=self.VERIFIED_ROLE_ID,
            DISCORD_UNVERIFIED_ROLE_ID=self.UNVERIFIED_ROLE_ID,
        ))
        body = json.dumps({
            "discord_user_id": "100000000000000080",
            "discord_username": "newuser",
            "discord_global_name": "New User",
            "email": "newuser@example.com",
            "email_verified": True,
            "assign_role": True,
        }).encode("utf-8")

        events: list[tuple[str, str, str]] = []
        with (
            mock.patch(
                "aria.integrations.discord_verify.add_member_role",
                side_effect=lambda g, u, r, t: events.append(("add", u, r)),
            ),
            mock.patch(
                "aria.integrations.discord_verify.remove_member_role",
                side_effect=lambda g, u, r, t: events.append(("remove", u, r)),
            ),
        ):
            status, payload = dispatch_internal_request(
                self.store,
                _REPO,
                _INTERNAL_TOKEN,
                method="PUT",
                target="/internal/verified-members",
                authorization=f"Bearer {_INTERNAL_TOKEN}",
                body=body,
                now=self.now,
                config=cfg_with_unverified,
                default_guild_id=self.GUILD_ID,
            )
        self.assertEqual(status, 200)
        self.assertEqual(payload["role_assignment"]["status"], "assigned")
        self.assertEqual(payload["role_assignment"]["unverified_role_removal"]["status"], "removed")
        self.assertEqual(payload["member"]["role_assigned_at"], "2026-12-24T15:00:00+00:00")
        self.assertEqual(
            events,
            [
                ("add", "100000000000000080", self.VERIFIED_ROLE_ID),
                ("remove", "100000000000000080", self.UNVERIFIED_ROLE_ID),
            ],
        )

        # Even if remove_member_role raises 403, internal API still succeeds and sets role_assigned_at
        body2 = json.dumps({
            "discord_user_id": "100000000000000081",
            "discord_username": "newuser2",
            "email": "newuser2@example.com",
            "email_verified": True,
            "assign_role": True,
        }).encode("utf-8")
        with (
            mock.patch("aria.integrations.discord_verify.add_member_role"),
            mock.patch(
                "aria.integrations.discord_verify.remove_member_role",
                side_effect=RuntimeError("discord.com returned HTTP 403"),
            ),
        ):
            status2, payload2 = dispatch_internal_request(
                self.store,
                _REPO,
                _INTERNAL_TOKEN,
                method="PUT",
                target="/internal/verified-members",
                authorization=f"Bearer {_INTERNAL_TOKEN}",
                body=body2,
                now=self.now,
                config=cfg_with_unverified,
                default_guild_id=self.GUILD_ID,
            )
        self.assertEqual(status2, 200)
        self.assertEqual(payload2["role_assignment"]["status"], "assigned")
        self.assertEqual(payload2["role_assignment"]["unverified_role_removal"]["status"], "error")
        self.assertEqual(payload2["member"]["role_assigned_at"], "2026-12-24T15:00:00+00:00")

    def test_grandfather_removes_unverified_only_when_configured_and_present(self) -> None:
        members = [
            {"user": {"id": "100000000000000090", "bot": False}, "roles": [self.UNVERIFIED_ROLE_ID]},
            {"user": {"id": "100000000000000091", "bot": False}, "roles": []},
            {"user": {"id": "100000000000000092", "bot": False}, "roles": [self.VERIFIED_ROLE_ID]},
            {"user": {"id": "100000000000000093", "bot": False}, "roles": [self.UNVERIFIED_ROLE_ID]},
        ]

        # 1. When DISCORD_UNVERIFIED_ROLE_ID is unset -> zero removals
        cfg_unset = get_config(_base_bot_env(
            DISCORD_GUILD_ID=self.GUILD_ID,
            DISCORD_VERIFIED_ROLE_ID=self.VERIFIED_ROLE_ID,
        ))
        removed_unset: list[tuple[str, str]] = []
        res_unset = grandfather_verified_role(
            cfg_unset,
            dry_run=False,
            fetch_members_fn=lambda g, t: members,
            add_role_fn=lambda g, u, r, t: None,
            remove_role_fn=lambda g, u, r, t: removed_unset.append((u, r)),
            sleep_fn=lambda _s: None,
        )
        self.assertEqual(res_unset["granted"], 3)
        self.assertEqual(res_unset["unverified_removed"], 0)
        self.assertEqual(removed_unset, [])
        self.assertNotIn("Removed Unverified role", format_grandfather_summary(res_unset))

        # 2. When DISCORD_UNVERIFIED_ROLE_ID is set: dry run makes zero changes
        cfg_set = get_config(_base_bot_env(
            DISCORD_GUILD_ID=self.GUILD_ID,
            DISCORD_VERIFIED_ROLE_ID=self.VERIFIED_ROLE_ID,
            DISCORD_UNVERIFIED_ROLE_ID=self.UNVERIFIED_ROLE_ID,
        ))
        removed_dry: list[tuple[str, str]] = []
        res_dry = grandfather_verified_role(
            cfg_set,
            dry_run=True,
            fetch_members_fn=lambda g, t: members,
            add_role_fn=lambda g, u, r, t: None,
            remove_role_fn=lambda g, u, r, t: removed_dry.append((u, r)),
            sleep_fn=lambda _s: None,
        )
        self.assertEqual(removed_dry, [])
        self.assertEqual(res_dry["granted"], 0)

        # 3. Live run grants Verified and removes Unverified only for members who had it;
        #    handles a 403 removal error gracefully without failing the run.
        added_live: list[str] = []
        removed_live: list[tuple[str, str]] = []

        def fake_remove(g: str, u: str, r: str, t: str) -> None:
            removed_live.append((u, r))
            if u == "100000000000000093":
                raise RuntimeError("discord.com returned HTTP 403")

        res_live = grandfather_verified_role(
            cfg_set,
            dry_run=False,
            fetch_members_fn=lambda g, t: members,
            add_role_fn=lambda g, u, r, t: added_live.append(u),
            remove_role_fn=fake_remove,
            sleep_fn=lambda _s: None,
            pace_seconds=0.0,
        )
        self.assertEqual(
            added_live,
            ["100000000000000090", "100000000000000091", "100000000000000093"],
        )
        self.assertEqual(
            removed_live,
            [
                ("100000000000000090", self.UNVERIFIED_ROLE_ID),
                ("100000000000000093", self.UNVERIFIED_ROLE_ID),
            ],
        )
        self.assertEqual(res_live["granted"], 3)
        self.assertEqual(res_live["unverified_removed"], 1)
        self.assertEqual(res_live["unverified_remove_failed"], 1)
        summary = format_grandfather_summary(res_live)
        self.assertIn("Removed Unverified role: 1", summary)
        self.assertIn("Failed to remove Unverified role: 1", summary)

    def test_discord_oauth_client_remove_role_handles_204_404_403_and_network(self) -> None:
        settings = load_discord_verify_settings(
            _base_verify_env(DISCORD_UNVERIFIED_ROLE_ID=self.UNVERIFIED_ROLE_ID)
        )
        assert settings is not None

        def opener_204(req, timeout=10.0):
            self.assertEqual(req.get_method(), "DELETE")
            self.assertTrue(req.full_url.endswith(f"/roles/{self.UNVERIFIED_ROLE_ID}"))
            return _FakeHTTPResponse(b"", status=204)

        res_204 = DiscordOAuthClient(opener=opener_204).remove_role(
            settings.guild_id, "100000000000000099", self.UNVERIFIED_ROLE_ID, settings.bot_token
        )
        self.assertEqual(res_204["status"], "removed")

        def opener_404(req, timeout=10.0):
            raise HTTPError(req.full_url, 404, "Not Found", {}, io.BytesIO(b"{}"))

        res_404 = DiscordOAuthClient(opener=opener_404).remove_role(
            settings.guild_id, "100000000000000099", self.UNVERIFIED_ROLE_ID, settings.bot_token
        )
        self.assertEqual(res_404["status"], "not_present")

        def opener_403(req, timeout=10.0):
            raise HTTPError(req.full_url, 403, "Forbidden", {}, io.BytesIO(b"{}"))

        res_403 = DiscordOAuthClient(opener=opener_403).remove_role(
            settings.guild_id, "100000000000000099", self.UNVERIFIED_ROLE_ID, settings.bot_token
        )
        self.assertEqual(res_403["status"], "error")
        self.assertEqual(res_403["http_status"], 403)

        def opener_net(req, timeout=10.0):
            raise URLError("connection refused")

        res_net = DiscordOAuthClient(opener=opener_net).remove_role(
            settings.guild_id, "100000000000000099", self.UNVERIFIED_ROLE_ID, settings.bot_token
        )
        self.assertEqual(res_net["status"], "error")
        self.assertEqual(res_net["http_status"], 502)

    def test_gateway_on_member_join_wiring_and_intents(self) -> None:
        class _FakeIntents:
            def __init__(self) -> None:
                self.guilds = False
                self.emojis_and_stickers = False
                self.guild_messages = False
                self.guild_reactions = False
                self.message_content = False
                self.members = False

            @classmethod
            def none(cls) -> _FakeIntents:
                return cls()

        captured: dict[str, object] = {}

        class _FakeClient:
            def __init__(self, *, intents, max_messages=100) -> None:
                captured["intents"] = intents
                self.events: dict[str, object] = {}

            def event(self, fn):
                self.events[fn.__name__] = fn
                return fn

            async def start(self, _token: str) -> None:
                handler = self.events["on_member_join"]
                member = SimpleNamespace(
                    id=100000000000000095,
                    bot=False,
                    guild=SimpleNamespace(id=int(self.guild_id)),
                    roles=[],
                )
                await handler(member)

        _FakeClient.guild_id = self.GUILD_ID
        fake_discord = SimpleNamespace(Intents=_FakeIntents, Client=_FakeClient)

        # 1. With DISCORD_UNVERIFIED_ROLE_ID set -> intents.members=True and assigns Unverified
        cfg_on = get_config(_base_bot_env(
            DISCORD_GUILD_ID=self.GUILD_ID,
            DISCORD_VERIFIED_ROLE_ID=self.VERIFIED_ROLE_ID,
            DISCORD_UNVERIFIED_ROLE_ID=self.UNVERIFIED_ROLE_ID,
        ))
        added_on: list[tuple[str, str, str]] = []
        gw_on = Gateway()
        with (
            mock.patch("aria.core.gateway.install_gateway_patches"),
            mock.patch("aria.core.gateway._bind_command_tree", return_value=None),
            mock.patch(
                "aria.integrations.discord_verify.add_member_role",
                side_effect=lambda g, u, r, t: added_on.append((g, u, r)),
            ),
        ):
            asyncio.run(gw_on._serve(fake_discord, cfg_on, store=None))
        self.assertTrue(captured["intents"].members)
        self.assertEqual(added_on, [(self.GUILD_ID, "100000000000000095", self.UNVERIFIED_ROLE_ID)])

        # 2. With DISCORD_UNVERIFIED_ROLE_ID unset -> intents.members=False and no role assigned
        cfg_off = get_config(_base_bot_env(
            DISCORD_GUILD_ID=self.GUILD_ID,
            DISCORD_VERIFIED_ROLE_ID=self.VERIFIED_ROLE_ID,
        ))
        added_off: list[tuple[str, str, str]] = []
        gw_off = Gateway()
        with (
            mock.patch("aria.core.gateway.install_gateway_patches"),
            mock.patch("aria.core.gateway._bind_command_tree", return_value=None),
            mock.patch(
                "aria.integrations.discord_verify.add_member_role",
                side_effect=lambda g, u, r, t: added_off.append((g, u, r)),
            ),
        ):
            asyncio.run(gw_off._serve(fake_discord, cfg_off, store=None))
        self.assertFalse(captured["intents"].members)
        self.assertEqual(added_off, [])


class VerifiedMemberIngestHelpersTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = Store(":memory:")
        self.addCleanup(self.store.close)

    def test_verify_ingest_secret_auth_helpers(self) -> None:
        self.assertEqual(configured_verify_ingest_secret({}), "")
        self.assertFalse(is_verify_ingest_configured({}))
        self.assertFalse(is_verify_ingest_configured({"VERIFY_INGEST_SECRET": "   "}))
        self.assertFalse(verify_ingest_bearer_header("Bearer anything", env={}))

        env = {"VERIFY_INGEST_SECRET": "ingest-secret-xyz"}
        self.assertTrue(is_verify_ingest_configured(env))
        self.assertEqual(configured_verify_ingest_secret(env), "ingest-secret-xyz")
        self.assertTrue(verify_ingest_bearer_header("Bearer ingest-secret-xyz", env=env))
        self.assertTrue(verify_ingest_bearer_header("bearer ingest-secret-xyz", env=env))

        for bad_hdr in (
            None,
            "",
            "ingest-secret-xyz",
            "Bearer",
            "Bearer ",
            "Bearer wrong-secret",
            "Bearer ingest-secret-xyz extra",
            "Basic aW5nZXN0LXNlY3JldC14eXo=",
            "Token ingest-secret-xyz",
        ):
            with self.subTest(header=bad_hdr):
                self.assertFalse(verify_ingest_bearer_header(bad_hdr, env=env))

    def test_parse_verified_member_ingest_payload_validation_and_defaults(self) -> None:
        minimal = parse_verified_member_ingest_payload({"discord_user_id": "100000000000000042"})
        self.assertEqual(
            minimal,
            {
                "discord_user_id": "100000000000000042",
                "discord_username": "",
                "discord_global_name": "",
                "email": "",
                "email_verified": False,
                "guild_id": "",
            },
        )

        with_nulls = parse_verified_member_ingest_payload({
            "discord_user_id": " 100000000000000042 ",
            "discord_username": "alice",
            "discord_global_name": None,
            "email": None,
            "email_verified": False,
            "guild_id": None,
        })
        self.assertEqual(with_nulls["discord_user_id"], "100000000000000042")
        self.assertEqual(with_nulls["discord_username"], "alice")
        self.assertEqual(with_nulls["discord_global_name"], "")
        self.assertEqual(with_nulls["email"], "")
        self.assertEqual(with_nulls["guild_id"], "")

        full = parse_verified_member_ingest_payload({
            "discord_user_id": "100000000000000042",
            "discord_username": "alice",
            "discord_global_name": "Alice Dev",
            "email": "alice@example.com",
            "email_verified": True,
            "guild_id": "999888777666555444",
        })
        self.assertEqual(full["email"], "alice@example.com")
        self.assertTrue(full["email_verified"])
        self.assertEqual(full["guild_id"], "999888777666555444")

        for bad_payload in (
            None,
            [],
            {},
            {"discord_user_id": ""},
            {"discord_user_id": "   "},
            {"discord_user_id": None},
            {"discord_user_id": 100000000000000042},
            {"discord_user_id": "not-a-snowflake"},
            {"discord_user_id": "100000000000000042", "email": "not-an-email"},
            {"discord_user_id": "100000000000000042", "email_verified": "true"},
            {"discord_user_id": "100000000000000042", "email_verified": 1},
            {"discord_user_id": "100000000000000042", "guild_id": "bad-guild"},
            {"discord_user_id": "100000000000000042", "discord_username": 123},
            {"discord_user_id": "100000000000000042", "access_token": "leak"},
            {"discord_user_id": "100000000000000042", "refresh_token": "leak"},
        ):
            with self.subTest(payload=bad_payload):
                with self.assertRaises(ValueError):
                    parse_verified_member_ingest_payload(bad_payload)

    def test_ingest_to_store_and_worker_idempotent_with_optional_email(self) -> None:
        first_payload = parse_verified_member_ingest_payload({
            "discord_user_id": "100000000000000088",
            "discord_username": "oss_dev",
            "discord_global_name": "OSS Dev",
            "email": "oss@litellm.ai",
            "email_verified": True,
            "guild_id": "999888777666555444",
        })
        first = ingest_verified_member_to_store(
            self.store,
            first_payload,
            now_iso="2026-12-24T10:00:00+00:00",
        )
        self.assertEqual(first["email"], "oss@litellm.ai")
        self.assertTrue(first["email_verified"])
        self.assertEqual(first["verified_at"], "2026-12-24T10:00:00+00:00")

        # Repeated upsert with null email preserves original email and verified_at without duplicating
        second_payload = parse_verified_member_ingest_payload({
            "discord_user_id": "100000000000000088",
            "discord_username": "oss_dev_v2",
            "discord_global_name": "OSS Dev Updated",
            "email": None,
            "email_verified": False,
            "guild_id": None,
        })
        second = ingest_verified_member_to_store(
            self.store,
            second_payload,
            now_iso="2026-12-24T12:00:00+00:00",
        )
        self.assertEqual(self.store.count_verified_members(), 1)
        self.assertEqual(second["discord_username"], "oss_dev_v2")
        self.assertEqual(second["email"], "oss@litellm.ai")
        self.assertTrue(second["email_verified"])
        self.assertEqual(second["guild_id"], "999888777666555444")
        self.assertEqual(second["verified_at"], "2026-12-24T10:00:00+00:00")
        self.assertEqual(second["updated_at"], "2026-12-24T12:00:00+00:00")

        # Worker API roundtrip with omitted email
        worker_store = Store(":memory:")
        self.addCleanup(worker_store.close)

        def fake_opener(req, timeout=8.0):
            target = req.full_url.removeprefix("http://worker:10000")
            status, payload = dispatch_internal_request(
                worker_store,
                _REPO,
                _INTERNAL_TOKEN,
                method=req.get_method(),
                target=target,
                authorization=req.get_header("Authorization"),
                body=req.data or b"",
                now=lambda: datetime(2026, 12, 24, 15, 0, tzinfo=timezone.utc),
            )
            return _FakeHTTPResponse(payload, status=status)

        worker = WorkerApiClient(
            WorkerApiSettings(base_url="http://worker:10000", token=_INTERNAL_TOKEN),
            opener=fake_opener,
        )
        no_email_payload = parse_verified_member_ingest_payload({
            "discord_user_id": "100000000000000089",
            "discord_username": "noemail_user",
        })
        ingest_verified_member_to_worker(
            worker,
            no_email_payload,
            now_iso="2026-12-24T15:00:00+00:00",
        )
        loaded = load_verified_members_from_worker(worker, q="noemail_user", limit=50, offset=0)
        self.assertEqual(loaded["total"], 1)
        self.assertEqual(loaded["members"][0]["discord_user_id"], "100000000000000089")
        self.assertEqual(loaded["members"][0]["email"], "")
        csv_text = render_verified_members_csv(loaded["members"])
        self.assertIn("100000000000000089,noemail_user", csv_text)


if __name__ == "__main__":
    unittest.main()
