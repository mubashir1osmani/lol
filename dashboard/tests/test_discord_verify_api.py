"""FastAPI integration tests for Discord OAuth2 verification and Verified Members admin API."""

from __future__ import annotations

import base64
import io
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

from fastapi.testclient import TestClient

from aria.core.config import Config
from aria.core.internal_api import dispatch_internal_request
from aria.core.store import Store
from dashboard.server.app import create_app
from dashboard.server.discord_oauth import (
    STATE_COOKIE_NAME,
    STATE_TTL_SECONDS,
    DiscordOAuthClient,
    create_oauth_state,
)
from dashboard.server.worker_client import WorkerApiClient, WorkerApiSettings

_ADMIN_PASS = "super-secret-dashboard-pass"
_INTERNAL_TOKEN = "internal-api-secret-token-123"
_STATE_SECRET = "discord-verify-state-secret-456"


class _MockResponse:
    def __init__(self, payload: object = b"", *, status: int = 200) -> None:
        self.status = status
        if isinstance(payload, bytes):
            self._raw = payload
        else:
            self._raw = json.dumps(payload).encode("utf-8")

    def read(self, limit: int = -1) -> bytes:
        return self._raw if limit < 0 else self._raw[:limit]

    def __enter__(self) -> _MockResponse:
        return self

    def __exit__(self, *_args: object) -> None:
        return None


def _basic_auth_header(password: str = _ADMIN_PASS) -> dict[str, str]:
    encoded = base64.b64encode(f"admin:{password}".encode()).decode("ascii")
    return {"Authorization": f"Basic {encoded}"}


def _verify_env(**extra: str) -> dict[str, str]:
    env = {
        "DASHBOARD_PASSWORD": _ADMIN_PASS,
        "DISCORD_CLIENT_ID": "123456789012345678",
        "DISCORD_CLIENT_SECRET": "discord-oauth-client-secret",
        "DISCORD_OAUTH_REDIRECT_URI": "https://aria-dashboard.onrender.com/auth/discord/callback",
        "DISCORD_GUILD_ID": "999888777666555444",
        "DISCORD_VERIFIED_ROLE_ID": "444555666777888999",
        "DISCORD_BOT_TOKEN": "discord-bot-token-secret-xyz",
        "DISCORD_VERIFY_STATE_SECRET": _STATE_SECRET,
        "DISCORD_INVITE_URL": "https://discord.gg/litellm",
    }
    env.update(extra)
    return env


def _mock_discord_oauth_client(
    *,
    user_payload: dict | None = None,
    role_status: int = 204,
    fail_token: bool = False,
) -> tuple[DiscordOAuthClient, list[tuple[str, str]]]:
    calls: list[tuple[str, str]] = []
    default_user = {
        "id": "100000000000000042",
        "username": "newcomer",
        "global_name": "New Comer",
        "email": "newcomer@gmail.com",
        "verified": True,
    }
    user_data = default_user if user_payload is None else user_payload

    def opener(req, timeout=10.0):
        calls.append((req.get_method(), req.full_url))
        if req.full_url.endswith("/oauth2/token"):
            if fail_token:
                raise HTTPError(req.full_url, 400, "Bad Request", {}, io.BytesIO(b'{"error":"invalid_grant"}'))
            return _MockResponse({
                "access_token": "ephemeral-oauth-access-token-secret",
                "refresh_token": "ephemeral-oauth-refresh-token-secret",
                "token_type": "Bearer",
            })
        if req.full_url.endswith("/users/@me"):
            return _MockResponse(user_data)
        if "/roles/" in req.full_url:
            if role_status >= 400:
                raise HTTPError(req.full_url, role_status, "Error", {}, io.BytesIO(b"{}"))
            return _MockResponse(b"", status=role_status)
        raise AssertionError(f"Unexpected Discord URL: {req.full_url}")

    return DiscordOAuthClient(opener=opener), calls


class DiscordVerifyApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.frontend_dir = Path(self._tmp.name)
        (self.frontend_dir / "index.html").write_text("<html></html>", encoding="utf-8")
        (self.frontend_dir / "main.js").write_text("", encoding="utf-8")
        (self.frontend_dir / "styles.css").write_text("", encoding="utf-8")
        self.store = Store(":memory:")
        self.addCleanup(self.store.close)
        self.now_dt = datetime(2026, 12, 21, 20, 0, tzinfo=timezone.utc)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _build_app(
        self,
        *,
        env: dict[str, str],
        discord_client: DiscordOAuthClient | None = None,
        worker_client: WorkerApiClient | None = None,
    ):
        return create_app(
            env=env,
            frontend_dir=self.frontend_dir,
            store_factory=(lambda: self.store) if worker_client is None else None,
            worker_client_factory=(lambda: worker_client) if worker_client is not None else None,
            discord_oauth_client_factory=(lambda: discord_client) if discord_client is not None else None,
            clock=lambda: self.now_dt,
        )

    def test_unconfigured_verification_fails_closed_with_friendly_page(self) -> None:
        app = self._build_app(env={"DASHBOARD_PASSWORD": _ADMIN_PASS})
        client = TestClient(app)

        r1 = client.get("/auth/discord/verify", follow_redirects=False)
        self.assertEqual(r1.status_code, 503)
        self.assertIn("Verification is not enabled yet", r1.text)

        r2 = client.get("/verify", follow_redirects=False)
        self.assertEqual(r2.status_code, 503)

        r3 = client.get("/auth/discord/callback?code=abc&state=xyz", follow_redirects=False)
        self.assertEqual(r3.status_code, 503)
        self.assertIn("Verification is not enabled yet", r3.text)

    def test_verify_start_redirects_with_signed_state_and_cookie(self) -> None:
        app = self._build_app(env=_verify_env())
        client = TestClient(app)

        resp = client.get(
            "/auth/discord/verify",
            headers={"X-Forwarded-Proto": "https"},
            follow_redirects=False,
        )
        self.assertEqual(resp.status_code, 302)
        location = resp.headers["location"]
        parsed = urlsplit(location)
        self.assertEqual(parsed.netloc, "discord.com")
        self.assertEqual(parsed.path, "/oauth2/authorize")
        qs = parse_qs(parsed.query)
        self.assertEqual(qs["scope"], ["identify email"])
        self.assertEqual(qs["prompt"], ["consent"])
        self.assertEqual(qs["response_type"], ["code"])
        state = qs["state"][0]

        set_cookie = resp.headers.get("set-cookie", "")
        self.assertIn(f"{STATE_COOKIE_NAME}={state}", set_cookie)
        self.assertIn("HttpOnly", set_cookie)
        self.assertIn("SameSite=lax", set_cookie)
        self.assertIn("Secure", set_cookie)
        self.assertEqual(resp.headers.get("cache-control"), "no-store")

    def test_callback_happy_path_persists_user_assigns_role_and_stores_no_tokens(self) -> None:
        discord_client, calls = _mock_discord_oauth_client()
        app = self._build_app(env=_verify_env(), discord_client=discord_client)
        client = TestClient(app)

        start = client.get("/auth/discord/verify", follow_redirects=False)
        state = parse_qs(urlsplit(start.headers["location"]).query)["state"][0]

        cb = client.get(f"/auth/discord/callback?code=valid-oauth-code&state={state}")
        self.assertEqual(cb.status_code, 200)
        self.assertIn("You&#x27;re verified!", cb.text)
        self.assertIn("channels are now unlocked", cb.text)
        self.assertNotIn("ephemeral-oauth-access-token-secret", cb.text)
        self.assertNotIn("ephemeral-oauth-refresh-token-secret", cb.text)

        # Cookie cleared after completion
        self.assertIn(f'{STATE_COOKIE_NAME}=""', cb.headers.get("set-cookie", ""))

        # Record persisted with role_assigned_at
        saved = self.store.get_verified_member("100000000000000042")
        assert saved is not None
        self.assertEqual(saved["discord_username"], "newcomer")
        self.assertEqual(saved["discord_global_name"], "New Comer")
        self.assertEqual(saved["email"], "newcomer@gmail.com")
        self.assertTrue(saved["email_verified"])
        self.assertEqual(saved["guild_id"], "999888777666555444")
        self.assertEqual(saved["role_assigned_at"], self.now_dt.isoformat())
        self.assertEqual(len(calls), 3)

        # Confirm raw DB dump contains zero OAuth tokens
        raw_rows = self.store._conn.execute("SELECT * FROM verified_members").fetchall()
        dumped = json.dumps([dict(row) for row in raw_rows])
        self.assertNotIn("ephemeral-oauth-access-token-secret", dumped)
        self.assertNotIn("ephemeral-oauth-refresh-token-secret", dumped)

    def test_callback_rejects_invalid_missing_and_expired_state(self) -> None:
        discord_client, calls = _mock_discord_oauth_client()
        app = self._build_app(env=_verify_env(), discord_client=discord_client)
        client = TestClient(app)

        # Missing state & cookie
        r_missing = client.get("/auth/discord/callback?code=abc1234")
        self.assertEqual(r_missing.status_code, 400)
        self.assertIn("expired or invalid", r_missing.text)

        # Mismatched cookie vs query
        client.cookies.set(STATE_COOKIE_NAME, "wrong-state", path="/auth/discord")
        r_mismatch = client.get("/auth/discord/callback?code=abc1234&state=other-state")
        self.assertEqual(r_mismatch.status_code, 400)

        # Expired signed state
        expired_state = create_oauth_state(
            _STATE_SECRET,
            now=self.now_dt.timestamp() - STATE_TTL_SECONDS - 60,
        )
        client.cookies.set(STATE_COOKIE_NAME, expired_state, path="/auth/discord")
        r_expired = client.get(f"/auth/discord/callback?code=abc1234&state={expired_state}")
        self.assertEqual(r_expired.status_code, 400)
        self.assertEqual(calls, [])
        self.assertEqual(self.store.count_verified_members(), 0)

    def test_callback_handles_access_denied(self) -> None:
        discord_client, calls = _mock_discord_oauth_client()
        app = self._build_app(env=_verify_env(), discord_client=discord_client)
        client = TestClient(app)

        resp = client.get("/auth/discord/callback?error=access_denied")
        self.assertEqual(resp.status_code, 400)
        self.assertIn("cancelled", resp.text.lower())
        self.assertIn("/auth/discord/verify", resp.text)
        self.assertEqual(calls, [])

    def test_callback_rejects_missing_or_unverified_email_by_default(self) -> None:
        for case, user_payload, expected_text in (
            (
                "missing_email",
                {"id": "100000000000000043", "username": "noemail", "email": "", "verified": False},
                "No email address found",
            ),
            (
                "unverified_email",
                {"id": "100000000000000044", "username": "unver", "email": "unver@gmail.com", "verified": False},
                "verify your Discord email first",
            ),
        ):
            with self.subTest(case=case):
                discord_client, _calls = _mock_discord_oauth_client(user_payload=user_payload)
                app = self._build_app(env=_verify_env(), discord_client=discord_client)
                client = TestClient(app)
                start = client.get("/auth/discord/verify", follow_redirects=False)
                state = parse_qs(urlsplit(start.headers["location"]).query)["state"][0]
                cb = client.get(f"/auth/discord/callback?code=code12345&state={state}")
                self.assertEqual(cb.status_code, 400)
                self.assertIn(expected_text, cb.text)
                self.assertEqual(self.store.count_verified_members(), 0)

    def test_callback_handles_role_assignment_404_and_403(self) -> None:
        # 404: user not in guild yet -> record saved, role_assigned_at None, friendly join prompt
        discord_404, _ = _mock_discord_oauth_client(role_status=404)
        app_404 = self._build_app(env=_verify_env(), discord_client=discord_404)
        client_404 = TestClient(app_404)
        start = client_404.get("/auth/discord/verify", follow_redirects=False)
        state = parse_qs(urlsplit(start.headers["location"]).query)["state"][0]
        cb_404 = client_404.get(f"/auth/discord/callback?code=code12345&state={state}")
        self.assertEqual(cb_404.status_code, 200)
        self.assertIn("join the Discord server first", cb_404.text)
        self.assertIn("https://discord.gg/litellm", cb_404.text)
        saved_404 = self.store.get_verified_member("100000000000000042")
        assert saved_404 is not None
        self.assertIsNone(saved_404["role_assigned_at"])

        # 403: bot role hierarchy / permission error -> record still saved, friendly 502 error
        discord_403, _ = _mock_discord_oauth_client(
            user_payload={
                "id": "100000000000000045",
                "username": "member403",
                "global_name": "Member 403",
                "email": "m403@gmail.com",
                "verified": True,
            },
            role_status=403,
        )
        app_403 = self._build_app(env=_verify_env(), discord_client=discord_403)
        client_403 = TestClient(app_403)
        start2 = client_403.get("/auth/discord/verify", follow_redirects=False)
        state2 = parse_qs(urlsplit(start2.headers["location"]).query)["state"][0]
        cb_403 = client_403.get(f"/auth/discord/callback?code=code12345&state={state2}")
        self.assertEqual(cb_403.status_code, 502)
        self.assertIn("couldn&#x27;t assign your role yet", cb_403.text)
        saved_403 = self.store.get_verified_member("100000000000000045")
        assert saved_403 is not None
        self.assertIsNone(saved_403["role_assigned_at"])

    def test_worker_api_delegation_when_bot_token_only_on_worker(self) -> None:
        bot_config = Config(
            discord_token="worker-bot-token",
            contributions_channel_id="111111111111111111",
            announcements_channel_id="222222222222222222",
            discord_guild_id="999888777666555444",
            discord_verified_role_id="444555666777888999",
        )

        def worker_opener(req, timeout=8.0):
            target = req.full_url.removeprefix("http://worker:10000")
            from unittest import mock as _mock

            with _mock.patch(
                "aria.integrations.discord_verify.assign_verified_role",
                return_value={"status": "assigned", "http_status": 204, "detail": ""},
            ):
                status, payload = dispatch_internal_request(
                    self.store,
                    "BerriAI/litellm",
                    _INTERNAL_TOKEN,
                    method=req.get_method(),
                    target=target,
                    authorization=req.get_header("Authorization"),
                    body=req.data or b"",
                    now=lambda: self.now_dt,
                    config=bot_config,
                    default_guild_id="999888777666555444",
                )
            return _MockResponse(payload, status=status)

        worker = WorkerApiClient(
            WorkerApiSettings(base_url="http://worker:10000", token=_INTERNAL_TOKEN),
            opener=worker_opener,
        )
        env = _verify_env()
        env.pop("DISCORD_BOT_TOKEN")
        discord_client, calls = _mock_discord_oauth_client()
        app = self._build_app(env=env, discord_client=discord_client, worker_client=worker)
        client = TestClient(app)

        start = client.get("/auth/discord/verify", follow_redirects=False)
        self.assertEqual(start.status_code, 302)
        state = parse_qs(urlsplit(start.headers["location"]).query)["state"][0]
        cb = client.get(f"/auth/discord/callback?code=validcode123&state={state}")
        self.assertEqual(cb.status_code, 200)
        # Dashboard only exchanged code + fetched /users/@me; worker assigned the role!
        self.assertEqual(len(calls), 2)
        saved = self.store.get_verified_member("100000000000000042")
        assert saved is not None
        self.assertEqual(saved["role_assigned_at"], self.now_dt.isoformat())

    def test_admin_verified_members_endpoints_require_auth_and_escape_csv(self) -> None:
        self.store.link_account("100000000000000077", "formula-dev", 777, "2026-12-01T00:00:00+00:00")
        self.store.upsert_verified_member(
            "100000000000000077",
            discord_username="=SUM(A1:A2)",
            discord_global_name="@Admin",
            email="dev@gmail.com",
            email_verified=True,
            guild_id="999888777666555444",
            role_assigned_at="2026-12-21T19:00:00+00:00",
            verified_at="2026-12-21T19:00:00+00:00",
        )
        app = self._build_app(env=_verify_env())
        client = TestClient(app)

        # Unauthenticated rejected
        self.assertEqual(client.get("/api/verified-members").status_code, 401)
        self.assertEqual(client.get("/api/verified-members.csv").status_code, 401)

        # Authenticated JSON search by GitHub handle
        res_json = client.get(
            "/api/verified-members?q=formula-dev",
            headers=_basic_auth_header(),
        )
        self.assertEqual(res_json.status_code, 200)
        body = res_json.json()
        self.assertTrue(body["available"])
        self.assertEqual(body["total"], 1)
        self.assertEqual(body["members"][0]["github_login"], "formula-dev")
        self.assertEqual(body["members"][0]["email"], "dev@gmail.com")

        # Authenticated CSV export escapes formula-injection cells
        res_csv = client.get(
            "/api/verified-members.csv",
            headers=_basic_auth_header(),
        )
        self.assertEqual(res_csv.status_code, 200)
        self.assertIn("text/csv", res_csv.headers["content-type"])
        self.assertIn("verified-members.csv", res_csv.headers["content-disposition"])
        self.assertIn("'=SUM(A1:A2)", res_csv.text)
        self.assertIn("'@Admin", res_csv.text)
        self.assertIn("formula-dev", res_csv.text)


if __name__ == "__main__":
    unittest.main()
