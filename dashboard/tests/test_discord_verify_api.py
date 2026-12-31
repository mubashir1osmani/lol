"""FastAPI integration tests for standalone Discord OAuth2 verification and admin Verified Members API."""

from __future__ import annotations

import base64
import io
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

from fastapi.testclient import TestClient

from aria.core.config import Config
from aria.core.internal_api import (
    dispatch_internal_request,
    start_internal_api_server,
    stop_internal_api_server,
)
from aria.core.store import Store
from dashboard.server import verify_app as verify_app_module
from dashboard.server.app import create_app
from dashboard.server.discord_oauth import (
    STATE_COOKIE_NAME,
    STATE_TTL_SECONDS,
    DiscordOAuthClient,
    create_oauth_state,
)
from dashboard.server.verify_app import create_verify_app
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
        "DISCORD_CLIENT_ID": "123456789012345678",
        "DISCORD_CLIENT_SECRET": "discord-oauth-client-secret",
        "DISCORD_OAUTH_REDIRECT_URI": "https://aria-verify.onrender.com/auth/discord/callback",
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
    remove_role_status: int = 204,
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
            status = remove_role_status if req.get_method() == "DELETE" else role_status
            if status >= 400:
                raise HTTPError(req.full_url, status, "Error", {}, io.BytesIO(b"{}"))
            return _MockResponse(b"", status=status)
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

    def _build_verify_app(
        self,
        *,
        env: dict[str, str],
        discord_client: DiscordOAuthClient | None = None,
        worker_client: WorkerApiClient | None = None,
        use_store: bool = True,
    ):
        return create_verify_app(
            env=env,
            store_factory=(lambda: self.store) if (worker_client is None and use_store) else None,
            worker_client_factory=(lambda: worker_client) if worker_client is not None else None,
            discord_oauth_client_factory=(lambda: discord_client) if discord_client is not None else None,
            clock=lambda: self.now_dt,
        )

    def _build_dashboard_app(
        self,
        *,
        env: dict[str, str],
        worker_client: WorkerApiClient | None = None,
    ):
        return create_app(
            env=env,
            frontend_dir=self.frontend_dir,
            store_factory=(lambda: self.store) if worker_client is None else None,
            worker_client_factory=(lambda: worker_client) if worker_client is not None else None,
            clock=lambda: self.now_dt,
        )

    def test_verify_app_starts_without_dashboard_lens_or_bot_env_and_serves_healthz(self) -> None:
        self.assertIsNotNone(verify_app_module.app)
        module_client = TestClient(verify_app_module.app)
        module_health = module_client.get("/healthz")
        self.assertEqual(module_health.status_code, 200)
        self.assertEqual(module_health.json(), {"status": "ok"})

        empty_app = self._build_verify_app(env={}, use_store=False)
        client = TestClient(empty_app)

        health = client.get("/healthz")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json(), {"status": "ok"})
        self.assertEqual(health.headers.get("cache-control"), "no-store")
        self.assertEqual(health.headers.get("x-frame-options"), "DENY")

        r1 = client.get("/auth/discord/verify", follow_redirects=False)
        self.assertEqual(r1.status_code, 503)
        self.assertIn("Verification is not enabled yet", r1.text)

        r2 = client.get("/auth/discord/callback?code=abc&state=xyz", follow_redirects=False)
        self.assertEqual(r2.status_code, 503)
        self.assertIn("Verification is not enabled yet", r2.text)

    def test_verify_app_mounts_only_verify_routes_and_returns_404_for_dashboard_routes(self) -> None:
        app = self._build_verify_app(env=_verify_env())
        registered_paths = {getattr(route, "path", "") for route in app.routes}
        self.assertEqual(
            registered_paths,
            {"/healthz", "/auth/discord/verify", "/auth/discord/callback"},
        )

        client = TestClient(app)
        for path in (
            "/",
            "/verify",
            "/main.js",
            "/styles.css",
            "/logo.png",
            "/docs",
            "/redoc",
            "/openapi.json",
            "/api/auth/status",
            "/api/auth/login",
            "/api/dashboard",
            "/api/dataset",
            "/api/todo",
            "/api/insights",
            "/api/contributors",
            "/api/verified-members",
            "/api/verified-members.csv",
            "/api/verification-metrics",
        ):
            with self.subTest(method="GET", path=path):
                self.assertEqual(client.get(path).status_code, 404)

        for path, body in (
            ("/api/auth/login", {"password": _ADMIN_PASS}),
            ("/api/auth/logout", {}),
            ("/api/todo/claim", {"number": 1, "claimed_by": "Aria"}),
        ):
            with self.subTest(method="POST", path=path):
                self.assertEqual(client.post(path, json=body).status_code, 404)

    def test_verify_start_redirects_with_signed_state_and_cookie(self) -> None:
        app = self._build_verify_app(env=_verify_env())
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
        app = self._build_verify_app(env=_verify_env(), discord_client=discord_client)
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
        app = self._build_verify_app(env=_verify_env(), discord_client=discord_client)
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
        app = self._build_verify_app(env=_verify_env(), discord_client=discord_client)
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
                app = self._build_verify_app(env=_verify_env(), discord_client=discord_client)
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
        app_404 = self._build_verify_app(env=_verify_env(), discord_client=discord_404)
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
        app_403 = self._build_verify_app(env=_verify_env(), discord_client=discord_403)
        client_403 = TestClient(app_403)
        start2 = client_403.get("/auth/discord/verify", follow_redirects=False)
        state2 = parse_qs(urlsplit(start2.headers["location"]).query)["state"][0]
        cb_403 = client_403.get(f"/auth/discord/callback?code=code12345&state={state2}")
        self.assertEqual(cb_403.status_code, 502)
        self.assertIn("couldn&#x27;t assign your role yet", cb_403.text)
        saved_403 = self.store.get_verified_member("100000000000000045")
        assert saved_403 is not None
        self.assertIsNone(saved_403["role_assigned_at"])

    def test_worker_api_delegation_without_dashboard_lens_or_bot_token(self) -> None:
        bot_config = Config(
            discord_token="worker-bot-token",
            contributions_channel_id="111111111111111111",
            announcements_channel_id="222222222222222222",
            discord_guild_id="999888777666555444",
            discord_verified_role_id="444555666777888999",
        )

        def worker_opener(req, timeout=8.0):
            target = req.full_url.removeprefix("http://worker:10000")
            with mock.patch(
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
        # Confirm none of the dashboard/Lens/bot secrets are set
        for forbidden in ("DASHBOARD_PASSWORD", "LENS_ADMIN_TOKEN", "LENS_URL", "DISCORD_BOT_TOKEN"):
            self.assertNotIn(forbidden, env)

        discord_client, calls = _mock_discord_oauth_client()
        app = self._build_verify_app(env=env, discord_client=discord_client, worker_client=worker)
        client = TestClient(app)

        health = client.get("/healthz")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json(), {"status": "ok"})

        start = client.get("/auth/discord/verify", follow_redirects=False)
        self.assertEqual(start.status_code, 302)
        state = parse_qs(urlsplit(start.headers["location"]).query)["state"][0]
        cb = client.get(f"/auth/discord/callback?code=validcode123&state={state}")
        self.assertEqual(cb.status_code, 200)
        # verify_app only exchanged code + fetched /users/@me; worker assigned the role!
        self.assertEqual(len(calls), 2)
        saved = self.store.get_verified_member("100000000000000042")
        assert saved is not None
        self.assertEqual(saved["role_assigned_at"], self.now_dt.isoformat())

    def test_verify_app_end_to_end_with_only_oauth_and_worker_env_vars(self) -> None:
        worker_store = Store(":memory:")
        self.addCleanup(worker_store.close)
        bot_config = Config(
            discord_token="worker-bot-token",
            contributions_channel_id="111111111111111111",
            announcements_channel_id="222222222222222222",
            discord_guild_id="999888777666555444",
            discord_verified_role_id="444555666777888999",
            internal_api_token=_INTERNAL_TOKEN,
            internal_api_port=0,
        )
        worker_server = start_internal_api_server(
            bot_config,
            store=worker_store,
            host="127.0.0.1",
            port=0,
            prefer_aiohttp=False,
        )
        self.addCleanup(stop_internal_api_server, worker_server)

        minimal_env = {
            "DISCORD_CLIENT_ID": "123456789012345678",
            "DISCORD_CLIENT_SECRET": "discord-oauth-client-secret",
            "DISCORD_OAUTH_REDIRECT_URI": "https://aria-verify.onrender.com/auth/discord/callback",
            "DISCORD_GUILD_ID": "999888777666555444",
            "DISCORD_VERIFIED_ROLE_ID": "444555666777888999",
            "WORKER_API_URL": f"http://127.0.0.1:{worker_server.port}",
            "INTERNAL_API_TOKEN": _INTERNAL_TOKEN,
        }
        discord_client, calls = _mock_discord_oauth_client()
        app = create_verify_app(
            env=minimal_env,
            discord_oauth_client_factory=lambda: discord_client,
            clock=lambda: self.now_dt,
        )
        client = TestClient(app)

        with mock.patch(
            "aria.integrations.discord_verify.assign_verified_role",
            return_value={"status": "assigned", "http_status": 204, "detail": ""},
        ):
            start = client.get("/auth/discord/verify", follow_redirects=False)
            self.assertEqual(start.status_code, 302)
            state = parse_qs(urlsplit(start.headers["location"]).query)["state"][0]
            cb = client.get(f"/auth/discord/callback?code=validcode456&state={state}")

        self.assertEqual(cb.status_code, 200)
        self.assertIn("You&#x27;re verified!", cb.text)
        self.assertEqual(len(calls), 2)
        saved = worker_store.get_verified_member("100000000000000042")
        assert saved is not None
        self.assertEqual(saved["email"], "newcomer@gmail.com")
        self.assertIsNotNone(saved["role_assigned_at"])

    def test_dashboard_app_returns_404_for_oauth_routes_and_keeps_admin_verified_members(self) -> None:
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
        # Even if OAuth env vars are present, dashboard app must NOT expose public OAuth routes.
        dashboard_env = _verify_env(DASHBOARD_PASSWORD=_ADMIN_PASS)
        app = self._build_dashboard_app(env=dashboard_env)
        client = TestClient(app)

        for path in (
            "/auth/discord/verify",
            "/auth/discord/callback",
            "/auth/discord/callback?code=abc&state=xyz",
            "/verify",
        ):
            with self.subTest(path=path):
                resp = client.get(path, follow_redirects=False)
                self.assertEqual(resp.status_code, 404)

        # Unauthenticated admin verified-members endpoints rejected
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

    def test_callback_removes_unverified_role_when_configured_and_tolerates_removal_errors(self) -> None:
        unverified_role_id = "555666777888999111"

        for case, remove_status in (("removed_204", 204), ("absent_404", 404), ("forbidden_403", 403)):
            with self.subTest(case=case):
                discord_client, calls = _mock_discord_oauth_client(remove_role_status=remove_status)
                app = self._build_verify_app(
                    env=_verify_env(DISCORD_UNVERIFIED_ROLE_ID=unverified_role_id),
                    discord_client=discord_client,
                )
                client = TestClient(app)

                start = client.get("/auth/discord/verify", follow_redirects=False)
                state = parse_qs(urlsplit(start.headers["location"]).query)["state"][0]
                cb = client.get(f"/auth/discord/callback?code=valid-oauth-code&state={state}")

                self.assertEqual(cb.status_code, 200)
                self.assertIn("You&#x27;re verified!", cb.text)
                self.assertEqual(len(calls), 4)
                self.assertEqual(calls[2][0], "PUT")
                self.assertTrue(calls[2][1].endswith("/roles/444555666777888999"))
                self.assertEqual(calls[3][0], "DELETE")
                self.assertTrue(calls[3][1].endswith(f"/roles/{unverified_role_id}"))
                saved = self.store.get_verified_member("100000000000000042")
                assert saved is not None
                self.assertEqual(saved["role_assigned_at"], self.now_dt.isoformat())

    def test_worker_delegation_removes_unverified_role_from_worker_config(self) -> None:
        unverified_role_id = "555666777888999111"
        bot_config = Config(
            discord_token="worker-bot-token",
            contributions_channel_id="111111111111111111",
            announcements_channel_id="222222222222222222",
            discord_guild_id="999888777666555444",
            discord_verified_role_id="444555666777888999",
            discord_unverified_role_id=unverified_role_id,
        )
        role_events: list[tuple[str, str, str]] = []

        def worker_opener(req, timeout=8.0):
            target = req.full_url.removeprefix("http://worker:10000")
            with (
                mock.patch(
                    "aria.integrations.discord_verify.add_member_role",
                    side_effect=lambda g, u, r, t: role_events.append(("add", u, r)),
                ),
                mock.patch(
                    "aria.integrations.discord_verify.remove_member_role",
                    side_effect=lambda g, u, r, t: role_events.append(("remove", u, r)),
                ),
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
        app = self._build_verify_app(env=env, discord_client=discord_client, worker_client=worker)
        client = TestClient(app)

        start = client.get("/auth/discord/verify", follow_redirects=False)
        state = parse_qs(urlsplit(start.headers["location"]).query)["state"][0]
        cb = client.get(f"/auth/discord/callback?code=validcode123&state={state}")

        self.assertEqual(cb.status_code, 200)
        self.assertEqual(len(calls), 2)
        self.assertEqual(
            role_events,
            [
                ("add", "100000000000000042", "444555666777888999"),
                ("remove", "100000000000000042", unverified_role_id),
            ],
        )

    def test_verify_app_records_human_funnel_events_filters_bots_and_survives_worker_failures(self) -> None:
        # 1. Human click recorded; link-previewers / bots / health-checkers filtered out
        discord_client, _calls = _mock_discord_oauth_client(fail_token=True)
        app = self._build_verify_app(env=_verify_env(), discord_client=discord_client)
        client = TestClient(app)

        human_ua = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36"
        for bot_headers in (
            {"User-Agent": "Mozilla/5.0 (compatible; Discordbot/2.0; +https://discordapp.com)"},
            {"User-Agent": "Slackbot-LinkExpanding 1.0 (+https://api.slack.com/robots)"},
            {"User-Agent": "GrokBot/1.0"},
            {"User-Agent": "curl/8.5.0"},
            {"User-Agent": "Go-http-client/1.1"},
            {"User-Agent": ""},
            {"User-Agent": human_ua, "Sec-Purpose": "prefetch"},
        ):
            r_bot = client.get("/auth/discord/verify", headers=bot_headers, follow_redirects=False)
            self.assertEqual(r_bot.status_code, 302)

        # Callback: access_denied -> verify_denied; other error -> verify_error
        r_denied = client.get(
            "/auth/discord/callback?error=access_denied",
            headers={"User-Agent": human_ua},
        )
        self.assertEqual(r_denied.status_code, 400)

        r_other_err = client.get(
            "/auth/discord/callback?error=server_error",
            headers={"User-Agent": human_ua},
        )
        self.assertEqual(r_other_err.status_code, 400)

        # Human start -> verify_started; followed by DiscordOAuthError on code exchange -> verify_error
        r_human = client.get(
            "/auth/discord/verify",
            headers={"User-Agent": human_ua},
            follow_redirects=False,
        )
        self.assertEqual(r_human.status_code, 302)
        state = parse_qs(urlsplit(r_human.headers["location"]).query)["state"][0]
        r_tok_err = client.get(
            f"/auth/discord/callback?code=secret-oauth-code-999&state={state}",
            headers={"User-Agent": human_ua},
        )
        self.assertEqual(r_tok_err.status_code, 502)

        events = self.store.verification_funnel_events_list(guild_id="999888777666555444")
        self.assertEqual(
            [e["event_type"] for e in events],
            ["verify_denied", "verify_error", "verify_started", "verify_error"],
        )
        self.assertEqual(events[0]["detail"], "access_denied")
        self.assertEqual(events[1]["detail"], "server_error")
        self.assertEqual(events[3]["detail"], "oauth_exchange_failed")
        dumped = json.dumps(events)
        self.assertNotIn("secret-oauth-code-999", dumped)
        self.assertNotIn(human_ua, dumped)

        # 2. Best-effort resilience: worker timeout/failure NEVER breaks redirect or callback
        def failing_opener(req, timeout=1.5):
            raise TimeoutError("worker timed out")

        failing_worker = WorkerApiClient(
            WorkerApiSettings(base_url="http://worker:10000", token=_INTERNAL_TOKEN),
            opener=failing_opener,
        )
        env_worker = _verify_env()
        env_worker.pop("DISCORD_BOT_TOKEN")
        resilient_app = self._build_verify_app(env=env_worker, worker_client=failing_worker)
        resilient_client = TestClient(resilient_app)

        r_redir = resilient_client.get(
            "/auth/discord/verify",
            headers={"User-Agent": human_ua},
            follow_redirects=False,
        )
        self.assertEqual(r_redir.status_code, 302)
        self.assertIn("discord.com/oauth2/authorize", r_redir.headers["location"])

        r_cancel = resilient_client.get(
            "/auth/discord/callback?error=access_denied",
            headers={"User-Agent": human_ua},
        )
        self.assertEqual(r_cancel.status_code, 400)
        self.assertIn("cancelled", r_cancel.text.lower())

    def test_dashboard_verification_metrics_endpoint_auth_windows_and_ui_presence(self) -> None:
        gid = "999888777666555444"
        self.store.set_insights_meta("members_intent", "true", "2026-12-21T19:00:00+00:00")
        self.store.record_verification_member_join(
            gid, "100000000000000501", unverified_assigned=True, joined_at="2026-12-21T18:00:00+00:00"
        )
        self.store.record_verification_funnel_event(
            "verify_started", guild_id=gid, created_at="2026-12-21T18:00:30+00:00"
        )
        self.store.upsert_verified_member(
            "100000000000000501",
            discord_username="alice",
            email="alice@example.com",
            email_verified=True,
            guild_id=gid,
            verified_at="2026-12-21T18:01:00+00:00",
        )
        self.store.record_verification_member_join(
            gid, "100000000000000502", unverified_assigned=True, joined_at="2026-12-21T18:10:00+00:00"
        )
        self.store.record_verification_member_leave(
            gid, "100000000000000502", left_at="2026-12-21T18:15:00+00:00"
        )

        dashboard_env = _verify_env(DASHBOARD_PASSWORD=_ADMIN_PASS)
        app = self._build_dashboard_app(env=dashboard_env)
        client = TestClient(app)

        # Unauthenticated rejected
        self.assertEqual(client.get("/api/verification-metrics").status_code, 401)
        # Invalid days rejected
        self.assertEqual(
            client.get("/api/verification-metrics?days=bogus", headers=_basic_auth_header()).status_code,
            400,
        )

        # Default 30d window
        res = client.get("/api/verification-metrics", headers=_basic_auth_header())
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(data["available"])
        self.assertEqual(data["window"], "30d")
        self.assertEqual(data["days"], 30)
        self.assertTrue(data["members_intent"])
        self.assertEqual(data["summary"]["joined"], 2)
        self.assertEqual(data["summary"]["verify_started"], 1)
        self.assertEqual(data["summary"]["verified"], 1)
        self.assertEqual(data["summary"]["left_before_verifying"], 1)
        self.assertEqual(data["summary"]["still_unverified"], 0)
        self.assertEqual(data["derived"]["join_to_verify_rate"], 0.5)
        self.assertEqual(data["derived"]["click_to_verify_rate"], 1.0)
        self.assertEqual(data["derived"]["bounce_rate"], 0.5)
        self.assertEqual(data["derived"]["median_time_to_verify_seconds"], 60.0)
        self.assertEqual(len(data["by_day"]), 30)
        self.assertEqual(data["by_day"][0]["date"], "2026-12-21")

        # 7d and all windows
        res_7d = client.get("/api/verification-metrics?days=7", headers=_basic_auth_header())
        self.assertEqual(res_7d.status_code, 200)
        self.assertEqual(len(res_7d.json()["by_day"]), 7)

        res_all = client.get("/api/verification-metrics?days=all", headers=_basic_auth_header())
        self.assertEqual(res_all.status_code, 200)
        self.assertIsNone(res_all.json()["days"])
        self.assertEqual(res_all.json()["window"], "all")
        self.assertEqual(len(res_all.json()["by_day"]), 1)

        # Worker restarting -> 503 with Retry-After
        def restarting_opener(req, timeout=8.0):
            raise ConnectionRefusedError("worker restarting")

        restarting_worker = WorkerApiClient(
            WorkerApiSettings(base_url="http://worker:10000", token=_INTERNAL_TOKEN),
            opener=restarting_opener,
        )
        restarting_app = self._build_dashboard_app(env=dashboard_env, worker_client=restarting_worker)
        restarting_client = TestClient(restarting_app)
        res_503 = restarting_client.get("/api/verification-metrics?days=7", headers=_basic_auth_header())
        self.assertEqual(res_503.status_code, 503)
        self.assertEqual(res_503.json()["status"], "worker_restarting")
        self.assertIn("retry-after", {k.lower() for k in res_503.headers})

        # Verify Elm UI renders Verification Funnel & Drop-Off section and cohort labels/fields
        elm_src = (
            Path(__file__).resolve().parent.parent / "frontend" / "src" / "Main.elm"
        ).read_text(encoding="utf-8")
        for needle in (
            "Verification Funnel & Drop-Off",
            "/api/verification-metrics?days=",
            "Joined (Cohort)",
            "Clicked Verify (Cohort)",
            "Verified (Cohort)",
            "Left Before Verifying",
            "Still Unverified",
            "OAuth Declined",
            "Median Time to Verify",
            "All time",
            "join_to_verify_rate",
            "click_to_verify_rate",
            "bounce_rate",
            "median_time_to_verify_seconds",
            "verified_outside_cohort",
            "verified_before_tracking",
            "untracked_clicks",
            "by_day",
        ):
            self.assertIn(needle, elm_src)

    def test_verify_app_links_session_cookie_to_user_and_separates_outside_cohort_verifications(self) -> None:
        gid = "999888777666555444"
        human_ua = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36"

        # Cohort user 100000000000000042 joined, clicks Verify twice (repeat click), then completes OAuth
        self.store.record_verification_member_join(
            gid, "100000000000000042", unverified_assigned=True, joined_at="2026-12-21T18:00:00+00:00"
        )
        # Second cohort user stays unverified
        self.store.record_verification_member_join(
            gid, "100000000000000043", unverified_assigned=True, joined_at="2026-12-21T18:05:00+00:00"
        )

        discord_client, _calls = _mock_discord_oauth_client()
        verify_app = self._build_verify_app(env=_verify_env(), discord_client=discord_client)
        v_client = TestClient(verify_app)

        first = v_client.get("/auth/discord/verify", headers={"User-Agent": human_ua}, follow_redirects=False)
        self.assertEqual(first.status_code, 302)
        second = v_client.get("/auth/discord/verify", headers={"User-Agent": human_ua}, follow_redirects=False)
        self.assertEqual(second.status_code, 302)
        state = parse_qs(urlsplit(second.headers["location"]).query)["state"][0]
        cb = v_client.get(f"/auth/discord/callback?code=validcode123&state={state}", headers={"User-Agent": human_ua})
        self.assertEqual(cb.status_code, 200)

        # Pre-tracking member (no join row) also clicks Verify and completes OAuth
        pre_discord, _ = _mock_discord_oauth_client(
            user_payload={
                "id": "100000000000000099",
                "username": "pretracking",
                "global_name": "Pre Tracking",
                "email": "pre@example.com",
                "verified": True,
            }
        )
        pre_app = self._build_verify_app(env=_verify_env(), discord_client=pre_discord)
        pre_client = TestClient(pre_app)
        pre_start = pre_client.get("/auth/discord/verify", headers={"User-Agent": human_ua}, follow_redirects=False)
        pre_state = parse_qs(urlsplit(pre_start.headers["location"]).query)["state"][0]
        pre_cb = pre_client.get(
            f"/auth/discord/callback?code=validcode456&state={pre_state}",
            headers={"User-Agent": human_ua},
        )
        self.assertEqual(pre_cb.status_code, 200)

        # Dashboard API returns consistent cohort metrics (no >100% rates, outside-cohort separated)
        dashboard_env = _verify_env(DASHBOARD_PASSWORD=_ADMIN_PASS)
        dash_app = self._build_dashboard_app(env=dashboard_env)
        dash_client = TestClient(dash_app)
        res = dash_client.get("/api/verification-metrics?days=30", headers=_basic_auth_header())
        self.assertEqual(res.status_code, 200)
        data = res.json()
        s = data["summary"]
        self.assertEqual(s["joined"], 2)
        self.assertEqual(s["verify_started"], 1)  # repeat clicks deduped, pre-tracking click excluded
        self.assertEqual(s["verified"], 1)
        self.assertEqual(s["still_unverified"], 1)
        self.assertEqual(s["left_before_verifying"], 0)
        self.assertEqual(s["untracked_clicks"], 0)  # session linked to user!
        self.assertEqual(s["verified_outside_cohort"], 1)
        self.assertEqual(s["verified_before_tracking"], 1)
        self.assertEqual(data["derived"]["join_to_verify_rate"], 0.5)
        self.assertEqual(data["derived"]["click_to_verify_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
