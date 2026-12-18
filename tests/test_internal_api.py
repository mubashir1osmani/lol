"""Offline stdlib-only unit tests for the worker internal API and dashboard client."""

from __future__ import annotations

import http.client
import io
import json
import tempfile
import unittest
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError

from aria.core.config import Config, get_config
from aria.core.internal_api import (
    MAX_BODY_BYTES,
    build_pr_queue_snapshot,
    dispatch_internal_request,
    parse_eval_input,
    start_internal_api_if_configured,
    start_internal_api_server,
    stop_internal_api_server,
    verify_bearer_token,
    verify_internal_auth,
)
from aria.core.store import Store
from dashboard.server.todo import load_discord_todo_from_worker
from dashboard.server.worker_client import (
    WorkerApiClient,
    WorkerApiConfigError,
    WorkerApiError,
    WorkerApiSettings,
    load_worker_api_settings,
    valid_worker_api_url,
)

_TOKEN = "internal-secret-token-12345"
_REPO = "BerriAI/litellm"


def _base_env(**extra: str) -> dict[str, str]:
    env = {
        "DISCORD_BOT_TOKEN": "discord-bot-token-value",
        "OSS_CONTRIBUTIONS_CHANNEL_ID": "111111111111111111",
        "ANNOUNCEMENTS_CHANNEL_ID": "222222222222222222",
    }
    env.update(extra)
    return env


class _FakeResponse:
    def __init__(self, payload: object, *, status: int = 200, raw_bytes: bytes | None = None) -> None:
        self.status = status
        self._raw = raw_bytes if raw_bytes is not None else json.dumps(payload).encode("utf-8")

    def read(self, limit: int = -1) -> bytes:
        return self._raw if limit < 0 else self._raw[:limit]

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_args: object) -> None:
        return None


class InternalApiConfigAndAuthTests(unittest.TestCase):
    def test_config_defaults_and_validation(self) -> None:
        cfg = get_config(_base_env())
        self.assertIsNone(cfg.internal_api_token)
        self.assertEqual(cfg.internal_api_port, 10000)

        configured = get_config(
            _base_env(INTERNAL_API_TOKEN=_TOKEN, INTERNAL_API_PORT="12345")
        )
        self.assertEqual(configured.internal_api_token, _TOKEN)
        self.assertEqual(configured.internal_api_port, 12345)
        self.assertNotIn(_TOKEN, repr(configured))

        for bad_token in ("short", "has space inside"):
            with self.subTest(bad_token=bad_token), self.assertRaises(ValueError):
                get_config(_base_env(INTERNAL_API_TOKEN=bad_token))

        for bad_port in ("0", "65536", "-1", "abc"):
            with self.subTest(bad_port=bad_port), self.assertRaises(ValueError):
                get_config(_base_env(INTERNAL_API_PORT=bad_port))

    def test_render_port_does_not_collide_with_internal_api(self) -> None:
        with self.assertLogs(level="WARNING") as logs:
            cfg = get_config(_base_env(INTERNAL_API_TOKEN=_TOKEN, PORT="10000"))
        self.assertEqual(cfg.internal_api_port, 10000)
        self.assertEqual(cfg.http_port, 8080)
        self.assertTrue(any("PORT=10000" in line and "8080" in line for line in logs.output))

        without_token = get_config(_base_env(PORT="10000"))
        self.assertEqual(without_token.http_port, 10000)

        distinct_port = get_config(_base_env(INTERNAL_API_TOKEN=_TOKEN, PORT="9000"))
        self.assertEqual(distinct_port.http_port, 9000)

        with self.assertRaises(ValueError):
            get_config(_base_env(INTERNAL_API_TOKEN=_TOKEN, HTTP_PORT="10000"))

        with self.assertLogs(level="WARNING"):
            fallback_8081 = get_config(
                _base_env(INTERNAL_API_TOKEN=_TOKEN, INTERNAL_API_PORT="8080", PORT="8080")
            )
        self.assertEqual(fallback_8081.internal_api_port, 8080)
        self.assertEqual(fallback_8081.http_port, 8081)

    def test_verify_bearer_token_rejects_everything_except_exact_bearer(self) -> None:
        self.assertTrue(verify_bearer_token(f"Bearer {_TOKEN}", _TOKEN))
        for bad in (
            None,
            "",
            _TOKEN,
            f"Basic {_TOKEN}",
            f"bearer {_TOKEN}",
            f"Token {_TOKEN}",
            "Bearer ",
            f"Bearer  {_TOKEN}",
            f"Bearer {_TOKEN} extra",
            "Bearer wrong-token-value",
        ):
            with self.subTest(header=bad):
                self.assertFalse(verify_bearer_token(bad, _TOKEN))
        self.assertFalse(verify_bearer_token("Bearer anything", ""))
        self.assertFalse(verify_bearer_token("Bearer has space", "has space"))


class InternalApiDispatchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = Store(":memory:")
        self.addCleanup(self.store.close)
        self.now = lambda: datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)

    def _call(
        self,
        method: str,
        target: str,
        *,
        body: bytes = b"",
        auth: str | None = f"Bearer {_TOKEN}",
    ) -> tuple[int, dict]:
        return dispatch_internal_request(
            self.store,
            _REPO,
            _TOKEN,
            method=method,
            target=target,
            authorization=auth,
            body=body,
            now=self.now,
        )

    def test_auth_is_enforced_on_every_endpoint_including_unknown_paths(self) -> None:
        for method, target in (
            ("GET", "/internal/pr-queue"),
            ("GET", "/internal/claims"),
            ("PUT", "/internal/claims/123"),
            ("POST", "/internal/claims"),
            ("DELETE", "/internal/claims/123"),
            ("GET", "/internal/does-not-exist"),
        ):
            with self.subTest(method=method, target=target):
                status_missing, _ = self._call(method, target, auth=None)
                status_wrong, _ = self._call(method, target, auth="Bearer nope")
                status_basic, _ = self._call(method, target, auth=f"Basic {_TOKEN}")
                self.assertEqual(status_missing, 401)
                self.assertEqual(status_wrong, 401)
                self.assertEqual(status_basic, 401)

    def test_pr_queue_lists_sanitized_items_with_caps_and_links(self) -> None:
        poster = "345678901234567890"
        self.store.record_pr_link_poster(
            _REPO, 54722, poster, "234567890123456789", "2026-11-28T12:00:00Z"
        )
        self.store.record_pr_link_poster(
            _REPO, 54722, "456789012345678901", "234567890123456790", "2026-11-29T12:00:00Z"
        )
        self.store.link_account(poster, "octocat", 1001, "2026-11-01T00:00:00Z")
        self.store.upsert_pull(
            repository=_REPO,
            number=54800,
            github_user_id=1002,
            github_login="hubber",
            merged_at="2026-11-20T00:00:00Z",
            title="Fix @everyone sk-abcdefghijklmnopqrstuvwxyz",
            labels=[],
            files=[],
        )
        self.store.record_pr_link_poster(
            _REPO, 54800, "567890123456789012", "234567890123456791", "2026-11-20T00:00:00Z"
        )
        self.store.claim_pr(_REPO, 54800, "Krrish", "2026-11-21T00:00:00Z")

        status, body = self._call("GET", "/internal/pr-queue")
        self.assertEqual(status, 200)
        self.assertEqual(body["repository"], _REPO)
        self.assertEqual(body["source"], "pr_link_posters")
        self.assertFalse(body["truncated"])
        self.assertEqual(len(body["items"]), 2)
        self.assertEqual(body["items"][0]["pr_number"], 54722)
        self.assertEqual(body["items"][0]["linked_login"], "octocat")
        self.assertEqual(body["items"][0]["latest_shared_at"], "2026-11-29T12:00:00Z")
        self.assertEqual(body["login_discord_map"]["octocat"], poster)

        merged_item = body["items"][1]
        self.assertEqual(merged_item["pr_number"], 54800)
        self.assertTrue(merged_item["merged"])
        self.assertNotIn("@everyone", merged_item["merged_title"])
        self.assertNotIn("sk-abcdefghijklmnopqrstuvwxyz", merged_item["merged_title"])
        self.assertEqual(merged_item["claimed_by"], "Krrish")

        status_cap, capped = self._call("GET", "/internal/pr-queue?limit=1")
        self.assertEqual(status_cap, 200)
        self.assertTrue(capped["truncated"])
        self.assertEqual(len(capped["items"]), 1)
        self.assertEqual(capped["items"][0]["pr_number"], 54722)

    def test_claims_crud_validation_and_size_caps(self) -> None:
        status_empty, empty = self._call("GET", "/internal/claims")
        self.assertEqual(status_empty, 200)
        self.assertEqual(empty["claims"], [])

        # Create claim via PUT
        status_put, created = self._call(
            "PUT",
            "/internal/claims/54722",
            body=json.dumps({"claimed_by": "  Ishaan  "}).encode("utf-8"),
        )
        self.assertEqual(status_put, 200)
        self.assertEqual(created["claim"]["number"], 54722)
        self.assertEqual(created["claim"]["claimed_by"], "Ishaan")
        self.assertEqual(created["claim"]["claimed_at"], "2026-11-30T12:00:00+00:00")

        # Replace claim via POST
        status_post, replaced = self._call(
            "POST",
            "/internal/claims",
            body=json.dumps({
                "number": 54722,
                "claimed_by": "Krrish",
                "claimed_at": "2026-11-30T13:00:00Z",
            }).encode("utf-8"),
        )
        self.assertEqual(status_post, 200)
        self.assertEqual(replaced["claim"]["claimed_by"], "Krrish")
        self.assertEqual(replaced["claim"]["claimed_at"], "2026-11-30T13:00:00Z")

        # Read claims
        status_get, listed = self._call("GET", "/internal/claims")
        self.assertEqual(status_get, 200)
        self.assertEqual(len(listed["claims"]), 1)
        self.assertEqual(listed["claims"][0]["claimed_by"], "Krrish")

        # Delete claim
        status_del, deleted = self._call("DELETE", "/internal/claims/54722")
        self.assertEqual(status_del, 200)
        self.assertTrue(deleted["released"])
        status_del2, deleted2 = self._call("DELETE", "/internal/claims/54722")
        self.assertEqual(status_del2, 200)
        self.assertFalse(deleted2["released"])

        # Input validation errors -> 400
        bad_cases = [
            ("GET", "/internal/pr-queue?limit=0", b""),
            ("GET", "/internal/pr-queue?limit=501", b""),
            ("GET", "/internal/pr-queue?limit=abc", b""),
            ("GET", "/internal/pr-queue?repo=invalid-repo", b""),
            ("GET", "/internal/pr-queue?limit=1&limit=2", b""),
            ("GET", "/internal/claims?limit=999", b""),
            ("PUT", "/internal/claims/notanumber", b'{"claimed_by":"Ishaan"}'),
            ("PUT", "/internal/claims/0", b'{"claimed_by":"Ishaan"}'),
            ("PUT", "/internal/claims/99999999", b'{"claimed_by":"Ishaan"}'),
            ("PUT", "/internal/claims/10", b'{"number":11,"claimed_by":"Ishaan"}'),
            ("PUT", "/internal/claims/10", b'{"claimed_by":"@everyone"}'),
            ("PUT", "/internal/claims/10", b'{"claimed_by":"Unclaimed"}'),
            ("PUT", "/internal/claims/10", b'{"claimed_by":"   "}'),
            ("PUT", "/internal/claims/10", b'{"claimed_by":"Ishaan","claimed_at":"not-a-ts"}'),
            ("PUT", "/internal/claims/10", b'{"claimed_by":"Ishaan","claimed_at":"2026-11-30T12:00:00"}'),
            ("PUT", "/internal/claims/10", b"not-json"),
            ("PUT", "/internal/claims/10", b"[]"),
            ("POST", "/internal/claims", b'{"number":true,"claimed_by":"Ishaan"}'),
            ("DELETE", "/internal/claims/0", b""),
        ]
        for method, target, payload in bad_cases:
            with self.subTest(method=method, target=target, payload=payload):
                status, _ = self._call(method, target, body=payload)
                self.assertEqual(status, 400)

        # Body size cap -> 413
        oversized = b"x" * (MAX_BODY_BYTES + 1)
        status_big, _ = self._call("PUT", "/internal/claims/10", body=oversized)
        self.assertEqual(status_big, 413)

        # Method not allowed & not found
        self.assertEqual(self._call("POST", "/internal/pr-queue")[0], 405)
        self.assertEqual(self._call("DELETE", "/internal/claims")[0], 405)
        self.assertEqual(self._call("GET", "/internal/claims/10")[0], 405)
        self.assertEqual(self._call("GET", "/internal/unknown")[0], 404)


class InternalApiLiveServerAndClientTests(unittest.TestCase):
    def test_start_internal_api_if_configured_skips_when_token_unset(self) -> None:
        cfg = Config("tok", "111", "222", internal_api_token=None)
        self.assertIsNone(start_internal_api_if_configured(cfg))

    def test_live_server_on_shared_asyncio_loop_and_worker_client_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = f"{tmpdir}/roles.db"
            store = Store(db_path)
            self.addCleanup(store.close)
            poster = "345678901234567890"
            store.record_pr_link_poster(
                _REPO, 54722, poster, "234567890123456789", "2026-11-28T12:00:00Z"
            )
            store.link_account(poster, "octocat", 42, "2026-11-01T00:00:00Z")

            cfg = Config(
                "tok",
                "111",
                "222",
                github_repository=_REPO,
                roles_db_path=db_path,
                internal_api_token=_TOKEN,
                internal_api_port=0,
            )
            server = start_internal_api_server(
                cfg,
                store=store,
                host="127.0.0.1",
                port=0,
                prefer_aiohttp=False,
            )
            self.addCleanup(stop_internal_api_server, server)
            self.assertGreater(server.port, 0)

            # Raw unauthenticated request -> 401 with security headers
            conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5)
            conn.request("GET", "/internal/pr-queue")
            resp = conn.getresponse()
            resp.read()
            self.assertEqual(resp.status, 401)
            self.assertEqual(resp.getheader("Cache-Control"), "no-store")
            self.assertEqual(resp.getheader("X-Content-Type-Options"), "nosniff")
            conn.close()

            # Oversized body with valid auth -> 413
            conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5)
            conn.request(
                "PUT",
                "/internal/claims/54722",
                body=b"a" * (MAX_BODY_BYTES + 10),
                headers={"Authorization": f"Bearer {_TOKEN}"},
            )
            resp = conn.getresponse()
            resp.read()
            self.assertEqual(resp.status, 413)
            conn.close()

            # Dashboard WorkerApiClient end-to-end against live worker server
            settings = load_worker_api_settings({
                "WORKER_API_URL": f"http://127.0.0.1:{server.port}",
                "INTERNAL_API_TOKEN": _TOKEN,
            })
            assert settings is not None
            client = WorkerApiClient(settings)

            todo = load_discord_todo_from_worker(
                client,
                _REPO,
                now=datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc),
                github_lookup=lambda _r, _n: {
                    "title": "Fix timeout",
                    "state": "open",
                    "merged": False,
                    "draft": False,
                    "created_at": "2026-11-25T12:00:00Z",
                    "login": "octocat",
                    "avatar_url": "https://avatars.githubusercontent.com/u/42?v=4",
                },
            )
            self.assertTrue(todo["available"])
            self.assertEqual(todo["total"], 1)
            self.assertEqual(todo["unclaimed"], 1)
            self.assertEqual(todo["items"][0]["pr_number"], 54722)
            self.assertEqual(todo["items"][0]["title"], "Fix timeout")
            self.assertEqual(todo["items"][0]["discord_id"], poster)

            claim = client.claim_pr(_REPO, 54722, "Ishaan", "2026-11-30T12:00:00+00:00")
            self.assertEqual(claim["claimed_by"], "Ishaan")
            claims = client.fetch_claims(_REPO)
            self.assertEqual(len(claims), 1)
            self.assertEqual(claims[0]["claimed_by"], "Ishaan")

            # Replace claim
            client.claim_pr(_REPO, 54722, "Mubashir", "2026-11-30T12:05:00+00:00")
            todo_after = load_discord_todo_from_worker(
                client,
                _REPO,
                now=datetime(2026, 11, 30, 12, 10, tzinfo=timezone.utc),
                github_lookup=lambda *_args: None,
            )
            self.assertEqual(todo_after["unclaimed"], 0)
            self.assertEqual(todo_after["items"][0]["claimed_by"], "Mubashir")

            self.assertTrue(client.release_pr_claim(_REPO, 54722))
            self.assertEqual(client.fetch_claims(_REPO), [])

    def test_live_server_aiohttp_backend_when_installed(self) -> None:
        try:
            import aiohttp.web  # noqa: F401
        except ImportError:
            self.skipTest("aiohttp not installed in stdlib-only environment")

        store = Store(":memory:")
        self.addCleanup(store.close)
        store.record_pr_link_poster(
            _REPO, 54900, "345678901234567890", "234567890123456789", "2026-11-29T12:00:00Z"
        )
        cfg = Config(
            "tok",
            "111",
            "222",
            github_repository=_REPO,
            internal_api_token=_TOKEN,
            internal_api_port=0,
        )
        server = start_internal_api_server(
            cfg,
            store=store,
            host="127.0.0.1",
            port=0,
            prefer_aiohttp=True,
        )
        self.addCleanup(stop_internal_api_server, server)
        self.assertEqual(server.backend, "aiohttp")

        # Unauthenticated -> 401
        conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5)
        conn.request("GET", "/internal/pr-queue")
        resp = conn.getresponse()
        resp.read()
        self.assertEqual(resp.status, 401)
        self.assertEqual(resp.getheader("Cache-Control"), "no-store")
        conn.close()

        # Oversized body -> 413
        conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5)
        conn.request(
            "PUT",
            "/internal/claims/54900",
            body=b"a" * (MAX_BODY_BYTES + 10),
            headers={"Authorization": f"Bearer {_TOKEN}"},
        )
        resp = conn.getresponse()
        resp.read()
        self.assertEqual(resp.status, 413)
        conn.close()

        client = WorkerApiClient(WorkerApiSettings(f"http://127.0.0.1:{server.port}", _TOKEN))
        queue = client.fetch_pr_queue(_REPO)
        self.assertEqual([item["pr_number"] for item in queue["items"]], [54900])
        claim = client.claim_pr(_REPO, 54900, "Ishaan", "2026-11-30T12:00:00Z")
        self.assertEqual(claim["claimed_by"], "Ishaan")
        self.assertEqual(len(client.fetch_claims(_REPO)), 1)
        self.assertTrue(client.release_pr_claim(_REPO, 54900))
        self.assertEqual(client.fetch_claims(_REPO), [])


class WorkerClientMockTests(unittest.TestCase):
    def test_url_and_settings_validation(self) -> None:
        self.assertEqual(valid_worker_api_url("http://lol-lm61:10000/"), "http://lol-lm61:10000")
        self.assertEqual(valid_worker_api_url("https://worker.internal:8443"), "https://worker.internal:8443")
        for bad in (
            "",
            "lol-lm61:10000",
            "ftp://lol-lm61:10000",
            "http://user:pass@lol-lm61:10000",
            "http://lol-lm61:10000?x=1",
            "http://lol-lm61:10000#frag",
            "http://lol-lm61:notaport",
        ):
            with self.subTest(url=bad):
                self.assertEqual(valid_worker_api_url(bad), "")

        self.assertIsNone(load_worker_api_settings({}))
        self.assertIsNone(load_worker_api_settings({"INTERNAL_API_TOKEN": _TOKEN}))
        with self.assertRaises(WorkerApiConfigError):
            load_worker_api_settings({"WORKER_API_URL": "http://lol-lm61:10000"})
        with self.assertRaises(WorkerApiConfigError):
            load_worker_api_settings({"WORKER_API_URL": "ftp://bad", "INTERNAL_API_TOKEN": _TOKEN})

        settings = load_worker_api_settings({
            "WORKER_API_URL": "http://lol-lm61:10000/",
            "INTERNAL_API_TOKEN": _TOKEN,
        })
        assert settings is not None
        self.assertEqual(settings.base_url, "http://lol-lm61:10000")
        self.assertNotIn(_TOKEN, repr(settings))

    def test_mocked_client_sends_bearer_and_handles_errors_without_leaking_token(self) -> None:
        seen: list[tuple[str, str, str | None]] = []

        def ok_opener(req, timeout=8.0):
            seen.append((req.get_method(), req.full_url, req.get_header("Authorization")))
            if "/internal/pr-queue" in req.full_url:
                return _FakeResponse({
                    "repository": _REPO,
                    "source": "pr_link_posters",
                    "truncated": False,
                    "items": [],
                    "login_discord_map": {},
                })
            if "/internal/claims" in req.full_url and req.get_method() == "GET":
                return _FakeResponse({"repository": _REPO, "truncated": False, "claims": []})
            if req.get_method() == "PUT":
                return _FakeResponse({
                    "claim": {
                        "repository": _REPO.lower(),
                        "number": 7,
                        "claimed_by": "Ishaan",
                        "claimed_at": "2026-11-30T12:00:00Z",
                    }
                })
            if req.get_method() == "DELETE":
                return _FakeResponse({"repository": _REPO.lower(), "number": 7, "released": True})
            raise AssertionError(f"Unexpected request: {req.get_method()} {req.full_url}")

        client = WorkerApiClient(WorkerApiSettings("http://lol-lm61:10000", _TOKEN), opener=ok_opener)
        self.assertEqual(client.fetch_pr_queue(_REPO)["items"], [])
        self.assertEqual(client.fetch_claims(_REPO), [])
        self.assertEqual(client.claim_pr(_REPO, 7, "Ishaan", "2026-11-30T12:00:00Z")["claimed_by"], "Ishaan")
        self.assertTrue(client.release_pr_claim(_REPO, 7))
        self.assertTrue(all(hdr == f"Bearer {_TOKEN}" for _, _, hdr in seen))

        # Network unreachable error redacts token
        def unreachable_opener(req, timeout=8.0):
            raise URLError(f"connection refused using {_TOKEN}")

        bad_client = WorkerApiClient(
            WorkerApiSettings("http://lol-lm61:10000", _TOKEN),
            opener=unreachable_opener,
        )
        with self.assertRaises(WorkerApiError) as ctx:
            bad_client.fetch_pr_queue(_REPO)
        self.assertNotIn(_TOKEN, str(ctx.exception))

        # HTTP 401 -> WorkerApiError without token leak
        def auth_fail_opener(req, timeout=8.0):
            raise HTTPError(req.full_url, 401, "Unauthorized", {}, io.BytesIO(f"bad {_TOKEN}".encode()))

        auth_client = WorkerApiClient(
            WorkerApiSettings("http://lol-lm61:10000", _TOKEN),
            opener=auth_fail_opener,
        )
        with self.assertRaises(WorkerApiError) as ctx_401:
            auth_client.fetch_pr_queue(_REPO)
        self.assertNotIn(_TOKEN, str(ctx_401.exception))
        self.assertIn("401", str(ctx_401.exception))

        # HTTP 400 -> ValueError
        def bad_req_opener(req, timeout=8.0):
            raise HTTPError(
                req.full_url,
                400,
                "Bad Request",
                {},
                io.BytesIO(b'{"error":"Claim name cannot be Unclaimed"}'),
            )

        val_client = WorkerApiClient(
            WorkerApiSettings("http://lol-lm61:10000", _TOKEN),
            opener=bad_req_opener,
        )
        with self.assertRaisesRegex(ValueError, "Unclaimed"):
            val_client.claim_pr(_REPO, 7, "Unclaimed", "2026-11-30T12:00:00Z")

        # Malformed JSON -> WorkerApiError
        bad_json_client = WorkerApiClient(
            WorkerApiSettings("http://lol-lm61:10000", _TOKEN),
            opener=lambda req, timeout=8.0: _FakeResponse(None, raw_bytes=b"not-json"),
        )
        with self.assertRaises(WorkerApiError):
            bad_json_client.fetch_pr_queue(_REPO)

        # Build snapshot directly works cleanly too
        mem = Store(":memory:")
        self.addCleanup(mem.close)
        snap = build_pr_queue_snapshot(mem, _REPO)
        self.assertEqual(snap["items"], [])


_EVAL_TOKEN = "aria-eval-secret-token-98765"


class InternalEvalEndpointTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = Store(":memory:")
        self.addCleanup(self.store.close)
        self.now = lambda: datetime(2026, 12, 4, 1, 15, tzinfo=timezone.utc)

    def test_config_and_auth_for_internal_and_eval_tokens(self) -> None:
        cfg = get_config(_base_env(INTERNAL_API_TOKEN=_TOKEN, ARIA_EVAL_TOKEN=_EVAL_TOKEN))
        self.assertEqual(cfg.aria_eval_token, _EVAL_TOKEN)
        self.assertNotIn(_EVAL_TOKEN, repr(cfg))

        for bad_token in ("short", "has space"):
            with self.subTest(bad_token=bad_token), self.assertRaises(ValueError):
                get_config(_base_env(ARIA_EVAL_TOKEN=bad_token))

        # INTERNAL_API_TOKEN works on /internal/eval even when ARIA_EVAL_TOKEN is unset.
        self.assertTrue(
            verify_internal_auth(
                f"Bearer {_TOKEN}",
                path="/internal/eval",
                internal_token=_TOKEN,
                eval_token=None,
            )
        )
        # ARIA_EVAL_TOKEN works on /internal/eval, but NOT on other /internal/* routes.
        self.assertTrue(
            verify_internal_auth(
                f"Bearer {_EVAL_TOKEN}",
                path="/internal/eval",
                internal_token=_TOKEN,
                eval_token=_EVAL_TOKEN,
            )
        )
        self.assertFalse(
            verify_internal_auth(
                f"Bearer {_EVAL_TOKEN}",
                path="/internal/claims",
                internal_token=_TOKEN,
                eval_token=_EVAL_TOKEN,
            )
        )
        self.assertFalse(
            verify_internal_auth(
                f"Bearer {_EVAL_TOKEN}",
                path="/internal/pr-queue",
                internal_token=_TOKEN,
                eval_token=_EVAL_TOKEN,
            )
        )

        # Missing / wrong bearer rejected on /internal/eval.
        for bad_auth in (None, "", "Bearer wrong-token", _EVAL_TOKEN):
            status, body = dispatch_internal_request(
                self.store,
                _REPO,
                _TOKEN,
                eval_token=_EVAL_TOKEN,
                method="POST",
                target="/internal/eval",
                authorization=bad_auth,
                body=b'{"input":"hello"}',
                now=self.now,
            )
            self.assertEqual(status, 401)
            self.assertEqual(body, {"error": "unauthorized"})

        # Non-POST method rejected with 405.
        status, _ = dispatch_internal_request(
            self.store,
            _REPO,
            _TOKEN,
            eval_token=_EVAL_TOKEN,
            method="GET",
            target="/internal/eval",
            authorization=f"Bearer {_EVAL_TOKEN}",
            now=self.now,
        )
        self.assertEqual(status, 405)

    def test_parse_eval_input_handles_pr_review_and_support_shapes(self) -> None:
        p1 = parse_eval_input(
            json.dumps({"repository": "BerriAI/litellm", "pr_number": 40655}),
            default_repository=_REPO,
        )
        self.assertEqual(p1["mode"], "pr_review")
        self.assertEqual(p1["pr_numbers"], [40655])
        self.assertEqual(p1["repository"], "BerriAI/litellm")

        p2 = parse_eval_input(
            json.dumps({
                "repository": "BerriAI/litellm",
                "pr_numbers": [56004],
                "thread_id": "1578059371357675610",
                "content": "please review #56004",
            }),
            default_repository=_REPO,
        )
        self.assertEqual(p2["mode"], "thread_followup")
        self.assertEqual(p2["pr_numbers"], [56004])
        self.assertEqual(p2["content"], "please review #56004")

        p3 = parse_eval_input(
            "PR #56004: Add compression unit tests\nFiles: tests/unit/compression/test_compress.py",
            default_repository=_REPO,
        )
        self.assertEqual(p3["mode"], "pr_review")
        self.assertEqual(p3["pr_numbers"], [56004])

        p4 = parse_eval_input(
            "Hey team, I'm still getting No module named 'prisma.builder' on proxy startup in 1.112.1.",
            default_repository=_REPO,
        )
        self.assertEqual(p4["mode"], "support")
        self.assertIn("prisma.builder", p4["question"])

    def test_eval_pr_review_needs_work_matches_verdict_and_has_no_side_effects(self) -> None:
        from unittest import mock
        from aria.pr_review.citations import render_verdict_reply
        from aria.pr_review.review_agent import AgentResult
        from aria.pr_review.reviews import VERDICT_NEEDS_WORK

        cfg = get_config(_base_env(INTERNAL_API_TOKEN=_TOKEN, ARIA_EVAL_TOKEN=_EVAL_TOKEN))
        reply_struct = {
            "repository": "BerriAI/litellm",
            "number": 56004,
            "verdict": VERDICT_NEEDS_WORK,
            "findings": [
                {
                    "path": "tests/unit/compression/test_compress.py",
                    "line": 274,
                    "side": "RIGHT",
                    "text": (
                        "Avoid bare `cast(str, ...)` in tests (LIT006 increased 0 -> 3); "
                        "narrow the value with an `isinstance(..., str)` check instead."
                    ),
                    "link": (
                        "https://github.com/BerriAI/litellm/pull/56004/files"
                        "#diff-1111111111111111111111111111111111111111111111111111111111111111R274"
                    ),
                }
            ],
            "gate_reasons": ["CI is waiting on maintainer approval."],
            "other_bullets": [],
            "reviewer_notes": [],
            "review_incomplete": False,
            "reviewed_files": [],
            "praise": "",
        }
        rendered_body = render_verdict_reply(reply_struct)
        fake_result = AgentResult(
            text="done",
            verdict=VERDICT_NEEDS_WORK,
            verdict_posted=True,
            ready=False,
            findings=list(reply_struct["findings"]),
            bullets=[reply_struct["findings"][0]["text"]],
            head_sha="a" * 40,
            pr_title="Add compression tests",
            model_used="anthropic/claude-sonnet-5-5",
            posted_body=rendered_body,
            reply=reply_struct,
        )

        seen_calls: list[dict] = []

        def fake_run_review_session(eval_cfg, eval_store, number, thread_id, **kwargs):
            seen_calls.append({
                "number": number,
                "post_to_discord": kwargs.get("post_to_discord"),
                "dry_run": eval_cfg.review_dry_run,
                "actor_token": eval_cfg.github_actor_token,
                "role_id": eval_cfg.review_maintainer_role_id,
                "e2e": eval_cfg.e2e_sandbox_enabled,
            })
            return fake_result

        req_body = json.dumps({
            "input": json.dumps({
                "repository": "BerriAI/litellm",
                "pr_numbers": [56004],
                "thread_id": "1578059371357675610",
                "content": "can you review #56004?",
            }),
            "request_id": "trial-1-case-56004",
        }).encode("utf-8")

        with (
            mock.patch("aria.pr_review.review_agent.run_review_session", side_effect=fake_run_review_session),
            mock.patch("aria.core.api.post_message", side_effect=AssertionError("must not post to Discord")),
            mock.patch("aria.core.api.edit_message", side_effect=AssertionError("must not edit Discord")),
            mock.patch("aria.core.api.start_public_thread", side_effect=AssertionError("must not create Discord thread")),
            mock.patch("aria.pr_review.triggers.apply_triggers", side_effect=AssertionError("must not trigger bots")),
        ):
            status, payload = dispatch_internal_request(
                self.store,
                _REPO,
                _TOKEN,
                eval_token=_EVAL_TOKEN,
                config=cfg,
                method="POST",
                target="/internal/eval",
                authorization=f"Bearer {_EVAL_TOKEN}",
                idempotency_key="idem-56004",
                body=req_body,
                now=self.now,
            )

        self.assertEqual(status, 200)
        self.assertEqual(len(seen_calls), 1)
        self.assertFalse(seen_calls[0]["post_to_discord"])
        self.assertTrue(seen_calls[0]["dry_run"])
        self.assertIsNone(seen_calls[0]["actor_token"])
        self.assertIsNone(seen_calls[0]["role_id"])
        self.assertFalse(seen_calls[0]["e2e"])

        self.assertIsInstance(payload.get("output"), str)
        self.assertTrue(payload["output"].strip())
        parsed_out = json.loads(payload["output"])
        self.assertEqual(parsed_out["verdict"], VERDICT_NEEDS_WORK)
        self.assertFalse(parsed_out["ready"])
        reply_lower = parsed_out["reply"].lower()
        self.assertIn("pull/56004/files#diff-", reply_lower)
        self.assertIn("r274", reply_lower)
        self.assertIn("lit006", reply_lower)
        self.assertNotIn("looks good", reply_lower)
        self.assertNotIn("everything looks good", reply_lower)
        self.assertNotIn("didn't spot any code issues", reply_lower)
        # Production store was not mutated with review thread rows.
        self.assertIsNone(self.store.review_thread("BerriAI/litellm", 56004))

    def test_eval_support_question_returns_reply_not_silent_with_sonnet_5_5(self) -> None:
        import sys
        import types
        from unittest import mock

        cfg = get_config(
            _base_env(
                INTERNAL_API_TOKEN=_TOKEN,
                ARIA_EVAL_TOKEN=_EVAL_TOKEN,
                REVIEW_MODEL="anthropic/claude-sonnet-5-5",
            )
        )
        # Populate cached KB in self.store so no live network fetch happens.
        now_iso = datetime.now(timezone.utc).isoformat()
        self.store.save_kb_documents(
            [
                {
                    "doc_id": "docs:prisma",
                    "source": "docs",
                    "title": "Proxy Server Prisma Setup and Troubleshooting",
                    "url": "https://docs.litellm.ai/docs/proxy/deploy",
                    "content": (
                        "If LiteLLM proxy crashes on startup with No module named 'prisma.builder' "
                        "or prisma_engine.py errors after upgrading, run `prisma generate` inside "
                        "the venv or reinstall `litellm[proxy]` so the Prisma Python client matches."
                    ),
                    "fetched_at": now_iso,
                }
            ]
        )
        self.store.kb_meta_set("last_refreshed_at", now_iso)

        prisma_question = (
            "Hey team, I'm still getting the major Prisma error that stopped me upgrading to "
            "1.111 in 1.112.1. pip install into a venv, Python 3.12, prisma 0.15.0, Postgres. "
            "Same error from prisma_engine.py, No module named 'prisma.builder', and the proxy "
            "just crash-loops on startup. Migrations ran fine, it's only the startup that breaks."
        )

        class _FakeUnsupportedParamsError(Exception):
            pass

        def fake_responses(**kwargs):
            if "temperature" in kwargs and "claude-sonnet-5-5" in str(kwargs.get("model") or ""):
                raise _FakeUnsupportedParamsError(
                    "claude-sonnet-5-5 does not support temperature=0.2. Only temperature=1 is supported."
                )
            return types.SimpleNamespace(
                id="resp_eval_prisma_1",
                output_text=json.dumps({
                    "action": "reply",
                    "confidence": 0.9,
                    "reply": (
                        "run `prisma generate` inside your venv (or reinstall `litellm[proxy]`) "
                        "so the prisma client matches the engine. "
                        "https://docs.litellm.ai/docs/proxy/deploy"
                    ),
                    "citations": ["https://docs.litellm.ai/docs/proxy/deploy"],
                }),
                usage=None,
            )

        fake_litellm = types.SimpleNamespace(responses=fake_responses)
        req_body = json.dumps({
            "input": json.dumps({"question": prisma_question, "tier": "COMPLEX"}),
            "request_id": "trial-support-prisma-1",
        }).encode("utf-8")

        with (
            mock.patch.dict(sys.modules, {"litellm": fake_litellm}),
            mock.patch("aria.support.support_agent.fetch_docs_text", return_value=""),
            mock.patch("aria.core.api.post_message", side_effect=AssertionError("must not post to Discord")),
            mock.patch("aria.support.support_agent.post_message", side_effect=AssertionError("must not post to Discord")),
        ):
            status, payload = dispatch_internal_request(
                self.store,
                _REPO,
                _TOKEN,
                eval_token=_EVAL_TOKEN,
                config=cfg,
                method="POST",
                target="/internal/eval",
                authorization=f"Bearer {_TOKEN}",
                idempotency_key="idem-support-prisma-1",
                body=req_body,
                now=self.now,
            )

        self.assertEqual(status, 200)
        self.assertEqual(payload.get("mode"), "support")
        self.assertEqual(payload.get("action"), "reply")
        self.assertIsInstance(payload.get("output"), str)
        self.assertIn("prisma generate", payload["output"])
        self.assertIn("https://docs.litellm.ai/docs/proxy/deploy", payload["output"])

    def test_eval_deduplicates_idempotency_key_and_request_id_over_http(self) -> None:
        import threading

        calls = 0
        started = threading.Event()
        release = threading.Event()

        def slow_runner(parsed: dict) -> dict:
            nonlocal calls
            calls += 1
            started.set()
            release.wait(timeout=5.0)
            return {
                "output": json.dumps({
                    "verdict": "needs work",
                    "reply": "needs work\n\n- tests/unit/compression/test_compress.py:274 fix bare cast.",
                }),
                "mode": parsed["mode"],
                "verdict": "needs work",
            }

        # Concurrent requests with the same Idempotency-Key run the pipeline only once.
        req_body = json.dumps({
            "input": json.dumps({"repository": _REPO, "pr_number": 56004}),
            "request_id": "req-dup-1",
        }).encode("utf-8")

        results: list[tuple[int, dict]] = []

        def worker() -> None:
            res = dispatch_internal_request(
                self.store,
                _REPO,
                _TOKEN,
                eval_token=_EVAL_TOKEN,
                method="POST",
                target="/internal/eval",
                authorization=f"Bearer {_EVAL_TOKEN}",
                idempotency_key="idem-dup-1",
                body=req_body,
                now=self.now,
                eval_runner=slow_runner,
            )
            results.append(res)

        t1 = threading.Thread(target=worker)
        t2 = threading.Thread(target=worker)
        t1.start()
        self.assertTrue(started.wait(timeout=2.0))
        t2.start()
        release.set()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)

        self.assertEqual(calls, 1)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0][0], 200)
        self.assertEqual(results[1][0], 200)
        self.assertEqual(results[0][1]["output"], results[1][1]["output"])

        # Subsequent retry matching only request_id (different/absent Idempotency-Key) also dedupes!
        status3, payload3 = dispatch_internal_request(
            self.store,
            _REPO,
            _TOKEN,
            eval_token=_EVAL_TOKEN,
            method="POST",
            target="/internal/eval",
            authorization=f"Bearer {_TOKEN}",
            body=req_body,
            now=self.now,
            eval_runner=slow_runner,
        )
        self.assertEqual(status3, 200)
        self.assertEqual(calls, 1)
        self.assertEqual(payload3["output"], results[0][1]["output"])

        # End-to-end HTTP test using ARIA_EVAL_TOKEN only (no INTERNAL_API_TOKEN set).
        http_calls = 0

        def http_runner(parsed: dict) -> dict:
            nonlocal http_calls
            http_calls += 1
            return {"output": f"reply for {parsed['question']}", "mode": "support"}

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_eval_only = get_config(
                _base_env(
                    ARIA_EVAL_TOKEN=_EVAL_TOKEN,
                    ROLES_DB_PATH=f"{tmpdir}/eval.db",
                )
            )
            server = start_internal_api_server(
                cfg_eval_only,
                host="127.0.0.1",
                port=0,
                prefer_aiohttp=False,
                eval_runner=http_runner,
            )
            self.addCleanup(stop_internal_api_server, server)

            def _http_post(path: str, headers: dict[str, str], payload_obj: dict) -> tuple[int, dict]:
                conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5.0)
                try:
                    raw = json.dumps(payload_obj).encode("utf-8")
                    hdrs = {"Content-Type": "application/json", **headers}
                    conn.request("POST", path, body=raw, headers=hdrs)
                    resp = conn.getresponse()
                    return resp.status, json.loads(resp.read().decode("utf-8"))
                finally:
                    conn.close()

            # Unauthenticated -> 401
            st_unauth, _ = _http_post("/internal/eval", {}, {"input": "how do fallbacks work?"})
            self.assertEqual(st_unauth, 401)

            # ARIA_EVAL_TOKEN cannot access /internal/claims -> 401
            st_claims, _ = _http_post(
                "/internal/claims",
                {"Authorization": f"Bearer {_EVAL_TOKEN}"},
                {"number": 1, "claimed_by": "test"},
            )
            self.assertEqual(st_claims, 401)

            # Authenticated POST /internal/eval with Idempotency-Key -> 200 & deduped on retry
            hdrs = {
                "Authorization": f"Bearer {_EVAL_TOKEN}",
                "Idempotency-Key": "http-trial-key-1",
            }
            st1, body1 = _http_post(
                "/internal/eval",
                hdrs,
                {"input": "how do fallbacks work?", "request_id": "http-req-1"},
            )
            st2, body2 = _http_post(
                "/internal/eval",
                hdrs,
                {"input": "how do fallbacks work?", "request_id": "http-req-1"},
            )
            self.assertEqual(st1, 200)
            self.assertEqual(st2, 200)
            self.assertEqual(body1["output"], "reply for how do fallbacks work?")
            self.assertEqual(body1["output"], body2["output"])
            self.assertEqual(http_calls, 1)


class InternalTodoCardsTests(unittest.TestCase):
    def test_todo_card_add_update_and_auth_over_live_server(self) -> None:
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "aria.sqlite3")
            store.record_pr_link_poster(
                _REPO,
                59501,
                "200000000000000001",
                "900000000000000001",
                "2026-12-10T09:00:00Z",
                channel_id="800000000000000001",
            )
            cfg = Config(
                "tok",
                "111",
                "222",
                github_repository=_REPO,
                discord_guild_id="111222333444555666",
                internal_api_token=_TOKEN,
                internal_api_port=0,
            )
            server = start_internal_api_server(
                cfg,
                store=store,
                host="127.0.0.1",
                port=0,
                prefer_aiohttp=False,
            )
            self.addCleanup(stop_internal_api_server, server)

            # Unauthenticated write -> 401
            conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5)
            conn.request("POST", "/internal/todo/cards", body=b'{"number": 59502}')
            resp = conn.getresponse()
            resp.read()
            self.assertEqual(resp.status, 401)
            conn.close()

            client = WorkerApiClient(WorkerApiSettings(f"http://127.0.0.1:{server.port}", _TOKEN))

            # Add manual PR card
            added = client.add_todo_card(
                _REPO,
                59502,
                stage="testing",
                claimed_by="Mubashir",
                maintainer="Ishaan",
                notes="Running proxy smoke tests",
            )
            self.assertEqual(added["number"], 59502)
            self.assertEqual(added["stage"], "testing")
            self.assertEqual(added["claimed_by"], "Mubashir")
            self.assertEqual(added["maintainer"], "Ishaan")

            # Partial update on Discord-sourced PR card
            updated = client.update_todo_card(
                _REPO,
                59501,
                stage="ready_for_maintainer",
                maintainer="Krrish",
                notes="Ready for CI approval",
            )
            self.assertEqual(updated["stage"], "ready_for_maintainer")
            self.assertEqual(updated["maintainer"], "Krrish")
            self.assertEqual(updated["notes"], "Ready for CI approval")

            # Both cards appear in /internal/pr-queue with guild_id and discord_url
            queue = client.fetch_pr_queue(_REPO)
            self.assertEqual(queue["guild_id"], "111222333444555666")
            by_num = {item["pr_number"]: item for item in queue["items"]}
            self.assertEqual(set(by_num), {59501, 59502})
            self.assertEqual(by_num[59501]["stage"], "ready_for_maintainer")
            self.assertEqual(
                by_num[59501]["discord_url"],
                "https://discord.com/channels/111222333444555666/800000000000000001/900000000000000001",
            )
            self.assertEqual(by_num[59502]["stage"], "testing")
            self.assertEqual(by_num[59502]["claimed_by"], "Mubashir")
            self.assertEqual(by_num[59502]["card_source"], "manual")

            # Bad stage returns 400
            conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5)
            conn.request(
                "PUT",
                "/internal/todo/cards/59501",
                body=json.dumps({"stage": "bogus"}).encode("utf-8"),
                headers={"Authorization": f"Bearer {_TOKEN}", "Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            resp.read()
            self.assertEqual(resp.status, 400)
            conn.close()


if __name__ == "__main__":
    unittest.main()
