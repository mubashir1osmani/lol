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
    start_internal_api_if_configured,
    start_internal_api_server,
    stop_internal_api_server,
    verify_bearer_token,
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


if __name__ == "__main__":
    unittest.main()
