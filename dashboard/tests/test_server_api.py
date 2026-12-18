"""FastAPI integration tests for the Aria dashboard server endpoints with Lens mocked."""

from __future__ import annotations

import base64
import json
import tempfile
import unittest
from pathlib import Path

from datetime import datetime, timezone

from fastapi.testclient import TestClient

from aria.core.store import Store
from dashboard.server.app import create_app
from dashboard.server.lens_client import LensClient, LensQueryError, LensSettings
from dashboard.server.worker_client import WorkerApiClient, WorkerApiSettings


class _MockHTTPResponse:
    def __init__(self, payload: object) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _MockHTTPResponse:
        return self

    def __exit__(self, *_args: object) -> None:
        return None


def _make_mock_lens_client(
    *,
    fail_traces: bool = False,
    token: str = "lens-secret-token-xyz",
) -> LensClient:
    def opener(req, timeout=15.0):
        assert req.get_header("Authorization") == f"Bearer {token}"
        if req.full_url.endswith("/v1/traces/query"):
            if fail_traces:
                raise RuntimeError(f"upstream failed with {token}")
            sql = json.loads(req.data.decode("utf-8"))["sql"]
            if "GROUP BY day" in sql:
                return _MockHTTPResponse({
                    "data": [
                        {"day": "2026-11-01", "spend_usd": 1.10, "cost_spans": 4},
                        {"day": "2026-11-02", "spend_usd": 0.90, "cost_spans": 3},
                    ]
                })
            if "GROUP BY TraceId" in sql:
                return _MockHTTPResponse({
                    "data": [
                        {
                            "trace_id": "tr-1",
                            "trace_cost_usd": 0.90,
                            "models": ["anthropic/claude-sonnet-4-5-20250929"],
                            "cost_spans": 3,
                        }
                    ]
                })
            return _MockHTTPResponse({
                "data": [
                    {
                        "trace_id": "tr-1",
                        "span_id": "sp-1",
                        "timestamp": "2026-11-02 15:30:00.000000000",
                        "duration_ns": 25_000_000_000,
                        "status_code": "STATUS_CODE_OK",
                        "status_message": "",
                        "model": "",
                        "pr_number": "54722",
                        "session_id": "aria-pr-review:BerriAI/litellm#54722:1111",
                        "source_title": "PR #54722 review",
                        "metadata": "",
                        "review_status": "",
                        "review_verdict": "looks good",
                        "review_exhausted": "",
                        "llm_model_name": "",
                        "root_cost_usd": 0.0,
                    },
                    {
                        "trace_id": "tr-2",
                        "span_id": "sp-2",
                        "timestamp": "2026-11-01 11:00:00.000000000",
                        "duration_ns": 50_000_000_000,
                        "status_code": "STATUS_CODE_ERROR",
                        "status_message": "Rate limit exceeded",
                        "model": "claude-sonnet-4-5",
                        "pr_number": "54725",
                        "session_id": "",
                        "source_title": "",
                        "metadata": "",
                        "review_status": "error",
                        "review_verdict": "",
                        "review_exhausted": "error",
                        "llm_model_name": "",
                        "root_cost_usd": 0.0,
                    },
                ]
            })
        if "/lens/admin/datasets/" in req.full_url:
            return _MockHTTPResponse({
                "id": "3cf7148e-1b3c-4bb5-8e76-3c1d1addbacc",
                "name": "aria-pr-review-cases",
                "revision": 9,
                "cases": [
                    {
                        "id": "fb-54722-pr_review-112233445566",
                        "input": {"pr_number": 54722, "title": "Fix streaming timeout"},
                        "metadata": {"source": "reaction_positive"},
                        "expected": "[source: maintainer-feedback 2026-11-02 maintainer]\n\nlooks good",
                    },
                    {
                        "id": "fb-54725-pr_review-112233445577",
                        "input": {"pr_number": 54725, "title": "Update router"},
                        "metadata": {"source": "reaction_negative_reply"},
                        "expected": "[source: maintainer-feedback 2026-11-02 maintainer]\n\nneeds work\n- litellm/router.py:10 - missing guard",
                    },
                ],
            })
        raise AssertionError(f"Unexpected mock Lens URL: {req.full_url}")

    settings = LensSettings(
        lens_url="https://lens-f7cz.onrender.com",
        admin_token=token,
    )
    return LensClient(settings, opener=opener)


class DashboardServerApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.frontend_dir = Path(self._tmp.name)
        (self.frontend_dir / "index.html").write_text("<html><body>Aria UI</body></html>", encoding="utf-8")
        (self.frontend_dir / "main.js").write_text("console.log('elm');", encoding="utf-8")
        (self.frontend_dir / "styles.css").write_text("body { background: #f7fbff; }", encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_refuses_to_serve_when_dashboard_password_unset(self) -> None:
        app = create_app(
            env={},
            lens_client_factory=_make_mock_lens_client,
            frontend_dir=self.frontend_dir,
        )
        client = TestClient(app)

        for path in (
            "/",
            "/main.js",
            "/styles.css",
            "/logo.png",
            "/favicon.png",
            "/train.gif",
            "/healthz",
            "/api/auth/status",
            "/api/dashboard",
            "/api/dataset",
            "/api/todo",
            "/api/insights",
        ):
            resp = client.get(path)
            self.assertEqual(resp.status_code, 503, f"Expected 503 for {path}")

        login_resp = client.post("/api/auth/login", json={"password": "anything"})
        self.assertEqual(login_resp.status_code, 503)
        claim_resp = client.post("/api/todo/claim", json={"number": 1, "claimed_by": "Aria"})
        self.assertEqual(claim_resp.status_code, 503)

    def test_static_assets_and_healthz_when_password_configured(self) -> None:
        app = create_app(
            env={"DASHBOARD_PASSWORD": "test-pass", "LENS_ADMIN_TOKEN": "lens-secret-token-xyz"},
            lens_client_factory=_make_mock_lens_client,
            frontend_dir=self.frontend_dir,
        )
        client = TestClient(app)

        health = client.get("/healthz")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json(), {"status": "ok"})

        index = client.get("/")
        self.assertEqual(index.status_code, 200)
        self.assertIn("Aria UI", index.text)
        self.assertNotIn("lens-secret-token-xyz", index.text)
        self.assertEqual(index.headers.get("x-frame-options"), "DENY")

        js = client.get("/main.js")
        self.assertEqual(js.status_code, 200)
        self.assertIn("javascript", js.headers["content-type"])

        css = client.get("/styles.css")
        self.assertEqual(css.status_code, 200)
        self.assertIn("text/css", css.headers["content-type"])

    def test_auth_required_and_basic_auth_serves_mocked_lens_data(self) -> None:
        secret_lens_token = "lens-secret-token-xyz"
        app = create_app(
            env={"DASHBOARD_PASSWORD": "test-pass", "LENS_ADMIN_TOKEN": secret_lens_token},
            lens_client_factory=lambda: _make_mock_lens_client(token=secret_lens_token),
            frontend_dir=self.frontend_dir,
        )
        client = TestClient(app)

        unauth = client.get("/api/dashboard")
        self.assertEqual(unauth.status_code, 401)
        self.assertIn("Basic", unauth.headers.get("www-authenticate", ""))

        # XHR from Elm suppresses browser Basic popup header
        unauth_xhr = client.get("/api/dashboard", headers={"X-Requested-With": "ElmDashboard"})
        self.assertEqual(unauth_xhr.status_code, 401)
        self.assertNotIn("www-authenticate", unauth_xhr.headers)

        basic_hdr = "Basic " + base64.b64encode(b"admin:test-pass").decode("ascii")
        resp = client.get(
            "/api/dashboard?start=2026-11-01&end=2026-11-02",
            headers={"Authorization": basic_hdr},
        )
        self.assertEqual(resp.status_code, 200)
        self.assertNotIn(secret_lens_token, resp.text)
        self.assertNotIn("test-pass", resp.text)

        data = resp.json()
        self.assertEqual(data["summary"]["total_spend_usd"], 2.0)
        self.assertEqual(data["summary"]["review_count"], 2)
        self.assertEqual(data["summary"]["unique_prs_reviewed"], 2)
        self.assertEqual(data["summary"]["avg_cost_per_review_usd"], 1.0)
        self.assertEqual(data["summary"]["success_rate_pct"], 50.0)
        self.assertEqual(data["summary"]["error_rate_pct"], 50.0)
        self.assertEqual(data["cost_per_pr"][0]["pr_url"], "https://github.com/BerriAI/litellm/pull/54722")
        self.assertEqual(data["dataset"]["case_count"], 2)
        self.assertEqual(data["dataset"]["approval_rate_pct"], 50.0)

        ds_resp = client.get("/api/dataset", headers={"Authorization": basic_hdr})
        self.assertEqual(ds_resp.status_code, 200)
        self.assertEqual(ds_resp.json()["dataset_name"], "aria-pr-review-cases")
        self.assertEqual(ds_resp.json()["revision"], 9)

    def test_cookie_login_and_logout_flow(self) -> None:
        app = create_app(
            env={"DASHBOARD_PASSWORD": "cookie-pass", "LENS_ADMIN_TOKEN": "lens-secret-token-xyz"},
            lens_client_factory=_make_mock_lens_client,
            frontend_dir=self.frontend_dir,
        )
        client = TestClient(app)

        status_before = client.get("/api/auth/status")
        self.assertEqual(status_before.status_code, 200)
        self.assertEqual(status_before.json(), {"authenticated": False})

        bad_login = client.post("/api/auth/login", json={"password": "wrong"})
        self.assertEqual(bad_login.status_code, 401)

        good_login = client.post("/api/auth/login", json={"password": "cookie-pass"})
        self.assertEqual(good_login.status_code, 200)
        self.assertEqual(good_login.json(), {"authenticated": True})
        self.assertIn("HttpOnly", good_login.headers.get("set-cookie", ""))

        dash = client.get("/api/dashboard?start=2026-11-01&end=2026-11-02")
        self.assertEqual(dash.status_code, 200)
        self.assertEqual(dash.json()["summary"]["review_count"], 2)

        logout = client.post("/api/auth/logout")
        self.assertEqual(logout.status_code, 200)
        after_logout = client.get("/api/dashboard")
        self.assertEqual(after_logout.status_code, 401)

    def test_bad_dates_missing_lens_token_and_upstream_errors(self) -> None:
        secret = "lens-super-secret-999"
        app = create_app(
            env={"DASHBOARD_PASSWORD": "pw"},
            lens_client_factory=lambda: _make_mock_lens_client(fail_traces=True, token=secret),
            frontend_dir=self.frontend_dir,
        )
        client = TestClient(app)
        basic_hdr = "Basic " + base64.b64encode(b":pw").decode("ascii")

        bad_date = client.get("/api/dashboard?start=2026-11-10&end=2026-11-01", headers={"Authorization": basic_hdr})
        self.assertEqual(bad_date.status_code, 400)

        upstream_err = client.get("/api/dashboard?start=2026-11-01&end=2026-11-02", headers={"Authorization": basic_hdr})
        self.assertEqual(upstream_err.status_code, 502)
        self.assertNotIn(secret, upstream_err.text)

        # Missing LENS_ADMIN_TOKEN returns 503
        unconfigured_lens_app = create_app(
            env={"DASHBOARD_PASSWORD": "pw"},
            frontend_dir=self.frontend_dir,
        )
        unconf_client = TestClient(unconfigured_lens_app)
        resp_503 = unconf_client.get("/api/dashboard", headers={"Authorization": basic_hdr})
        self.assertEqual(resp_503.status_code, 503)
        self.assertIn("LENS_ADMIN_TOKEN", resp_503.json()["detail"])

        # Sanity-check LensQueryError export
        self.assertTrue(issubclass(LensQueryError, Exception))

    def test_dashboard_retries_503_limit_caches_trace_costs_and_splits_eval_runs(self) -> None:
        import io
        from unittest.mock import patch
        from urllib.error import HTTPError

        trace_cost_calls = [0]

        def mock_opener(req, timeout=15.0):
            if req.full_url.endswith("/v1/traces/query"):
                sql = json.loads(req.data.decode("utf-8"))["sql"]
                if "GROUP BY day" in sql:
                    return _MockHTTPResponse({
                        "data": [{"day": "2026-11-10", "spend_usd": 7.49, "cost_spans": 10}]
                    })
                if "GROUP BY TraceId" in sql:
                    trace_cost_calls[0] += 1
                    if trace_cost_calls[0] == 1:
                        raise HTTPError(
                            req.full_url,
                            503,
                            "Service Unavailable",
                            {},
                            io.BytesIO(
                                b'{"detail":"Trace SQL query failed or exceeded reader limits"}'
                            ),
                        )
                    return _MockHTTPResponse({
                        "data": [
                            {
                                "trace_id": "real-tr-1",
                                "trace_cost_usd": 0.80,
                                "models": ["anthropic/claude-sonnet-4-5"],
                                "cost_spans": 2,
                            },
                            {
                                "trace_id": "eval-tr-54147",
                                "trace_cost_usd": 6.69,
                                "models": ["anthropic/claude-sonnet-4-5"],
                                "cost_spans": 8,
                            },
                        ]
                    })
                rows = [
                    {
                        "trace_id": "real-tr-1",
                        "span_id": "sp-real",
                        "timestamp": "2026-11-10 14:00:00.000000000",
                        "duration_ns": 20_000_000_000,
                        "status_code": "STATUS_CODE_OK",
                        "pr_number": "54147",
                        "discord_thread_id": "1406459939375022130",
                        "tags": '["pr:54147","channel:1406459939375022130"]',
                        "review_verdict": "looks good",
                        "review_cost_usd": 0.80,
                        "root_cost_usd": 0.0,
                    },
                ]
                for i in range(8):
                    rows.append({
                        "trace_id": "eval-tr-54147",
                        "span_id": f"sp-eval-{i}",
                        "original_trace_id": f"orig-eval-{i}",
                        "timestamp": f"2026-11-10 03:0{i}:00.000000000",
                        "duration_ns": 15_000_000_000,
                        "status_code": "STATUS_CODE_OK",
                        "pr_number": "54147",
                        "discord_thread_id": "eval-54147",
                        "tags": '["pr:54147","channel:eval-54147"]',
                        "review_cost_usd": 0.0,
                        "root_cost_usd": 0.0,
                    })
                return _MockHTTPResponse({"data": rows})
            if "/lens/admin/datasets/" in req.full_url:
                return _MockHTTPResponse({
                    "id": "3cf7148e-1b3c-4bb5-8e76-3c1d1addbacc",
                    "name": "aria-pr-review-cases",
                    "revision": 1,
                    "cases": [],
                })
            raise AssertionError(f"Unexpected URL: {req.full_url}")

        with patch("dashboard.server.lens_client._DEFAULT_OPENER", mock_opener), patch(
            "dashboard.server.lens_client.time.sleep"
        ) as mock_sleep:
            app = create_app(
                env={
                    "DASHBOARD_PASSWORD": "test-pass",
                    "LENS_ADMIN_TOKEN": "lens-secret-token-xyz",
                },
                frontend_dir=self.frontend_dir,
            )
            client = TestClient(app)
            basic = {"Authorization": "Basic " + base64.b64encode(b":test-pass").decode("ascii")}

            resp1 = client.get("/api/dashboard?start=2026-11-10&end=2026-11-10", headers=basic)
            self.assertEqual(resp1.status_code, 200)
            self.assertEqual(trace_cost_calls[0], 2)
            mock_sleep.assert_called_once()

            data = resp1.json()
            self.assertEqual(data["summary"]["total_spend_usd"], 7.49)
            self.assertEqual(data["summary"]["review_count"], 1)
            self.assertEqual(data["summary"]["eval_run_count"], 8)
            self.assertEqual(data["cost_per_pr"][0]["review_count"], 1)
            self.assertAlmostEqual(data["cost_per_pr"][0]["attributed_cost_usd"], 0.80, places=5)
            self.assertEqual(data["cost_per_pr"][0]["eval_run_count"], 8)
            self.assertEqual(data["eval_cost_per_pr"][0]["eval_run_count"], 8)
            self.assertAlmostEqual(data["eval_cost_per_pr"][0]["attributed_cost_usd"], 6.69, places=5)

            # Second page refresh within 60s reuses app-level TraceCostCache.
            resp2 = client.get("/api/dashboard?start=2026-11-10&end=2026-11-10", headers=basic)
            self.assertEqual(resp2.status_code, 200)
            self.assertEqual(trace_cost_calls[0], 2)

    def test_todo_requires_auth_lists_discord_prs_and_records_claims(self) -> None:
        store = Store(":memory:")
        repo = "BerriAI/litellm"
        poster = "345678901234567890"
        store.record_pr_link_poster(repo, 54722, poster, "234567890123456789", "2026-11-28T12:00:00Z")
        store.link_account(poster, "octocat", 42, "2026-11-01T00:00:00Z")

        def lookup(_repository: str, number: int) -> dict | None:
            if number != 54722:
                return None
            return {
                "title": "Fix streaming timeout",
                "state": "open",
                "merged": False,
                "draft": False,
                "created_at": "2026-11-25T12:00:00Z",
                "user": {
                    "login": "octocat",
                    "avatar_url": "https://avatars.githubusercontent.com/u/42?v=4",
                },
            }

        app = create_app(
            env={
                "DASHBOARD_PASSWORD": "test-pass",
                "LENS_ADMIN_TOKEN": "lens-secret-token-xyz",
                "GITHUB_REPOSITORY": repo,
            },
            lens_client_factory=_make_mock_lens_client,
            frontend_dir=self.frontend_dir,
            store_factory=lambda: store,
            github_pr_lookup=lookup,
            clock=lambda: datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc),
        )
        client = TestClient(app)
        basic = {"Authorization": "Basic " + base64.b64encode(b"aria:test-pass").decode("ascii")}

        unauth = client.get("/api/todo", headers={"X-Requested-With": "ElmDashboard"})
        self.assertEqual(unauth.status_code, 401)

        listed = client.get("/api/todo", headers=basic)
        self.assertEqual(listed.status_code, 200)
        body = listed.json()
        self.assertEqual(body["source"], "pr_link_posters")
        self.assertEqual(body["total"], 1)
        self.assertEqual(body["unclaimed"], 1)
        item = body["items"][0]
        self.assertEqual(item["pr_number"], 54722)
        self.assertEqual(item["title"], "Fix streaming timeout")
        self.assertEqual(item["github_login"], "octocat")
        self.assertEqual(item["discord_id"], poster)
        self.assertEqual(item["claimed_by"], "")
        self.assertEqual(item["status"], "open")
        self.assertNotIn("lens-secret-token-xyz", listed.text)

        missing_name = client.post("/api/todo/claim", json={"number": 54722, "claimed_by": "  "}, headers=basic)
        self.assertEqual(missing_name.status_code, 400)

        ping = client.post("/api/todo/claim", json={"number": 54722, "claimed_by": "@everyone"}, headers=basic)
        self.assertEqual(ping.status_code, 400)

        claimed = client.post(
            "/api/todo/claim",
            json={"number": 54722, "claimed_by": "Ishaan"},
            headers=basic,
        )
        self.assertEqual(claimed.status_code, 200)
        self.assertEqual(claimed.json()["unclaimed"], 0)
        self.assertEqual(claimed.json()["items"][0]["claimed_by"], "Ishaan")

        released = client.post("/api/todo/release", json={"number": 54722}, headers=basic)
        self.assertEqual(released.status_code, 200)
        self.assertEqual(released.json()["items"][0]["claimed_by"], "")
        self.assertEqual(released.json()["unclaimed"], 1)

    def test_todo_without_database_is_empty_and_claim_is_refused(self) -> None:
        app = create_app(
            env={"DASHBOARD_PASSWORD": "test-pass", "LENS_ADMIN_TOKEN": "lens-secret-token-xyz"},
            lens_client_factory=_make_mock_lens_client,
            frontend_dir=self.frontend_dir,
            store_factory=lambda: None,
            github_pr_lookup=lambda *_args: None,
        )
        client = TestClient(app)
        basic = {"Authorization": "Basic " + base64.b64encode(b":test-pass").decode("ascii")}
        listed = client.get("/api/todo", headers=basic)
        self.assertEqual(listed.status_code, 200)
        self.assertFalse(listed.json()["available"])
        self.assertEqual(listed.json()["items"], [])
        claim = client.post("/api/todo/claim", json={"number": 1, "claimed_by": "Ishaan"}, headers=basic)
        self.assertEqual(claim.status_code, 503)

    def test_todo_uses_worker_api_instead_of_sqlite_when_configured(self) -> None:
        from aria.core.config import Config
        from aria.core.internal_api import start_internal_api_server, stop_internal_api_server

        worker_token = "worker-secret-token-99999"
        worker_store = Store(":memory:")
        self.addCleanup(worker_store.close)
        local_store = Store(":memory:")
        self.addCleanup(local_store.close)
        repo = "BerriAI/litellm"
        worker_store.record_pr_link_poster(
            repo, 55001, "345678901234567890", "234567890123456789", "2026-11-29T12:00:00Z"
        )
        local_store.record_pr_link_poster(
            repo, 99999, "111111111111111111", "222222222222222222", "2026-11-20T12:00:00Z"
        )

        cfg = Config(
            "discord-tok",
            "111",
            "222",
            github_repository=repo,
            internal_api_token=worker_token,
            internal_api_port=0,
        )
        worker_server = start_internal_api_server(
            cfg,
            store=worker_store,
            host="127.0.0.1",
            port=0,
            prefer_aiohttp=False,
        )
        self.addCleanup(stop_internal_api_server, worker_server)

        app = create_app(
            env={
                "DASHBOARD_PASSWORD": "test-pass",
                "LENS_ADMIN_TOKEN": "lens-secret-token-xyz",
                "GITHUB_REPOSITORY": repo,
                "WORKER_API_URL": f"http://127.0.0.1:{worker_server.port}",
                "INTERNAL_API_TOKEN": worker_token,
            },
            lens_client_factory=_make_mock_lens_client,
            frontend_dir=self.frontend_dir,
            store_factory=lambda: local_store,
            github_pr_lookup=lambda *_args: None,
            clock=lambda: datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc),
        )
        client = TestClient(app)
        basic = {"Authorization": "Basic " + base64.b64encode(b":test-pass").decode("ascii")}

        listed = client.get("/api/todo", headers=basic)
        self.assertEqual(listed.status_code, 200)
        body = listed.json()
        self.assertTrue(body["available"])
        self.assertEqual([item["pr_number"] for item in body["items"]], [55001])
        self.assertNotIn(worker_token, listed.text)

        claimed = client.post(
            "/api/todo/claim",
            json={"number": 55001, "claimed_by": "Ishaan"},
            headers=basic,
        )
        self.assertEqual(claimed.status_code, 200)
        self.assertEqual(claimed.json()["items"][0]["claimed_by"], "Ishaan")
        self.assertEqual(worker_store.pr_claims(repo)[0]["claimed_by"], "Ishaan")
        self.assertEqual(local_store.pr_claims(repo), [])

        replaced = client.post(
            "/api/todo/claim",
            json={"number": 55001, "claimed_by": "Mubashir"},
            headers=basic,
        )
        self.assertEqual(replaced.status_code, 200)
        self.assertEqual(replaced.json()["items"][0]["claimed_by"], "Mubashir")

        released = client.post("/api/todo/release", json={"number": 55001}, headers=basic)
        self.assertEqual(released.status_code, 200)
        self.assertEqual(released.json()["items"][0]["claimed_by"], "")
        self.assertEqual(worker_store.pr_claims(repo), [])

    def test_todo_shows_clear_error_state_when_worker_is_unreachable_or_misconfigured(self) -> None:
        import io
        from urllib.error import HTTPError

        worker_token = "worker-secret-token-77777"

        def failing_opener(req, timeout=8.0):
            raise HTTPError(
                req.full_url,
                502,
                "Bad Gateway",
                {},
                io.BytesIO(f'{{"error":"upstream failed with {worker_token}"}}'.encode()),
            )

        failing_worker = WorkerApiClient(
            WorkerApiSettings("http://lol-lm61:10000", worker_token),
            opener=failing_opener,
        )
        app = create_app(
            env={"DASHBOARD_PASSWORD": "test-pass"},
            lens_client_factory=_make_mock_lens_client,
            frontend_dir=self.frontend_dir,
            worker_client_factory=lambda: failing_worker,
            github_pr_lookup=lambda *_args: None,
        )
        client = TestClient(app)
        basic = {"Authorization": "Basic " + base64.b64encode(b":test-pass").decode("ascii")}

        listed = client.get("/api/todo", headers=basic)
        self.assertEqual(listed.status_code, 200)
        body = listed.json()
        self.assertFalse(body["available"])
        self.assertEqual(body["items"], [])
        self.assertIn("Worker API unavailable", body["detail"])
        self.assertNotIn("status", body)
        self.assertNotIn(worker_token, listed.text)

        claim = client.post(
            "/api/todo/claim",
            json={"number": 55001, "claimed_by": "Ishaan"},
            headers=basic,
        )
        self.assertEqual(claim.status_code, 503)
        self.assertNotIn(worker_token, claim.text)

        release = client.post("/api/todo/release", json={"number": 55001}, headers=basic)
        self.assertEqual(release.status_code, 503)
        self.assertNotIn(worker_token, release.text)

        partial_app = create_app(
            env={
                "DASHBOARD_PASSWORD": "test-pass",
                "WORKER_API_URL": "http://lol-lm61:10000",
            },
            lens_client_factory=_make_mock_lens_client,
            frontend_dir=self.frontend_dir,
        )
        partial_client = TestClient(partial_app)
        partial_resp = partial_client.get("/api/todo", headers=basic)
        self.assertEqual(partial_resp.status_code, 200)
        self.assertFalse(partial_resp.json()["available"])
        self.assertIn("INTERNAL_API_TOKEN", partial_resp.json()["detail"])

    def test_todo_and_insights_return_structured_worker_restarting_response(self) -> None:
        import socket
        from urllib.error import URLError

        worker_token = "worker-secret-restart-token-12345"
        basic = {"Authorization": "Basic " + base64.b64encode(b":test-pass").decode("ascii")}

        restarting_errors = [
            URLError(socket.gaierror(-2, f"Name or service not known {worker_token}")),
            URLError(ConnectionRefusedError(111, f"Connection refused {worker_token}")),
            URLError(TimeoutError(f"timed out {worker_token}")),
        ]

        for err in restarting_errors:
            with self.subTest(err=repr(err)):
                def failing_opener(_req, timeout=8.0, exc=err):
                    raise exc

                restarting_worker = WorkerApiClient(
                    WorkerApiSettings("http://lol-lm61:10000", worker_token),
                    opener=failing_opener,
                )
                app = create_app(
                    env={"DASHBOARD_PASSWORD": "test-pass"},
                    lens_client_factory=_make_mock_lens_client,
                    frontend_dir=self.frontend_dir,
                    worker_client_factory=lambda w=restarting_worker: w,
                    github_pr_lookup=lambda *_args: None,
                )
                client = TestClient(app)

                for method, path, payload in (
                    ("GET", "/api/todo", None),
                    ("GET", "/api/insights?days=30", None),
                    ("POST", "/api/todo/claim", {"number": 55001, "claimed_by": "Ishaan"}),
                    ("POST", "/api/todo/release", {"number": 55001}),
                ):
                    if method == "GET":
                        resp = client.get(path, headers=basic)
                    else:
                        resp = client.post(path, json=payload, headers=basic)
                    self.assertEqual(resp.status_code, 503, f"Expected 503 for {method} {path}")
                    self.assertEqual(resp.headers.get("retry-after"), "10")
                    self.assertEqual(resp.headers.get("cache-control"), "no-store")
                    self.assertEqual(resp.json(), {"status": "worker_restarting", "retry_after": 10})
                    self.assertNotIn(worker_token, resp.text)
                    self.assertNotIn("Name or service not known", resp.text)
                    self.assertNotIn("Errno", resp.text)

    def test_todo_and_insights_keep_auth_and_5xx_distinct_from_worker_restarting(self) -> None:
        import io
        from urllib.error import HTTPError

        worker_token = "worker-secret-http-token-67890"
        basic = {"Authorization": "Basic " + base64.b64encode(b":test-pass").decode("ascii")}

        for status_code in (401, 500, 502, 503):
            with self.subTest(status_code=status_code):
                def http_fail_opener(req, timeout=8.0, code=status_code):
                    raise HTTPError(
                        req.full_url,
                        code,
                        "Error",
                        {},
                        io.BytesIO(f'{{"error":"failed {worker_token}"}}'.encode()),
                    )

                failing_worker = WorkerApiClient(
                    WorkerApiSettings("http://lol-lm61:10000", worker_token),
                    opener=http_fail_opener,
                )
                app = create_app(
                    env={"DASHBOARD_PASSWORD": "test-pass"},
                    lens_client_factory=_make_mock_lens_client,
                    frontend_dir=self.frontend_dir,
                    worker_client_factory=lambda w=failing_worker: w,
                    github_pr_lookup=lambda *_args: None,
                )
                client = TestClient(app)

                todo_resp = client.get("/api/todo", headers=basic)
                self.assertEqual(todo_resp.status_code, 200)
                todo_body = todo_resp.json()
                self.assertFalse(todo_body["available"])
                self.assertNotEqual(todo_body.get("status"), "worker_restarting")
                self.assertIn("Worker API unavailable", todo_body["detail"])
                self.assertNotIn(worker_token, todo_resp.text)

                insights_resp = client.get("/api/insights?days=30", headers=basic)
                self.assertEqual(insights_resp.status_code, 200)
                insights_body = insights_resp.json()
                self.assertFalse(insights_body["available"])
                self.assertNotEqual(insights_body.get("status"), "worker_restarting")
                self.assertIn("Worker API unavailable", insights_body["detail"])
                self.assertNotIn(worker_token, insights_resp.text)

    def test_todo_and_insights_recover_after_worker_restart(self) -> None:
        import socket
        from urllib.error import URLError

        worker_token = "worker-secret-recover-token"
        basic = {"Authorization": "Basic " + base64.b64encode(b":test-pass").decode("ascii")}
        calls = {"todo": 0, "insights": 0}

        class _WorkerJSONResponse:
            status = 200

            def __init__(self, payload: object) -> None:
                self._raw = json.dumps(payload).encode("utf-8")

            def read(self, _limit: int = -1) -> bytes:
                return self._raw

            def __enter__(self) -> _WorkerJSONResponse:
                return self

            def __exit__(self, *_args: object) -> None:
                return None

        def flaky_opener(req, timeout=8.0):
            if "/internal/pr-queue" in req.full_url:
                calls["todo"] += 1
                if calls["todo"] == 1:
                    raise URLError(socket.gaierror(-2, "Name or service not known"))
                return _WorkerJSONResponse({
                    "repository": "BerriAI/litellm",
                    "items": [],
                    "login_discord_map": {},
                })
            if "/internal/insights" in req.full_url:
                calls["insights"] += 1
                if calls["insights"] == 1:
                    raise URLError(socket.gaierror(-2, "Name or service not known"))
                return _WorkerJSONResponse({
                    "available": True,
                    "guild_id": "1123360753068540065",
                    "guild_name": "LiteLLM",
                    "days": 7,
                    "start_date": "2026-11-24",
                    "end_date": "2026-11-30",
                    "detail": "",
                    "intents": {"guilds": True, "guild_messages": True, "members": False},
                    "metrics": {
                        "member_count": "available",
                        "member_joins": "unavailable",
                        "member_leaves": "unavailable",
                        "messages": "available",
                        "active_members": "available",
                        "top_channels": "available",
                    },
                    "warnings": [],
                    "totals": {"messages": 0},
                    "daily": [],
                    "top_channels": [],
                })
            raise AssertionError(f"Unexpected URL: {req.full_url}")

        worker = WorkerApiClient(
            WorkerApiSettings("http://lol-lm61:10000", worker_token),
            opener=flaky_opener,
        )
        app = create_app(
            env={"DASHBOARD_PASSWORD": "test-pass"},
            lens_client_factory=_make_mock_lens_client,
            frontend_dir=self.frontend_dir,
            worker_client_factory=lambda: worker,
            github_pr_lookup=lambda *_args: None,
        )
        client = TestClient(app)

        first_todo = client.get("/api/todo", headers=basic)
        self.assertEqual(first_todo.status_code, 503)
        self.assertEqual(first_todo.json(), {"status": "worker_restarting", "retry_after": 10})

        second_todo = client.get("/api/todo", headers=basic)
        self.assertEqual(second_todo.status_code, 200)
        self.assertTrue(second_todo.json()["available"])

        first_insights = client.get("/api/insights?days=7", headers=basic)
        self.assertEqual(first_insights.status_code, 503)
        self.assertEqual(first_insights.json(), {"status": "worker_restarting", "retry_after": 10})

        second_insights = client.get("/api/insights?days=7", headers=basic)
        self.assertEqual(second_insights.status_code, 200)
        self.assertTrue(second_insights.json()["available"])

    def test_logo_assets_are_served_when_present(self) -> None:
        (self.frontend_dir / "logo.png").write_bytes(b"\x89PNG\r\nlogo")
        (self.frontend_dir / "favicon.png").write_bytes(b"\x89PNG\r\nfav")
        (self.frontend_dir / "train.gif").write_bytes(b"GIF89a-train")
        app = create_app(
            env={"DASHBOARD_PASSWORD": "test-pass"},
            lens_client_factory=_make_mock_lens_client,
            frontend_dir=self.frontend_dir,
        )
        client = TestClient(app)
        logo = client.get("/logo.png")
        favicon = client.get("/favicon.png")
        train = client.get("/train.gif")
        self.assertEqual(logo.status_code, 200)
        self.assertIn("image/png", logo.headers["content-type"])
        self.assertEqual(logo.content, b"\x89PNG\r\nlogo")
        self.assertEqual(favicon.status_code, 200)
        self.assertEqual(favicon.content, b"\x89PNG\r\nfav")
        self.assertEqual(train.status_code, 200)
        self.assertIn("image/gif", train.headers["content-type"])
        self.assertEqual(train.content, b"GIF89a-train")

    def test_insights_requires_auth_validates_days_and_fetches_from_worker(self) -> None:
        from types import SimpleNamespace
        from aria.core.config import Config
        from aria.core.insights import (
            DEFAULT_INSIGHTS_GUILD_ID,
            record_gateway_ready,
            record_member_join_event,
            record_message_event,
        )
        from aria.core.internal_api import start_internal_api_server, stop_internal_api_server

        worker_token = "worker-insights-secret-77777"
        worker_store = Store(":memory:")
        self.addCleanup(worker_store.close)
        now_utc = datetime.now(timezone.utc)
        cfg = Config(
            "discord-tok",
            "111",
            "222",
            discord_guild_id=DEFAULT_INSIGHTS_GUILD_ID,
            discord_members_intent=True,
            internal_api_token=worker_token,
            internal_api_port=0,
        )
        guild = SimpleNamespace(
            id=int(DEFAULT_INSIGHTS_GUILD_ID),
            name="LiteLLM",
            member_count=4800,
            channels=[SimpleNamespace(id=5001, name="general")],
        )
        record_gateway_ready(cfg, worker_store, guild=guild, members_intent=True, now=now_utc)
        record_message_event(
            cfg,
            worker_store,
            SimpleNamespace(
                id=1,
                guild=guild,
                channel=SimpleNamespace(id=5001, name="general", type=0, parent=None, parent_id=None),
                channel_id=5001,
                author=SimpleNamespace(id=8001, bot=False),
                webhook_id=None,
                content="secret message",
                created_at=now_utc,
            ),
            now=now_utc,
        )
        record_member_join_event(
            cfg,
            worker_store,
            SimpleNamespace(id=8002, bot=False, guild=SimpleNamespace(id=int(DEFAULT_INSIGHTS_GUILD_ID), member_count=4801)),
            now=now_utc,
        )

        worker_server = start_internal_api_server(
            cfg,
            store=worker_store,
            host="127.0.0.1",
            port=0,
            prefer_aiohttp=False,
        )
        self.addCleanup(stop_internal_api_server, worker_server)

        app = create_app(
            env={
                "DASHBOARD_PASSWORD": "test-pass",
                "WORKER_API_URL": f"http://127.0.0.1:{worker_server.port}",
                "INTERNAL_API_TOKEN": worker_token,
            },
            lens_client_factory=_make_mock_lens_client,
            frontend_dir=self.frontend_dir,
        )
        client = TestClient(app)
        basic = {"Authorization": "Basic " + base64.b64encode(b":test-pass").decode("ascii")}

        unauth = client.get("/api/insights", headers={"X-Requested-With": "ElmDashboard"})
        self.assertEqual(unauth.status_code, 401)

        bad_days = client.get("/api/insights?days=999", headers=basic)
        self.assertEqual(bad_days.status_code, 400)

        resp = client.get("/api/insights?days=7", headers=basic)
        self.assertEqual(resp.status_code, 200)
        self.assertNotIn(worker_token, resp.text)
        body = resp.json()
        self.assertTrue(body["available"])
        self.assertEqual(body["days"], 7)
        self.assertEqual(len(body["daily"]), 7)
        self.assertEqual(body["totals"]["messages"], 1)
        self.assertEqual(body["totals"]["joins"], 1)
        self.assertEqual(body["totals"]["latest_member_count"], 4801)
        self.assertEqual(body["top_channels"][0]["channel_name"], "general")

    def test_insights_degrades_gracefully_when_worker_unreachable_or_unconfigured(self) -> None:
        from urllib.error import URLError

        worker_token = "worker-insights-secret-88888"
        failing_worker = WorkerApiClient(
            WorkerApiSettings("http://lol-lm61:10000", worker_token),
            opener=lambda _req, timeout=8.0: (_ for _ in ()).throw(URLError(f"refused {worker_token}")),
        )
        app = create_app(
            env={"DASHBOARD_PASSWORD": "test-pass"},
            lens_client_factory=_make_mock_lens_client,
            frontend_dir=self.frontend_dir,
            worker_client_factory=lambda: failing_worker,
        )
        client = TestClient(app)
        basic = {"Authorization": "Basic " + base64.b64encode(b":test-pass").decode("ascii")}

        resp = client.get("/api/insights?days=30", headers=basic)
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertFalse(body["available"])
        self.assertIn("Worker API unavailable", body["detail"])
        self.assertNotIn(worker_token, resp.text)
        self.assertEqual(body["metrics"]["member_joins"], "unavailable")

        no_db_app = create_app(
            env={"DASHBOARD_PASSWORD": "test-pass"},
            lens_client_factory=_make_mock_lens_client,
            frontend_dir=self.frontend_dir,
            store_factory=lambda: None,
        )
        no_db_resp = TestClient(no_db_app).get("/api/insights", headers=basic)
        self.assertEqual(no_db_resp.status_code, 200)
        self.assertFalse(no_db_resp.json()["available"])
        self.assertIn("WORKER_API_URL", no_db_resp.json()["detail"])

    def test_contributors_endpoint_auth_sqlite_worker_and_filters(self) -> None:
        from aria.core.config import Config
        from aria.core.internal_api import start_internal_api_server, stop_internal_api_server

        store = Store(":memory:")
        self.addCleanup(store.close)
        store.upsert_contributor_identity(
            discord_user_id="8101",
            discord_username="alice",
            discord_display_name="Alice",
            github_login="alice-gh",
            github_id=81010,
            mapping_source="verified_oauth",
            confidence=1.0,
        )
        store.upsert_contributor_metrics(
            "gh:81010",
            "BerriAI/litellm",
            {"merged_prs": 8, "contributions_30d": 3, "activity_tier": "core"},
        )
        store.upsert_contributor_identity(
            discord_user_id=None,
            github_login="gh-only-contrib",
            github_id=81020,
            mapping_source="github_only",
            confidence=1.0,
        )
        store.upsert_contributor_metrics(
            "gh:81020",
            "BerriAI/litellm",
            {"merged_prs": 2, "contributions_30d": 0, "activity_tier": "dormant"},
        )
        store.upsert_contributor_candidate(
            discord_user_id="8103",
            github_login="maybe-contrib",
            score=0.51,
            discord_username="charlie",
            evidence=[{
                "signal": "pr_url_author",
                "score": 0.51,
                "depth": 2,
                "url": "https://github.com/BerriAI/litellm/pull/8103",
                "message_url": "https://discord.com/channels/999/888/777",
            }],
        )

        # 1) Local SQLite mode + auth + validation
        sqlite_app = create_app(
            env={"DASHBOARD_PASSWORD": "test-pass"},
            lens_client_factory=_make_mock_lens_client,
            frontend_dir=self.frontend_dir,
            store_factory=lambda: store,
        )
        sqlite_client = TestClient(sqlite_app)
        basic = {"Authorization": "Basic " + base64.b64encode(b":test-pass").decode("ascii")}

        unauth = sqlite_client.get("/api/contributors", headers={"X-Requested-With": "ElmDashboard"})
        self.assertEqual(unauth.status_code, 401)

        bad_tier = sqlite_client.get("/api/contributors?tier=bogus", headers=basic)
        self.assertEqual(bad_tier.status_code, 400)

        resp = sqlite_client.get("/api/contributors?tier=core&sort=merged_prs&order=desc", headers=basic)
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertTrue(body["available"])
        self.assertEqual(body["summary"]["total"], 2)
        self.assertEqual(body["summary"]["low_confidence_candidates"], 1)
        self.assertEqual(len(body["contributors"]), 1)
        self.assertEqual(body["contributors"][0]["github_login"], "alice-gh")
        self.assertEqual(len(body["candidates"]), 1)
        self.assertEqual(body["candidates"][0]["github_login"], "maybe-contrib")

        # 2) Worker internal API mode
        worker_token = "worker-contrib-secret-999"
        cfg = Config(
            "discord-tok",
            "111",
            "222",
            discord_guild_id="999",
            internal_api_token=worker_token,
            internal_api_port=0,
        )
        srv = start_internal_api_server(cfg, store=store, host="127.0.0.1", port=0, prefer_aiohttp=False)
        self.addCleanup(stop_internal_api_server, srv)

        worker_app = create_app(
            env={
                "DASHBOARD_PASSWORD": "test-pass",
                "WORKER_API_URL": f"http://127.0.0.1:{srv.port}",
                "INTERNAL_API_TOKEN": worker_token,
            },
            lens_client_factory=_make_mock_lens_client,
            frontend_dir=self.frontend_dir,
        )
        worker_resp = TestClient(worker_app).get("/api/contributors", headers=basic)
        self.assertEqual(worker_resp.status_code, 200)
        self.assertNotIn(worker_token, worker_resp.text)
        worker_body = worker_resp.json()
        self.assertTrue(worker_body["available"])
        self.assertEqual(len(worker_body["contributors"]), 2)

        # 3) Worker restarting returns 503 with Retry-After
        restarting_worker = WorkerApiClient(
            WorkerApiSettings("http://lol-worker:10000", worker_token),
            opener=lambda _req, timeout=8.0: (_ for _ in ()).throw(ConnectionRefusedError(111, "refused")),
        )
        restarting_app = create_app(
            env={"DASHBOARD_PASSWORD": "test-pass"},
            lens_client_factory=_make_mock_lens_client,
            frontend_dir=self.frontend_dir,
            worker_client_factory=lambda: restarting_worker,
        )
        restarting_resp = TestClient(restarting_app).get("/api/contributors", headers=basic)
        self.assertEqual(restarting_resp.status_code, 503)
        self.assertEqual(restarting_resp.json(), {"status": "worker_restarting", "retry_after": 10})

    def test_contributors_role_filtering_and_pagination_sqlite_and_worker(self) -> None:
        from aria.core.config import Config
        from aria.core.internal_api import start_internal_api_server, stop_internal_api_server

        store = Store(":memory:")
        self.addCleanup(store.close)
        repo = "BerriAI/litellm"

        fixtures = [
            ("8201", "alice", "Alice Champ", "alice-champ", 82010, "verified_oauth", 20, "core", ["contributor", "oss_champion"]),
            ("8202", "bob", "Bob Agent", "bob-agent", 82020, "verified_oauth", 15, "core", ["contributor", "oss_champion", "agent_builder"]),
            ("8203", "carol", "Carol Wiz", "carol-wiz", 82030, "manual", 12, "core", ["contributor", "oss_champion", "provider_wizard"]),
            (None, "", "", "dave-wiz", 82040, "github_only", 6, "active", ["contributor", "provider_wizard"]),
            ("8205", "erin", "Erin Contrib", "erin-contrib", 82050, "verified_oauth", 2, "active", ["contributor"]),
            ("8206", "frank", "Frank New", "frank-new", 82060, "verified_oauth", 0, "new", []),
        ]
        for did, uname, dname, login, gh_id, src, merged, tier, roles in fixtures:
            store.upsert_contributor_identity(
                discord_user_id=did,
                discord_username=uname,
                discord_display_name=dname,
                github_login=login,
                github_id=gh_id,
                mapping_source=src,
                confidence=1.0,
                evidence=[{"signal": src, "score": 1.0}] if src != "github_only" else [],
            )
            store.upsert_contributor_metrics(
                f"gh:{gh_id}",
                repo,
                {
                    "merged_prs": merged,
                    "contributions_30d": 1 if merged else 0,
                    "activity_tier": tier,
                    "earned_roles": roles,
                },
            )

        basic = {"Authorization": "Basic " + base64.b64encode(b":test-pass").decode("ascii")}

        sqlite_app = create_app(
            env={"DASHBOARD_PASSWORD": "test-pass"},
            lens_client_factory=_make_mock_lens_client,
            frontend_dir=self.frontend_dir,
            store_factory=lambda: store,
        )
        worker_token = "worker-role-page-secret"
        cfg = Config(
            "discord-tok",
            "111",
            "222",
            discord_guild_id="999",
            internal_api_token=worker_token,
            internal_api_port=0,
        )
        srv = start_internal_api_server(cfg, store=store, host="127.0.0.1", port=0, prefer_aiohttp=False)
        self.addCleanup(stop_internal_api_server, srv)
        worker_app = create_app(
            env={
                "DASHBOARD_PASSWORD": "test-pass",
                "WORKER_API_URL": f"http://127.0.0.1:{srv.port}",
                "INTERNAL_API_TOKEN": worker_token,
            },
            lens_client_factory=_make_mock_lens_client,
            frontend_dir=self.frontend_dir,
        )

        for mode_name, app_instance in (("sqlite", sqlite_app), ("worker", worker_app)):
            client = TestClient(app_instance)
            with self.subTest(mode=mode_name):
                # Role filtering for every role + all + invalid role.
                r_all = client.get("/api/contributors?role=all", headers=basic)
                self.assertEqual(r_all.status_code, 200)
                b_all = r_all.json()
                self.assertEqual(b_all["total"], 6)
                self.assertEqual(
                    b_all["summary"]["by_role"],
                    {
                        "contributor": 5,
                        "oss_champion": 3,
                        "agent_builder": 1,
                        "provider_wizard": 2,
                    },
                )

                r_champ = client.get("/api/contributors?role=oss_champion", headers=basic)
                self.assertEqual(r_champ.status_code, 200)
                self.assertEqual(r_champ.json()["total"], 3)
                self.assertEqual(
                    [c["github_login"] for c in r_champ.json()["contributors"]],
                    ["alice-champ", "bob-agent", "carol-wiz"],
                )

                r_contrib = client.get("/api/contributors?role=contributor", headers=basic)
                self.assertEqual(r_contrib.status_code, 200)
                self.assertEqual(r_contrib.json()["total"], 5)

                r_agent = client.get("/api/contributors?role=agent_builder", headers=basic)
                self.assertEqual(r_agent.status_code, 200)
                self.assertEqual([c["github_login"] for c in r_agent.json()["contributors"]], ["bob-agent"])

                r_wiz = client.get("/api/contributors?role=provider_wizard", headers=basic)
                self.assertEqual(r_wiz.status_code, 200)
                self.assertEqual(
                    [c["github_login"] for c in r_wiz.json()["contributors"]],
                    ["carol-wiz", "dave-wiz"],
                )

                # Combine role filter with q search and link filter.
                r_combo = client.get("/api/contributors?role=oss_champion&q=carol", headers=basic)
                self.assertEqual(r_combo.status_code, 200)
                b_combo = r_combo.json()
                self.assertEqual(b_combo["total"], 1)
                self.assertEqual(b_combo["total_pages"], 1)
                self.assertEqual([c["github_login"] for c in b_combo["contributors"]], ["carol-wiz"])

                r_wiz_dc = client.get("/api/contributors?role=provider_wizard&link=discord_mapped", headers=basic)
                self.assertEqual(r_wiz_dc.status_code, 200)
                self.assertEqual([c["github_login"] for c in r_wiz_dc.json()["contributors"]], ["carol-wiz"])

                # Pagination across pages + out-of-range page.
                p1 = client.get("/api/contributors?page=1&page_size=2", headers=basic).json()
                p2 = client.get("/api/contributors?page=2&page_size=2", headers=basic).json()
                p3 = client.get("/api/contributors?page=3&page_size=2", headers=basic).json()
                p_oob = client.get("/api/contributors?page=9&page_size=2", headers=basic).json()

                self.assertEqual((p1["total"], p1["page"], p1["page_size"], p1["total_pages"], p1["has_more"]), (6, 1, 2, 3, True))
                self.assertEqual([c["github_login"] for c in p1["contributors"]], ["alice-champ", "bob-agent"])
                self.assertEqual((p2["total"], p2["page"], p2["page_size"], p2["total_pages"], p2["has_more"]), (6, 2, 2, 3, True))
                self.assertEqual([c["github_login"] for c in p2["contributors"]], ["carol-wiz", "dave-wiz"])
                self.assertEqual((p3["total"], p3["page"], p3["page_size"], p3["total_pages"], p3["has_more"]), (6, 3, 2, 3, False))
                self.assertEqual([c["github_login"] for c in p3["contributors"]], ["erin-contrib", "frank-new"])
                self.assertEqual((p_oob["total"], p_oob["page"], p_oob["page_size"], p_oob["total_pages"], p_oob["has_more"]), (6, 9, 2, 3, False))
                self.assertEqual(p_oob["contributors"], [])

                # Pagination combined with role filter reports accurate filtered total & total_pages.
                rp1 = client.get("/api/contributors?role=oss_champion&page=1&page_size=2", headers=basic).json()
                rp2 = client.get("/api/contributors?role=oss_champion&page=2&page_size=2", headers=basic).json()
                self.assertEqual((rp1["total"], rp1["total_pages"], rp1["has_more"]), (3, 2, True))
                self.assertEqual([c["github_login"] for c in rp1["contributors"]], ["alice-champ", "bob-agent"])
                self.assertEqual((rp2["total"], rp2["total_pages"], rp2["has_more"]), (3, 2, False))
                self.assertEqual([c["github_login"] for c in rp2["contributors"]], ["carol-wiz"])

                # Backward-compatible limit + offset.
                off = client.get("/api/contributors?limit=2&offset=3", headers=basic).json()
                self.assertEqual(off["total"], 6)
                self.assertEqual([c["github_login"] for c in off["contributors"]], ["dave-wiz", "erin-contrib"])
                self.assertTrue(off["has_more"])

                # Validation rejects invalid role / page / page_size / offset with 400.
                for bad_qs in ("role=bogus", "page=0", "page=-2", "page_size=0", "page_size=5000", "offset=-1"):
                    bad_resp = client.get(f"/api/contributors?{bad_qs}", headers=basic)
                    self.assertEqual(bad_resp.status_code, 400, f"Expected 400 for ?{bad_qs}")

    def test_contributor_prs_endpoint_auth_sqlite_worker_and_link_filter(self) -> None:
        from aria.core.internal_api import dispatch_internal_request
        from aria.core.store import Store

        db_dir = tempfile.TemporaryDirectory()
        self.addCleanup(db_dir.cleanup)
        db_path = Path(db_dir.name) / "contributor_prs_api.db"
        store = Store(str(db_path))
        store.upsert_contributor_identity(
            discord_user_id="1038142549266808930",
            discord_username="dc_user",
            discord_display_name="DC User",
            github_login="dc-mapped",
            github_id=76001,
            mapping_source="verified_oauth",
            confidence=1.0,
            evidence=[{"signal": "verified_oauth", "score": 1.0}],
        )
        store.upsert_contributor_identity(
            discord_user_id=None,
            github_login="gh-only-dev",
            github_id=76002,
            mapping_source="github_only",
            confidence=1.0,
        )
        for i in range(1, 5):
            store.upsert_contributor_pr(
                repository="BerriAI/litellm",
                pr_number=800 + i,
                contributor_key="gh:76002",
                role="coauthor" if i == 2 else "author",
                title=f"Fix #{i}",
                state="merged",
                created_at=f"2026-03-0{i}T00:00:00+00:00",
                merged_at=f"2026-03-0{i}T06:00:00+00:00",
                url=f"https://github.com/BerriAI/litellm/pull/{800 + i}",
            )
        store.close()

        basic = {"Authorization": "Basic " + base64.b64encode(b":test-pass").decode("ascii")}
        sqlite_app = create_app(
            env={"DASHBOARD_PASSWORD": "test-pass", "DASHBOARD_DB_PATH": str(db_path)},
            lens_client_factory=_make_mock_lens_client,
            frontend_dir=self.frontend_dir,
        )
        client = TestClient(sqlite_app)

        # Auth required
        unauth = client.get("/api/contributors/prs?key=gh:76002", headers={"X-Requested-With": "ElmDashboard"})
        self.assertEqual(unauth.status_code, 401)

        # Link filter works on /api/contributors
        gh_only_resp = client.get("/api/contributors?link=github_only", headers=basic)
        self.assertEqual(gh_only_resp.status_code, 200)
        self.assertEqual([c["github_login"] for c in gh_only_resp.json()["contributors"]], ["gh-only-dev"])

        dc_resp = client.get("/api/contributors?link=discord_mapped", headers=basic)
        self.assertEqual(dc_resp.status_code, 200)
        self.assertEqual([c["github_login"] for c in dc_resp.json()["contributors"]], ["dc-mapped"])

        # Paginated /api/contributors/prs
        p1 = client.get("/api/contributors/prs?key=gh:76002&limit=2&offset=0", headers=basic)
        self.assertEqual(p1.status_code, 200)
        b1 = p1.json()
        self.assertEqual(b1["total"], 4)
        self.assertTrue(b1["has_more"])
        self.assertEqual([p["pr_number"] for p in b1["prs"]], [804, 803])

        p2 = client.get("/api/contributors/prs?key=gh:76002&limit=2&offset=2", headers=basic)
        self.assertEqual(p2.status_code, 200)
        b2 = p2.json()
        self.assertFalse(b2["has_more"])
        self.assertEqual([p["pr_number"] for p in b2["prs"]], [802, 801])
        self.assertEqual(b2["prs"][0]["role"], "coauthor")

        # Worker API proxy mode for /api/contributors/prs
        from urllib.parse import urlsplit
        worker_store = Store(str(db_path))
        self.addCleanup(worker_store.close)
        worker_token = "internal-secret-token"

        class _FakeResp:
            def __init__(self, status: int, data: bytes) -> None:
                self.status = status
                self._data = data
            def read(self, _n: int = -1) -> bytes:
                return self._data
            def __enter__(self):
                return self
            def __exit__(self, *_a):
                return False

        def fake_opener(req, timeout=8.0):
            parts = urlsplit(req.full_url)
            target = parts.path + (f"?{parts.query}" if parts.query else "")
            status, payload = dispatch_internal_request(
                worker_store,
                "BerriAI/litellm",
                worker_token,
                method=req.get_method(),
                target=target,
                authorization=req.get_header("Authorization"),
            )
            return _FakeResp(status, json.dumps(payload).encode("utf-8"))

        worker = WorkerApiClient(WorkerApiSettings("http://lol-worker:10000", worker_token), opener=fake_opener)
        worker_app = create_app(
            env={"DASHBOARD_PASSWORD": "test-pass"},
            lens_client_factory=_make_mock_lens_client,
            frontend_dir=self.frontend_dir,
            worker_client_factory=lambda: worker,
        )
        w_resp = TestClient(worker_app).get("/api/contributors/prs?key=gh:76002&limit=2&offset=0", headers=basic)
        self.assertEqual(w_resp.status_code, 200)
        self.assertEqual(w_resp.json()["total"], 4)
        self.assertEqual([p["pr_number"] for p in w_resp.json()["prs"]], [804, 803])

    def test_contributor_card_png_endpoint_auth_validation_sqlite_and_worker(self) -> None:
        import struct
        from urllib.parse import urlsplit
        from aria.core.internal_api import dispatch_internal_request
        from aria.core.store import Store

        db_dir = tempfile.TemporaryDirectory()
        self.addCleanup(db_dir.cleanup)
        db_path = Path(db_dir.name) / "contributor_card_api.db"
        store = Store(str(db_path))
        store.upsert_contributor_identity(
            discord_user_id="1038142549266808931",
            discord_username="card_dc",
            discord_display_name="Card User",
            github_login="card-hero",
            github_id=77001,
            mapping_source="verified_oauth",
            confidence=1.0,
        )
        store.record_grant(
            "1038142549266808931",
            "oss_champion",
            "OSS Champion",
            "2026-03-01T00:00:00+00:00",
        )
        for i in range(1, 4):
            store.upsert_contributor_pr(
                repository="BerriAI/litellm",
                pr_number=900 + i,
                contributor_key="gh:77001",
                role="author",
                title=f"Card PR #{i}",
                state="merged",
                created_at=f"2026-03-0{i}T00:00:00+00:00",
                merged_at=f"2026-03-0{i}T08:00:00+00:00",
            )
        store.close()

        basic = {"Authorization": "Basic " + base64.b64encode(b":test-pass").decode("ascii")}

        # 503 when password not configured
        unconfigured = create_app(
            env={"DASHBOARD_DB_PATH": str(db_path)},
            lens_client_factory=_make_mock_lens_client,
            frontend_dir=self.frontend_dir,
            card_avatar_fetcher=lambda _login: None,
            card_background_fetcher=lambda _m, _s: None,
        )
        self.assertEqual(TestClient(unconfigured).get("/api/contributors/card.png").status_code, 503)

        # SQLite mode
        sqlite_app = create_app(
            env={"DASHBOARD_PASSWORD": "test-pass", "DASHBOARD_DB_PATH": str(db_path)},
            lens_client_factory=_make_mock_lens_client,
            frontend_dir=self.frontend_dir,
            card_avatar_fetcher=lambda _login: None,
            card_background_fetcher=lambda _m, _s: None,
        )
        client = TestClient(sqlite_app)

        # Auth required
        unauth = client.get("/api/contributors/card.png?month=2026-03&n=8", headers={"X-Requested-With": "ElmDashboard"})
        self.assertEqual(unauth.status_code, 401)

        # Validation errors -> 400
        self.assertEqual(client.get("/api/contributors/card.png?month=2026-99", headers=basic).status_code, 400)
        self.assertEqual(client.get("/api/contributors/card.png?month=2026-03&n=99", headers=basic).status_code, 400)
        self.assertEqual(client.get("/api/contributors/card.png?month=2026-03&size=banner", headers=basic).status_code, 400)

        # Valid portrait PNG
        resp = client.get("/api/contributors/card.png?month=2026-03&n=8", headers=basic)
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers["content-type"], "image/png")
        self.assertIn("inline;", resp.headers["content-disposition"])
        self.assertIn("litellm-top-contributors-2026-03.png", resp.headers["content-disposition"])
        self.assertEqual(resp.headers["cache-control"], "no-store")
        self.assertTrue(resp.content.startswith(b"\x89PNG\r\n\x1a\n"))
        w, h = struct.unpack(">II", resp.content[16:24])
        self.assertEqual((w, h), (1080, 1350))

        # Valid story PNG with download=1
        story_resp = client.get("/api/contributors/card.png?month=2026-03&n=8&size=story&download=1", headers=basic)
        self.assertEqual(story_resp.status_code, 200)
        self.assertIn("attachment;", story_resp.headers["content-disposition"])
        self.assertIn("litellm-top-contributors-2026-03-story.png", story_resp.headers["content-disposition"])
        sw, sh = struct.unpack(">II", story_resp.content[16:24])
        self.assertEqual((sw, sh), (1080, 1920))

        # Worker API proxy mode
        worker_store = Store(str(db_path))
        self.addCleanup(worker_store.close)
        worker_token = "internal-secret-token"

        class _FakeResp:
            def __init__(self, status: int, data: bytes) -> None:
                self.status = status
                self._data = data
            def read(self, _n: int = -1) -> bytes:
                return self._data
            def __enter__(self):
                return self
            def __exit__(self, *_a):
                return False

        def fake_opener(req, timeout=8.0):
            parts = urlsplit(req.full_url)
            target = parts.path + (f"?{parts.query}" if parts.query else "")
            status, payload = dispatch_internal_request(
                worker_store,
                "BerriAI/litellm",
                worker_token,
                method=req.get_method(),
                target=target,
                authorization=req.get_header("Authorization"),
            )
            return _FakeResp(status, json.dumps(payload).encode("utf-8"))

        worker = WorkerApiClient(WorkerApiSettings("http://lol-worker:10000", worker_token), opener=fake_opener)
        worker_app = create_app(
            env={"DASHBOARD_PASSWORD": "test-pass"},
            lens_client_factory=_make_mock_lens_client,
            frontend_dir=self.frontend_dir,
            worker_client_factory=lambda: worker,
            card_avatar_fetcher=lambda _login: None,
            card_background_fetcher=lambda _m, _s: None,
        )
        w_resp = TestClient(worker_app).get("/api/contributors/card.png?month=2026-03&n=8", headers=basic)
        self.assertEqual(w_resp.status_code, 200)
        self.assertEqual(w_resp.headers["content-type"], "image/png")
        ww, wh = struct.unpack(">II", w_resp.content[16:24])
        self.assertEqual((ww, wh), (1080, 1350))

        # Worker restarting -> 503 JSON
        from urllib.error import URLError

        def down_opener(_req, timeout=8.0):
            raise URLError("Connection refused")

        down_worker = WorkerApiClient(WorkerApiSettings("http://lol-worker:10000", worker_token), opener=down_opener)
        down_app = create_app(
            env={"DASHBOARD_PASSWORD": "test-pass"},
            lens_client_factory=_make_mock_lens_client,
            frontend_dir=self.frontend_dir,
            worker_client_factory=lambda: down_worker,
            card_avatar_fetcher=lambda _login: None,
            card_background_fetcher=lambda _m, _s: None,
        )
        down_resp = TestClient(down_app).get("/api/contributors/card.png?month=2026-03&n=8", headers=basic)
        self.assertEqual(down_resp.status_code, 503)
        self.assertEqual(down_resp.json(), {"status": "worker_restarting", "retry_after": 10})

    def test_todo_kanban_card_and_add_endpoints_sqlite_and_worker(self) -> None:
        from aria.core.config import Config
        from aria.core.internal_api import start_internal_api_server, stop_internal_api_server
        from aria.core.store import Store
        from dashboard.server.worker_client import WorkerApiClient, WorkerApiSettings

        repo = "BerriAI/litellm"
        guild_id = "111222333444555666"
        local_db = Path(self._tmp.name) / "kanban_local.sqlite3"
        local_store = Store(local_db)
        local_store.record_pr_link_poster(
            repo,
            59601,
            "123456789012345678",
            "999000000000000001",
            "2026-12-10T09:00:00Z",
            channel_id="888000000000000001",
        )

        def lookup(_repo: str, number: int):
            return {
                "number": number,
                "title": f"Fix issue #{number}",
                "state": "open",
                "merged": False,
                "draft": False,
                "created_at": "2026-12-09T09:00:00Z",
                "login": f"dev{number}",
                "avatar_url": "",
            }

        app = create_app(
            env={
                "DASHBOARD_PASSWORD": "test-pass",
                "DASHBOARD_DB_PATH": str(local_db),
                "GITHUB_REPO": repo,
                "DISCORD_GUILD_ID": guild_id,
            },
            lens_client_factory=_make_mock_lens_client,
            frontend_dir=self.frontend_dir,
            github_pr_lookup=lookup,
        )
        client = TestClient(app)
        basic = {"Authorization": "Basic " + base64.b64encode(b":test-pass").decode("ascii")}

        # Auth required on both endpoints
        self.assertEqual(client.post("/api/todo/add", json={"pr": "#59602"}).status_code, 401)
        self.assertEqual(
            client.post("/api/todo/card", json={"number": 59601, "stage": "testing"}).status_code,
            401,
        )

        # Add PR via shorthand and via full GitHub URL
        add1 = client.post(
            "/api/todo/add",
            json={
                "pr": "#59602",
                "stage": "testing",
                "claimed_by": "Mubashir",
                "maintainer": "Ishaan",
                "notes": "Verified locally\nno @everyone leak sk-ant-secret1234567890",
            },
            headers=basic,
        )
        self.assertEqual(add1.status_code, 200)
        items = {item["pr_number"]: item for item in add1.json()["items"]}
        self.assertIn(59602, items)
        self.assertEqual(items[59602]["stage"], "testing")
        self.assertEqual(items[59602]["claimed_by"], "Mubashir")
        self.assertEqual(items[59602]["maintainer"], "Ishaan")
        self.assertNotIn("@everyone", items[59602]["notes"])
        self.assertNotIn("sk-ant-secret1234567890", items[59602]["notes"])

        add2 = client.post(
            "/api/todo/add",
            json={"pr": "https://github.com/BerriAI/litellm/pull/59603"},
            headers=basic,
        )
        self.assertEqual(add2.status_code, 200)
        self.assertIn(59603, {item["pr_number"] for item in add2.json()["items"]})

        # Wrong-repo PR URL rejected with 400
        bad_add = client.post(
            "/api/todo/add",
            json={"pr": "https://github.com/other/repo/pull/59604"},
            headers=basic,
        )
        self.assertEqual(bad_add.status_code, 400)

        # Move 59601 to ready_for_maintainer with handoff details
        moved = client.post(
            "/api/todo/card",
            json={
                "number": 59601,
                "stage": "ready_for_maintainer",
                "claimed_by": "Mubashir",
                "maintainer": "Krrish",
                "notes": "All unit tests pass; ready for CI approval.",
            },
            headers=basic,
        )
        self.assertEqual(moved.status_code, 200)
        moved_items = {item["pr_number"]: item for item in moved.json()["items"]}
        self.assertEqual(moved_items[59601]["stage"], "ready_for_maintainer")
        self.assertEqual(moved_items[59601]["maintainer"], "Krrish")
        self.assertEqual(
            moved_items[59601]["discord_url"],
            f"https://discord.com/channels/{guild_id}/888000000000000001/999000000000000001",
        )
        self.assertEqual(
            moved.json()["stage_counts"],
            {"to_test": 1, "testing": 1, "ready_for_maintainer": 1, "done": 0},
        )
        self.assertEqual(moved.json()["known_people"], ["Ishaan", "Krrish", "Mubashir"])

        # Bad stage rejected with 400
        bad_stage = client.post(
            "/api/todo/card",
            json={"number": 59601, "stage": "not-a-stage"},
            headers=basic,
        )
        self.assertEqual(bad_stage.status_code, 400)

        # Worker API mode delegates add & card updates to worker_store (not local_store)
        worker_db = Path(self._tmp.name) / "kanban_worker.sqlite3"
        worker_store = Store(worker_db)
        worker_token = "worker-kanban-secret-99999"
        worker_cfg = Config(
            "tok",
            "111",
            "222",
            github_repository=repo,
            discord_guild_id=guild_id,
            internal_api_token=worker_token,
            internal_api_port=0,
        )
        server = start_internal_api_server(
            worker_cfg,
            store=worker_store,
            host="127.0.0.1",
            port=0,
            prefer_aiohttp=False,
        )
        self.addCleanup(stop_internal_api_server, server)
        worker_client = WorkerApiClient(
            WorkerApiSettings(f"http://127.0.0.1:{server.port}", worker_token)
        )
        worker_app = create_app(
            env={"DASHBOARD_PASSWORD": "test-pass", "DASHBOARD_DB_PATH": str(local_db), "GITHUB_REPO": repo},
            lens_client_factory=_make_mock_lens_client,
            frontend_dir=self.frontend_dir,
            worker_client_factory=lambda: worker_client,
            github_pr_lookup=lookup,
        )
        w_client = TestClient(worker_app)

        w_add = w_client.post(
            "/api/todo/add",
            json={"pr": "PR #59701", "maintainer": "Ishaan", "notes": "From worker mode"},
            headers=basic,
        )
        self.assertEqual(w_add.status_code, 200)
        self.assertNotIn(worker_token, w_add.text)
        self.assertEqual([item["pr_number"] for item in w_add.json()["items"]], [59701])
        self.assertIsNotNone(worker_store.get_pr_todo_card(repo, 59701))
        self.assertIsNone(local_store.get_pr_todo_card(repo, 59701))

        w_move = w_client.post(
            "/api/todo/card",
            json={"number": 59701, "stage": "ready_for_maintainer", "claimed_by": "Mubashir"},
            headers=basic,
        )
        self.assertEqual(w_move.status_code, 200)
        self.assertEqual(w_move.json()["items"][0]["stage"], "ready_for_maintainer")
        self.assertEqual(w_move.json()["items"][0]["claimed_by"], "Mubashir")

    def test_todo_mutations_never_fetch_github_on_cache_miss_and_reuse_app_cache(self) -> None:
        from unittest.mock import patch
        from urllib.parse import urlsplit

        from aria.core.internal_api import dispatch_internal_request
        from aria.core.store import Store

        repo = "BerriAI/litellm"
        db_path = Path(self._tmp.name) / "cache_only_mutations.sqlite3"
        store = Store(db_path)
        for idx, pr_num in enumerate((59801, 59802, 59803), start=1):
            store.record_pr_link_poster(
                repo,
                pr_num,
                f"20000000000000000{idx}",
                f"90000000000000000{idx}",
                f"2026-12-1{idx}T10:00:00Z",
            )
        store.close()

        github_calls: list[int] = []

        class _GHResp:
            status = 200

            def __init__(self, payload: object) -> None:
                self._raw = json.dumps(payload).encode("utf-8")

            def read(self) -> bytes:
                return self._raw

            def __enter__(self) -> _GHResp:
                return self

            def __exit__(self, *_args: object) -> None:
                return None

        def fake_github_open(req, timeout=4.0):
            pr_num = int(req.full_url.rsplit("/", 1)[-1])
            github_calls.append(pr_num)
            return _GHResp({
                "title": f"GitHub Title #{pr_num}",
                "state": "open",
                "merged": False,
                "draft": False,
                "created_at": "2026-12-09T09:00:00Z",
                "user": {"login": f"dev{pr_num}", "avatar_url": ""},
            })

        basic = {"Authorization": "Basic " + base64.b64encode(b":test-pass").decode("ascii")}

        with patch("dashboard.server.todo._open_request", fake_github_open):
            app = create_app(
                env={
                    "DASHBOARD_PASSWORD": "test-pass",
                    "DASHBOARD_DB_PATH": str(db_path),
                    "GITHUB_REPOSITORY": repo,
                },
                lens_client_factory=_make_mock_lens_client,
                frontend_dir=self.frontend_dir,
            )
            client = TestClient(app)

            # Cold cache: /card, /claim, and /release must make ZERO outbound GitHub requests.
            r_card = client.post(
                "/api/todo/card",
                json={"number": 59801, "stage": "testing", "claimed_by": "Mubashir"},
                headers=basic,
            )
            self.assertEqual(r_card.status_code, 200)
            self.assertEqual(github_calls, [])

            r_claim = client.post(
                "/api/todo/claim",
                json={"number": 59802, "claimed_by": "Ishaan"},
                headers=basic,
            )
            self.assertEqual(r_claim.status_code, 200)
            self.assertEqual(github_calls, [])

            r_release = client.post(
                "/api/todo/release",
                json={"number": 59802},
                headers=basic,
            )
            self.assertEqual(r_release.status_code, 200)
            self.assertEqual(github_calls, [])

            # /api/todo/add fetches ONLY the newly added PR (#59804), not the 3 existing PRs.
            r_add = client.post(
                "/api/todo/add",
                json={"pr": "#59804", "stage": "to_test"},
                headers=basic,
            )
            self.assertEqual(r_add.status_code, 200)
            self.assertEqual(github_calls, [59804])
            by_num_add = {item["pr_number"]: item for item in r_add.json()["items"]}
            self.assertEqual(by_num_add[59804]["title"], "GitHub Title #59804")
            self.assertEqual(by_num_add[59801]["title"], "PR #59801")

            # GET /api/todo populates the app-level cache for the remaining 3 PRs.
            r_get1 = client.get("/api/todo", headers=basic)
            self.assertEqual(r_get1.status_code, 200)
            self.assertEqual(set(github_calls), {59801, 59802, 59803, 59804})
            self.assertEqual(len(github_calls), 4)

            # Second GET /api/todo hits the app-level cache (0 new GitHub calls).
            r_get2 = client.get("/api/todo", headers=basic)
            self.assertEqual(r_get2.status_code, 200)
            self.assertEqual(len(github_calls), 4)

            # Subsequent mutation reuses cached GitHub metadata with 0 network calls.
            r_move = client.post(
                "/api/todo/card",
                json={"number": 59801, "stage": "ready_for_maintainer", "maintainer": "Krrish"},
                headers=basic,
            )
            self.assertEqual(r_move.status_code, 200)
            self.assertEqual(len(github_calls), 4)
            by_num_move = {item["pr_number"]: item for item in r_move.json()["items"]}
            self.assertEqual(by_num_move[59801]["title"], "GitHub Title #59801")
            self.assertEqual(by_num_move[59801]["stage"], "ready_for_maintainer")

        # Worker mode: mutation uses a single worker HTTP hop when worker supports include_queue=1,
        # and falls back cleanly when talking to an older worker without include_queue support.
        worker_store = Store(db_path)
        self.addCleanup(worker_store.close)
        worker_token = "worker-single-hop-secret"

        for strip_queue, expected_hops in ((False, 1), (True, 2)):
            with self.subTest(strip_queue=strip_queue):
                worker_calls: list[str] = []
                spy_gh_calls: list[int] = []

                class _FakeWorkerResp:
                    status = 200

                    def __init__(self, data: bytes) -> None:
                        self._data = data

                    def read(self, _n: int = -1) -> bytes:
                        return self._data

                    def __enter__(self):
                        return self

                    def __exit__(self, *_a):
                        return False

                def fake_worker_open(
                    req,
                    timeout=8.0,
                    calls=worker_calls,
                    should_strip=strip_queue,
                ):
                    parts = urlsplit(req.full_url)
                    target = parts.path + (f"?{parts.query}" if parts.query else "")
                    calls.append(f"{req.get_method()} {parts.path}")
                    status_code, payload = dispatch_internal_request(
                        worker_store,
                        repo,
                        worker_token,
                        method=req.get_method(),
                        target=target,
                        authorization=req.get_header("Authorization"),
                        body=req.data or b"",
                    )
                    self.assertEqual(status_code, 200)
                    if should_strip and "queue" in payload:
                        payload = {k: v for k, v in payload.items() if k != "queue"}
                    return _FakeWorkerResp(json.dumps(payload).encode("utf-8"))

                def spy_lookup(_repo: str, number: int, calls=spy_gh_calls):
                    calls.append(number)
                    return {"title": f"Spy #{number}", "state": "open", "merged": False, "draft": False}

                worker = WorkerApiClient(
                    WorkerApiSettings("http://lol-worker:10000", worker_token),
                    opener=fake_worker_open,
                )
                w_app = create_app(
                    env={"DASHBOARD_PASSWORD": "test-pass", "GITHUB_REPOSITORY": repo},
                    lens_client_factory=_make_mock_lens_client,
                    frontend_dir=self.frontend_dir,
                    worker_client_factory=lambda w=worker: w,
                    github_pr_lookup=spy_lookup,
                )
                w_client = TestClient(w_app)
                resp = w_client.post(
                    "/api/todo/card",
                    json={"number": 59801, "stage": "done"},
                    headers=basic,
                )
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(len(worker_calls), expected_hops)
                self.assertEqual(spy_gh_calls, [])
                by_num = {item["pr_number"]: item for item in resp.json()["items"]}
                self.assertEqual(by_num[59801]["stage"], "done")


if __name__ == "__main__":
    unittest.main()
