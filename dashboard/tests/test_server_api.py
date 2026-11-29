"""FastAPI integration tests for the Aria dashboard server endpoints with Lens mocked."""

from __future__ import annotations

import base64
import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from dashboard.server.app import create_app
from dashboard.server.lens_client import LensClient, LensQueryError, LensSettings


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

        for path in ("/", "/main.js", "/styles.css", "/healthz", "/api/auth/status", "/api/dashboard", "/api/dataset"):
            resp = client.get(path)
            self.assertEqual(resp.status_code, 503, f"Expected 503 for {path}")

        login_resp = client.post("/api/auth/login", json={"password": "anything"})
        self.assertEqual(login_resp.status_code, 503)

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


if __name__ == "__main__":
    unittest.main()
