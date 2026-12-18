"""Offline stdlib-only unit tests for the Aria dashboard auth and Lens client."""

from __future__ import annotations

import base64
import errno
import io
import json
import socket
import unittest
from datetime import date, datetime, timezone
from urllib.error import HTTPError, URLError

from aria.core.store import Store, normalize_claim_name
from dashboard.server import auth, lens_client
from dashboard.server.todo import format_age, load_discord_todo, public_text, resolve_db_path
from dashboard.server.worker_client import (
    DEFAULT_WORKER_RESTARTING_RETRY_AFTER,
    WorkerApiClient,
    WorkerApiError,
    WorkerApiSettings,
    WorkerRestartingError,
    classify_worker_restarting_error,
)


class _FakeHTTPResponse:
    def __init__(self, payload: object) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *_args: object) -> None:
        return None


class DashboardAuthTests(unittest.TestCase):
    def test_unset_password_rejects_everything(self) -> None:
        env: dict[str, str] = {}
        self.assertFalse(auth.is_password_configured(env))
        self.assertFalse(auth.verify_password("anything", env=env))
        self.assertFalse(auth.is_authenticated(authorization="Basic YTpi", env=env))
        with self.assertRaises(ValueError):
            auth.create_session_token(env=env)

    def test_basic_auth_validation(self) -> None:
        env = {"DASHBOARD_PASSWORD": "s3cr3t-password"}
        good = "Basic " + base64.b64encode(b"aria:s3cr3t-password").decode("ascii")
        good_empty_user = "Basic " + base64.b64encode(b":s3cr3t-password").decode("ascii")
        bad_pw = "Basic " + base64.b64encode(b"aria:wrong").decode("ascii")

        self.assertTrue(auth.verify_basic_auth_header(good, env=env))
        self.assertTrue(auth.verify_basic_auth_header(good_empty_user, env=env))
        self.assertFalse(auth.verify_basic_auth_header(bad_pw, env=env))
        self.assertFalse(auth.verify_basic_auth_header("Bearer s3cr3t-password", env=env))
        self.assertFalse(auth.verify_basic_auth_header("Basic not-valid-base64!!!", env=env))

    def test_session_cookie_lifecycle_and_tamper_detection(self) -> None:
        env = {"DASHBOARD_PASSWORD": "my-password"}
        token = auth.create_session_token(env=env, now=1_700_000_000, ttl_seconds=3600)
        self.assertTrue(auth.verify_session_token(token, env=env, now=1_700_000_500))
        self.assertFalse(auth.verify_session_token(token, env=env, now=1_700_004_000))

        tampered = token[:-1] + ("0" if token[-1] != "0" else "1")
        self.assertFalse(auth.verify_session_token(tampered, env=env, now=1_700_000_500))

        rotated_env = {"DASHBOARD_PASSWORD": "different-password"}
        self.assertFalse(auth.verify_session_token(token, env=rotated_env, now=1_700_000_500))


class DashboardLensLogicTests(unittest.TestCase):
    def test_resolve_date_range_defaults_to_month_to_date(self) -> None:
        today = date(2026, 11, 29)
        start, end, preset = lens_client.resolve_date_range(today=today)
        self.assertEqual(start, date(2026, 11, 1))
        self.assertEqual(end, date(2026, 11, 29))
        self.assertEqual(preset, "mtd")

        start7, end7, preset7 = lens_client.resolve_date_range("2026-11-23", "2026-11-29", today=today)
        self.assertEqual((start7, end7, preset7), (date(2026, 11, 23), date(2026, 11, 29), "7d"))

        with self.assertRaises(ValueError):
            lens_client.resolve_date_range("2026-11-29", "2026-11-01", today=today)
        with self.assertRaises(ValueError):
            lens_client.resolve_date_range("not-a-date", "2026-11-29", today=today)
        with self.assertRaises(ValueError):
            lens_client.resolve_date_range("2024-01-01", "2026-11-29", today=today)

    def test_load_lens_settings_validation(self) -> None:
        with self.assertRaises(lens_client.LensConfigError):
            lens_client.load_lens_settings({"LENS_URL": "https://lens-f7cz.onrender.com"})
        with self.assertRaises(lens_client.LensConfigError):
            lens_client.load_lens_settings({
                "LENS_URL": "http://untrusted.example.com",
                "LENS_ADMIN_TOKEN": "tok-123",
            })

        settings = lens_client.load_lens_settings({
            "LENS_ADMIN_TOKEN": "tok-123",
        })
        self.assertEqual(settings.lens_url, lens_client.DEFAULT_LENS_URL)
        self.assertEqual(settings.service_name, "aria-litellm-discord")
        self.assertEqual(settings.dataset_id, "3cf7148e-1b3c-4bb5-8e76-3c1d1addbacc")
        self.assertEqual(settings.dataset_name, "aria-pr-review-cases")

    def test_sql_queries_filter_service_agent_and_cost_attribute(self) -> None:
        daily_sql = lens_client.build_daily_spend_sql(
            "aria-litellm-discord", date(2026, 11, 1), date(2026, 11, 5)
        )
        roots_sql = lens_client.build_review_roots_sql(
            "aria-litellm-discord", date(2026, 11, 1), date(2026, 11, 5)
        )
        traces_sql = lens_client.build_trace_costs_sql(
            "aria-litellm-discord", date(2026, 11, 1), date(2026, 11, 5)
        )
        self.assertIn("FROM otel_traces", daily_sql)
        self.assertIn("ServiceName = 'aria-litellm-discord'", daily_sql)
        self.assertIn("gen_ai.cost.total_cost", daily_sql)
        self.assertIn("SpanAttributes['agent.name'] = 'aria-pr-review'", roots_sql)
        self.assertIn("SpanAttributes['review.cost_usd']", roots_sql)
        self.assertIn("SpanAttributes['discord.thread_id']", roots_sql)
        self.assertIn("SpanAttributes['discord.channel_id']", roots_sql)
        self.assertIn("SpanAttributes['tag.tags']", roots_sql)
        self.assertIn("SpanAttributes['lens.original_trace_id']", roots_sql)
        self.assertIn("2026-11-06 00:00:00", roots_sql)
        self.assertIn("GROUP BY TraceId", traces_sql)
        self.assertIn("LIMIT 5000", traces_sql)

    def test_aggregate_dashboard_handles_separate_llm_trace_ids(self) -> None:
        daily_rows = [
            {"day": "2026-11-01", "spend_usd": 1.25, "cost_spans": 5},
            {"day": "2026-11-03", "spend_usd": 0.75, "cost_spans": 3},
        ]
        review_rows = [
            {
                "trace_id": "trace-matched",
                "span_id": "span-1",
                "timestamp": "2026-11-03 14:20:00.000000000",
                "duration_ns": 45_000_000_000,
                "status_code": "STATUS_CODE_OK",
                "status_message": "",
                "model": "",
                "pr_number": "54722",
                "session_id": "aria-pr-review:BerriAI/litellm#54722:abcd",
                "source_title": "PR #54722 review",
                "metadata": "",
                "review_status": "",
                "review_verdict": "looks good",
                "review_exhausted": "",
                "llm_model_name": "",
                "root_cost_usd": 0.0,
            },
            {
                "trace_id": "trace-separate-llm",
                "span_id": "span-2",
                "timestamp": "2026-11-01 10:00:00.000000000",
                "duration_ns": 30_000_000_000,
                "status_code": "STATUS_CODE_ERROR",
                "status_message": "Upstream timeout",
                "model": "claude-sonnet-4-5",
                "pr_number": "",
                "session_id": "aria-pr-review:BerriAI/litellm#54800:efgh",
                "source_title": "PR #54800 review",
                "metadata": "",
                "review_status": "error",
                "review_verdict": "",
                "review_exhausted": "error",
                "llm_model_name": "",
                "root_cost_usd": 0.0,
            },
            {
                "trace_id": "trace-repeat-pr",
                "span_id": "span-3",
                "timestamp": "2026-11-01 09:00:00.000000000",
                "duration_ns": 15_000_000_000,
                "status_code": "STATUS_CODE_OK",
                "status_message": "",
                "model": "",
                "pr_number": "54722",
                "session_id": "",
                "source_title": "",
                "metadata": "",
                "review_status": "",
                "review_verdict": "needs work",
                "review_exhausted": "",
                "llm_model_name": "anthropic/claude-sonnet-4-5-20250929",
                "root_cost_usd": 0.0,
            },
        ]
        trace_cost_rows = [
            {
                "trace_id": "trace-matched",
                "trace_cost_usd": 0.75,
                "models": ["anthropic/claude-sonnet-4-5-20250929"],
                "cost_spans": 3,
            },
            {
                # Separate trace ID whose LLM spans are not parented under review root
                "trace_id": "orphan-llm-trace",
                "trace_cost_usd": 1.25,
                "models": ["anthropic/claude-sonnet-4-5"],
                "cost_spans": 5,
            },
        ]

        result = lens_client.aggregate_dashboard_data(
            daily_spend_rows=daily_rows,
            review_root_rows=review_rows,
            trace_cost_rows=trace_cost_rows,
            start_date=date(2026, 11, 1),
            end_date=date(2026, 11, 3),
            preset="custom",
        )

        summary = result["summary"]
        self.assertEqual(summary["total_spend_usd"], 2.0)
        self.assertEqual(summary["attributed_spend_usd"], 0.75)
        self.assertEqual(summary["unattributed_spend_usd"], 1.25)
        self.assertEqual(summary["review_count"], 3)
        self.assertEqual(summary["unique_prs_reviewed"], 2)
        self.assertAlmostEqual(summary["avg_cost_per_review_usd"], 2.0 / 3.0, places=5)
        self.assertEqual(summary["success_count"], 2)
        self.assertEqual(summary["error_count"], 1)
        self.assertEqual(summary["success_rate_pct"], 66.7)
        self.assertEqual(summary["error_rate_pct"], 33.3)
        self.assertEqual(summary["avg_duration_ms"], 30000.0)

        # Daily spend fills gap day 2026-11-02 with 0.0
        self.assertEqual([d["date"] for d in result["daily_spend"]], ["2026-11-01", "2026-11-02", "2026-11-03"])
        self.assertEqual(result["daily_spend"][1]["spend_usd"], 0.0)
        self.assertEqual(result["daily_spend"][0]["review_count"], 2)

        # Cost per PR links to BerriAI/litellm/pull/N
        pr_rows = result["cost_per_pr"]
        self.assertEqual(len(pr_rows), 2)
        self.assertEqual(pr_rows[0]["pr_number"], 54722)
        self.assertEqual(pr_rows[0]["pr_url"], "https://github.com/BerriAI/litellm/pull/54722")
        self.assertEqual(pr_rows[0]["review_count"], 2)
        self.assertEqual(pr_rows[0]["attributed_cost_usd"], 0.75)
        self.assertEqual(pr_rows[1]["pr_number"], 54800)
        self.assertEqual(pr_rows[1]["attributed_cost_usd"], 0.0)
        self.assertEqual(pr_rows[1]["error_count"], 1)

        # Recent reviews preserves unattributed cost as None while attributed has exact float
        recent = result["recent_reviews"]
        self.assertEqual(recent[0]["pr_number"], 54722)
        self.assertEqual(recent[0]["cost_usd"], 0.75)
        self.assertEqual(recent[0]["model"], "anthropic/claude-sonnet-4-5")
        self.assertEqual(recent[1]["pr_number"], 54800)
        self.assertIsNone(recent[1]["cost_usd"])
        self.assertEqual(recent[1]["status"], "error")

    def test_is_eval_run_span_detection_variants(self) -> None:
        self.assertFalse(lens_client.is_eval_run_span({
            "discord_thread_id": "1406459939375022130",
            "discord_channel_id": "1123360753068540065",
            "tags": '["pr:54722","channel:1406459939375022130","mode:review"]',
            "metadata": '{"channel_id": "1406459939375022130", "pr_numbers": [54722]}',
            "session_id": "aria-pr-review:BerriAI/litellm#54722:1111",
        }))
        self.assertTrue(lens_client.is_eval_run_span({"discord_thread_id": "eval-54147"}))
        self.assertTrue(lens_client.is_eval_run_span({"discord_channel_id": "eval-channel"}))
        self.assertTrue(lens_client.is_eval_run_span({"tags": '["pr:54147","channel:eval-54147","mode:review"]'}))
        self.assertTrue(lens_client.is_eval_run_span({"tags": ["pr:56530", "channel:eval-56530"]}))
        self.assertTrue(lens_client.is_eval_run_span({"tags": "pr:51752, channel:eval-51752"}))
        self.assertTrue(lens_client.is_eval_run_span({"metadata": '{"channel_id": "eval-54147"}'}))
        self.assertTrue(lens_client.is_eval_run_span({"metadata": {"thread_id": "eval-56530"}}))
        self.assertTrue(lens_client.is_eval_run_span({"session_id": "aria-pr-review:eval-channel:eval-discord-msg"}))

    def test_shared_trace_id_never_multiplies_cost_by_run_count(self) -> None:
        daily_rows = [
            {"day": "2026-11-10", "spend_usd": 13.05, "cost_spans": 24},
        ]
        review_rows: list[dict[str, object]] = []
        # 8 real review spans sharing one TraceId ($6.69 total) without review.cost_usd
        for i in range(8):
            review_rows.append({
                "trace_id": "shared-trace-54147",
                "span_id": f"sp-54147-{i}",
                "original_trace_id": f"orig-54147-{i}",
                "timestamp": f"2026-11-10 10:0{i}:00.000000000",
                "duration_ns": 10_000_000_000,
                "status_code": "STATUS_CODE_OK",
                "pr_number": "54147",
                "discord_thread_id": "1406459939375022130",
                "review_cost_usd": 0.0,
                "root_cost_usd": 0.0,
            })
        # 12 real review spans sharing one TraceId ($2.40 total) without review.cost_usd
        for i in range(12):
            review_rows.append({
                "trace_id": "shared-trace-56530",
                "span_id": f"sp-56530-{i}",
                "original_trace_id": f"orig-56530-{i}",
                "timestamp": f"2026-11-10 11:{i:02d}:00.000000000",
                "duration_ns": 10_000_000_000,
                "status_code": "STATUS_CODE_OK",
                "pr_number": "56530",
                "discord_thread_id": "1406459939375022131",
                "review_cost_usd": 0.0,
                "root_cost_usd": 0.0,
            })
        # 4 real review spans sharing one TraceId ($3.96 total) with per-span review.cost_usd
        for i, span_cost in enumerate((0.90, 1.00, 1.06, 1.00)):
            review_rows.append({
                "trace_id": "shared-trace-51752",
                "span_id": f"sp-51752-{i}",
                "original_trace_id": f"orig-51752-{i}",
                "timestamp": f"2026-11-10 12:0{i}:00.000000000",
                "duration_ns": 10_000_000_000,
                "status_code": "STATUS_CODE_OK",
                "pr_number": "51752",
                "discord_thread_id": "1406459939375022132",
                "review_cost_usd": span_cost,
                "root_cost_usd": 0.0,
            })

        trace_cost_rows = [
            {"trace_id": "shared-trace-54147", "trace_cost_usd": 6.69, "models": ["anthropic/claude-sonnet-4-5"]},
            {"trace_id": "shared-trace-56530", "trace_cost_usd": 2.40, "models": ["anthropic/claude-sonnet-4-5"]},
            {"trace_id": "shared-trace-51752", "trace_cost_usd": 3.96, "models": ["anthropic/claude-sonnet-4-5"]},
        ]

        result = lens_client.aggregate_dashboard_data(
            daily_spend_rows=daily_rows,
            review_root_rows=review_rows,
            trace_cost_rows=trace_cost_rows,
            start_date=date(2026, 11, 10),
            end_date=date(2026, 11, 10),
            preset="custom",
        )

        # Headline total spend remains unchanged.
        self.assertEqual(result["summary"]["total_spend_usd"], 13.05)
        self.assertEqual(result["summary"]["attributed_spend_usd"], 13.05)
        self.assertEqual(result["summary"]["unattributed_spend_usd"], 0.0)

        by_pr = {row["pr_number"]: row for row in result["cost_per_pr"]}
        self.assertEqual(by_pr[54147]["review_count"], 8)
        self.assertAlmostEqual(by_pr[54147]["attributed_cost_usd"], 6.69, places=5)
        self.assertEqual(by_pr[56530]["review_count"], 12)
        self.assertAlmostEqual(by_pr[56530]["attributed_cost_usd"], 2.40, places=5)
        self.assertEqual(by_pr[51752]["review_count"], 4)
        self.assertAlmostEqual(by_pr[51752]["attributed_cost_usd"], 3.96, places=5)

    def test_eval_channel_runs_split_out_and_headline_total_unchanged(self) -> None:
        daily_rows = [
            {"day": "2026-11-10", "spend_usd": 14.85, "cost_spans": 30},
        ]
        review_rows: list[dict[str, object]] = [
            # Real Discord review on PR #54147 ($0.80)
            {
                "trace_id": "real-trace-54147",
                "span_id": "sp-real-1",
                "timestamp": "2026-11-10 09:00:00.000000000",
                "duration_ns": 20_000_000_000,
                "status_code": "STATUS_CODE_OK",
                "pr_number": "54147",
                "discord_thread_id": "1406459939375022130",
                "tags": '["pr:54147","channel:1406459939375022130","mode:review"]',
                "review_verdict": "looks good",
                "review_cost_usd": 0.80,
                "root_cost_usd": 0.0,
            },
        ]
        # 8 eval/A-B runs on PR #54147 sharing one Lens TraceId ($6.69)
        for i in range(8):
            review_rows.append({
                "trace_id": "eval-shared-54147",
                "span_id": f"sp-eval-54147-{i}",
                "original_trace_id": f"orig-eval-54147-{i}",
                "timestamp": f"2026-11-10 03:0{i}:00.000000000",
                "duration_ns": 15_000_000_000,
                "status_code": "STATUS_CODE_OK",
                "pr_number": "54147",
                "discord_thread_id": "eval-54147",
                "tags": '["pr:54147","channel:eval-54147","mode:review"]',
                "review_cost_usd": 0.0,
                "root_cost_usd": 0.0,
            })
        # 12 eval-only runs on PR #56530 sharing one TraceId ($2.40)
        for i in range(12):
            review_rows.append({
                "trace_id": "eval-shared-56530",
                "span_id": f"sp-eval-56530-{i}",
                "original_trace_id": f"orig-eval-56530-{i}",
                "timestamp": f"2026-11-10 04:{i:02d}:00.000000000",
                "duration_ns": 12_000_000_000,
                "status_code": "STATUS_CODE_OK",
                "pr_number": "56530",
                "metadata": '{"channel_id": "eval-56530", "pr_numbers": [56530]}',
                "tags": '["pr:56530","channel:eval-56530"]',
                "review_cost_usd": 0.0,
                "root_cost_usd": 0.0,
            })
        # 4 eval-only runs on PR #51752 with per-span review.cost_usd totaling $3.96
        for i in range(4):
            review_rows.append({
                "trace_id": "eval-shared-51752",
                "span_id": f"sp-eval-51752-{i}",
                "original_trace_id": f"orig-eval-51752-{i}",
                "timestamp": f"2026-11-10 05:0{i}:00.000000000",
                "duration_ns": 18_000_000_000,
                "status_code": "STATUS_CODE_ERROR" if i == 0 else "STATUS_CODE_OK",
                "pr_number": "51752",
                "discord_channel_id": "eval-51752",
                "review_cost_usd": 0.99,
                "root_cost_usd": 0.0,
            })

        trace_cost_rows = [
            {"trace_id": "real-trace-54147", "trace_cost_usd": 0.80, "models": ["anthropic/claude-sonnet-4-5"]},
            {"trace_id": "eval-shared-54147", "trace_cost_usd": 6.69, "models": ["anthropic/claude-sonnet-4-5"]},
            {"trace_id": "eval-shared-56530", "trace_cost_usd": 2.40, "models": ["anthropic/claude-sonnet-4-5"]},
            {"trace_id": "eval-shared-51752", "trace_cost_usd": 3.96, "models": ["anthropic/claude-opus-4-5"]},
        ]

        result = lens_client.aggregate_dashboard_data(
            daily_spend_rows=daily_rows,
            review_root_rows=review_rows,
            trace_cost_rows=trace_cost_rows,
            start_date=date(2026, 11, 10),
            end_date=date(2026, 11, 10),
            preset="mtd",
        )

        summary = result["summary"]
        # Headline total spend is completely unchanged ($14.85 = $0.80 real + $13.05 eval + $1.00 other).
        self.assertEqual(summary["total_spend_usd"], 14.85)
        self.assertEqual(summary["attributed_spend_usd"], 0.80)
        self.assertEqual(summary["eval_spend_usd"], 13.05)
        self.assertEqual(summary["unattributed_spend_usd"], 1.00)
        self.assertEqual(summary["review_count"], 1)
        self.assertEqual(summary["unique_prs_reviewed"], 1)
        self.assertEqual(summary["eval_run_count"], 24)
        self.assertEqual(summary["eval_unique_prs"], 3)

        # Real cost_per_pr contains ONLY PR #54147 with real count & cost, plus its eval run count.
        self.assertEqual(len(result["cost_per_pr"]), 1)
        real_row = result["cost_per_pr"][0]
        self.assertEqual(real_row["pr_number"], 54147)
        self.assertEqual(real_row["review_count"], 1)
        self.assertAlmostEqual(real_row["attributed_cost_usd"], 0.80, places=5)
        self.assertEqual(real_row["eval_run_count"], 8)
        self.assertAlmostEqual(real_row["eval_cost_usd"], 6.69, places=5)

        # Eval runs are tracked separately with accurate non-inflated costs.
        eval_by_pr = {row["pr_number"]: row for row in result["eval_cost_per_pr"]}
        self.assertEqual(set(eval_by_pr), {54147, 56530, 51752})
        self.assertEqual(eval_by_pr[54147]["eval_run_count"], 8)
        self.assertAlmostEqual(eval_by_pr[54147]["attributed_cost_usd"], 6.69, places=5)
        self.assertEqual(eval_by_pr[56530]["eval_run_count"], 12)
        self.assertAlmostEqual(eval_by_pr[56530]["attributed_cost_usd"], 2.40, places=5)
        self.assertEqual(eval_by_pr[51752]["eval_run_count"], 4)
        self.assertAlmostEqual(eval_by_pr[51752]["attributed_cost_usd"], 3.96, places=5)
        self.assertEqual(eval_by_pr[51752]["error_count"], 1)

        # Recent reviews only shows real Discord reviews; daily_spend separates counts.
        self.assertEqual(len(result["recent_reviews"]), 1)
        self.assertEqual(result["recent_reviews"][0]["pr_number"], 54147)
        self.assertEqual(result["daily_spend"][0]["review_count"], 1)
        self.assertEqual(result["daily_spend"][0]["eval_run_count"], 24)
        self.assertEqual(result["daily_spend"][0]["spend_usd"], 14.85)

    def test_mixed_review_cost_and_fallback_within_same_trace(self) -> None:
        # 1 span has review.cost_usd = 1.00, 1 span has review.cost_usd = 0.0, shared trace_cost = 1.50.
        review_rows = [
            {
                "trace_id": "tr-mix",
                "span_id": "sp-1",
                "timestamp": "2026-11-10 10:00:00.000000000",
                "duration_ns": 10_000_000_000,
                "status_code": "STATUS_CODE_OK",
                "pr_number": "55000",
                "review_cost_usd": 1.00,
                "root_cost_usd": 0.0,
            },
            {
                "trace_id": "tr-mix",
                "span_id": "sp-2",
                "timestamp": "2026-11-10 10:05:00.000000000",
                "duration_ns": 10_000_000_000,
                "status_code": "STATUS_CODE_ERROR",
                "pr_number": "55000",
                "review_cost_usd": 0.0,
                "root_cost_usd": 0.0,
            },
        ]
        trace_cost_rows = [
            {"trace_id": "tr-mix", "trace_cost_usd": 1.50, "models": ["anthropic/claude-sonnet-4-5"]},
        ]
        result = lens_client.aggregate_dashboard_data(
            daily_spend_rows=[{"day": "2026-11-10", "spend_usd": 1.50, "cost_spans": 4}],
            review_root_rows=review_rows,
            trace_cost_rows=trace_cost_rows,
            start_date=date(2026, 11, 10),
            end_date=date(2026, 11, 10),
            preset="custom",
        )
        self.assertEqual(result["cost_per_pr"][0]["attributed_cost_usd"], 1.50)
        self.assertEqual(result["summary"]["total_spend_usd"], 1.50)
        self.assertEqual(result["summary"]["attributed_spend_usd"], 1.50)

    def test_dataset_summary_computes_feedback_approval_rate(self) -> None:
        payload = {
            "id": "3cf7148e-1b3c-4bb5-8e76-3c1d1addbacc",
            "name": "aria-pr-review-cases",
            "revision": 7,
            "cases": [
                {
                    "id": "seed-1",
                    "input": {"pr_number": 50001, "title": "Seed PR"},
                    "expected": "looks good",
                },
                {
                    "id": "fb-54722-pr_review-abcdef012345",
                    "input": {"pr_number": 54722, "title": "Fix timeout"},
                    "metadata": {"source": "reaction_positive"},
                    "expected": "[source: maintainer-feedback 2026-11-28 maintainer]\n\nlooks good",
                },
                {
                    "id": "fb-54723-recheck-abcdef012346",
                    "input": {"pr_number": 54723, "title": "Add test"},
                    "metadata": {"source": "reaction_positive"},
                    "expected": "[source: maintainer-feedback 2026-11-28 maintainer]\n\nlooks good",
                },
                {
                    "id": "fb-54724-pr_review-abcdef012347",
                    "input": {"pr_number": 54724, "title": "Refactor cache"},
                    "metadata": {"source": "reaction_negative_reply"},
                    "expected": "[source: maintainer-feedback 2026-11-29 maintainer]\n\nneeds work\n- litellm/cache.py:12 - false positive",
                },
            ],
        }
        summary = lens_client.summarize_dataset_payload(payload)
        self.assertTrue(summary["available"])
        self.assertEqual(summary["revision"], 7)
        self.assertEqual(summary["case_count"], 4)
        self.assertEqual(summary["seed_case_count"], 1)
        self.assertEqual(summary["feedback_case_count"], 3)
        self.assertEqual(summary["positive_feedback_count"], 2)
        self.assertEqual(summary["negative_feedback_count"], 1)
        self.assertEqual(summary["approval_rate_pct"], 66.7)
        self.assertEqual(summary["kind_counts"]["pr_review"], 3)
        self.assertEqual(summary["kind_counts"]["recheck"], 1)
        self.assertEqual(summary["recent_cases"][0]["pr_number"], 54724)
        self.assertEqual(summary["recent_cases"][0]["polarity"], "negative")
        self.assertEqual(summary["recent_cases"][0]["short_id"], "fb-54724-abcdef")

    def test_dataset_cases_use_short_id_and_never_duplicate_long_uuid(self) -> None:
        long_uuid_1 = "3cf7148e-1b3c-4bb5-8e76-3c1d1addbacc"
        long_uuid_2 = "9a12b34c-5d6e-4f78-9012-abcdef123456"
        long_uuid_3 = "11223344-5566-4777-8888-999900001111"
        payload = {
            "id": long_uuid_1,
            "name": "aria-pr-review-cases",
            "revision": 2,
            "cases": [
                {
                    "id": long_uuid_1,
                    "messages": [
                        {"role": "system", "content": "Review this PR."},
                        {"role": "user", "content": "PR #55012: Support native Lens callback\nChanged files: litellm/lens.py"},
                    ],
                    "expected": "looks good",
                },
                {
                    "id": long_uuid_2,
                    "input": {},
                    "expected": "needs work\n- litellm/router.py:42 - missing retry guard",
                },
                {
                    "id": long_uuid_3,
                    "input": {
                        "message": "<@123456789> please review https://github.com/BerriAI/litellm/pull/55099 and see https://docs.example.com/spec"
                    },
                    "expected": "looks good <@987654321>",
                },
            ],
        }
        summary = lens_client.summarize_dataset_payload(payload)
        cases = summary["recent_cases"]
        # Reversed order: long_uuid_3, long_uuid_2, long_uuid_1
        self.assertEqual(cases[0]["short_id"], "11223344")
        self.assertEqual(cases[0]["pr_number"], 55099)
        self.assertEqual(cases[0]["pr_url"], "https://github.com/BerriAI/litellm/pull/55099")
        self.assertNotIn("<@123456789>", cases[0]["summary"])
        self.assertNotIn("https://", cases[0]["summary"])
        self.assertIn("PR #55099", cases[0]["summary"])
        self.assertNotIn("<@987654321>", cases[0]["expected_preview"])

        # Empty input gets a concise distinct title, keeping expected_preview separate (not duplicated)
        self.assertEqual(cases[1]["short_id"], "9a12b34c")
        self.assertEqual(cases[1]["summary"], "Review case")
        self.assertNotEqual(cases[1]["summary"], cases[1]["expected_preview"])
        self.assertIn("missing retry guard", cases[1]["expected_preview"])

        # Leading redundant "PR #55012:" stripped from summary since PR link is shown beside it
        self.assertEqual(cases[2]["short_id"], "3cf7148e")
        self.assertEqual(cases[2]["pr_number"], 55012)
        self.assertEqual(cases[2]["summary"], "Support native Lens callback")
        self.assertNotIn(long_uuid_1, cases[2]["summary"])

    def test_dataset_strips_guillemet_and_angle_discord_mentions(self) -> None:
        payload = {
            "id": "dataset-mentions",
            "name": "aria-pr-review-cases",
            "revision": 3,
            "cases": [
                {
                    "id": "fb-55120-followup-a1b2c3d4",
                    "input": {
                        "message": (
                            "\u2039@1406459939375022130\u203a \u2039@!999888777\u203a "
                            "\u2039@&555444333\u203a \u2039#111222333\u203a "
                            "<@444555666> <@&777888999> <#222333444> "
                            "Check timeout handling on \u2039https://github.com/BerriAI/litellm/pull/55120\u203a"
                        )
                    },
                    "expected": (
                        "[source: maintainer-feedback] "
                        "\u2039@1406459939375022130\u203a \u2039@&555444333\u203a \u2039#111222333\u203a "
                        "needs work: verify retry timeout budget"
                    ),
                }
            ],
        }
        summary = lens_client.summarize_dataset_payload(payload)
        case = summary["recent_cases"][0]
        self.assertEqual(case["pr_number"], 55120)
        self.assertEqual(case["summary"], "Check timeout handling on PR #55120")
        self.assertEqual(case["expected_preview"], "needs work: verify retry timeout budget")
        for field in (case["summary"], case["expected_preview"]):
            self.assertNotIn("\u2039", field)
            self.assertNotIn("\u203a", field)
            self.assertNotIn("<@", field)
            self.assertNotIn("<#", field)

    def test_dataset_truncates_on_word_boundary_with_ellipsis(self) -> None:
        long_title = " ".join(["specification"] * 20)
        long_expected = (
            "The provider adapter drops streaming chunks whenever retry backoff expires and "
            "fails to emit remaining usage telemetry across multiple fallback deployments "
            "while handling specific edge cases in router cooldown tracking and remaining "
            "error classification paths under high concurrency load in production"
        )
        self.assertGreater(len(long_expected), 280)
        payload = {
            "id": "dataset-trunc",
            "name": "aria-pr-review-cases",
            "revision": 4,
            "cases": [
                {
                    "id": "case-trunc-1",
                    "input": {"title": long_title},
                    "expected": long_expected,
                }
            ],
        }
        summary = lens_client.summarize_dataset_payload(payload)
        case = summary["recent_cases"][0]

        self.assertLessEqual(len(case["summary"]), 140)
        self.assertTrue(case["summary"].endswith("\u2026"))
        self.assertTrue(case["summary"][:-1].endswith("specification"))

        self.assertLessEqual(len(case["expected_preview"]), 280)
        self.assertTrue(case["expected_preview"].endswith("\u2026"))
        # Every word before the ellipsis must be a complete word from the source text
        last_word = case["expected_preview"][:-1].split()[-1]
        self.assertIn(last_word, long_expected.split())

    def test_dataset_repairs_source_truncated_descriptions(self) -> None:
        base = (
            "The router cooldown calculation updates failure counts across retries and "
            "persists provider health metadata while checking active deployment limits "
            "before dispatching requests to secondary fallback targets. "
        )
        mid_word = base + "Must be inten"
        unbalanced_bracket = base + "List length must be exactly [5"
        unbalanced_paren = base + "Ensure timeout (see config"
        complete_period = base + "Must be intentional."
        complete_code = base + "Return `True`"
        complete_bracket = base + "Allowed values are [1, 2, 3]"

        payload = {
            "id": "dataset-source-cutoff",
            "name": "aria-pr-review-cases",
            "revision": 5,
            "cases": [
                {"id": "c-mid", "input": {"title": "Mid word"}, "expected": mid_word},
                {"id": "c-bracket", "input": {"title": "Unbalanced bracket"}, "expected": unbalanced_bracket},
                {"id": "c-paren", "input": {"title": "Unbalanced paren"}, "expected": unbalanced_paren},
                {"id": "c-period", "input": {"title": "Complete period"}, "expected": complete_period},
                {"id": "c-code", "input": {"title": "Complete code"}, "expected": complete_code},
                {"id": "c-closed", "input": {"title": "Complete bracket"}, "expected": complete_bracket},
            ],
        }
        summary = lens_client.summarize_dataset_payload(payload)
        by_id = {c["case_id"]: c["expected_preview"] for c in summary["recent_cases"]}

        self.assertTrue(by_id["c-mid"].endswith("Must be\u2026"))
        self.assertNotIn("inten", by_id["c-mid"])

        self.assertTrue(by_id["c-bracket"].endswith("exactly\u2026"))
        self.assertNotIn("[5", by_id["c-bracket"])

        self.assertTrue(by_id["c-paren"].endswith("timeout\u2026"))
        self.assertNotIn("(see", by_id["c-paren"])

        self.assertEqual(by_id["c-period"], complete_period)
        self.assertEqual(by_id["c-code"], complete_code)
        self.assertEqual(by_id["c-closed"], complete_bracket)

    def test_lens_client_sends_bearer_token_and_falls_back_on_dataset_404(self) -> None:
        calls: list[tuple[str, str, str | None]] = []

        def fake_opener(req, timeout=15.0):
            calls.append((req.get_method(), req.full_url, req.get_header("Authorization")))
            if req.full_url.endswith("/v1/traces/query"):
                body = json.loads(req.data.decode("utf-8"))
                sql = body["sql"]
                if "GROUP BY day" in sql:
                    return _FakeHTTPResponse({"data": [{"day": "2026-11-29", "spend_usd": 0.42, "cost_spans": 2}]})
                if "GROUP BY TraceId" in sql:
                    return _FakeHTTPResponse({"data": [{"trace_id": "t1", "trace_cost_usd": 0.42, "models": ["anthropic/claude-sonnet-4-5"], "cost_spans": 2}]})
                return _FakeHTTPResponse({
                    "data": [{
                        "trace_id": "t1",
                        "span_id": "s1",
                        "timestamp": "2026-11-29 12:00:00.000000000",
                        "duration_ns": 12_000_000_000,
                        "status_code": "STATUS_CODE_OK",
                        "status_message": "",
                        "model": "",
                        "pr_number": "55100",
                        "session_id": "",
                        "source_title": "",
                        "metadata": "",
                        "review_status": "",
                        "review_verdict": "looks good",
                        "review_exhausted": "",
                        "llm_model_name": "",
                        "root_cost_usd": 0.0,
                    }]
                })
            if req.full_url.endswith("/lens/admin/datasets/missing-id"):
                raise HTTPError(req.full_url, 404, "Not Found", {}, io.BytesIO(b"not found"))
            if req.full_url.endswith("/lens/admin/datasets"):
                return _FakeHTTPResponse([{"id": "resolved-id", "name": "aria-pr-review-cases"}])
            if req.full_url.endswith("/lens/admin/datasets/resolved-id"):
                return _FakeHTTPResponse({"id": "resolved-id", "name": "aria-pr-review-cases", "revision": 3, "cases": []})
            raise AssertionError(f"Unexpected URL: {req.full_url}")

        settings = lens_client.LensSettings(
            lens_url="https://lens-f7cz.onrender.com",
            admin_token="super-secret-lens-token",
            dataset_id="missing-id",
            dataset_name="aria-pr-review-cases",
        )
        client = lens_client.LensClient(settings, opener=fake_opener)
        dashboard = client.fetch_dashboard(date(2026, 11, 29), date(2026, 11, 29), preset="custom")

        self.assertEqual(dashboard["summary"]["total_spend_usd"], 0.42)
        self.assertEqual(dashboard["summary"]["review_count"], 1)
        self.assertEqual(dashboard["dataset"]["dataset_id"], "resolved-id")
        self.assertEqual(dashboard["dataset"]["revision"], 3)
        self.assertTrue(all(auth_hdr == "Bearer super-secret-lens-token" for _, _, auth_hdr in calls))

    def test_lens_client_redacts_token_on_error(self) -> None:
        secret = "lens_admin_secret_987654321"

        def failing_opener(req, timeout=15.0):
            raise HTTPError(
                req.full_url,
                500,
                "Internal Server Error",
                {},
                io.BytesIO(f"bad token Bearer {secret}".encode()),
            )

        settings = lens_client.LensSettings(
            lens_url="https://lens-f7cz.onrender.com",
            admin_token=secret,
        )
        client = lens_client.LensClient(settings, opener=failing_opener)
        with self.assertRaises(lens_client.LensQueryError) as ctx:
            client.query_traces("SELECT 1")
        self.assertNotIn(secret, str(ctx.exception))

    def test_trace_costs_retries_once_on_503_reader_limit_and_caches_60s(self) -> None:
        now = [1000.0]
        sleeps: list[float] = []
        trace_cost_calls = [0]

        def fake_opener(req, timeout=15.0):
            body = json.loads(req.data.decode("utf-8"))
            sql = body["sql"]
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
                return _FakeHTTPResponse({
                    "data": [
                        {
                            "trace_id": "t1",
                            "trace_cost_usd": 1.25,
                            "models": ["anthropic/claude-sonnet-4-5"],
                            "cost_spans": 3,
                        }
                    ]
                })
            raise AssertionError(f"Unexpected SQL: {sql}")

        settings = lens_client.LensSettings(
            lens_url="https://lens-f7cz.onrender.com",
            admin_token="tok-retry-cache",
        )
        client = lens_client.LensClient(
            settings,
            opener=fake_opener,
            clock=lambda: now[0],
            sleep=sleeps.append,
        )

        # First call hits 503 reader limits once, sleeps briefly, retries, and succeeds.
        rows1 = client.query_trace_costs(date(2026, 11, 1), date(2026, 11, 30))
        self.assertEqual(len(rows1), 1)
        self.assertEqual(rows1[0]["trace_cost_usd"], 1.25)
        self.assertEqual(trace_cost_calls[0], 2)
        self.assertEqual(len(sleeps), 1)
        self.assertGreater(sleeps[0], 0.0)

        # Mutating caller's result must not corrupt the cached entry.
        rows1[0]["trace_cost_usd"] = 999.0

        # Refresh within 60s hits cache without calling Lens again.
        now[0] += 30.0
        rows2 = client.query_trace_costs(date(2026, 11, 1), date(2026, 11, 30))
        self.assertEqual(trace_cost_calls[0], 2)
        self.assertEqual(rows2[0]["trace_cost_usd"], 1.25)

        # After 60s TTL expires, re-queries Lens.
        now[0] += 31.0
        rows3 = client.query_trace_costs(date(2026, 11, 1), date(2026, 11, 30))
        self.assertEqual(trace_cost_calls[0], 3)
        self.assertEqual(rows3[0]["trace_cost_usd"], 1.25)

    def test_trace_costs_only_retries_once_and_does_not_retry_other_errors(self) -> None:
        sleeps: list[float] = []
        calls = [0]

        def always_503_limit(req, timeout=15.0):
            calls[0] += 1
            raise HTTPError(
                req.full_url,
                503,
                "Service Unavailable",
                {},
                io.BytesIO(b'{"detail":"Trace SQL query failed or exceeded reader limits"}'),
            )

        settings = lens_client.LensSettings(
            lens_url="https://lens-f7cz.onrender.com",
            admin_token="tok-limit-fail",
        )
        client = lens_client.LensClient(settings, opener=always_503_limit, sleep=sleeps.append)
        with self.assertRaises(lens_client.LensQueryError):
            client.query_trace_costs(date(2026, 11, 1), date(2026, 11, 30))
        # Exactly 1 initial attempt + 1 retry.
        self.assertEqual(calls[0], 2)
        self.assertEqual(len(sleeps), 1)

        # A 503 with a different detail must not retry.
        other_calls = [0]
        other_sleeps: list[float] = []

        def other_503(req, timeout=15.0):
            other_calls[0] += 1
            raise HTTPError(
                req.full_url,
                503,
                "Service Unavailable",
                {},
                io.BytesIO(b'{"detail":"upstream maintenance"}'),
            )

        other_client = lens_client.LensClient(settings, opener=other_503, sleep=other_sleeps.append)
        with self.assertRaises(lens_client.LensQueryError):
            other_client.query_trace_costs(date(2026, 11, 1), date(2026, 11, 30))
        self.assertEqual(other_calls[0], 1)
        self.assertEqual(other_sleeps, [])


class DashboardTodoTests(unittest.TestCase):
    def test_claim_name_rejects_pings_and_blank(self) -> None:
        self.assertEqual(normalize_claim_name("  Ishaan   J. "), "Ishaan J.")
        self.assertEqual(normalize_claim_name("name\nwith  break"), "name with break")
        for bad in ("", "   ", "unclaimed", "@everyone", "hey @here", "<@&123>", "a" * 41, "bad/name"):
            with self.assertRaises(ValueError):
                normalize_claim_name(bad)

    def test_public_text_strips_pings_and_secrets(self) -> None:
        cleaned = public_text("look @everyone sk-abcdefghijklmnopqrstuvwxyz")
        self.assertNotIn("@everyone", cleaned)
        self.assertIn("@\u200beveryone", cleaned)
        self.assertNotIn("sk-abcdefghijklmnopqrstuvwxyz", cleaned)
        self.assertIn("[redacted]", cleaned)

    def test_format_age_buckets(self) -> None:
        now = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)
        self.assertEqual(format_age(datetime(2026, 11, 30, 11, 0, tzinfo=timezone.utc), now), "1h")
        self.assertEqual(format_age(datetime(2026, 11, 28, 12, 0, tzinfo=timezone.utc), now), "2d")

    def test_resolve_db_path_does_not_invent_a_database(self) -> None:
        self.assertIsNone(resolve_db_path({}))
        self.assertEqual(resolve_db_path({"DASHBOARD_DB_PATH": "/tmp/aria.db"}), "/tmp/aria.db")
        self.assertEqual(resolve_db_path({"ROLES_DB_PATH": "/tmp/roles.db"}), "/tmp/roles.db")

    def test_todo_uses_pr_link_posters_and_claims(self) -> None:
        store = Store(":memory:")
        repo = "BerriAI/litellm"
        poster = "345678901234567890"
        message = "234567890123456789"
        store.record_pr_link_poster(
            repo,
            54722,
            poster,
            message,
            "2026-11-28T12:00:00Z",
            message_text="please look https://github.com/BerriAI/litellm/pull/54722",
        )
        store.record_pr_link_poster(
            repo,
            54722,
            "456789012345678901",
            "234567890123456790",
            "2026-11-29T12:00:00Z",
        )
        store.link_account(poster, "octocat", 1001, "2026-11-01T00:00:00Z")
        store.upsert_pull(
            repository=repo,
            number=54800,
            github_user_id=1002,
            github_login="hubber",
            merged_at="2026-11-20T00:00:00Z",
            title="Merged already @everyone",
            labels=[],
            files=[],
        )
        store.record_pr_link_poster(
            repo,
            54800,
            "567890123456789012",
            "234567890123456791",
            "2026-11-20T00:00:00Z",
        )
        store.claim_pr(repo, 54800, "Krrish", "2026-11-21T00:00:00Z")

        def lookup(_repository: str, number: int) -> dict | None:
            if number == 54722:
                return {
                    "title": "Fix streaming @here",
                    "state": "open",
                    "merged": False,
                    "draft": False,
                    "created_at": "2026-11-25T12:00:00Z",
                    "login": "octocat",
                    "avatar_url": "https://avatars.githubusercontent.com/u/1001?v=4",
                }
            return None

        payload = load_discord_todo(
            store,
            repo,
            now=datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc),
            github_lookup=lookup,
        )
        self.assertTrue(payload["available"])
        self.assertEqual(payload["source"], "pr_link_posters")
        self.assertEqual(payload["total"], 2)
        self.assertEqual(payload["unclaimed"], 1)
        self.assertEqual(payload["open_count"], 1)
        by_number = {item["pr_number"]: item for item in payload["items"]}
        open_pr = by_number[54722]
        self.assertEqual(open_pr["title"], "Fix streaming @\u200bhere")
        self.assertEqual(open_pr["status"], "open")
        self.assertEqual(open_pr["age"], "5d")
        self.assertEqual(open_pr["github_login"], "octocat")
        self.assertEqual(open_pr["github_url"], "https://github.com/octocat")
        self.assertTrue(open_pr["avatar_url"].startswith("https://avatars.githubusercontent.com/"))
        self.assertEqual(open_pr["discord_id"], poster)
        self.assertEqual(open_pr["shared_at"], "2026-11-28T12:00:00Z")
        self.assertEqual(open_pr["claimed_by"], "")
        self.assertEqual(open_pr["pr_url"], "https://github.com/BerriAI/litellm/pull/54722")

        merged = by_number[54800]
        self.assertEqual(merged["status"], "merged")
        self.assertNotIn("@everyone", merged["title"])
        self.assertIn("Merged already", merged["title"])
        self.assertEqual(merged["github_login"], "hubber")
        self.assertEqual(merged["claimed_by"], "Krrish")
        self.assertEqual(merged["discord_id"], "567890123456789012")

        store.release_pr_claim(repo, 54800)
        self.assertEqual(store.pr_claims(repo), [])
        self.assertFalse(store.release_pr_claim(repo, 54800))


class WorkerRestartingClassificationTests(unittest.TestCase):
    def test_classifies_dns_refused_and_connect_timeout_as_worker_restarting(self) -> None:
        token = "worker-secret-token-classify-123"
        cases = [
            (URLError(socket.gaierror(-2, f"Name or service not known {token}")), "dns_error"),
            (socket.gaierror(-2, "Name or service not known"), "dns_error"),
            (URLError(f"[Errno -2] Name or service not known ({token})"), "dns_error"),
            (URLError(ConnectionRefusedError(111, f"Connection refused {token}")), "connection_refused"),
            (ConnectionRefusedError(111, "Connection refused"), "connection_refused"),
            (URLError(OSError(errno.ECONNREFUSED, "Connection refused")), "connection_refused"),
            (URLError(f"connection refused with {token}"), "connection_refused"),
            (URLError(TimeoutError(f"timed out {token}")), "connect_timeout"),
            (TimeoutError("timed out"), "connect_timeout"),
            (URLError(OSError(errno.ETIMEDOUT, "Connection timed out")), "connect_timeout"),
            (URLError("connect timed out"), "connect_timeout"),
        ]
        for err, expected_reason in cases:
            with self.subTest(err=repr(err)):
                self.assertEqual(classify_worker_restarting_error(err), expected_reason)

                def _opener(_req, timeout=8.0, exc=err):
                    raise exc

                client = WorkerApiClient(
                    WorkerApiSettings("http://lol-worker:10000", token),
                    opener=_opener,
                )
                with self.assertRaises(WorkerRestartingError) as todo_ctx:
                    client.fetch_pr_queue("BerriAI/litellm")
                self.assertEqual(todo_ctx.exception.status, "worker_restarting")
                self.assertEqual(todo_ctx.exception.retry_after, DEFAULT_WORKER_RESTARTING_RETRY_AFTER)
                self.assertEqual(todo_ctx.exception.reason_code, expected_reason)
                self.assertEqual(
                    todo_ctx.exception.to_payload(),
                    {"status": "worker_restarting", "retry_after": DEFAULT_WORKER_RESTARTING_RETRY_AFTER},
                )
                self.assertNotIn(token, str(todo_ctx.exception))
                self.assertNotIn("Errno -2", str(todo_ctx.exception))

                with self.assertRaises(WorkerRestartingError) as insights_ctx:
                    client.fetch_insights(days=30)
                self.assertEqual(insights_ctx.exception.reason_code, expected_reason)
                self.assertNotIn(token, str(insights_ctx.exception))

    def test_auth_5xx_and_non_connect_errors_are_not_worker_restarting(self) -> None:
        token = "worker-secret-token-nonrestart-456"
        http_errors = [
            HTTPError("http://lol-worker:10000/internal/pr-queue", 401, "Unauthorized", {}, io.BytesIO(f"bad {token}".encode())),
            HTTPError("http://lol-worker:10000/internal/pr-queue", 403, "Forbidden", {}, io.BytesIO(b"forbidden")),
            HTTPError("http://lol-worker:10000/internal/pr-queue", 500, "Internal Server Error", {}, io.BytesIO(f"err {token}".encode())),
            HTTPError("http://lol-worker:10000/internal/pr-queue", 502, "Bad Gateway", {}, io.BytesIO(b"bad gateway")),
            HTTPError("http://lol-worker:10000/internal/pr-queue", 503, "Service Unavailable", {}, io.BytesIO(b"overloaded")),
            HTTPError("http://lol-worker:10000/internal/pr-queue", 504, "Gateway Timeout", {}, io.BytesIO(b"gateway timeout")),
        ]
        other_errors = [
            RuntimeError("Worker API redirects are disabled"),
            URLError(f"unexpected TLS certificate failure {token}"),
            URLError(f"boom {token}"),
        ]
        for err in [*http_errors, *other_errors]:
            with self.subTest(err=repr(err)):
                self.assertIsNone(classify_worker_restarting_error(err))

                def _opener(_req, timeout=8.0, exc=err):
                    raise exc

                client = WorkerApiClient(
                    WorkerApiSettings("http://lol-worker:10000", token),
                    opener=_opener,
                )
                with self.assertRaises(WorkerApiError) as ctx:
                    client.fetch_pr_queue("BerriAI/litellm")
                self.assertNotIsInstance(ctx.exception, WorkerRestartingError)
                self.assertNotIn(token, str(ctx.exception))

    def test_mid_body_read_timeout_is_not_classified_as_worker_restarting(self) -> None:
        token = "worker-secret-token-read-789"

        class _SlowReadResponse:
            status = 200

            def read(self, _limit: int = -1) -> bytes:
                raise TimeoutError(f"read timed out {token}")

            def __enter__(self) -> _SlowReadResponse:
                return self

            def __exit__(self, *_args: object) -> None:
                return None

        client = WorkerApiClient(
            WorkerApiSettings("http://lol-worker:10000", token),
            opener=lambda _req, timeout=8.0: _SlowReadResponse(),
        )
        with self.assertRaises(WorkerApiError) as ctx:
            client.fetch_insights(days=7)
        self.assertNotIsInstance(ctx.exception, WorkerRestartingError)
        self.assertNotIn(token, str(ctx.exception))


class DashboardContributorsModuleTests(unittest.TestCase):
    def test_parse_query_and_load_contributors_from_store_and_worker(self) -> None:
        from dashboard.server.contributors import (
            load_contributors_from_store,
            load_contributors_from_worker,
            parse_contributors_query,
        )

        params = parse_contributors_query(
            view="all",
            q="alice",
            tier="core",
            source="verified_oauth",
            sort="merged_prs",
            order="desc",
            limit="50",
        )
        self.assertEqual(params["view"], "all")
        self.assertEqual(params["q"], "alice")
        self.assertEqual(params["tier"], "core")
        self.assertEqual(params["source"], "verified_oauth")
        self.assertEqual(params["sort"], "merged_prs")
        self.assertEqual(params["order"], "desc")
        self.assertEqual(params["limit"], 50)

        with self.assertRaises(ValueError):
            parse_contributors_query(tier="invalid_tier")
        with self.assertRaises(ValueError):
            parse_contributors_query(sort="unknown_col")
        with self.assertRaises(ValueError):
            parse_contributors_query(view="bogus")

        store = Store(":memory:")
        self.addCleanup(store.close)
        store.upsert_contributor_identity(
            discord_user_id="9001",
            discord_username="alice",
            discord_display_name="Alice @everyone",
            github_login="alice-gh",
            github_id=90010,
            mapping_source="verified_oauth",
            confidence=1.0,
        )
        store.upsert_contributor_metrics(
            "gh:90010",
            "BerriAI/litellm",
            {"merged_prs": 5, "contributions_30d": 2, "activity_tier": "core"},
        )
        store.upsert_contributor_candidate(
            discord_user_id="9002",
            github_login="low-conf",
            score=0.45,
            discord_username="bob",
            evidence=[{
                "signal": "pr_url_author",
                "score": 0.45,
                "depth": 2,
                "url": "https://github.com/BerriAI/litellm/pull/45",
                "message_url": "https://discord.com/channels/111/222/333",
            }],
        )

        payload = load_contributors_from_store(store, "BerriAI/litellm")
        self.assertTrue(payload["available"])
        self.assertEqual(payload["summary"]["total"], 1)
        self.assertEqual(payload["summary"]["low_confidence_candidates"], 1)
        self.assertNotIn("@everyone", payload["contributors"][0]["discord_display_name"])

        class _FakeWorkerClient:
            def fetch_contributors(self, _repository, **_kwargs):
                return payload

        worker_payload = load_contributors_from_worker(_FakeWorkerClient(), "BerriAI/litellm")
        self.assertTrue(worker_payload["available"])
        self.assertEqual(worker_payload["contributors"][0]["github_login"], "alice-gh")

    def test_normalize_contributors_drops_zero_weight_evidence_and_candidates_and_formats_drawer(self) -> None:
        from dashboard.server.contributors import normalize_contributors_payload

        raw = {
            "available": True,
            "repository": "BerriAI/litellm",
            "summary": {
                "total": 1,
                "mapped": 1,
                "active_30d": 1,
                "low_confidence_candidates": 2,
                "by_tier": {"core": 1, "active": 0, "new": 0, "dormant": 0},
                "by_source": {"verified_oauth": 1, "manual": 0, "inferred": 0, "github_only": 0, "unmapped": 0},
            },
            "contributors": [
                {
                    "contributor_key": "gh:1001",
                    "discord_user_id": "557567844511121410",
                    "discord_username": "mubashir",
                    "discord_display_name": "Mubashir",
                    "github_login": "mubashir1osmani",
                    "github_id": 1001,
                    "mapping_source": "verified_oauth",
                    "confidence": 1.0,
                    "evidence": [
                        {"signal": "verified_oauth"},
                        {
                            "signal": "member_identity_note",
                            "score": 0.0,
                            "detail": "code_topic:proxy,server: <@557567844511121410> We are using a proxy server",
                        },
                    ],
                    "metrics": {"activity_tier": "core"},
                }
            ],
            "candidates": [
                {
                    "discord_user_id": "1516152630953639936",
                    "discord_username": "",
                    "discord_display_name": "",
                    "github_login": "mubashir1osmani",
                    "score": 0.55,
                    "status": "pending",
                    "evidence": [
                        {
                            "signal": "member_identity_note",
                            "score": 0.0,
                            "depth": 0,
                            "detail": "code_topic:proxy,server: <@557567844511121410> We are using a proxy server",
                        }
                    ],
                },
                {
                    "discord_user_id": "557567844511121412",
                    "discord_username": "realuser",
                    "discord_display_name": "Real User",
                    "github_login": "real-cand",
                    "score": 0.52,
                    "status": "pending",
                    "evidence": [
                        {"signal": "member_identity_note", "score": 0.0, "detail": "code_topic:proxy,server: hi"},
                        {
                            "signal": "self_claim_profile_url",
                            "score": 0.52,
                            "depth": 1,
                            "url": "https://github.com/real-cand",
                            "message_url": "https://discord.com/channels/111/222/333",
                        },
                    ],
                },
            ],
        }

        norm = normalize_contributors_payload(raw)
        # Zero-weight / code_topic candidate dropped and summary decremented.
        self.assertEqual(norm["summary"]["low_confidence_candidates"], 1)
        self.assertEqual(len(norm["candidates"]), 1)
        cand = norm["candidates"][0]
        self.assertEqual(cand["github_login"], "real-cand")
        self.assertEqual(len(cand["evidence"]), 1)
        self.assertEqual(cand["evidence"][0]["description"], "Pasted their own GitHub profile URL")
        self.assertEqual(cand["evidence"][0]["message_url"], "https://discord.com/channels/111/222/333")
        # Verified OAuth evidence retained with readable description; zero-weight note stripped.
        contrib_ev = norm["contributors"][0]["evidence"]
        self.assertEqual(len(contrib_ev), 1)
        self.assertEqual(contrib_ev[0]["signal"], "verified_oauth")
        self.assertEqual(contrib_ev[0]["score"], 1.0)
        self.assertIn("OAuth", contrib_ev[0]["description"])

    def test_normalize_contributors_exposes_left_server_and_blocks_zero_evidence_inferred(self) -> None:
        from dashboard.server.contributors import normalize_contributors_payload

        raw = {
            "available": True,
            "repository": "BerriAI/litellm",
            "summary": {
                "total": 2,
                "mapped": 2,
                "active_30d": 1,
                "low_confidence_candidates": 0,
            },
            "contributors": [
                {
                    "contributor_key": "gh:91003",
                    "discord_user_id": "1038142549266808884",
                    "discord_username": "left_dev",
                    "discord_display_name": "Left Dev",
                    "discord_left_server": True,
                    "github_login": "former-member",
                    "github_id": 91003,
                    "mapping_source": "verified_oauth",
                    "confidence": 1.0,
                    "evidence": [{"signal": "verified_oauth", "score": 1.0}],
                    "metrics": {"merged_prs": 2, "contributions_30d": 0, "activity_tier": "dormant"},
                },
                {
                    "contributor_key": "gh:55001",
                    "discord_user_id": "1038142549266808890",
                    "discord_username": "",
                    "discord_display_name": "",
                    "github_login": "andresrguzman",
                    "github_id": 55001,
                    "mapping_source": "inferred",
                    "confidence": 0.96,
                    "evidence": [],
                    "metrics": {"merged_prs": 1, "contributions_30d": 0, "activity_tier": "dormant"},
                },
            ],
            "candidates": [],
        }

        norm = normalize_contributors_payload(raw)
        by_login = {c["github_login"]: c for c in norm["contributors"]}
        self.assertTrue(by_login["former-member"]["discord_left_server"])
        # Unexplained 'inferred 96%' with 0 evidence is never surfaced as 'inferred'.
        self.assertEqual(by_login["andresrguzman"]["mapping_source"], "github_only")
        self.assertIsNone(by_login["andresrguzman"]["discord_user_id"])

    def test_parse_query_role_and_pagination_and_normalize_fallbacks(self) -> None:
        from dashboard.server.contributors import (
            normalize_contributors_payload,
            parse_contributors_query,
        )

        p_role = parse_contributors_query(role="OSS_CHAMPION", page="2", page_size="25")
        self.assertEqual(p_role["role"], "oss_champion")
        self.assertEqual(p_role["page"], 2)
        self.assertEqual(p_role["page_size"], 25)
        self.assertEqual(p_role["offset"], 25)
        self.assertFalse(p_role["use_offset"])

        p_all = parse_contributors_query(role="all", page="3")
        self.assertEqual(p_all["role"], "")
        self.assertEqual(p_all["page"], 3)
        self.assertEqual(p_all["page_size"], 50)
        self.assertEqual(p_all["offset"], 100)

        p_multi = parse_contributors_query(role="oss_champion, agent_builder, oss_champion")
        self.assertEqual(p_multi["role"], "oss_champion,agent_builder")

        p_off = parse_contributors_query(limit="20", offset="10")
        self.assertEqual(p_off["limit"], 20)
        self.assertEqual(p_off["offset"], 10)
        self.assertTrue(p_off["use_offset"])

        for bad_kwargs in (
            {"role": "unknown_role"},
            {"role": "oss_champion,"},
            {"page": "0"},
            {"page": "-1"},
            {"page": "abc"},
            {"page_size": "0"},
            {"page_size": "1001"},
            {"offset": "-5"},
        ):
            with self.assertRaises(ValueError):
                parse_contributors_query(**bad_kwargs)

        # Legacy payload without by_role or pagination keys gets safe fallback values.
        legacy_norm = normalize_contributors_payload({
            "available": True,
            "repository": "BerriAI/litellm",
            "summary": {"total": 2, "mapped": 2, "active_30d": 1, "low_confidence_candidates": 0},
            "contributors": [
                {
                    "contributor_key": "gh:1",
                    "github_login": "dev-one",
                    "mapping_source": "github_only",
                    "confidence": 1.0,
                    "metrics": {"merged_prs": 12, "earned_roles": ["contributor", "oss_champion"], "activity_tier": "core"},
                },
                {
                    "contributor_key": "gh:2",
                    "github_login": "dev-two",
                    "mapping_source": "github_only",
                    "confidence": 1.0,
                    "metrics": {"merged_prs": 2, "earned_roles": ["contributor", "agent_builder"], "activity_tier": "active"},
                },
            ],
            "candidates": [],
        })
        self.assertEqual(
            legacy_norm["summary"]["by_role"],
            {"contributor": 2, "oss_champion": 1, "agent_builder": 1, "provider_wizard": 0},
        )
        self.assertEqual(legacy_norm["total"], 2)
        self.assertEqual(legacy_norm["page"], 1)
        self.assertEqual(legacy_norm["total_pages"], 1)
        self.assertFalse(legacy_norm["has_more"])


class TodoKanbanBoardTests(unittest.TestCase):
    def test_parse_pr_input_supports_numbers_urls_and_rejects_wrong_repo(self) -> None:
        from dashboard.server.todo import parse_pr_input

        repo = "BerriAI/litellm"
        for raw, expected in (
            ("59495", 59495),
            ("#59495", 59495),
            ("PR 59495", 59495),
            ("pr #59495", 59495),
            ("pull/59495", 59495),
            ("BerriAI/litellm#59495", 59495),
            ("https://github.com/BerriAI/litellm/pull/59495", 59495),
            ("https://github.com/berriai/litellm/pull/59495/files?diff=unified", 59495),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(parse_pr_input(raw, repo), expected)

        for bad in (
            "",
            "   ",
            "0",
            "-5",
            "not a pr",
            "https://github.com/other/repo/pull/59495",
            "other/repo#59495",
            "https://example.com/pull/59495",
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_pr_input(bad, repo)

    def test_kanban_migration_defaults_auto_done_manual_cards_and_discord_links(self) -> None:
        import tempfile
        from pathlib import Path

        from aria.core.store import Store
        from dashboard.server.todo import load_discord_todo

        repo = "BerriAI/litellm"
        guild_id = "111222333444555666"
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "aria.sqlite3")
            # 1. Existing open unclaimed PR posted in Discord -> defaults to "to_test"
            store.record_pr_link_poster(
                repo,
                59401,
                "200000000000000001",
                "900000000000000001",
                "2026-12-10T10:00:00Z",
                channel_id="800000000000000001",
            )
            # 2. Existing open PR with legacy pr_claims row only -> defaults to "testing"
            store.record_pr_link_poster(
                repo,
                59402,
                "200000000000000002",
                "900000000000000002",
                "2026-12-11T10:00:00Z",
            )
            store.claim_pr(repo, 59402, "Mubashir", claimed_at="2026-12-11T11:00:00Z")
            # Also give 59402 a review thread -> discord_url should prefer the thread
            store.save_review_thread(
                repository=repo,
                number=59402,
                channel_id="800000000000000001",
                message_id="900000000000000002",
                thread_id="777777777777777777",
                created_at="2026-12-11T10:05:00Z",
            )

            # 3. PR moved to ready_for_maintainer with handoff maintainer & notes
            store.record_pr_link_poster(
                repo,
                59403,
                "200000000000000003",
                "900000000000000003",
                "2026-12-12T10:00:00Z",
                channel_id="800000000000000001",
            )
            store.upsert_pr_todo_card(
                repo,
                59403,
                stage="ready_for_maintainer",
                claimed_by="Mubashir",
                maintainer="Ishaan",
                notes="Tested locally with pytest.\nWatch out for @everyone and sk-ant-secret1234567890",
                updated_at="2026-12-12T12:00:00Z",
            )

            # 4. PR stored in "ready_for_maintainer" that is now merged on GitHub -> auto "done"
            store.record_pr_link_poster(
                repo,
                59404,
                "200000000000000004",
                "900000000000000004",
                "2026-12-09T10:00:00Z",
            )
            store.upsert_pr_todo_card(
                repo,
                59404,
                stage="ready_for_maintainer",
                maintainer="Krrish",
                updated_at="2026-12-09T12:00:00Z",
            )

            # 5. Manually added PR (no pr_link_posters row at all)
            store.upsert_pr_todo_card(
                repo,
                59495,
                stage="to_test",
                maintainer="Ishaan",
                notes="Community fix for Bedrock",
                source="manual",
                updated_at="2026-12-13T09:00:00Z",
            )

            # 6. Open PR manually moved to "done" -> stays "done"
            store.upsert_pr_todo_card(
                repo,
                59496,
                stage="done",
                source="manual",
                updated_at="2026-12-13T10:00:00Z",
            )

            def lookup(_repo: str, number: int):
                if number == 59404:
                    return {
                        "number": 59404,
                        "title": "Already merged PR",
                        "state": "closed",
                        "merged": True,
                        "draft": False,
                        "created_at": "2026-12-08T10:00:00Z",
                        "login": "contrib4",
                        "avatar_url": "",
                    }
                return {
                    "number": number,
                    "title": f"PR {number} title",
                    "state": "open",
                    "merged": False,
                    "draft": False,
                    "created_at": "2026-12-10T00:00:00Z",
                    "login": f"contrib{number}",
                    "avatar_url": "",
                }

            payload = load_discord_todo(
                store,
                repo,
                now=datetime(2026, 12, 14, 12, 0, tzinfo=timezone.utc),
                github_lookup=lookup,
                guild_id=guild_id,
            )
            by_num = {item["pr_number"]: item for item in payload["items"]}
            self.assertEqual(set(by_num), {59401, 59402, 59403, 59404, 59495, 59496})

            self.assertEqual(by_num[59401]["stage"], "to_test")
            self.assertEqual(
                by_num[59401]["discord_url"],
                f"https://discord.com/channels/{guild_id}/800000000000000001/900000000000000001",
            )
            self.assertEqual(by_num[59402]["stage"], "testing")
            self.assertEqual(by_num[59402]["claimed_by"], "Mubashir")
            self.assertEqual(
                by_num[59402]["discord_url"],
                f"https://discord.com/channels/{guild_id}/777777777777777777",
            )
            self.assertEqual(by_num[59403]["stage"], "ready_for_maintainer")
            self.assertEqual(by_num[59403]["claimed_by"], "Mubashir")
            self.assertEqual(by_num[59403]["maintainer"], "Ishaan")
            self.assertNotIn("@everyone", by_num[59403]["notes"])
            self.assertNotIn("sk-ant-secret1234567890", by_num[59403]["notes"])
            self.assertIn("\n", by_num[59403]["notes"])

            # Merged PR auto-placed into done
            self.assertEqual(by_num[59404]["status"], "merged")
            self.assertEqual(by_num[59404]["stage"], "done")

            # Manual PR has source="manual" and no discord_url
            self.assertEqual(by_num[59495]["stage"], "to_test")
            self.assertEqual(by_num[59495]["card_source"], "manual")
            self.assertEqual(by_num[59495]["discord_url"], "")

            # Open PR manually moved to done stays done
            self.assertEqual(by_num[59496]["status"], "open")
            self.assertEqual(by_num[59496]["stage"], "done")

            self.assertEqual(
                payload["stage_counts"],
                {"to_test": 2, "testing": 1, "ready_for_maintainer": 1, "done": 2},
            )
            self.assertEqual(payload["known_people"], ["Ishaan", "Krrish", "Mubashir"])

            # Partial update preserves untouched fields & clearing claimed_by removes pr_claims row
            store.upsert_pr_todo_card(repo, 59403, stage="done")
            card = store.get_pr_todo_card(repo, 59403)
            assert card is not None
            self.assertEqual(card["stage"], "done")
            self.assertEqual(card["maintainer"], "Ishaan")
            self.assertIn("Tested locally", card["notes"])

            store.upsert_pr_todo_card(repo, 59403, claimed_by="")
            claims_by_num = {row["number"]: row["claimed_by"] for row in store.pr_claims(repo)}
            self.assertNotIn(59403, claims_by_num)

            # Validation rejects invalid stage and ping in maintainer
            with self.assertRaises(ValueError):
                store.upsert_pr_todo_card(repo, 59403, stage="invalid_stage")
            with self.assertRaises(ValueError):
                store.upsert_pr_todo_card(repo, 59403, maintainer="@everyone")

    def test_build_discord_todo_parallelizes_github_lookups_and_matches_serial_output(self) -> None:
        import threading
        import time

        from dashboard.server.todo import build_discord_todo

        repo = "BerriAI/litellm"
        snapshot = {
            "repository": repo,
            "items": [
                {
                    "pr_number": 60000 + i,
                    "poster_discord_id": f"2000000000000000{i:02d}",
                    "shared_at": f"2026-12-{(i % 20) + 1:02d}T10:00:00Z",
                    "latest_shared_at": f"2026-12-{(i % 20) + 1:02d}T10:00:00Z",
                    "claimed_by": "Mubashir" if i % 3 == 0 else "",
                    "maintainer": "Ishaan" if i % 4 == 0 else "",
                    "stage": "testing" if i % 3 == 0 else "to_test",
                }
                for i in range(12)
            ],
            "login_discord_map": {},
        }
        now = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)

        lock = threading.Lock()
        active = 0
        peak_concurrency = 0
        barrier = threading.Barrier(4, timeout=2.0)

        def concurrent_lookup(_repo: str, number: int) -> dict[str, object] | None:
            nonlocal active, peak_concurrency
            with lock:
                active += 1
                peak_concurrency = max(peak_concurrency, active)
            try:
                try:
                    barrier.wait()
                except threading.BrokenBarrierError:
                    time.sleep(0.01)
                if number == 60005:
                    raise RuntimeError("transient github failure")
                return {
                    "title": f"PR #{number} title",
                    "state": "open",
                    "merged": False,
                    "draft": False,
                    "created_at": "2026-12-01T00:00:00Z",
                    "login": f"dev{number}",
                    "avatar_url": "",
                }
            finally:
                with lock:
                    active -= 1

        def serial_lookup(_repo: str, number: int) -> dict[str, object] | None:
            if number == 60005:
                raise RuntimeError("transient github failure")
            return {
                "title": f"PR #{number} title",
                "state": "open",
                "merged": False,
                "draft": False,
                "created_at": "2026-12-01T00:00:00Z",
                "login": f"dev{number}",
                "avatar_url": "",
            }

        parallel_payload = build_discord_todo(
            snapshot,
            now=now,
            github_lookup=concurrent_lookup,
            max_workers=8,
        )
        serial_payload = build_discord_todo(
            snapshot,
            now=now,
            github_lookup=serial_lookup,
            max_workers=1,
        )

        self.assertGreaterEqual(peak_concurrency, 4)
        self.assertEqual(parallel_payload, serial_payload)

    def test_caching_github_lookup_cache_only_never_fetches_and_uses_tight_timeout(self) -> None:
        from dashboard.server.todo import (
            GITHUB_FETCH_TIMEOUT_SECONDS,
            build_discord_todo,
            caching_github_lookup,
        )

        now = [100.0]
        calls: list[tuple[str, float]] = []

        class _GHResponse:
            status = 200

            def __init__(self, payload: object) -> None:
                self._raw = json.dumps(payload).encode("utf-8")

            def read(self) -> bytes:
                return self._raw

            def __enter__(self) -> _GHResponse:
                return self

            def __exit__(self, *_args: object) -> None:
                return None

        def fake_opener(req, timeout=8.0):
            calls.append((req.full_url, timeout))
            pr_num = int(req.full_url.rsplit("/", 1)[-1])
            return _GHResponse({
                "title": f"Cached PR #{pr_num}",
                "state": "open",
                "merged": False,
                "draft": False,
                "created_at": "2026-12-10T00:00:00Z",
                "user": {"login": f"author{pr_num}", "avatar_url": ""},
            })

        lookup = caching_github_lookup(
            "gh-token",
            opener=fake_opener,
            ttl_seconds=60.0,
            clock=lambda: now[0],
        )

        # Cache-only miss must NOT make any HTTP call or poison the miss cache.
        self.assertIsNone(lookup("BerriAI/litellm", 61001, cache_only=True))
        self.assertEqual(calls, [])

        # Live lookup fetches once with the tighter 4s timeout.
        fetched = lookup("BerriAI/litellm", 61001)
        assert fetched is not None
        self.assertEqual(fetched["title"], "Cached PR #61001")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1], GITHUB_FETCH_TIMEOUT_SECONDS)
        self.assertEqual(GITHUB_FETCH_TIMEOUT_SECONDS, 4.0)

        # Even after TTL expiry, cache_only=True returns stale cached metadata without network calls.
        now[0] += 120.0
        stale = lookup("BerriAI/litellm", 61001, cache_only=True)
        assert stale is not None
        self.assertEqual(stale["title"], "Cached PR #61001")
        self.assertEqual(len(calls), 1)

        # build_discord_todo with cache_only=True reads cached #61001 and skips uncached #61002.
        snapshot = {
            "repository": "BerriAI/litellm",
            "items": [
                {"pr_number": 61001, "shared_at": "2026-12-11T00:00:00Z"},
                {"pr_number": 61002, "shared_at": "2026-12-12T00:00:00Z"},
            ],
            "login_discord_map": {},
        }
        payload = build_discord_todo(
            snapshot,
            now=datetime(2026, 12, 14, 12, 0, tzinfo=timezone.utc),
            github_lookup=lookup.cache_only_view(),
            cache_only=True,
        )
        self.assertEqual(len(calls), 1)
        by_num = {item["pr_number"]: item for item in payload["items"]}
        self.assertEqual(by_num[61001]["title"], "Cached PR #61001")
        self.assertEqual(by_num[61002]["title"], "PR #61002")

    def test_internal_api_and_worker_client_include_queue_backwards_compatibility(self) -> None:
        from urllib.parse import urlsplit

        from aria.core.internal_api import dispatch_internal_request

        store = Store(":memory:")
        self.addCleanup(store.close)
        repo = "BerriAI/litellm"
        token = "worker-compat-token-123"
        store.record_pr_link_poster(
            repo, 62001, "200000000000000001", "900000000000000001", "2026-12-10T10:00:00Z"
        )

        # Without include_queue=1, worker omits "queue" (legacy response shape).
        status, body_without = dispatch_internal_request(
            store,
            repo,
            token,
            method="PUT",
            target="/internal/todo/cards/62001",
            authorization=f"Bearer {token}",
            body=json.dumps({"repo": repo, "stage": "testing"}).encode("utf-8"),
        )
        self.assertEqual(status, 200)
        self.assertIn("card", body_without)
        self.assertNotIn("queue", body_without)

        # With include_queue=1, worker returns updated queue in the same response.
        status2, body_with = dispatch_internal_request(
            store,
            repo,
            token,
            method="PUT",
            target="/internal/todo/cards/62001?include_queue=1",
            authorization=f"Bearer {token}",
            body=json.dumps({"repo": repo, "stage": "ready_for_maintainer"}).encode("utf-8"),
        )
        self.assertEqual(status2, 200)
        self.assertEqual(body_with["card"]["stage"], "ready_for_maintainer")
        self.assertIn("queue", body_with)
        self.assertEqual(body_with["queue"]["items"][0]["stage"], "ready_for_maintainer")

        # WorkerApiClient handles an older worker that omits "queue" cleanly.
        class _LegacyResp:
            status = 200

            def __init__(self, payload: object) -> None:
                self._raw = json.dumps(payload).encode("utf-8")

            def read(self, _limit: int = -1) -> bytes:
                return self._raw

            def __enter__(self) -> _LegacyResp:
                return self

            def __exit__(self, *_args: object) -> None:
                return None

        def legacy_opener(req, timeout=8.0):
            parts = urlsplit(req.full_url)
            # Strip include_queue to simulate an older worker deployment.
            status_code, payload = dispatch_internal_request(
                store,
                repo,
                token,
                method=req.get_method(),
                target=parts.path + (f"?repo={repo}" if req.get_method() == "DELETE" else ""),
                authorization=req.get_header("Authorization"),
                body=req.data or b"",
            )
            self.assertEqual(status_code, 200)
            return _LegacyResp(payload)

        legacy_client = WorkerApiClient(
            WorkerApiSettings("http://lol-worker:10000", token),
            opener=legacy_opener,
        )
        card, queue = legacy_client.update_todo_card_and_queue(repo, 62001, stage="done")
        self.assertEqual(card["stage"], "done")
        self.assertIsNone(queue)


if __name__ == "__main__":
    unittest.main()
