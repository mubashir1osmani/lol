"""Offline stdlib-only tests for all 7 Aria PR review improvement outcomes."""

from __future__ import annotations

import json
import logging
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from aria.core.config import Config, get_config
from aria.core.routing import (
    FALLBACK_REVIEW_MODEL,
    STRONG_REVIEW_MODEL,
    complete_with_fallback,
    is_provider_error,
    is_review_capable_model,
    select_review_model,
)
from aria.core.store import Store
from aria.pr_review import citations, difftool, e2e_judge, e2e_report, e2e_sandbox, review_agent, reviews
from aria.pr_review.review_github import Snapshot


def _base_env() -> dict[str, str]:
    return {
        "DISCORD_BOT_TOKEN": "tok",
        "OSS_CONTRIBUTIONS_CHANNEL_ID": "222222222222222222",
        "ANNOUNCEMENTS_CHANNEL_ID": "333333333333333333",
    }


def _cfg(db_path: str, **overrides) -> Config:
    base = get_config({**_base_env(), "DB_PATH": db_path})
    return replace(base, **overrides)


def _snapshot(number: int = 60151, title: str = "fix: update handler", head_sha: str = "a" * 40) -> Snapshot:
    return Snapshot(
        number=number,
        title=title,
        head_sha=head_sha,
        draft=False,
        merged=False,
        state="open",
        mergeable=True,
        mergeable_state="clean",
        author_login="contributor",
        author_id=42,
        author_association="CONTRIBUTOR",
        base_sha="b" * 40,
        reviews=[{"user": {"login": "cursor[bot]"}, "commit_id": head_sha, "state": "COMMENTED", "body": "ok"}],
        comments=[],
        threads=[],
        check_runs=[{"name": "unit-tests", "status": "completed", "conclusion": "success"}],
        combined_state="success",
        workflow_runs=[{"name": "CI", "status": "completed", "conclusion": "success"}],
        diff="",
        body="Fixes bug.",
    )


def _build_large_multi_hunk_patch(num_hunks: int = 20) -> str:
    hunks: list[str] = []
    for idx in range(num_hunks):
        start = idx * 40 + 10
        body = "\n".join(
            f"+    value_{idx}_{k} = compute_step_{idx}({k}, payload, context='line_{start + k}')"
            for k in range(10)
        )
        hunks.append(f"@@ -{start},2 +{start},12 @@ def process_chunk_{idx}(payload):\n     existing = payload\n{body}")
    return "\n".join(hunks) + "\n"


class _FakeAsyncSandboxes:
    """Offline async fake for Render's sandbox client."""

    def __init__(self, *, checkout_code: int = 0, pytest_code: int | None = 0, pytest_output: str = "") -> None:
        self.checkout_code = checkout_code
        self.pytest_code = pytest_code
        self.pytest_output = pytest_output
        self.terminated: list[str] = []
        self.created_count = 0

    async def create(self, **_kwargs):
        self.created_count += 1
        return SimpleNamespace(id=f"sbx-{self.created_count}")

    async def wait_until_running(self, _sandbox_id: str, timeout_seconds: int = 90):
        return None

    async def copy_to(self, _sandbox_id: str, _local: str, _remote: str):
        return None

    async def terminate(self, sandbox_id: str):
        self.terminated.append(sandbox_id)


class Outcome1CoverageAndVerdictGatingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = Store(str(Path(self.tmp.name) / "aria.db"))
        self.addCleanup(self.store.close)
        self.cfg = _cfg(str(Path(self.tmp.name) / "aria.db"))

    def test_large_file_truncation_tracks_unread_hunks_and_blocks_looks_good_until_paginated(self) -> None:
        large_patch = _build_large_multi_hunk_patch(20)
        self.assertGreater(len(large_patch), difftool.DEFAULT_MAX_FILE_CHARS)
        files = [
            {
                "filename": "litellm/proxy/proxy_server.py",
                "status": "modified",
                "additions": 200,
                "deletions": 20,
                "patch": large_patch,
            },
            {
                "filename": "tests/unit/test_proxy_server.py",
                "status": "modified",
                "additions": 20,
                "deletions": 0,
                "patch": "@@ -1,2 +1,6 @@\n+def test_chunks():\n+    assert True\n",
            },
        ]
        ctx = review_agent.ReviewContext(
            config=self.cfg,
            store=self.store,
            number=60151,
            thread_id="t-60151",
            snapshot=_snapshot(60151),
            files=files,
            risk_map={"pr_type": ["proxy"], "checks_required": []},
            post_to_discord=True,
        )

        # Initial read returns truncated=True with omitted_line_ranges and next_start_line.
        first_page = json.loads(review_agent.tool_pr_hunks(ctx, {"path": "litellm/proxy/proxy_server.py"}))
        self.assertTrue(first_page["truncated"])
        self.assertTrue(first_page["omitted_line_ranges"])
        self.assertIsNotNone(first_page["next_start_line"])
        self.assertFalse(first_page["coverage"]["complete"])
        self.assertIn("litellm/proxy/proxy_server.py", first_page["coverage"]["partial_files"])

        # Attempting looks good while hunks are unread must bounce.
        bounced = json.loads(
            review_agent.tool_submit_verdict(ctx, {"verdict": reviews.VERDICT_LOOKS_GOOD, "findings": []})
        )
        self.assertIn("error", bounced)
        self.assertFalse(ctx.verdict_posted)
        self.assertTrue(any("unread_hunks:litellm/proxy/proxy_server.py" in m for m in bounced["missing_checks"]))
        self.assertIn("litellm/proxy/proxy_server.py", bounced["partial_files"])

        # Paginate through remaining hunks using start_line / end_line until complete.
        safety = 0
        page = first_page
        while page.get("truncated") and page.get("omitted_line_ranges") and safety < 15:
            safety += 1
            next_start = page["next_start_line"]
            last_end = page["omitted_line_ranges"][-1][1]
            page = json.loads(
                review_agent.tool_pr_hunks(
                    ctx,
                    {"path": "litellm/proxy/proxy_server.py", "start_line": next_start, "end_line": last_end},
                )
            )
        cov = review_agent.production_hunk_coverage(ctx, files)
        self.assertTrue(cov["complete"])
        self.assertEqual(cov["incomplete_files"], [])
        self.assertEqual(ctx.truncated_reads, {})

        # Once all hunks are read, looks good is accepted and posted cleanly.
        posted: list[str] = []
        with mock.patch.object(
            review_agent,
            "post_message",
            side_effect=lambda _c, _t, payload, **_k: (posted.append(payload["content"]) or {"id": "m1", "channel_id": _c}),
        ):
            res = json.loads(
                review_agent.tool_submit_verdict(ctx, {"verdict": reviews.VERDICT_LOOKS_GOOD, "findings": []})
            )
        self.assertEqual(res["verdict"], reviews.VERDICT_LOOKS_GOOD)
        self.assertTrue(res["ready"])
        self.assertEqual(len(posted), 1)

    def test_unread_hunks_never_approve_even_after_retries_and_post_honest_partial_review(self) -> None:
        files = [
            {
                "filename": "litellm/router.py",
                "status": "modified",
                "additions": 10,
                "deletions": 2,
                "patch": "@@ -10,2 +10,5 @@\n a\n+b\n",
            },
            {
                "filename": "litellm/proxy/proxy_server.py",
                "status": "modified",
                "additions": 15,
                "deletions": 1,
                "patch": "@@ -20,2 +20,5 @@\n c\n+d\n",
            },
            {
                "filename": "tests/unit/test_router.py",
                "status": "modified",
                "additions": 5,
                "deletions": 0,
                "patch": "@@ -1,1 +1,3 @@\n+def test_ok(): assert True\n",
            },
        ]
        ctx = review_agent.ReviewContext(
            config=self.cfg,
            store=self.store,
            number=60152,
            thread_id="t-60152",
            snapshot=_snapshot(60152),
            files=files,
            risk_map={"pr_type": ["router"], "checks_required": []},
            post_to_discord=True,
        )
        ctx.model_read_paths.add("litellm/router.py")
        # Force past coverage retries (still never read proxy_server.py).
        ctx.coverage_retry_count = 4
        posted: list[str] = []
        with mock.patch.object(
            review_agent,
            "post_message",
            side_effect=lambda _c, _t, payload, **_k: (posted.append(payload["content"]) or {"id": "m2", "channel_id": _c}),
        ):
            res = json.loads(
                review_agent.tool_submit_verdict(ctx, {"verdict": reviews.VERDICT_LOOKS_GOOD, "findings": []})
            )
        self.assertEqual(res["verdict"], "incomplete")
        self.assertTrue(res["incomplete"])
        self.assertFalse(res["ready"])
        self.assertEqual(len(posted), 1)
        body = posted[0]
        self.assertIn("`litellm/router.py`", body)
        self.assertIn("`litellm/proxy/proxy_server.py`", body)
        self.assertNotIn("looks good", body.lower())
        self.assertFalse(citations.mentions_review_limits(body))
        for banned in ("budget", "token limit", "max_turns", "rate limit", "cost cap"):
            self.assertNotIn(banned, body.lower())


class Outcome2BudgetScalingAndExhaustionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = Store(str(Path(self.tmp.name) / "aria.db"))
        self.addCleanup(self.store.close)
        self.cfg = _cfg(str(Path(self.tmp.name) / "aria.db"))

    def test_small_pr_keeps_base_and_large_complex_pr_scales_up_to_hard_cap(self) -> None:
        small_files = [
            {"filename": "litellm/llms/openai/chat.py", "status": "modified", "additions": 15, "deletions": 5, "patch": "@@ -1 +1 @@\n-a\n+b\n"},
        ]
        small_budget = review_agent.effective_review_budget_usd(1.0, files=small_files, config=self.cfg)
        self.assertEqual(small_budget, 1.0)

        complex_files = [
            {"filename": "litellm/proxy/auth/user_api_key_auth.py", "status": "modified", "additions": 180, "deletions": 40, "patch": "@@ -1 +1 @@\n-a\n+b\n"},
            {"filename": "litellm/proxy/spend_tracking/spend_tracking_utils.py", "status": "modified", "additions": 160, "deletions": 30, "patch": "@@ -1 +1 @@\n-a\n+b\n"},
            {"filename": "litellm/router.py", "status": "modified", "additions": 210, "deletions": 50, "patch": "@@ -1 +1 @@\n-a\n+b\n"},
            {"filename": "litellm/proxy/guardrails/guardrail_hooks/presidio.py", "status": "modified", "additions": 140, "deletions": 20, "patch": "@@ -1 +1 @@\n-a\n+b\n"},
            {"filename": "litellm/proxy/proxy_server.py", "status": "modified", "additions": 190, "deletions": 40, "patch": "@@ -1 +1 @@\n-a\n+b\n"},
            {"filename": "litellm/llms/vertex_ai/gemini/transformation.py", "status": "modified", "additions": 150, "deletions": 30, "patch": "@@ -1 +1 @@\n-a\n+b\n"},
            {"filename": "litellm/responses/main.py", "status": "modified", "additions": 120, "deletions": 15, "patch": "@@ -1 +1 @@\n-a\n+b\n"},
            {"filename": "litellm/integrations/datadog/datadog.py", "status": "modified", "additions": 90, "deletions": 10, "patch": "@@ -1 +1 @@\n-a\n+b\n"},
        ]
        comp = reviews.compute_pr_complexity(complex_files)
        self.assertEqual(comp["meaningful_files"], 8)
        self.assertGreaterEqual(len(comp["risk_areas"]), 4)
        self.assertFalse(comp["is_low_value_huge_pr"])

        scaled = review_agent.effective_review_budget_usd(1.0, files=complex_files, config=self.cfg)
        self.assertGreater(scaled, 2.0)
        self.assertLessEqual(scaled, self.cfg.review_hard_max_cost_usd)

        # Massive PR still respects hard cap.
        massive_files = [
            {"filename": f"litellm/proxy/auth/mod_{i}.py", "status": "modified", "additions": 500, "deletions": 100, "patch": "@@ -1 +1 @@\n-a\n+b\n"}
            for i in range(40)
        ]
        capped = review_agent.effective_review_budget_usd(1.0, files=massive_files, config=self.cfg)
        self.assertEqual(capped, self.cfg.review_hard_max_cost_usd)

    def test_huge_low_value_churn_pr_does_not_get_inflated_budget(self) -> None:
        churn_files = [
            {"filename": "poetry.lock", "status": "modified", "additions": 4000, "deletions": 3500},
            {"filename": "ui/litellm-dashboard/package-lock.json", "status": "modified", "additions": 6000, "deletions": 5000},
            {"filename": "litellm/proxy/openapi.generated.ts", "status": "modified", "additions": 2000, "deletions": 1500},
            {"filename": "vendor/third_party/lib.py", "status": "modified", "additions": 1200, "deletions": 800},
            {"filename": "tests/__snapshots__/snap_1.snap", "status": "modified", "additions": 900, "deletions": 900},
            {"filename": "docs/my-website/docs/guide.md", "status": "modified", "additions": 500, "deletions": 200},
            {"filename": "litellm/old_module.py", "status": "renamed", "additions": 0, "deletions": 0, "patch": ""},
            {
                "filename": "litellm/formatting_only.py",
                "status": "modified",
                "additions": 3,
                "deletions": 3,
                "patch": "@@ -1,3 +1,3 @@\n-def foo( a, b ):\n-    return a + b\n+def foo(a, b):\n+    return a+b\n",
            },
            {"filename": "litellm/constants.py", "status": "modified", "additions": 2, "deletions": 1, "patch": "@@ -1 +1 @@\n-X = 1\n+X = 2\n"},
        ]
        comp = reviews.compute_pr_complexity(churn_files)
        self.assertEqual(comp["meaningful_files"], 1)
        self.assertEqual(comp["churn_files"], 8)
        self.assertTrue(comp["is_low_value_huge_pr"])

        budget = review_agent.effective_review_budget_usd(1.0, files=churn_files, config=self.cfg)
        self.assertEqual(budget, 1.0)

    def test_budget_env_vars_configure_base_scaling_and_hard_cap(self) -> None:
        custom_cfg = get_config({
            **_base_env(),
            "REVIEW_BASE_COST_USD": "0.80",
            "REVIEW_HARD_MAX_COST_USD": "2.50",
            "REVIEW_COST_PER_FILE_USD": "0.20",
            "REVIEW_COST_PER_100_LINES_USD": "0.10",
            "REVIEW_COST_PER_SUBSYSTEM_USD": "0.15",
            "REVIEW_COST_RISK_AREA_USD": "0.25",
        })
        self.assertAlmostEqual(custom_cfg.review_max_cost_usd, 0.80, places=4)
        self.assertAlmostEqual(custom_cfg.review_hard_max_cost_usd, 2.50, places=4)
        self.assertAlmostEqual(custom_cfg.review_cost_per_file_usd, 0.20, places=4)
        self.assertAlmostEqual(custom_cfg.review_cost_per_100_lines_usd, 0.10, places=4)
        self.assertAlmostEqual(custom_cfg.review_cost_per_subsystem_usd, 0.15, places=4)
        self.assertAlmostEqual(custom_cfg.review_cost_risk_area_usd, 0.25, places=4)

        big_files = [
            {"filename": f"litellm/proxy/auth/f{i}.py", "status": "modified", "additions": 200, "deletions": 50, "patch": "@@ -1 +1 @@\n-a\n+b\n"}
            for i in range(12)
        ]
        self.assertEqual(
            review_agent.effective_review_budget_usd(custom_cfg.review_max_cost_usd, files=big_files, config=custom_cfg),
            2.50,
        )

    def test_budget_exhaustion_always_posts_review_never_silent(self) -> None:
        files = [
            {"filename": "litellm/proxy/billing.py", "status": "modified", "additions": 40, "deletions": 10, "patch": "@@ -1 +1 @@\n-a\n+b\n"},
            {"filename": "litellm/router.py", "status": "modified", "additions": 20, "deletions": 5, "patch": "@@ -1 +1 @@\n-x\n+y\n"},
        ]
        ctx = review_agent.ReviewContext(
            config=self.cfg,
            store=self.store,
            number=57244,
            thread_id="t-57244",
            snapshot=_snapshot(57244),
            files=files,
            post_to_discord=True,
        )
        ctx.model_read_paths.add("litellm/router.py")
        posted: list[str] = []
        with mock.patch.object(
            review_agent,
            "post_message",
            side_effect=lambda _c, _t, payload, **_k: (posted.append(payload["content"]) or {"id": "m-57244", "channel_id": _c}),
        ):
            posted_ok = review_agent._submit_on_what_was_read(ctx)

        self.assertTrue(posted_ok)
        self.assertTrue(ctx.verdict_posted)
        self.assertEqual(len(posted), 1)
        self.assertNotIn("looks good", posted[0].lower())
        self.assertIn("litellm/proxy/billing.py", posted[0])
        self.assertFalse(citations.mentions_review_limits(posted[0]))


class Outcome3CallerAndSiblingRouteSweepTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = Store(str(Path(self.tmp.name) / "aria.db"))
        self.addCleanup(self.store.close)
        self.cfg = _cfg(str(Path(self.tmp.name) / "aria.db"))

    def test_identifies_changed_functions_and_sibling_route_families(self) -> None:
        files = [
            {
                "filename": "litellm/llms/vertex_ai/gemini/vertex_and_google_ai_studio_gemini.py",
                "status": "modified",
                "patch": (
                    "@@ -120,4 +120,8 @@ def transform_gemini_request(model, messages, stream=False):\n"
                    "+    url = f'/v1beta/models/{model}:generateContent'\n"
                    "+    if stream:\n"
                    "+        return stream_chunks(url)\n"
                ),
            },
            {
                "filename": "litellm/proxy/_experimental/mcp_server/rest_endpoints.py",
                "status": "modified",
                "patch": (
                    "@@ -40,2 +40,6 @@ async def handle_mcp_tool_call(body):\n"
                    "+    return await call_mcp_tool(body)\n"
                ),
            },
            {
                "filename": "litellm/responses/main.py",
                "status": "modified",
                "patch": (
                    "@@ -80,2 +80,5 @@ def responses_endpoint(input):\n"
                    "+    return normalize_input(input)\n"
                ),
            },
        ]
        targets = reviews.identify_caller_and_sibling_targets(files)
        self.assertIn("transform_gemini_request", targets["changed_functions"])
        self.assertIn("handle_mcp_tool_call", targets["changed_functions"])
        self.assertIn("responses_endpoint", targets["changed_functions"])
        self.assertIn("gemini_vertex_routes", targets["sibling_families"])
        self.assertIn("streaming_parity", targets["sibling_families"])
        self.assertIn("mcp_tool_results", targets["sibling_families"])
        self.assertIn("responses_api", targets["sibling_families"])
        self.assertTrue(any("streamGenerateContent" in h for h in targets["sibling_hints"]))

        rmap = reviews.deterministic_risk_map("fix: gemini + mcp + responses", files)
        self.assertIn("caller_sweep", rmap["checks_required"])
        self.assertIn("sibling_routes", rmap["checks_required"])
        self.assertIn("transform_gemini_request", rmap["caller_sweep_targets"])

    def test_missing_coverage_enforces_caller_and_sibling_sweep_before_looks_good(self) -> None:
        files = [
            {
                "filename": "litellm/llms/anthropic/experimental_pass_through/messages/handler.py",
                "status": "modified",
                "patch": "@@ -30,2 +30,5 @@ def anthropic_messages_handler(request):\n+    return normalize_messages(request)\n",
            },
            {
                "filename": "tests/unit/test_messages.py",
                "status": "modified",
                "patch": "@@ -1 +1,3 @@\n+def test_msg(): assert True\n",
            },
        ]
        rmap = reviews.deterministic_risk_map("fix: /v1/messages normalization", files)
        ctx = review_agent.ReviewContext(
            config=self.cfg,
            store=self.store,
            number=60200,
            thread_id="t-60200",
            snapshot=_snapshot(60200),
            files=files,
            risk_map=rmap,
            post_to_discord=False,
        )
        ctx.model_read_paths.add(files[0]["filename"])

        missing_before = review_agent._missing_coverage_checks(ctx, files)
        self.assertIn("caller_sweep", missing_before)
        self.assertIn("sibling_routes", missing_before)

        # Calling find_callers / search_code satisfies both sweep checks.
        ctx.called_tools.add("find_callers")
        missing_after = review_agent._missing_coverage_checks(ctx, files)
        self.assertNotIn("caller_sweep", missing_after)
        self.assertNotIn("sibling_routes", missing_after)


class Outcome4VerdictFollowsFindingsAndDropNitsTests(unittest.TestCase):
    def _clean_gate(self) -> dict:
        return reviews.assess_gate(
            bots=("cursor[bot]",),
            head_sha="a" * 40,
            draft=False,
            merged=False,
            state="open",
            mergeable=True,
            mergeable_state="clean",
            reviews=[{"user": {"login": "cursor[bot]"}, "commit_id": "a" * 40, "state": "COMMENTED", "body": "ok"}],
            comments=[],
            threads=[],
            check_runs=[{"name": "ci", "status": "completed", "conclusion": "success"}],
            combined_state="success",
            workflow_runs=[{"name": "CI", "status": "completed", "conclusion": "success"}],
        )

    def test_real_defect_phrased_as_question_forces_needs_work(self) -> None:
        # PR #56607 regression: real bug phrased as a question must drive needs work.
        question_defect = {
            "path": "litellm/proxy/proxy_server.py",
            "line": 412,
            "severity": "suggestion",
            "kind": "maintainer_question",
            "text": "Won't a 409 conflict response drop conversation turns here instead of retrying cleanly?",
        }
        self.assertTrue(reviews.is_verdict_driving_finding(question_defect))
        verdict, ready, bullets = reviews.resolve_verdict(
            self._clean_gate(),
            requested_verdict=reviews.VERDICT_LOOKS_GOOD,
            findings=[question_defect],
            deterministic_findings=[],
        )
        self.assertEqual(verdict, reviews.VERDICT_NEEDS_WORK)
        self.assertFalse(ready)
        self.assertEqual(len(bullets), 1)

    def test_pure_open_design_question_does_not_force_needs_work(self) -> None:
        open_q = {
            "path": "litellm/proxy/proxy_server.py",
            "line": 412,
            "severity": "suggestion",
            "kind": "maintainer_question",
            "text": "Should we consider moving this helper into a shared module in a follow-up?",
        }
        self.assertFalse(reviews.is_verdict_driving_finding(open_q))
        verdict, ready, _ = reviews.resolve_verdict(
            self._clean_gate(),
            requested_verdict=reviews.VERDICT_LOOKS_GOOD,
            findings=[open_q],
            deterministic_findings=[],
        )
        self.assertEqual(verdict, reviews.VERDICT_LOOKS_GOOD)
        self.assertTrue(ready)

    def test_house_rule_and_scope_nits_are_dropped_and_never_drive_verdict(self) -> None:
        nits = [
            {
                "path": "docs/GUIDE.md",
                "line": 10,
                "severity": "blocker",
                "rule": "no_md_files",
                "text": "Remove .md file edit from contributor PR.",
            },
            {
                "path": "litellm/utils.py",
                "line": 1,
                "severity": "suggestion",
                "text": "Unrelated file header comment edit is out of scope for this PR.",
            },
        ]
        res = reviews.verify_findings(nits)
        self.assertEqual(res["kept"], [])
        self.assertEqual(len(res["dropped"]), 2)

        verdict, ready, bullets = reviews.resolve_verdict(
            self._clean_gate(),
            requested_verdict=reviews.VERDICT_LOOKS_GOOD,
            findings=nits,
            deterministic_findings=[],
        )
        self.assertEqual(verdict, reviews.VERDICT_LOOKS_GOOD)
        self.assertTrue(ready)
        self.assertEqual(list(bullets), [])


class Outcome5SpecificBugClassScannersTests(unittest.TestCase):
    def test_type_coercion_scanner_flags_string_booleans_and_numbers(self) -> None:
        patch = (
            "@@ -10,2 +10,8 @@ def load_guardrail_config(config):\n"
            "+    enabled = bool(config.get('enable_guardrail'))\n"
            "+    if os.getenv('STRICT_MODE'):\n"
            "+        threshold = request_body.get('threshold')\n"
            "+        if threshold == True:\n"
            "+            return True\n"
        )
        signals = reviews.scan_patch_type_coercion_signals("litellm/proxy/guardrails/hook.py", patch)
        self.assertGreaterEqual(len(signals), 2)
        self.assertEqual(signals[0]["path"], "litellm/proxy/guardrails/hook.py")
        self.assertIn("hint", signals[0])

    def test_invalid_numeric_scanner_flags_nan_bypass_in_range_checks(self) -> None:
        patch = (
            "@@ -20,2 +20,7 @@ def validate_sampling(params):\n"
            "+    temperature = float(params.get('temperature', 0.7))\n"
            "+    if temperature < 0.0 or temperature > 2.0:\n"
            "+        raise ValueError('bad temperature')\n"
        )
        signals = reviews.scan_patch_invalid_numeric_signals("litellm/llms/openai/chat.py", patch)
        self.assertGreaterEqual(len(signals), 1)
        self.assertEqual(signals[0]["path"], "litellm/llms/openai/chat.py")

        # Properly guarded with math.isfinite should not fire on that line.
        safe_patch = (
            "@@ -20,2 +20,6 @@ def validate_sampling(params):\n"
            "+    if not math.isfinite(temperature) or temperature < 0.0 or temperature > 2.0:\n"
            "+        raise ValueError('bad temperature')\n"
        )
        self.assertEqual(reviews.scan_patch_invalid_numeric_signals("litellm/llms/openai/chat.py", safe_patch), [])

    def test_extra_body_scanner_flags_unvalidated_param_forwarding_and_triggers_risk_map(self) -> None:
        patch = (
            "@@ -50,2 +50,7 @@ def transform_request(optional_params):\n"
            "+    extra_body = optional_params.get('extra_body') or {}\n"
            "+    payload.update(extra_body)\n"
        )
        files = [{"filename": "litellm/llms/bedrock/chat/transformation.py", "status": "modified", "patch": patch}]
        signals = reviews.scan_patch_extra_body_param_signals(files[0]["filename"], patch)
        self.assertGreaterEqual(len(signals), 1)
        self.assertEqual(signals[0]["path"], files[0]["filename"])

        analysis = reviews.analyze_pr_files(files)
        self.assertGreaterEqual(len(analysis["extra_body_param_signals"]), 1)
        rmap = reviews.deterministic_risk_map("fix: forward extra_body params", files)
        self.assertIn("extra_body_params", rmap["checks_required"])


class Outcome6FallbackModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_is_provider_error_classifies_billing_auth_rate_limit_and_5xx(self) -> None:
        for msg in (
            "AnthropicError: Your credit balance is too low to access the Anthropic API",
            "HTTP 402 Payment Required: insufficient_quota",
            "AuthenticationError: 401 invalid x-api-key",
            "RateLimitError: 429 too many requests",
            "InternalServerError: 529 overloaded_error",
            "503 Service Unavailable from upstream gateway",
        ):
            self.assertTrue(is_provider_error(RuntimeError(msg)), msg)
        self.assertFalse(is_provider_error(ValueError("local schema mismatch")))
        self.assertFalse(is_provider_error(KeyError("missing field")))

    def test_resolve_review_fallback_model_allows_cross_provider_strong_models_and_rejects_weak(self) -> None:
        self.assertTrue(is_review_capable_model("openai/gpt-5"))
        self.assertTrue(is_review_capable_model("gemini/gemini-2.5-pro"))
        self.assertTrue(is_review_capable_model("anthropic/claude-sonnet-5-5"))
        self.assertFalse(is_review_capable_model("openai/gpt-5-mini"))
        self.assertFalse(is_review_capable_model("anthropic/claude-haiku-4-5"))
        self.assertFalse(is_review_capable_model("gemini/gemini-2.5-flash-lite"))

        cfg_openai = _cfg(str(Path(self.tmp.name) / "a.db"), review_fallback_model="openai/gpt-5")
        cfg_gemini = _cfg(str(Path(self.tmp.name) / "b.db"), review_fallback_model="gemini/gemini-2.5-pro")
        cfg_weak_mini = _cfg(str(Path(self.tmp.name) / "c.db"), review_fallback_model="openai/gpt-5-mini")
        cfg_weak_haiku = _cfg(str(Path(self.tmp.name) / "d.db"), review_fallback_model="anthropic/claude-haiku-4-5")

        self.assertEqual(select_review_model(cfg_openai, "compose").fallback, "openai/gpt-5")
        self.assertEqual(select_review_model(cfg_gemini, "compose").fallback, "gemini/gemini-2.5-pro")
        self.assertEqual(select_review_model(cfg_weak_mini, "compose").fallback, FALLBACK_REVIEW_MODEL)
        self.assertEqual(select_review_model(cfg_weak_haiku, "compose").fallback, FALLBACK_REVIEW_MODEL)

    def test_run_agent_loop_retries_on_fallback_model_and_logs_without_secrets(self) -> None:
        seen_models: list[str] = []

        def fake_complete(model, messages, tools, *, timeout=60.0, tool_choice=None):
            seen_models.append(model)
            if model == STRONG_REVIEW_MODEL:
                raise RuntimeError("402 Your credit balance is too low (key sk-ant-secretkey1234567890abcdef)")
            return review_agent.Completion("fallback completed review", [], 120)

        with self.assertLogs(level=logging.INFO) as logs:
            res = review_agent.run_agent_loop(
                [{"role": "system", "content": "sys"}, {"role": "user", "content": "review #61989"}],
                model=STRONG_REVIEW_MODEL,
                fallback_model="openai/gpt-5",
                complete=fake_complete,
                execute=lambda _n, _a: "{}",
                max_steps=3,
                max_tokens=0,
                timeout_seconds=30.0,
            )

        self.assertEqual(seen_models, [STRONG_REVIEW_MODEL, "openai/gpt-5"])
        self.assertIn("fallback completed review", res.text)
        joined_logs = "\n".join(logs.output)
        self.assertIn("openai/gpt-5", joined_logs)
        self.assertNotIn("sk-ant-secretkey1234567890abcdef", joined_logs)

    def test_complete_with_fallback_redacts_secrets_and_uses_fallback(self) -> None:
        cfg = _cfg(str(Path(self.tmp.name) / "fb.db"), review_fallback_model="openai/gpt-5")
        route = select_review_model(cfg, "compose")
        self.assertEqual(route.fallback, "openai/gpt-5")

        def fake_call(model, messages, **_kwargs):
            if model == route.primary:
                raise RuntimeError("401 invalid api_key=sk-secret-value-99999999999")
            return "composed with fallback"

        with self.assertLogs(level=logging.WARNING) as logs:
            text, used, fell_back = complete_with_fallback(
                cfg,
                route,
                [{"role": "user", "content": "hi"}],
                complete_fn=fake_call,
            )
        self.assertEqual(text, "composed with fallback")
        self.assertEqual(used, "openai/gpt-5")
        self.assertTrue(fell_back)
        self.assertNotIn("sk-secret-value-99999999999", "\n".join(logs.output))


class Outcome7TargetedE2ETestExecutionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = Store(str(Path(self.tmp.name) / "aria.db"))
        self.addCleanup(self.store.close)

    def test_discover_targeted_tests_selects_touched_and_module_matched_tests(self) -> None:
        files = [
            {"filename": "litellm/proxy/auth/user_api_key_auth.py", "status": "modified"},
            {"filename": "tests/unit/proxy/auth/test_user_api_key_auth.py", "status": "modified"},
            {"filename": "tests/e2e/test_live_openai.py", "status": "modified"},
            {"filename": "litellm/llms/gemini/chat/transformation.py", "status": "modified"},
        ]
        repo_tests = [
            "tests/unit/proxy/auth/test_user_api_key_auth.py",
            "tests/unit/llms/gemini/test_gemini_chat.py",
            "tests/unit/proxy/test_unrelated.py",
        ]
        plan = e2e_judge.discover_targeted_tests(files, repo_test_paths=repo_tests)
        self.assertEqual(plan["touched"], ("tests/unit/proxy/auth/test_user_api_key_auth.py",))
        self.assertIn("tests/unit/llms/gemini/test_gemini_chat.py", plan["module_matched"])
        self.assertNotIn("tests/unit/proxy/test_unrelated.py", plan["all"])

    def test_targeted_e2e_degrades_cleanly_when_disabled_unavailable_or_timed_out(self) -> None:
        files = [{"filename": "litellm/proxy/auth/user_api_key_auth.py", "status": "modified"}]
        # 1. Disabled
        disabled_cfg = _cfg(str(Path(self.tmp.name) / "d.db"), e2e_sandbox_enabled=False)
        ev_disabled = e2e_sandbox.run_targeted_pr_tests_for_review(
            disabled_cfg, self.store, pr_number=101, files=files
        )
        self.assertEqual(ev_disabled.status, "disabled")
        self.assertFalse(ev_disabled.has_failures)

        # 2. Enabled but missing Render credentials -> disabled/unavailable cleanly
        unavail_cfg = _cfg(
            str(Path(self.tmp.name) / "u.db"),
            e2e_sandbox_enabled=True,
            render_api_key="",
            render_workspace_id="",
        )
        ev_unavail = e2e_sandbox.run_targeted_pr_tests_for_review(
            unavail_cfg, self.store, pr_number=102, files=files
        )
        self.assertIn(ev_unavail.status, {"disabled", "unavailable"})
        self.assertFalse(ev_unavail.has_failures)

        # 3. Enabled + timeout -> degrades cleanly and ALWAYS terminates sandbox
        enabled_cfg = _cfg(
            str(Path(self.tmp.name) / "t.db"),
            e2e_sandbox_enabled=True,
            render_api_key="rnd_test_key",
            render_workspace_id="tea-123",
            e2e_review_timeout_seconds=60,
        )
        fake_sbx = _FakeAsyncSandboxes()
        fake_snap = {"snapshot_id": "snap-1", "sandbox_group_id": "grp-1", "name": "litellm-base"}
        fake_sdk = {"NetworkPolicy": lambda **kw: kw}

        async def _timeout_detached(*_args, **_kwargs):
            return None, ""

        with (
            mock.patch.object(e2e_sandbox, "_load_stored_snapshot", return_value=fake_snap),
            mock.patch.object(e2e_sandbox, "_run_detached", side_effect=_timeout_detached),
        ):
            ev_timeout = e2e_sandbox.run_targeted_pr_tests_for_review(
                enabled_cfg,
                self.store,
                pr_number=103,
                files=files,
                sandboxes_client=fake_sbx,
                sdk=fake_sdk,
                poll_interval=0.01,
            )
        self.assertEqual(ev_timeout.status, "timeout")
        self.assertFalse(ev_timeout.has_failures)
        self.assertEqual(fake_sbx.terminated, ["sbx-1"])

    def test_targeted_e2e_failing_tests_drive_needs_work_and_passing_tests_allow_looks_good(self) -> None:
        files = [
            {
                "filename": "litellm/proxy/auth/user_api_key_auth.py",
                "status": "modified",
                "additions": 10,
                "deletions": 2,
                "patch": "@@ -10,2 +10,5 @@\n def auth(k):\n+    return k == 'ok'\n",
            },
            {
                "filename": "tests/unit/proxy/auth/test_user_api_key_auth.py",
                "status": "modified",
                "additions": 8,
                "deletions": 0,
                "patch": "@@ -1,2 +1,6 @@\n+def test_auth_rejects_empty():\n+    assert False\n",
            },
        ]
        cfg = _cfg(
            str(Path(self.tmp.name) / "e2e.db"),
            e2e_sandbox_enabled=True,
            render_api_key="rnd_test_key",
            render_workspace_id="tea-123",
            e2e_review_timeout_seconds=120,
        )

        # Case A: Failing targeted tests force needs work with concrete failure evidence.
        failing_ev = e2e_report.E2ETestEvidence(
            status="failed",
            touched_tests=("tests/unit/proxy/auth/test_user_api_key_auth.py",),
            selected_tests=("tests/unit/proxy/auth/test_user_api_key_auth.py",),
            failed_tests=("tests/unit/proxy/auth/test_user_api_key_auth.py::test_auth_rejects_empty",),
            failed_touched_tests=("tests/unit/proxy/auth/test_user_api_key_auth.py::test_auth_rejects_empty",),
            summary="1 failed in 4.20s",
            failure_output="AssertionError: assert False",
            duration_seconds=4.2,
        )
        ctx_fail = review_agent.ReviewContext(
            config=cfg,
            store=self.store,
            number=60301,
            thread_id="t-60301",
            snapshot=_snapshot(60301),
            files=files,
            risk_map={"pr_type": ["auth"], "checks_required": []},
            post_to_discord=True,
        )
        ctx_fail.model_read_paths.add("litellm/proxy/auth/user_api_key_auth.py")
        ctx_fail.called_tools.add("find_callers")

        posted_fail: list[str] = []
        with (
            mock.patch.object(e2e_sandbox, "run_targeted_pr_tests_for_review", return_value=failing_ev),
            mock.patch.object(
                review_agent,
                "post_message",
                side_effect=lambda _c, _t, payload, **_k: (posted_fail.append(payload["content"]) or {"id": "m-fail", "channel_id": _c}),
            ),
        ):
            # First looks_good submission bounces once with failing test evidence.
            bounce = json.loads(
                review_agent.tool_submit_verdict(ctx_fail, {"verdict": reviews.VERDICT_LOOKS_GOOD, "findings": []})
            )
            self.assertTrue(bounce.get("resubmit_required"))
            self.assertIn("e2e_test_evidence", bounce)
            self.assertFalse(ctx_fail.verdict_posted)

            # Second looks_good submission still fails deterministically to needs work.
            final = json.loads(
                review_agent.tool_submit_verdict(ctx_fail, {"verdict": reviews.VERDICT_LOOKS_GOOD, "findings": []})
            )
        self.assertEqual(final["verdict"], reviews.VERDICT_NEEDS_WORK)
        self.assertFalse(final["ready"])
        self.assertEqual(len(posted_fail), 1)
        self.assertIn("test_auth_rejects_empty", posted_fail[0])

        # Case B: Passing targeted tests allow looks good cleanly.
        passing_ev = e2e_report.E2ETestEvidence(
            status="passed",
            touched_tests=("tests/unit/proxy/auth/test_user_api_key_auth.py",),
            selected_tests=("tests/unit/proxy/auth/test_user_api_key_auth.py",),
            summary="1 passed in 3.10s",
            duration_seconds=3.1,
        )
        ctx_pass = review_agent.ReviewContext(
            config=cfg,
            store=self.store,
            number=60302,
            thread_id="t-60302",
            snapshot=_snapshot(60302),
            files=files,
            risk_map={"pr_type": ["auth"], "checks_required": []},
            post_to_discord=False,
        )
        ctx_pass.model_read_paths.add("litellm/proxy/auth/user_api_key_auth.py")
        ctx_pass.called_tools.add("find_callers")
        with mock.patch.object(e2e_sandbox, "run_targeted_pr_tests_for_review", return_value=passing_ev):
            ok = json.loads(
                review_agent.tool_submit_verdict(ctx_pass, {"verdict": reviews.VERDICT_LOOKS_GOOD, "findings": []})
            )
        self.assertEqual(ok["verdict"], reviews.VERDICT_LOOKS_GOOD)
        self.assertTrue(ok["ready"])

    def test_targeted_e2e_sandbox_exec_parses_failing_guest_output_and_cleans_up(self) -> None:
        files = [
            {"filename": "litellm/proxy/auth/user_api_key_auth.py", "status": "modified"},
            {"filename": "tests/unit/proxy/auth/test_user_api_key_auth.py", "status": "modified"},
        ]
        cfg = _cfg(
            str(Path(self.tmp.name) / "sbx.db"),
            e2e_sandbox_enabled=True,
            render_api_key="rnd_test_key",
            render_workspace_id="tea-123",
            e2e_review_timeout_seconds=120,
        )
        discovered_payload = {
            "touched": ["tests/unit/proxy/auth/test_user_api_key_auth.py"],
            "module_matched": [],
            "selected": ["tests/unit/proxy/auth/test_user_api_key_auth.py"],
        }
        pytest_stdout = (
            f"TARGETED_TESTS_JSON {json.dumps(discovered_payload)}\n"
            "FAILED tests/unit/proxy/auth/test_user_api_key_auth.py::test_rejects_empty_key - AssertionError\n"
            "E       AssertionError: assert True is False\n"
            "1 failed in 5.40s\n"
        )
        fake_sbx = _FakeAsyncSandboxes()
        fake_snap = {"snapshot_id": "snap-2", "sandbox_group_id": "grp-1", "name": "litellm-base"}
        fake_sdk = {"NetworkPolicy": lambda **kw: kw}
        step = {"n": 0}

        async def _fake_detached(*_args, **_kwargs):
            step["n"] += 1
            if step["n"] == 1:
                return 0, "checked out"
            return 1, pytest_stdout

        with (
            mock.patch.object(e2e_sandbox, "_load_stored_snapshot", return_value=fake_snap),
            mock.patch.object(e2e_sandbox, "_run_detached", side_effect=_fake_detached),
        ):
            ev = e2e_sandbox.run_targeted_pr_tests_for_review(
                cfg,
                self.store,
                pr_number=60401,
                files=files,
                sandboxes_client=fake_sbx,
                sdk=fake_sdk,
                poll_interval=0.01,
            )
        self.assertEqual(ev.status, "failed")
        self.assertTrue(ev.has_failures)
        self.assertTrue(ev.has_new_test_failures)
        self.assertIn("tests/unit/proxy/auth/test_user_api_key_auth.py::test_rejects_empty_key", ev.failed_tests)
        self.assertIn("AssertionError", ev.failure_output)
        self.assertEqual(fake_sbx.terminated, ["sbx-1"])


if __name__ == "__main__":
    unittest.main()
