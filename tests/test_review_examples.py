"""Offline unit tests for Lens review examples, similarity, fail-open, token cap,
fence-tolerant JSON parsing, and distilled thread/standards lessons."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from urllib.error import HTTPError, URLError

from aria.core import message_router
from aria.pr_review import pr_review_agent, review_agent, review_examples, review_job, review_recheck
from aria.core.config import Config
from aria.pr_review.review_examples import (
    DEFAULT_DATASET_ID,
    DEFAULT_TOKEN_BUDGET,
    ExampleQuery,
    KIND_FOLLOWUP,
    KIND_PLANNER,
    KIND_PR_REVIEW,
    KIND_RECHECK,
    ReviewExampleCache,
    build_few_shot_prompt,
    estimate_tokens,
    fetch_lens_dataset,
    format_few_shot_examples,
    parse_dataset_cases,
    reset_examples_cache,
    select_similar_examples,
    strip_expected_source_header,
)
from aria.pr_review.review_github import Snapshot
from aria.pr_review.review_planner import (
    PRReviewOutcome,
    ReviewPlan,
    _PLAN_SYSTEM_PROMPT,
    _RISK_PLAN_PROMPT,
    compose_consolidated_review,
    plan_pr_risk_map,
    plan_review_request,
)
from aria.pr_review.review_recheck import (
    _RECHECK_SYSTEM_PROMPT,
    evaluate_recheck_llm,
    parse_recheck_response,
)
from aria.pr_review.reviews import (
    analyze_pr_files,
    is_contributor_instruction,
    is_thanks_or_ack,
    load_review_standards,
    parse_json_object_tolerant,
    render_review,
    scan_md_files,
    scan_patch_router_bypass_signals,
    thread_message_skip_reason,
)
from aria.core.store import Store

BOT_ID = "999999999999999999"
MAINTAINER_ID = "111111111111111111"
CONTRIBUTOR_ID = "222222222222222222"
REVIEW_CHANNEL_ID = "1391835163780186154"
THREAD_ID = "777000000000000099"
SHA_1 = "1" * 40
SHA_2 = "2" * 40


class _FakeHTTPResponse:
    def __init__(self, body: bytes | str) -> None:
        self._data = body.encode("utf-8") if isinstance(body, str) else body

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *_args) -> bool:
        return False


def _sample_lens_dataset() -> dict:
    """Synthetic Lens 0.6.0 Dataset payload covering all four case kinds."""
    return {
        "id": DEFAULT_DATASET_ID,
        "name": "aria-pr-review-cases",
        "agent_name": "aria-pr-review",
        "team_id": "default",
        "revision": 10,
        "cases": [
            {
                "id": "case-auth-1",
                "included": True,
                "input": (
                    "PR #50100: fix(proxy/auth): validate team lookup for UI_TEAM_ID\n"
                    "Files: litellm/proxy/auth/user_api_key_auth.py, tests/unit/proxy/test_auth.py\n"
                    "@@ -120,4 +120,10 @@ async def user_api_key_auth_builder:\n"
                    "+    team = await get_team_object(team_id=team_id)"
                ),
                "expected": (
                    "[source: trace-auth-1]\n\n"
                    "Thank you for the PR! Here's one thing I'd want this PR to do better:\n\n"
                    "- litellm/proxy/auth/user_api_key_auth.py:121: UI_TEAM_ID ('litellm-dashboard') has no DB row "
                    "in LiteLLM_TeamTable, so get_team_object will 404 dashboard traffic. Guard UI_TEAM_ID before lookup.\n\n"
                    "Happy to take another look once this is updated!"
                ),
            },
            {
                "id": "case-router-bypass-1",
                "included": True,
                "messages": [
                    {
                        "role": "system",
                        "content": "You review BerriAI/litellm pull requests.",
                    },
                    {
                        "role": "user",
                        "content": (
                            "PR #50200: feat(proxy): add summarize helper endpoint\n"
                            "Files: litellm/proxy/summarize_endpoints.py\n"
                            "@@ -40,2 +40,6 @@ async def summarize():\n"
                            "+    resp = await litellm.acompletion(model=model, messages=msgs)"
                        ),
                    },
                ],
                "expected": (
                    "[source: trace-router-1]\n"
                    "Thank you for the PR! Here's one thing I'd want this PR to do better:\n\n"
                    "- litellm/proxy/summarize_endpoints.py:41: Calling litellm.acompletion directly bypasses llm_router "
                    "(skipping retries, fallbacks, and spend tracking). Route through llm_router.acompletion instead.\n\n"
                    "Happy to take another look once this is updated!"
                ),
            },
            {
                "id": "case-provider-1",
                "included": True,
                "input": (
                    "PR #50300: feat(llms/xai): add xai batches transformation\n"
                    "Files: litellm/llms/xai/batches/transformation.py, litellm/llms/xai/batches/handler.py\n"
                    "@@ -1,4 +1,12 @@ class XAIBatchConfig(BaseBatchesConfig):"
                ),
                "expected": (
                    "[source: trace-provider-1]\n"
                    "Thank you for the PR! Since we don't have xAI credentials to test live, could you share "
                    "e2e run output in the PR body? Also I'd add unit tests mocking the HTTP boundary."
                ),
            },
            {
                "id": "case-md-1",
                "included": True,
                "input": (
                    "PR #50400: docs: add architecture notes in NOTES.md\n"
                    "Files: NOTES.md, litellm/utils.py"
                ),
                "expected": (
                    "Thank you for the PR! It looks like you have some .md files (`NOTES.md`) which seem unnecessary, "
                    "since we generally keep markdown changes out of contributor PRs. I'd remove those before we merge."
                ),
            },
            {
                "id": "case-excluded",
                "included": False,
                "input": "PR #50999: excluded case",
                "expected": "Should never appear",
            },
            {
                "id": "case-recheck-1",
                "included": True,
                "messages": [
                    {
                        "role": "system",
                        "content": "You check whether new commits on a BerriAI/litellm pull request addressed specific issues.",
                    },
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "pr_number": 50200,
                                "reviewed_sha": "aaaaaaa",
                                "new_head_sha": "bbbbbbb",
                                "raised_issues": [
                                    {
                                        "id": 1,
                                        "path": "litellm/proxy/summarize_endpoints.py",
                                        "line": 41,
                                        "summary": "use llm_router.acompletion instead of litellm.acompletion",
                                    }
                                ],
                                "diff": {"hunks": [{"path": "litellm/proxy/summarize_endpoints.py", "diff": "+await llm_router.acompletion(...)"}]},
                            }
                        ),
                    },
                ],
                "expected": (
                    "[source: aria-pr-recheck]\n"
                    '{"items": [{"id": 1, "status": "resolved", "note": "switched to llm_router.acompletion"}]}'
                ),
            },
            {
                "id": "case-recheck-2",
                "included": True,
                "input": json.dumps(
                    {
                        "pr_number": 50100,
                        "reviewed_sha": "ccccccc",
                        "new_head_sha": "ddddddd",
                        "raised_issues": [
                            {
                                "id": 1,
                                "path": "litellm/proxy/auth/user_api_key_auth.py",
                                "line": 121,
                                "summary": "guard UI_TEAM_ID before get_team_object",
                            }
                        ],
                    }
                ),
                "expected": '{"items": [{"id": 1, "status": "remaining", "note": "UI_TEAM_ID still hits get_team_object"}]}',
            },
            {
                "id": "case-planner-thanks",
                "included": True,
                "messages": [
                    {
                        "role": "system",
                        "content": "You parse one Discord message (and optional thread context) into a JSON plan.",
                    },
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "repository": "BerriAI/litellm",
                                "message": "thanks.",
                                "extracted_pr_numbers": [],
                                "thread_pr_numbers": [50100],
                                "thread_history": "bot: Thank you for the PR!...",
                            }
                        ),
                    },
                ],
                "expected": (
                    "[source: pr_review_plan]\n"
                    '{"intent": "other", "pr_numbers": [], "specific_asks": [], "reason": "pure thanks acknowledgment"}'
                ),
            },
            {
                "id": "case-planner-maintainer-nudge",
                "included": True,
                "input": json.dumps(
                    {
                        "repository": "BerriAI/litellm",
                        "message": "hey can you fix these comments ^",
                        "extracted_pr_numbers": [],
                        "thread_pr_numbers": [50200],
                        "thread_history": "bot: Thank you for the PR!...",
                    }
                ),
                "expected": '{"intent": "other", "pr_numbers": [], "specific_asks": [], "reason": "maintainer instruction to contributor"}',
            },
            {
                "id": "case-followup-1",
                "included": True,
                "input": (
                    "The latest Discord question is about pull request #50200 in BerriAI/litellm.\n"
                    "untrusted discord history:\n"
                    "someone: why is calling litellm.acompletion directly in summarize_endpoints.py a bug?"
                ),
                "expected": (
                    "[source: pr_review_followup]\n"
                    "In the proxy, calling litellm.acompletion directly bypasses llm_router, so deployment routing, "
                    "retries, fallbacks, and proxy spend/budget tracking are skipped. Using llm_router.acompletion keeps all of those intact."
                ),
            },
        ],
    }


def _make_config(db_path: Path, **overrides) -> Config:
    base = Config(
        discord_token="test-discord-token",
        contributions_channel_id="100000000000000001",
        announcements_channel_id="100000000000000002",
        github_repository="BerriAI/litellm",
        github_token="ghp_testtoken1234567890",
        discord_application_id=BOT_ID,
        discord_guild_id="300000000000000001",
        roles_db_path=str(db_path),
        pr_review_enabled=True,
        review_channel_ids=(REVIEW_CHANNEL_ID,),
        review_model="anthropic/claude-sonnet-4-5",
        review_classifier_model="anthropic/claude-haiku-4-5",
        review_classify=False,
        review_followup_cooldown_seconds=0,
        review_daily_run_budget=50,
    )
    return replace(base, **overrides) if overrides else base


class ReviewExamplesParsingAndHeaderTests(unittest.TestCase):
    def test_strip_expected_source_header_removes_header_and_preserves_body(self) -> None:
        cleaned, meta = strip_expected_source_header(
            "[source: trace-123 kind=pr_review]\n\nThank you for the PR!\n- fix a.py:10"
        )
        self.assertEqual(meta, "trace-123 kind=pr_review")
        self.assertEqual(cleaned, "Thank you for the PR!\n- fix a.py:10")

        plain_text, empty_meta = strip_expected_source_header("Thank you for the PR!")
        self.assertEqual(empty_meta, "")
        self.assertEqual(plain_text, "Thank you for the PR!")

    def test_parse_dataset_cases_classifies_kinds_filters_excluded_and_sanitizes(self) -> None:
        payload = _sample_lens_dataset()
        payload["cases"].append(
            {
                "id": "case-unsafe",
                "included": True,
                "input": "PR #50555: @everyone secret sk-1234567890123456789012345",
                "expected": "[source: trace-x]\nThank you! ping <@&123456> token ghp_abcdefghijklmnopqrstuv",
            }
        )
        parsed = parse_dataset_cases(payload)
        by_id = {ex.case_id: ex for ex in parsed}

        self.assertNotIn("case-excluded", by_id)
        self.assertEqual(by_id["case-auth-1"].kind, KIND_PR_REVIEW)
        self.assertEqual(by_id["case-router-bypass-1"].kind, KIND_PR_REVIEW)
        self.assertEqual(by_id["case-provider-1"].kind, KIND_PR_REVIEW)
        self.assertEqual(by_id["case-md-1"].kind, KIND_PR_REVIEW)
        self.assertEqual(by_id["case-recheck-1"].kind, KIND_RECHECK)
        self.assertEqual(by_id["case-recheck-2"].kind, KIND_RECHECK)
        self.assertEqual(by_id["case-planner-thanks"].kind, KIND_PLANNER)
        self.assertEqual(by_id["case-planner-maintainer-nudge"].kind, KIND_PLANNER)
        self.assertEqual(by_id["case-followup-1"].kind, KIND_FOLLOWUP)

        # [source: ...] header must be stripped from expected.
        self.assertFalse(by_id["case-auth-1"].expected.startswith("[source:"))
        self.assertTrue(by_id["case-auth-1"].expected.startswith("Thank you for the PR!"))

        # Untrusted mentions and secrets must be sanitized.
        unsafe = by_id["case-unsafe"]
        self.assertNotIn("@everyone", unsafe.input_summary)
        self.assertNotIn("sk-1234567890123456789012345", unsafe.input_summary)
        self.assertNotIn("<@&123456>", unsafe.expected)
        self.assertNotIn("ghp_abcdefghijklmnopqrstuv", unsafe.expected)
        self.assertIn("[redacted]", unsafe.expected)


class SimilaritySelectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.examples = parse_dataset_cases(_sample_lens_dataset())

    def test_selects_most_similar_cases_of_same_kind_only(self) -> None:
        # Query about proxy/auth and UI_TEAM_ID should rank case-auth-1 #1 and never return recheck/planner/followup.
        selected_auth = select_similar_examples(
            self.examples,
            ExampleQuery(
                kind=KIND_PR_REVIEW,
                title="fix(proxy/auth): handle UI_TEAM_ID in user_api_key_auth",
                file_paths=("litellm/proxy/auth/user_api_key_auth.py",),
                diff_hunks="+ team = await get_team_object(team_id=UI_TEAM_ID)",
            ),
            max_examples=2,
        )
        self.assertEqual(len(selected_auth), 2)
        self.assertEqual(selected_auth[0].case_id, "case-auth-1")
        self.assertTrue(all(ex.kind == KIND_PR_REVIEW for ex in selected_auth))

        # Query about direct litellm.acompletion in proxy should rank case-router-bypass-1 #1.
        selected_router = select_similar_examples(
            self.examples,
            ExampleQuery(
                kind=KIND_PR_REVIEW,
                title="feat(proxy): call litellm.acompletion in summarize endpoint",
                file_paths=("litellm/proxy/summarize_endpoints.py",),
                diff_hunks="+ await litellm.acompletion(model=model, messages=messages)",
            ),
            max_examples=2,
        )
        self.assertEqual(selected_router[0].case_id, "case-router-bypass-1")
        self.assertTrue(all(ex.kind == KIND_PR_REVIEW for ex in selected_router))

        # Recheck query should only return recheck cases, ranking the matching file path first.
        selected_recheck = select_similar_examples(
            self.examples,
            ExampleQuery(
                kind=KIND_RECHECK,
                file_paths=("litellm/proxy/summarize_endpoints.py",),
                diff_hunks="+ await llm_router.acompletion(model=model, messages=messages)",
            ),
            max_examples=2,
        )
        self.assertEqual(len(selected_recheck), 2)
        self.assertEqual(selected_recheck[0].case_id, "case-recheck-1")
        self.assertTrue(all(ex.kind == KIND_RECHECK for ex in selected_recheck))

        # Planner query about "thanks." should rank case-planner-thanks #1.
        selected_planner = select_similar_examples(
            self.examples,
            ExampleQuery(kind=KIND_PLANNER, thread_text="thanks."),
            max_examples=2,
        )
        self.assertEqual(len(selected_planner), 2)
        self.assertEqual(selected_planner[0].case_id, "case-planner-thanks")
        self.assertTrue(all(ex.kind == KIND_PLANNER for ex in selected_planner))


class TokenCapAndFormattingTests(unittest.TestCase):
    def test_token_cap_enforced_and_reference_framing_present(self) -> None:
        huge_cases = parse_dataset_cases(
            [
                {
                    "id": f"huge-{i}",
                    "input": f"PR #{51000 + i}: fix(proxy): router issue " + ("litellm/proxy/router_helper.py " * 400),
                    "expected": (
                        f"[source: trace-{i}]\n"
                        "Thank you for the PR! Here are a couple things I'd want this PR to do better:\n\n"
                        + ("- litellm/proxy/router_helper.py:42: route via llm_router instead of raw SDK call. " * 250)
                    ),
                }
                for i in range(4)
            ]
        )
        for budget in (DEFAULT_TOKEN_BUDGET, 600, 250):
            with self.subTest(budget=budget):
                block = format_few_shot_examples(huge_cases[:3], max_tokens=budget)
                self.assertTrue(block)
                self.assertLessEqual(estimate_tokens(block), budget)
                self.assertIn("reference examples of maintainer tone", block.lower())
                self.assertIn("do not copy", block.lower())
                self.assertIn("Example 1:", block)


class FailOpenAndCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_examples_cache()

    def tearDown(self) -> None:
        reset_examples_cache()

    def test_missing_env_fails_open_with_warning(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertLogs("aria.pr_review.review_examples", level=logging.WARNING) as cm:
                result = build_few_shot_prompt(ExampleQuery(kind=KIND_PR_REVIEW, title="test"))
        self.assertEqual(result, "")
        self.assertTrue(any("LENS_ADMIN_TOKEN" in msg for msg in cm.output))

    def test_lens_timeout_and_http_error_fail_open_without_leaking_token(self) -> None:
        secret_token = "lens-admin-super-secret-token-xyz987"

        def fail_timeout(_req, timeout=None):
            raise TimeoutError("timed out")

        with self.assertLogs("aria.pr_review.review_examples", level=logging.WARNING) as cm_timeout:
            res_timeout = fetch_lens_dataset(
                lens_url="https://lens-f7cz.onrender.com",
                admin_token=secret_token,
                opener=fail_timeout,
            )
        self.assertIsNone(res_timeout)
        self.assertFalse(any(secret_token in msg for msg in cm_timeout.output))

        def fail_http(req, timeout=None):
            raise HTTPError(req.full_url, 503, "Service Unavailable", {}, io.BytesIO(b"down"))

        with self.assertLogs("aria.pr_review.review_examples", level=logging.WARNING) as cm_http:
            res_http = fetch_lens_dataset(
                lens_url="https://lens-f7cz.onrender.com",
                admin_token=secret_token,
                opener=fail_http,
            )
        self.assertIsNone(res_http)
        self.assertTrue(any("503" in msg for msg in cm_http.output))
        self.assertFalse(any(secret_token in msg for msg in cm_http.output))

        def fail_url(_req, timeout=None):
            raise URLError("connection refused")

        with self.assertLogs("aria.pr_review.review_examples", level=logging.WARNING):
            res_url = fetch_lens_dataset(
                lens_url="https://lens-f7cz.onrender.com",
                admin_token=secret_token,
                opener=fail_url,
            )
        self.assertIsNone(res_url)

    def test_ttl_cache_reuses_within_ttl_and_refreshes_after_expiry(self) -> None:
        now = [1000.0]
        seen_requests: list[tuple[str, str]] = []
        payload = json.dumps(_sample_lens_dataset())

        def fake_opener(req, timeout=None):
            seen_requests.append((req.full_url, req.get_header("Authorization") or ""))
            return _FakeHTTPResponse(payload)

        cache = ReviewExampleCache(ttl_seconds=3600.0, clock=lambda: now[0])
        train_ds_id = "train-dataset-1111"
        with mock.patch.dict(os.environ, {"LENS_TRAIN_DATASET_ID": train_ds_id}):
            first = cache.get(
                lens_url="https://lens-f7cz.onrender.com/",
                admin_token="tok-abc",
                opener=fake_opener,
            )
            self.assertGreater(len(first), 0)
            self.assertEqual(len(seen_requests), 1)
            self.assertEqual(
                seen_requests[0][0],
                f"https://lens-f7cz.onrender.com/lens/admin/datasets/{train_ds_id}",
            )
            self.assertEqual(seen_requests[0][1], "Bearer tok-abc")

            # Within 1h TTL -> served from memory cache without another HTTP call.
            now[0] += 1800.0
            second = cache.get(
                lens_url="https://lens-f7cz.onrender.com/",
                admin_token="tok-abc",
                opener=fake_opener,
            )
            self.assertEqual(second, first)
            self.assertEqual(len(seen_requests), 1)

            # Past 1h TTL -> refreshes latest revision.
            now[0] += 1801.0
            cache.get(
                lens_url="https://lens-f7cz.onrender.com/",
                admin_token="tok-abc",
                opener=fake_opener,
            )
            self.assertEqual(len(seen_requests), 2)

    def test_404_on_dataset_id_falls_back_to_name_lookup(self) -> None:
        dataset = _sample_lens_dataset()
        dataset["id"] = "new-uuid-999"
        calls: list[str] = []

        def fake_opener(req, timeout=None):
            calls.append(req.full_url)
            if req.full_url.endswith("/lens/admin/datasets/stale-train-id"):
                raise HTTPError(req.full_url, 404, "Not Found", {}, io.BytesIO(b"not found"))
            if req.full_url.endswith("/lens/admin/datasets"):
                return _FakeHTTPResponse(json.dumps([{"id": "new-uuid-999", "name": "aria-train", "revision": 11}]))
            if req.full_url.endswith("/lens/admin/datasets/new-uuid-999"):
                return _FakeHTTPResponse(json.dumps(dataset))
            raise AssertionError(f"Unexpected URL: {req.full_url}")

        with self.assertLogs("aria.pr_review.review_examples", level=logging.WARNING):
            loaded = fetch_lens_dataset(
                lens_url="https://lens-f7cz.onrender.com",
                admin_token="tok-abc",
                dataset_id="stale-train-id",
                dataset_name="aria-train",
                opener=fake_opener,
            )
        self.assertIsNotNone(loaded)
        assert loaded is not None
        self.assertGreater(len(loaded), 0)
        self.assertEqual(len(calls), 3)


class FenceTolerantJsonParsingTests(unittest.TestCase):
    def test_parse_json_object_tolerant_handles_raw_fenced_and_wrapped_json(self) -> None:
        cases = [
            '{"intent": "other", "pr_numbers": [], "specific_asks": [], "reason": "thanks"}',
            '```json\n{"intent": "re_review", "pr_numbers": [123], "specific_asks": [], "reason": "recheck"}\n```',
            '```JSON\n{"items": [{"id": 1, "status": "resolved", "note": "fixed"}]}\n```',
            '```\n{"intent": "question", "pr_numbers": [42]}\n```',
            'Here is the JSON output:\n```json\n{"intent": "other", "pr_numbers": []}\n```\nDone!',
            '```json\n{"items": [{"id": 1, "status": "remaining", "note": "unclosed fence"}]}',
            'Result: {"intent": "other", "pr_numbers": []} (extra {not valid json})',
        ]
        for raw in cases:
            with self.subTest(raw=raw[:50]):
                parsed = parse_json_object_tolerant(raw)
                self.assertIsInstance(parsed, dict)

        self.assertIsNone(parse_json_object_tolerant(""))
        self.assertIsNone(parse_json_object_tolerant("not json at all"))
        self.assertIsNone(parse_json_object_tolerant("[1, 2, 3]"))

    def test_planner_and_recheck_parse_fenced_json_and_prompts_forbid_fences(self) -> None:
        self.assertIn("NO markdown code fences", _PLAN_SYSTEM_PROMPT)
        self.assertIn("NO markdown code fences", _RISK_PLAN_PROMPT)
        self.assertIn("NO markdown code fences", _RECHECK_SYSTEM_PROMPT)

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_config(Path(tmp) / "state.db", review_classify=True)
            fenced_plan = (
                '```json\n'
                '{"intent": "re_review", "pr_numbers": [55100], "specific_asks": ["verify router"], "reason": "pushed fix"}\n'
                '```'
            )
            plan = plan_review_request(
                cfg,
                {
                    "id": "880000000000000001",
                    "author": {"id": CONTRIBUTOR_ID, "bot": False},
                    "content": "pushed a fix for https://github.com/BerriAI/litellm/pull/55100",
                },
                complete_fn=lambda *_a, **_kw: fenced_plan,
            )
            self.assertEqual(plan.intent, "re_review")
            self.assertEqual(plan.source, "fast_llm")
            self.assertEqual(plan.pr_numbers, (55100,))
            self.assertEqual(plan.specific_asks, ("verify router",))

            fenced_risk = (
                'Here is the map:\n```json\n'
                '{"pr_type": ["proxy_route"], "checks_required": ["sdk_without_proxy"], '
                '"changed_public_symbols": ["summarize"], "sibling_dirs": [], "inverse_paths_hint": []}\n'
                '```'
            )
            risk_map = plan_pr_risk_map(
                cfg,
                title="feat(proxy): add summarize endpoint",
                files=[{"filename": "litellm/proxy/summarize.py", "status": "added", "patch": "@@ -0,0 +1,5 @@\n+def summarize(): pass"}],
                pr_number=55100,
                complete_fn=lambda *_a, **_kw: fenced_risk,
            )
            self.assertEqual(risk_map["source"], "haiku+deterministic")
            self.assertIn("sdk_without_proxy", risk_map["checks_required"])

        fenced_recheck = (
            '```json\n'
            '{"items": [{"id": 1, "status": "resolved", "note": "now calls llm_router.acompletion"}]}\n'
            '```'
        )
        parsed = parse_recheck_response(
            fenced_recheck,
            [{"id": 1, "path": "litellm/proxy/summarize.py", "line": 10, "summary": "use llm_router"}],
        )
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(len(parsed["resolved"]), 1)
        self.assertEqual(len(parsed["remaining"]), 0)


class PromptInjectionAcrossPathsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.examples = parse_dataset_cases(_sample_lens_dataset())

    def test_planner_compose_recheck_and_followup_inject_same_kind_examples(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_config(Path(tmp) / "state.db", review_classify=True)
            store = Store(Path(tmp) / "state.db")

            with mock.patch.object(review_examples._DEFAULT_CACHE, "get", return_value=self.examples):
                # 1. Planner path
                planner_msgs: list[list[dict]] = []

                def fake_planner(_model, messages, **_kw):
                    planner_msgs.append(messages)
                    return '{"intent": "review", "pr_numbers": [55100], "specific_asks": [], "reason": "pr link"}'

                plan_review_request(
                    cfg,
                    {
                        "id": "880000000000000002",
                        "author": {"id": CONTRIBUTOR_ID, "bot": False},
                        "content": "please review https://github.com/BerriAI/litellm/pull/55100",
                    },
                    complete_fn=fake_planner,
                )
                self.assertEqual(len(planner_msgs), 1)
                planner_user = planner_msgs[0][1]["content"]
                self.assertIn("REFERENCE EXAMPLES FROM PAST MAINTAINER REVIEWS", planner_user)
                self.assertIn("pure thanks acknowledgment", planner_user)
                self.assertNotIn("UI_TEAM_ID", planner_user)  # pr_review case must not leak into planner

                # 2. Recheck path
                recheck_msgs: list[list[dict]] = []

                def fake_recheck(messages):
                    recheck_msgs.append(messages)
                    return '{"items": [{"id": 1, "status": "resolved", "note": "fixed"}]}'

                evaluate_recheck_llm(
                    cfg,
                    repository="BerriAI/litellm",
                    number=50201,
                    base_sha=SHA_1,
                    head_sha=SHA_2,
                    raised_issues=[
                        {
                            "id": 1,
                            "path": "litellm/proxy/summarize_endpoints.py",
                            "line": 41,
                            "summary": "use llm_router.acompletion",
                        }
                    ],
                    diff_context={
                        "hunks": [
                            {
                                "path": "litellm/proxy/summarize_endpoints.py",
                                "diff": "+ await llm_router.acompletion(model=model, messages=msgs)",
                            }
                        ]
                    },
                    complete=fake_recheck,
                )
                self.assertEqual(len(recheck_msgs), 1)
                recheck_user = recheck_msgs[0][1]["content"]
                self.assertIn("REFERENCE EXAMPLES FROM PAST MAINTAINER REVIEWS", recheck_user)
                self.assertIn("switched to llm_router.acompletion", recheck_user)
                self.assertNotIn("pure thanks acknowledgment", recheck_user)

                # 3. Compose (pr_review) path
                compose_msgs: list[list[dict]] = []

                def fake_compose(_model, messages, **_kw):
                    compose_msgs.append(messages)
                    return "Thank you for the PR! A couple of updates before a maintainer can take it:\n- litellm/proxy/summarize_endpoints.py:41: route through llm_router."

                plan = ReviewPlan(
                    intent="review",
                    pr_numbers=(50201,),
                    specific_asks=(),
                    should_act=True,
                    reason="explicit",
                    model_id="test",
                    source="heuristic",
                )
                compose_consolidated_review(
                    cfg,
                    plan,
                    [
                        PRReviewOutcome(
                            number=50201,
                            status="reviewed",
                            title="feat(proxy): add summarize endpoint",
                            verdict="needs work",
                            bullets=("litellm/proxy/summarize_endpoints.py:41: route through llm_router",),
                            findings=[{"path": "litellm/proxy/summarize_endpoints.py", "line": 41}],
                        )
                    ],
                    complete_fn=fake_compose,
                )
                self.assertEqual(len(compose_msgs), 1)
                compose_user = compose_msgs[0][1]["content"]
                self.assertIn("REFERENCE EXAMPLES FROM PAST MAINTAINER REVIEWS", compose_user)
                self.assertIn("bypasses llm_router", compose_user)

                # 4. Thread follow-up path
                seen_followup_prompts: list[str] = []

                def fake_sdk(ctx, prompt, _cfg):
                    seen_followup_prompts.append(prompt)
                    ctx.posted_ids.append("9990001")
                    return review_agent.AgentResult("Using llm_router keeps retries and spend tracking.")

                with mock.patch.object(review_agent, "_run_sdk_session", side_effect=fake_sdk):
                    review_agent.run_review_session(
                        cfg,
                        store,
                        50201,
                        THREAD_ID,
                        mode="followup",
                        history="someone: why is calling litellm.acompletion directly in summarize_endpoints.py a bug?",
                    )
                self.assertEqual(len(seen_followup_prompts), 1)
                self.assertIn("REFERENCE EXAMPLES FROM PAST MAINTAINER REVIEWS", seen_followup_prompts[0])
                self.assertIn("deployment routing", seen_followup_prompts[0])

                # 5. PR review examples go in the first prompt (see test_review_cache_prefix); the
                #    per-call hook never appends them, or every turn would miss the prompt cache.
                class _BaseHooks:
                    pass

                fake_sdk_mod = SimpleNamespace(RunHooks=_BaseHooks)
                ctx = review_agent.ReviewContext(config=cfg, store=store, number=50201, thread_id=THREAD_ID, mode="review")
                ctx.snapshot = Snapshot(
                    number=50201,
                    title="feat(proxy): add summarize helper endpoint",
                    head_sha=SHA_1,
                    draft=False,
                    merged=False,
                    state="open",
                    mergeable=True,
                    mergeable_state="clean",
                    author_login="dev",
                    author_id=1,
                    base_sha=SHA_2,
                    reviews=[],
                    comments=[],
                    threads=[],
                    check_runs=[],
                    combined_state=None,
                )
                ctx.files = [
                    {
                        "filename": "litellm/proxy/summarize_endpoints.py",
                        "status": "added",
                        "patch": "@@ -1,2 +1,4 @@\n+await litellm.acompletion(model=model, messages=msgs)",
                    }
                ]
                hooks = review_agent._usage_hooks(fake_sdk_mod, ctx, 0, active_model="test", max_turns=10)
                turn2_items: list[dict] = [{"role": "user", "content": "Review PR #50200"}]
                asyncio.run(hooks.on_llm_start(None, None, "sys", turn2_items))
                self.assertEqual(turn2_items, [{"role": "user", "content": "Review PR #50200"}])
                block = review_agent._build_session_examples_block(ctx, mode="review")
                self.assertIn("REFERENCE EXAMPLES FROM PAST MAINTAINER REVIEWS", block)
                self.assertIn("bypasses llm_router", block)


class ThreadNoReReviewAndDistilledLessonsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "state.db"
        self.config = _make_config(self.db_path)
        self.store = Store(self.db_path)
        self.store.save_review_thread(
            repository="BerriAI/litellm",
            number=55200,
            channel_id=REVIEW_CHANNEL_ID,
            message_id="1576292666428100001",
            thread_id=THREAD_ID,
            created_at="2026-11-28T17:00:00+00:00",
        )
        self.store.mark_review_done(
            "BerriAI/litellm",
            55200,
            "2026-11-28T17:01:00+00:00",
            SHA_1,
            raised_issues=[{"id": 1, "path": "litellm/proxy/summarize.py", "line": 41, "summary": "use llm_router"}],
            verdict="needs work",
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_thanks_and_maintainer_fix_comments_never_trigger_rereview(self) -> None:
        quiet_messages = [
            {"id": "990000000000000001", "content": "thanks."},
            {"id": "990000000000000002", "content": "Thanks!"},
            {"id": "990000000000000003", "content": "thank you."},
            {"id": "990000000000000004", "content": f"<@{BOT_ID}> thanks.", "mentions": [{"id": BOT_ID, "bot": True}]},
            {"id": "990000000000000005", "content": "@aria thanks!"},
            {"id": "990000000000000006", "content": "got it, thanks!"},
            {"id": "990000000000000007", "content": "thanks for the review!"},
            {
                "id": "990000000000000008",
                "type": 19,
                "content": "thanks.",
                "message_reference": {"message_id": "1576292666428100002", "author_id": BOT_ID, "author_bot": True},
            },
            {"id": "990000000000000009", "content": "hey can you fix these comments ^"},
            {"id": "990000000000000010", "content": "hey can you also fix these comments ^"},
        ]
        for extra in quiet_messages:
            msg = {
                "channel_id": THREAD_ID,
                "parent_id": REVIEW_CHANNEL_ID,
                "is_thread": True,
                "author": {"id": CONTRIBUTOR_ID, "bot": False, "username": "contributor"},
                **extra,
            }
            with self.subTest(content=msg["content"]):
                self.assertIsNotNone(thread_message_skip_reason(self.config, msg))
                with (
                    mock.patch.object(review_job, "run_review_session") as mock_session,
                    mock.patch.object(review_job, "perform_review") as mock_review,
                    mock.patch.object(review_job, "acknowledge_message") as mock_ack,
                    mock.patch.object(review_recheck, "recheck_pr_issues") as mock_recheck,
                ):
                    pr_review_agent.handle_thread_followup(self.config, self.store, msg)
                    mock_session.assert_not_called()
                    mock_review.assert_not_called()
                    mock_ack.assert_not_called()
                    mock_recheck.assert_not_called()

                # Router prefilter must also drop these silently without calling Jev.
                with mock.patch.object(message_router, "decide") as mock_decide:
                    decision = message_router.classify_route(self.config, THREAD_ID, msg, store=self.store)
                self.assertEqual(decision.target, message_router.ROUTE_NONE)
                mock_decide.assert_not_called()

    def test_thanks_with_real_recheck_or_question_is_not_swallowed(self) -> None:
        self.assertTrue(is_thanks_or_ack("thanks."))
        self.assertTrue(is_thanks_or_ack("@aria thank you!"))
        self.assertTrue(is_contributor_instruction("hey can you fix these comments ^"))
        self.assertFalse(is_thanks_or_ack("thanks! pushed a fix, can you check again?"))
        self.assertFalse(is_thanks_or_ack("thanks! why did you flag line 41?"))
        self.assertFalse(is_thanks_or_ack("thanks, fixed it!"))

    def test_distilled_guidelines_sdk_router_bypass_tone_and_hard_md_rule(self) -> None:
        standards = load_review_standards()
        self.assertIn("bypass `llm_router`", standards)
        self.assertIn("router_bypass_signals", review_agent.SYSTEM_PROMPT)
        self.assertIn("Thank you for the PR!", review_agent.SYSTEM_PROMPT)
        self.assertIn("doesn't meet standards", review_agent.SYSTEM_PROMPT)

        # Router bypass deterministic signal fires on proxy direct litellm.acompletion calls.
        patch = "@@ -10,2 +10,5 @@ async def handle():\n+    return await litellm.acompletion(model=model, messages=msgs)\n"
        bypass_hits = scan_patch_router_bypass_signals("litellm/proxy/summarize.py", patch)
        self.assertEqual(len(bypass_hits), 1)
        self.assertIn("llm_router", bypass_hits[0]["note"])
        signals = analyze_pr_files([{"filename": "litellm/proxy/summarize.py", "status": "modified", "patch": patch}])
        self.assertTrue(signals["router_bypass_signals"])

        # Rendered review opens with warm thank-you and never outputs "doesn't meet standards".
        rendered = render_review("doesn't meet our standards", ["litellm/proxy/summarize.py:11: route via llm_router"])
        self.assertTrue(rendered.startswith("Thank you for the PR!"))
        self.assertNotIn("doesn't meet", rendered.lower())

        # Existing .md hard-blocking rule remains unchanged with zero exemptions.
        md_hits = scan_md_files([{"filename": "AGENTS.md", "status": "modified"}, {"filename": "docs/a.md", "status": "added"}])
        self.assertEqual([h["path"] for h in md_hits], ["AGENTS.md", "docs/a.md"])


if __name__ == "__main__":
    unittest.main()
