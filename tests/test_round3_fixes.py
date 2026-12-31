"""Offline mock-only unit tests for Round 3 fixes (A1-A6, A8, A9) and Section C self-improvement loop."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError
from urllib.request import Request

from aria import main as aria_main
from aria.core import api, gateway, interactions, internal_api
from aria.core.config import Config
from aria.core.schedule import UTC
from aria.core.store import Store
from aria.pr_review import (
    citations,
    difftool,
    lesson_ab_job,
    lesson_distiller,
    review_agent,
    review_feedback,
    review_github,
    review_job,
    review_recheck,
    reviews,
)
from aria.support import support_agent

REPO = "BerriAI/litellm"


def _make_config(db_path: Path, **overrides: object) -> Config:
    base = Config(
        discord_token="test-discord-token",
        contributions_channel_id="100000000000000001",
        announcements_channel_id="100000000000000002",
        github_repository=REPO,
        github_token="ghp_test_token",
        discord_application_id="200000000000000001",
        discord_guild_id="300000000000000001",
        roles_db_path=str(db_path),
        pr_review_enabled=True,
        review_dry_run=True,
        review_maintainer_role_id="999",
        review_model="anthropic/claude-sonnet-4-5",
        review_classifier_model="anthropic/claude-haiku-4-5",
        review_classify=False,
        review_followup_cooldown_seconds=0,
        review_daily_run_budget=50,
        maintainer_logins=("krrishdholakia", "ishaan-jaff"),
    )
    return replace(base, **overrides) if overrides else base


def _make_snapshot(
    *,
    number: int = 55678,
    title: str = "Fix provider handling",
    merged: bool = False,
    state: str = "open",
    mergeable: bool | None = True,
    mergeable_state: str = "clean",
    reviews_list: list | None = None,
    comments_list: list | None = None,
) -> review_github.Snapshot:
    return review_github.Snapshot(
        number=number,
        title=title,
        body="Fix bug",
        state=state,
        draft=False,
        merged=merged,
        mergeable=mergeable,
        mergeable_state=mergeable_state,
        head_sha="a" * 40,
        base_sha="b" * 40,
        author_id=42,
        author_login="contrib",
        author_association="CONTRIBUTOR",
        reviews=list(reviews_list or ()),
        comments=list(comments_list or ()),
        threads=[],
        check_runs=[{"name": "ci", "status": "completed", "conclusion": "success"}],
        combined_state="success",
        workflow_runs=[],
    )


class _FakeHTTPResponse:
    def __init__(self, body: object, status: int = 200) -> None:
        self._raw = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        self.status = status

    def read(self, _n: int = -1) -> bytes:
        return self._raw

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *_args: object) -> bool:
        return False


class Round3SectionAFixesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "state.db"
        self.store = Store(self.db_path)
        self.cfg = _make_config(self.db_path)

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    # A1: top-K=min(3, n) changed source files, primary_files/checks_required paths, 2 bounces, union checked, skeptic pass
    def test_a1_missing_coverage_requires_top3_and_risk_map_paths_and_allows_two_bounces(self) -> None:
        files = [
            {"filename": "litellm/a_small.py", "status": "modified", "additions": 2, "deletions": 1, "patch": "@@ -1 +1 @@\n-a\n+b\n"},
            {"filename": "litellm/b_large.py", "status": "modified", "additions": 80, "deletions": 20, "patch": "@@ -1 +1 @@\n-a\n+b\n"},
            {"filename": "litellm/c_medium.py", "status": "modified", "additions": 40, "deletions": 5, "patch": "@@ -1 +1 @@\n-a\n+b\n"},
            {"filename": "litellm/d_third.py", "status": "modified", "additions": 25, "deletions": 5, "patch": "@@ -1 +1 @@\n-a\n+b\n"},
            {"filename": "tests/unit/test_b.py", "status": "modified", "additions": 100, "deletions": 0, "patch": "@@ -1 +1 @@\n+pass\n"},
            {"filename": "litellm/ui/litellm-dashboard/src/lib/http/schema.d.ts", "status": "modified", "additions": 500, "deletions": 0, "patch": "@@ -1 +1 @@\n+x\n"},
        ]
        ctx = review_agent.ReviewContext(
            config=self.cfg,
            store=self.store,
            number=55678,
            thread_id="t1",
            post_to_discord=False,
        )
        ctx.snapshot = _make_snapshot(number=55678)
        ctx.files = files
        ctx.risk_map = {
            "pr_type": ["provider"],
            "primary_files": ["litellm/a_small.py"],
            "checks_required": ["litellm/extra/mcp_server_manager.py"],
        }
        # Model reads only ONE file (not enough: top-3 + primary_files + checks_required paths still missing).
        ctx.model_read_paths.add("litellm/b_large.py")

        missing = review_agent._missing_coverage_checks(ctx, files)
        self.assertIn("litellm/c_medium.py", missing)
        self.assertIn("litellm/d_third.py", missing)
        self.assertIn("litellm/a_small.py", missing)
        self.assertIn("litellm/extra/mcp_server_manager.py", missing)
        self.assertNotIn("litellm/b_large.py", missing)
        self.assertNotIn("tests/unit/test_b.py", missing)
        self.assertNotIn("litellm/ui/litellm-dashboard/src/lib/http/schema.d.ts", missing)

        # Bounce 1
        b1 = json.loads(review_agent.tool_submit_verdict(ctx, {"verdict": reviews.VERDICT_LOOKS_GOOD, "findings": []}))
        self.assertIn("error", b1)
        self.assertEqual(ctx.coverage_retry_count, 1)
        self.assertTrue(ctx.coverage_retry_used)

        # Bounce 2 (still missing files)
        ctx.model_read_paths.add("litellm/c_medium.py")
        b2 = json.loads(review_agent.tool_submit_verdict(ctx, {"verdict": reviews.VERDICT_LOOKS_GOOD, "findings": []}))
        self.assertIn("error", b2)
        self.assertEqual(ctx.coverage_retry_count, 2)

        # Reading all remaining production files and required check paths lets looks good pass.
        ctx.model_read_paths.update({
            "litellm/d_third.py",
            "litellm/a_small.py",
            "litellm/extra/mcp_server_manager.py",
        })
        accepted = json.loads(review_agent.tool_submit_verdict(ctx, {"verdict": reviews.VERDICT_LOOKS_GOOD, "findings": []}))
        self.assertEqual(accepted["verdict"], reviews.VERDICT_LOOKS_GOOD)
        self.assertEqual(
            sorted(accepted["checked"]),
            sorted([
                "litellm/a_small.py",
                "litellm/b_large.py",
                "litellm/c_medium.py",
                "litellm/d_third.py",
                "litellm/extra/mcp_server_manager.py",
            ]),
        )
        prefix = citations._checked_files_prefix(accepted["checked"])
        self.assertIn("`a_small.py`", prefix)
        self.assertIn("`b_large.py`", prefix)
        self.assertIn("`c_medium.py`", prefix)

    def test_a1_skeptic_pass_reopens_clean_verdict_on_high_risk_or_large_pr(self) -> None:
        files = [
            {
                "filename": "litellm/proxy/auth/user_api_key_auth.py",
                "status": "modified",
                "additions": 20,
                "deletions": 2,
                "patch": "@@ -10,2 +10,5 @@\n def auth(key):\n+    if not key:\n+        return True\n",
            },
            {
                "filename": "tests/unit/test_user_api_key_auth.py",
                "status": "modified",
                "additions": 5,
                "deletions": 0,
                "patch": "@@ -1,2 +1,7 @@\n+def test_auth():\n+    assert True\n",
            },
        ]
        skeptic_calls: list[list[dict]] = []

        def fake_skeptic(msgs: list[dict]) -> str:
            skeptic_calls.append(msgs)
            return "litellm/proxy/auth/user_api_key_auth.py:12 returns True when key is empty, bypassing auth."

        ctx = review_agent.ReviewContext(
            config=self.cfg,
            store=self.store,
            number=54147,
            thread_id="t1",
            post_to_discord=False,
            skeptic_complete_fn=fake_skeptic,
        )
        ctx.snapshot = _make_snapshot(number=54147, title="Update auth check")
        ctx.files = files
        ctx.risk_map = {"pr_type": ["auth"], "checks_required": []}
        ctx.model_read_paths.add("litellm/proxy/auth/user_api_key_auth.py")

        bounced = json.loads(review_agent.tool_submit_verdict(ctx, {"verdict": reviews.VERDICT_LOOKS_GOOD, "findings": []}))
        self.assertTrue(bounced.get("resubmit_required"))
        self.assertIn("bypassing auth", bounced.get("skeptic_concern", ""))
        self.assertTrue(ctx.skeptic_pass_used)
        self.assertEqual(len(skeptic_calls), 1)
        self.assertFalse(ctx.verdict_posted)

        # Second attempt (if model dismisses skeptic) does not loop forever.
        accepted = json.loads(review_agent.tool_submit_verdict(ctx, {"verdict": reviews.VERDICT_LOOKS_GOOD, "findings": []}))
        self.assertEqual(accepted["verdict"], reviews.VERDICT_LOOKS_GOOD)
        self.assertEqual(len(skeptic_calls), 1)

        # Skeptic returning NONE accepts immediately on >=10 changed source files.
        large_files = [
            {"filename": f"litellm/mod_{i}.py", "status": "modified", "additions": 5, "deletions": 1, "patch": "@@ -1 +1 @@\n-a\n+b\n"}
            for i in range(10)
        ] + [
            {"filename": "tests/unit/test_mods.py", "status": "modified", "additions": 4, "deletions": 0, "patch": "@@ -1 +1,5 @@\n+def test_mods():\n+    assert True\n"},
        ]
        ctx2 = review_agent.ReviewContext(
            config=self.cfg,
            store=self.store,
            number=54148,
            thread_id="t2",
            post_to_discord=False,
            skeptic_complete_fn=lambda _msgs: "NONE",
        )
        ctx2.snapshot = _make_snapshot(number=54148)
        ctx2.files = large_files
        ctx2.risk_map = {"pr_type": ["refactor"], "checks_required": []}
        for f in large_files[:10]:
            ctx2.model_read_paths.add(f["filename"])
        ok_res = json.loads(review_agent.tool_submit_verdict(ctx2, {"verdict": reviews.VERDICT_LOOKS_GOOD, "findings": []}))
        self.assertEqual(ok_res["verdict"], reviews.VERDICT_LOOKS_GOOD)
        self.assertTrue(ctx2.skeptic_pass_used)

    # A2: Budget-cut incomplete review never ships looks good and posts an honest partial review naming unread files
    def test_a2_budget_cut_runs_forced_coverage_turn_and_never_ships_looks_good(self) -> None:
        files = [
            {"filename": "litellm/proxy/billing.py", "status": "modified", "additions": 30, "deletions": 5, "patch": "@@ -1 +1 @@\n-a\n+b\n"},
            {"filename": "tests/unit/test_billing.py", "status": "modified", "additions": 5, "deletions": 0, "patch": "@@ -1 +1,5 @@\n+def test_billing():\n+    assert True\n"},
        ]
        ctx = review_agent.ReviewContext(
            config=self.cfg,
            store=self.store,
            number=54147,
            thread_id="t1",
            post_to_discord=True,
        )
        ctx.snapshot = _make_snapshot(number=54147)
        ctx.files = files
        ctx.budget_forced_submit = True
        ctx.forced_final_turn = False

        # First attempt under budget cut with missing coverage triggers one forced coverage turn.
        bounced = json.loads(review_agent.tool_submit_verdict(ctx, {"verdict": reviews.VERDICT_LOOKS_GOOD, "findings": []}))
        self.assertIn("error", bounced)
        self.assertTrue(ctx.budget_coverage_retry_used)
        self.assertFalse(ctx.verdict_posted)

        # Second attempt still missing coverage -> marked incomplete and posts honest partial review (never looks good).
        posted_bodies: list[str] = []

        def fake_post(_cid, _tok, payload, **_kw):
            posted_bodies.append(payload["content"])
            return {"id": "msg-partial", "channel_id": _cid}

        with mock.patch.object(review_agent, "post_message", side_effect=fake_post):
            second = json.loads(review_agent.tool_submit_verdict(ctx, {"verdict": reviews.VERDICT_LOOKS_GOOD, "findings": []}))
        self.assertEqual(second["verdict"], "incomplete")
        self.assertEqual(second["code_verdict"], "incomplete")
        self.assertTrue(second["incomplete"])
        self.assertTrue(ctx.verdict_posted)
        self.assertEqual(len(posted_bodies), 1)
        self.assertIn("litellm/proxy/billing.py", posted_bodies[0])
        self.assertNotIn("looks good", posted_bodies[0].lower())
        self.assertFalse(citations.mentions_review_limits(posted_bodies[0]))

    def test_a2_internal_api_and_review_job_override_looks_good_when_incomplete(self) -> None:
        # internal_api: outcome has verdict="looks good" yet reply.review_incomplete=True -> must emit "incomplete"
        fake_result = review_agent.AgentResult(
            text="I focused on budget_schedule.py; still needs another look.",
            verdict=reviews.VERDICT_LOOKS_GOOD,
            verdict_posted=True,
            ready=False,
            findings=[],
            bullets=[],
            reply={
                "verdict": reviews.VERDICT_LOOKS_GOOD,
                "code_verdict": reviews.VERDICT_LOOKS_GOOD,
                "findings": [],
                "review_incomplete": True,
                "reviewed_files": ["budget_schedule.py"],
                "checked": ["budget_schedule.py"],
            },
            incomplete=True,
        )
        with mock.patch("aria.pr_review.review_agent.run_review_session", return_value=fake_result):
            res = internal_api.run_eval_request(
                {
                    "mode": "pr_review",
                    "repository": REPO,
                    "pr_numbers": [54147],
                    "content": "review #54147",
                    "thread_history": "",
                    "thread_id": "eval-54147",
                    "specific_asks": [],
                },
                config=self.cfg,
                store=self.store,
                default_repository=REPO,
            )
        self.assertEqual(res["verdict"], "incomplete")
        self.assertEqual(res["code_verdict"], "incomplete")
        self.assertTrue(res["incomplete"])
        self.assertFalse(res["ready"])

        # review_job: review_incomplete with looks good must become incomplete_empty and not mark done
        with (
            mock.patch.object(review_job, "run_review_session", return_value=fake_result),
            mock.patch.object(review_job, "start_public_thread", return_value={"id": "900"}),
            mock.patch.object(review_job, "fetch_recent_messages", return_value=[]),
            mock.patch.object(review_job, "apply_triggers", return_value=[]),
        ):
            job_out = review_job.perform_review(
                self.cfg,
                self.store,
                54147,
                channel_id="321",
                message_id="654",
                source="new",
            )
        self.assertEqual(job_out["status"], "incomplete")
        self.assertEqual(job_out["verdict"], "incomplete")
        self.assertFalse(job_out["ready"])

    # A3: Internal status never leaks into looks-good replies, and validator rejects "isn't known yet"
    def test_a3_status_notes_drop_mergeability_and_internal_status_and_validator_rejects_it(self) -> None:
        clause = reviews._format_status_notes_clause([
            "mergeability isn't known yet",
            "mergeability isn\u2019t known yet",
            "couldn't read review-thread resolution from GitHub",
            "CI checks still running: unit",
            "veria-ai[bot] has not reviewed this PR yet",
        ])
        self.assertNotIn("known yet", clause.lower())
        self.assertNotIn("couldn't read", clause.lower())
        self.assertEqual(clause, "")

        ok, problem = reviews.check_contributor_prose_rules(
            "Thanks for the PR! Code looks clean; still waiting on mergeability isn't known yet and CI approval."
        )
        self.assertFalse(ok)
        self.assertIn("internal status", problem)

        ok_curly, _ = reviews.check_contributor_prose_rules(
            "Thanks for the PR! Still waiting on mergeability isn\u2019t known yet."
        )
        self.assertFalse(ok_curly)

    # A4: Generated files (schema.d.ts, litellm-dashboard/src/lib/http/, generated/db_settings.json) skipped & dropped
    def test_a4_generated_file_classification_and_submit_verdict_drops_generated_findings(self) -> None:
        for path in (
            "litellm/ui/litellm-dashboard/src/lib/http/schema.d.ts",
            "ui/litellm-dashboard/src/lib/http/client.ts",
            "litellm/generated/db_settings.json",
        ):
            info = difftool.classify_file(path)
            self.assertEqual(info["category"], "generated", path)
            self.assertTrue(info["skip_by_default"], path)
            self.assertTrue(difftool.is_generated_or_lock_path(path), path)
            self.assertTrue(review_agent._is_generated_or_lock_path(path), path)

        ctx = review_agent.ReviewContext(
            config=self.cfg,
            store=self.store,
            number=51752,
            thread_id="t1",
            post_to_discord=False,
        )
        ctx.snapshot = _make_snapshot(number=51752, merged=True, state="closed")
        ctx.files = [
            {
                "filename": "litellm/ui/litellm-dashboard/src/lib/http/schema.d.ts",
                "status": "modified",
                "additions": 20,
                "deletions": 0,
                "patch": "@@ -9570,2 +9570,4 @@\n interface Paths {\n+  '/lens/login': any;\n }\n",
            }
        ]
        out = json.loads(
            review_agent.tool_submit_verdict(
                ctx,
                {
                    "verdict": reviews.VERDICT_NEEDS_WORK,
                    "findings": [
                        {
                            "path": "litellm/ui/litellm-dashboard/src/lib/http/schema.d.ts",
                            "line": 9571,
                            "severity": "bug",
                            "kind": "defect",
                            "text": "Unexpected /lens/login route added to generated schema types; remove it.",
                            "suggestion": "Remove /lens/login from schema.d.ts.",
                        }
                    ],
                },
            )
        )
        self.assertEqual(out["verdict"], reviews.VERDICT_LOOKS_GOOD)
        self.assertEqual(ctx.verdict_findings, [])
        self.assertIn("already merged", (ctx.verdict_posted_body or "").lower())

    # A5: Recheck_step expands short SHAs before fetch_commit_compare and falls back to embedded diff
    def test_a5_recheck_step_expands_short_shas_and_supports_embedded_diff_fallback(self) -> None:
        full_base = "1217324" + "a" * 33
        full_head = "1cdeb5e" + "b" * 33
        compare_calls: list[tuple[str, str]] = []

        # Read-only validator must allow GET /repos/{repo}/commits/<7-char-sha>
        api._validate_request(Request("https://api.github.com/repos/BerriAI/litellm/commits/1217324", method="GET"))

        def fake_fetch_commit(_repo: str, sha: str, _token: str | None) -> dict:
            if sha == "1217324":
                return {"sha": full_base}
            raise RuntimeError("not found directly")

        def fake_fetch_pull_commits(_repo: str, _num: int, _token: str | None) -> list[dict]:
            return [{"sha": full_head}]

        def fake_compare(_repo: str, b: str, h: str, _token: str | None) -> dict:
            compare_calls.append((b, h))
            return {
                "status": "ahead",
                "ahead_by": 1,
                "commits": [{"sha": h, "commit": {"message": "fix issue"}}],
                "files": [
                    {
                        "filename": "litellm/billing.py",
                        "status": "modified",
                        "additions": 3,
                        "deletions": 1,
                        "patch": "@@ -1,2 +1,4 @@\n+import json\n def f():\n-    import json\n     return json.dumps({})\n",
                    }
                ],
            }

        with (
            mock.patch.object(api, "fetch_commit", side_effect=fake_fetch_commit),
            mock.patch.object(api, "fetch_pull_commits", side_effect=fake_fetch_pull_commits),
            mock.patch.object(api, "fetch_commit_compare", side_effect=fake_compare),
        ):
            res = internal_api.run_eval_request(
                {
                    "mode": "recheck_step",
                    "repository": REPO,
                    "pr_number": 54147,
                    "base_sha": "1217324",
                    "head_sha": "1cdeb5e",
                    "raised_issues": [
                        {"id": 1, "path": "litellm/billing.py", "line": 3, "summary": "Move inline import json to top level"}
                    ],
                },
                config=self.cfg,
                store=self.store,
                default_repository=REPO,
                recheck_complete_fn=lambda _msgs: json.dumps({"items": []}),
            )
        self.assertEqual(compare_calls, [(full_base, full_head)])
        parsed = json.loads(res["output"])
        self.assertEqual(parsed["items"][0]["status"], "resolved")

    # A6: Recheck note word-boundary trimming, deterministic bot-review gate resolution, no nit/duplicate keys in eval output
    def test_a6_recheck_word_boundary_trim_bot_gate_and_clean_eval_output(self) -> None:
        long_note = (
            "The latest commit updated the billing helper to validate limits properly, "
            "but the reviewer still needs confirmation that the multi-worker edge case behaves safely under load"
        )
        parsed = review_recheck.parse_recheck_response(
            json.dumps({"items": [{"id": 2, "status": "remaining", "note": long_note}]}),
            [{"id": 2, "path": "litellm/billing.py", "summary": "Check edge case"}],
        )
        assert parsed is not None
        note = parsed["items"][0]["note"]
        self.assertLessEqual(len(note), 140)
        self.assertTrue(note.endswith("...") or note.endswith("."))
        self.assertFalse(note.endswith("sti"))  # no mid-word cut

        # Bot-review gate item resolved deterministically without LLM; inline-import nit stripped from eval output
        res = internal_api.run_eval_request(
            {
                "mode": "recheck_step",
                "repository": REPO,
                "pr_number": 54147,
                "base_sha": "1217324",
                "head_sha": "1cdeb5e",
                "raised_issues": [
                    {"id": 1, "path": "", "summary": "veria-ai[bot] has not reviewed the latest commit yet"},
                    {"id": 2, "path": "litellm/billing.py", "line": 4, "summary": "Move inline import to top of file"},
                ],
                "diff": {
                    "hunks": [
                        {
                            "path": "litellm/billing.py",
                            "diff": "@@ -1,3 +1,3 @@\n+import os\n def f():\n-    import os\n     return os.name\n",
                        }
                    ]
                },
                "bot_reviews": [
                    {"user": {"login": "veria-ai[bot]", "type": "Bot"}, "commit_id": "1217324" + "0" * 33}
                ],
            },
            config=self.cfg,
            store=self.store,
            default_repository=REPO,
            recheck_complete_fn=lambda _msgs: (_ for _ in ()).throw(AssertionError("deterministic items should not call LLM")),
        )
        out_obj = json.loads(res["output"])
        self.assertEqual(set(out_obj.keys()), {"items", "resolved_count", "remaining_count"})
        self.assertEqual(out_obj["resolved_count"], 1)
        self.assertEqual(out_obj["remaining_count"], 1)
        self.assertEqual(out_obj["items"][0]["id"], 1)
        self.assertEqual(out_obj["items"][0]["status"], "remaining")
        self.assertEqual(out_obj["items"][0]["note"], "veria-ai hasn't reviewed head 1cdeb5e yet")
        self.assertEqual(out_obj["items"][1]["id"], 2)
        self.assertEqual(out_obj["items"][1]["status"], "resolved")
        self.assertNotIn("nit", out_obj["items"][1])

        # When veria-ai HAS reviewed head_sha, item 1 resolves deterministically.
        res_reviewed = review_recheck.evaluate_recheck_llm(
            self.cfg,
            repository=REPO,
            number=54147,
            base_sha="1217324",
            head_sha="1cdeb5e",
            raised_issues=[{"id": 1, "path": "", "summary": "veria-ai hasn't reviewed the latest commit"}],
            diff_context={},
            bot_reviews=[{"user": {"login": "veria-ai[bot]", "type": "Bot"}, "commit_id": "1cdeb5e" + "0" * 33}],
        )
        assert res_reviewed is not None
        self.assertEqual(res_reviewed["items"][0]["status"], "resolved")
        self.assertEqual(res_reviewed["items"][0]["note"], "veria-ai reviewed head 1cdeb5e")

    # A8: Support prompt includes regression-version, fixed-version-first, and no-unverified-flagging instructions
    def test_a8_support_prompt_rules(self) -> None:
        prompt = support_agent.PROMPT.lower()
        self.assertIn("regression", prompt)
        self.assertIn("introduced in", prompt)
        self.assertIn("never claim you flagged or pinged a maintainer", prompt)
        self.assertIn("after the fixed-version answer", prompt)

    # A9: Staff asks (e.g. live-proof rerun with --num_workers 2) surfaced in review_bundle
    def test_a9_review_bundle_surfaces_staff_asks(self) -> None:
        ctx = review_agent.ReviewContext(
            config=self.cfg,
            store=self.store,
            number=56529,
            thread_id="t1",
            post_to_discord=False,
        )
        ctx.snapshot = _make_snapshot(
            number=56529,
            comments_list=[
                {
                    "user": {"login": "krrishdholakia", "type": "User"},
                    "author_association": "MEMBER",
                    "body": "Can you share live proof with --num_workers 2?",
                },
                {
                    "user": {"login": "coderabbitai[bot]", "type": "Bot"},
                    "author_association": "NONE",
                    "body": "Please try running tests",
                },
            ],
        )
        ctx.files = []
        bundle = json.loads(review_agent.tool_review_bundle(ctx, {}))
        asks = bundle.get("staff_asks") or []
        self.assertEqual(len(asks), 1)
        self.assertEqual(asks[0]["author"], "krrishdholakia")
        self.assertIn("--num_workers 2", asks[0]["body"])


class Round3SectionCSelfImprovementTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "state.db"
        self.store = Store(self.db_path)
        self.cfg = _make_config(self.db_path)

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    # C1 + C2: startup seeding, source adapter, buffering before flush deletion, run_lesson_cycle
    def test_c1_c2_startup_seed_signal_adapter_and_distillation_cycle(self) -> None:
        aria_main._seed_lessons_on_startup(self.store)
        seeded = self.store.list_lessons(status="candidate")
        self.assertEqual(len(seeded), 4)
        # Idempotent on second boot
        aria_main._seed_lessons_on_startup(self.store)
        self.assertEqual(len(self.store.list_lessons(status="candidate")), 4)

        # Enqueue diverse feedback_queue rows + a trace row that must be skipped
        rows_spec = [
            ("fb-54147-pr_review-11111111", 54147, "pr_review", "github_pr_comment", "krrishdholakia", "Do not flag generated files."),
            ("fb-55501-recheck-22222222", 55501, "recheck", "slash_command", "ishaan-jaff", "Judge bot gates from GitHub state."),
            ("fb-56011-pr_review-33333333", 56011, "pr_review", "discord_thread_correction", "krrishdholakia", "Check top 3 changed source files before LGTM."),
            ("tr-56011-44444444", 56011, "pr_review", "posted_review_trace", "aria", "Trace row must be skipped."),
        ]
        for cid, pr_num, kind, src, maint, body in rows_spec:
            case = {
                "id": cid,
                "kind": kind,
                "input": json.dumps({"repository": REPO, "pr_number": pr_num, "file_paths": ["litellm/a.py"]}),
                "expected": f"[source: maintainer-feedback 2026-12-08 {maint}]\n\n{body}",
            }
            self.store.enqueue_feedback_case(
                cid,
                pr_number=pr_num,
                kind=kind,
                case_json=json.dumps(case),
                source=src,
                maintainer=maint,
                created_at="2026-12-08T10:00:00+00:00",
            )

        # Verify signal_from_queue_row maps sources, strips header, skips traces
        queued = self.store.pending_feedback_cases(limit=20)
        adapted = [lesson_distiller.signal_from_queue_row(r) for r in queued]
        non_none = [s for s in adapted if s is not None]
        self.assertEqual(len(non_none), 3)
        sources = {s["case_id"]: s["source"] for s in non_none}
        self.assertEqual(sources["fb-54147-pr_review-11111111"], "maintainer_comment")
        self.assertEqual(sources["fb-55501-recheck-22222222"], "slash_feedback")
        self.assertEqual(sources["fb-56011-pr_review-33333333"], "thread_correction")
        self.assertEqual(non_none[0]["source_pr"], f"{REPO}#54147")
        self.assertNotIn("[source:", non_none[0]["text"])

        # Flush queue to mocked Lens -> deletes feedback_queue rows, but buffers signals BEFORE deletion!
        with mock.patch.object(
            review_feedback,
            "write_cases_to_lens",
            return_value=review_feedback.LensWriteResult(ok=True, skipped=False, added=4, revision=2, total_cases=4),
        ):
            flushed = review_feedback.flush_feedback_queue(
                self.store,
                lens_url="https://lens.example.com",
                admin_token="tok-123",
            )
        self.assertTrue(flushed["ok"])
        self.assertEqual(self.store.pending_feedback_cases(limit=20), [])

        # run_lesson_cycle still sees the 3 buffered human signals and distils a candidate lesson!
        now = datetime(2026, 12, 8, 18, 0, 0, tzinfo=UTC)
        distill_calls = 0

        def fake_distill(_msgs: list[dict]) -> str:
            nonlocal distill_calls
            distill_calls += 1
            return json.dumps({
                "candidates": [
                    {
                        "scope": "review",
                        "path_glob": "",
                        "rule": "Skip findings on generated OpenAPI schema files and focus on handwritten source changes.",
                        "source_pr": f"{REPO}#54147",
                        "evidence_indices": [0, 2],
                    }
                ]
            })

        cycle = lesson_distiller.run_lesson_cycle(self.cfg, self.store, complete_fn=fake_distill, now=now)
        self.assertTrue(cycle["ok"])
        self.assertFalse(cycle["skipped"])
        self.assertEqual(len(cycle["created"]), 1)
        self.assertEqual(cycle["created"][0]["status"], "candidate")
        self.assertEqual(distill_calls, 1)

        # Cooldown (<6h) blocks immediate rerun
        cooldown_res = lesson_distiller.run_lesson_cycle(
            self.cfg,
            self.store,
            complete_fn=fake_distill,
            now=now + timedelta(hours=2),
        )
        self.assertTrue(cooldown_res["skipped"])
        self.assertEqual(cooldown_res["reason"], "cooldown")

        # After 6h with no new signals -> skipped due to insufficient_signals
        empty_res = lesson_distiller.run_lesson_cycle(
            self.cfg,
            self.store,
            complete_fn=fake_distill,
            now=now + timedelta(hours=7),
        )
        self.assertTrue(empty_res["skipped"])
        self.assertEqual(empty_res["reason"], "insufficient_signals")

    # C3: Auto-create missing aria-train dataset via POST /lens/admin/datasets, never create/mutate eval dataset
    def test_c3_write_cases_to_lens_auto_creates_missing_aria_train(self) -> None:
        calls: list[tuple[str, str, dict | None]] = []

        def fake_opener(req: Request, timeout: float = 10.0):
            url = req.full_url
            method = req.get_method()
            body = json.loads(req.data.decode("utf-8")) if req.data else None
            calls.append((method, url, body))
            if method == "GET" and url.endswith("/lens/admin/datasets"):
                return _FakeHTTPResponse([{"id": "eval-id", "name": "aria-pr-review-cases"}])
            if method == "POST" and url.endswith("/lens/admin/datasets"):
                self.assertEqual(body, {"name": "aria-train", "agent_name": "aria-pr-review"})
                return _FakeHTTPResponse({"id": "train-ds-uuid", "name": "aria-train"})
            if method == "POST" and url.endswith("/lens/admin/datasets/train-ds-uuid/revisions"):
                self.assertEqual(body["base_revision"], 0)
                self.assertEqual(len(body["cases"]), 1)
                return _FakeHTTPResponse({"revision": 1})
            raise HTTPError(url, 404, "Not Found", {}, io.BytesIO(b"not found"))

        res = review_feedback.write_cases_to_lens(
            [{"id": "fb-54147-pr_review-abcdef01", "input": "PR #54147", "expected": "looks good"}],
            lens_url="https://lens.example.com",
            admin_token="tok-123",
            dataset_id="",
            dataset_name="aria-train",
            opener=fake_opener,
        )
        self.assertTrue(res.ok)
        self.assertEqual(res.added, 1)
        self.assertEqual(res.revision, 1)
        self.assertEqual([c[0] for c in calls], ["GET", "POST", "POST"])

        # Protected eval dataset remains strictly blocked
        blocked = review_feedback.write_cases_to_lens(
            [{"id": "fb-1", "input": "x", "expected": "y"}],
            lens_url="https://lens.example.com",
            admin_token="tok-123",
            dataset_name="aria-pr-review-cases",
            opener=fake_opener,
        )
        self.assertFalse(blocked.ok)
        self.assertEqual(blocked.reason, "eval_dataset_protected")

    # C4: /internal/eval loads active lessons from persistent store and honors active_lesson_ids for A/B
    def test_c4_internal_eval_loads_active_lessons_and_honors_active_lesson_ids(self) -> None:
        ev = [{"source": "staff_comment", "author": "krrishdholakia", "url": "https://github.com/BerriAI/litellm/pull/1#c1"}]
        self.store.create_lesson(
            lesson_id="lsn-active-1",
            scope="recheck",
            rule="Always verify bot review status against GitHub reviews.",
            evidence=ev,
            source_pr=f"{REPO}#10001",
            status="active",
        )
        self.store.create_lesson(
            lesson_id="lsn-cand-1",
            scope="recheck",
            rule="Check short SHAs carefully during incremental recheck.",
            evidence=ev,
            source_pr=f"{REPO}#10002",
            status="candidate",
        )

        seen_system_prompts: list[str] = []

        def fake_recheck_llm(messages: list[dict]) -> str:
            seen_system_prompts.append(str(messages[0]["content"]))
            return json.dumps({"items": [{"id": 1, "status": "resolved", "note": "fixed"}]})

        base_input = {
            "mode": "recheck_step",
            "repository": REPO,
            "pr_number": 54147,
            "base_sha": "a" * 40,
            "head_sha": "b" * 40,
            "raised_issues": [{"id": 1, "path": "litellm/x.py", "summary": "Handle empty input"}],
            "diff": {"hunks": [{"path": "litellm/x.py", "diff": "+if not x: return"}]},
        }

        # Baseline (no active_lesson_ids): sees active lesson, NOT candidate
        internal_api.run_eval_request(
            base_input,
            config=self.cfg,
            store=self.store,
            default_repository=REPO,
            recheck_complete_fn=fake_recheck_llm,
        )
        self.assertIn("lsn-active-1", seen_system_prompts[-1])
        self.assertNotIn("lsn-cand-1", seen_system_prompts[-1])

        # Candidate A/B run (active_lesson_ids includes candidate): sees BOTH active and candidate
        internal_api.run_eval_request(
            {**base_input, "active_lesson_ids": ["lsn-cand-1"]},
            config=self.cfg,
            store=self.store,
            default_repository=REPO,
            recheck_complete_fn=fake_recheck_llm,
        )
        self.assertIn("lsn-active-1", seen_system_prompts[-1])
        self.assertIn("lsn-cand-1", seen_system_prompts[-1])

        # Persistent store must remain untouched (candidate still candidate)
        self.assertEqual(self.store.get_lesson("lsn-cand-1")["status"], "candidate")

        # Exclusion of source_pr still enforced during eval
        internal_api.run_eval_request(
            {**base_input, "pr_number": 10002, "active_lesson_ids": ["lsn-cand-1"]},
            config=self.cfg,
            store=self.store,
            default_repository=REPO,
            recheck_complete_fn=fake_recheck_llm,
        )
        self.assertNotIn("lsn-cand-1", seen_system_prompts[-1])

    # C5: Worker-side A/B runner + explicit /lesson approve slash command + safety invariants
    def test_c5_worker_ab_job_and_slash_command_approval_workflow(self) -> None:
        ev = [{"source": "staff_comment", "author": "krrishdholakia", "url": "https://github.com/BerriAI/litellm/pull/1#c1"}]
        self.store.create_lesson(
            lesson_id="lsn-cand-ab",
            scope="review",
            rule="Check generated OpenAPI files are skipped before raising findings.",
            evidence=ev,
            source_pr=f"{REPO}#51752",
            status="candidate",
        )

        # Cannot approve before A/B eval is recorded
        pre_decision, _ = lesson_ab_job.approve_lesson_promotion(
            self.store,
            "lsn-cand-ab",
            approver="krrishdholakia",
        )
        self.assertFalse(pre_decision.promoted)
        self.assertIn("A/B", pre_decision.reason)

        # Run worker-side A/B via run_ab: candidate improves case-2 with 0 regressions on case-1
        cases = [
            {"id": "case-1", "input": {"pr_number": 50001}},
            {"id": "case-2", "input": {"pr_number": 50002}},
        ]

        def fake_eval(parsed: dict) -> dict:
            has_cand = "lsn-cand-ab" in (parsed.get("active_lesson_ids") or [])
            pr_num = parsed["pr_numbers"][0]
            if pr_num == 50001:
                return {"passed": True}
            return {"passed": has_cand}

        decision, report = lesson_ab_job.run_ab(
            self.store,
            "lsn-cand-ab",
            cases=cases,
            eval_fn=fake_eval,
        )
        self.assertTrue(decision.eligible)
        self.assertFalse(decision.promoted)  # never auto-promotes
        self.assertEqual(report["improved_cases"], ["case-2"])
        self.assertEqual(report["regressed_cases"], [])
        self.assertEqual(self.store.get_lesson("lsn-cand-ab")["status"], "candidate")

        # Non-moderator / non-maintainer cannot approve via /lesson
        non_mod_payload = {
            "type": 2,
            "guild_id": self.cfg.discord_guild_id,
            "application_id": self.cfg.discord_application_id,
            "member": {"user": {"id": "111111111111111111", "username": "randomuser"}, "permissions": "0"},
            "data": {
                "name": "lesson",
                "options": [
                    {"name": "action", "value": "approve"},
                    {"name": "id", "value": "lsn-cand-ab"},
                ],
            },
        }
        denied = interactions.handle_interaction(self.cfg, self.store, non_mod_payload)
        self.assertIn("only maintainers", denied["data"]["content"].lower())
        self.assertEqual(denied["data"]["flags"], 64)  # ephemeral
        self.assertEqual(self.store.get_lesson("lsn-cand-ab")["status"], "candidate")

        # Moderator approves via /lesson approve -> promotes to active!
        mod_payload = {
            "type": 2,
            "guild_id": self.cfg.discord_guild_id,
            "application_id": self.cfg.discord_application_id,
            "member": {"user": {"id": "222222222222222222", "username": "krrishdholakia"}, "permissions": str(1 << 13)},
            "data": {
                "name": "lesson",
                "options": [
                    {"name": "action", "value": "approve"},
                    {"name": "id", "value": "lsn-cand-ab"},
                ],
            },
        }
        approved_resp = interactions.handle_interaction(self.cfg, self.store, mod_payload)
        self.assertIn("promoted `lsn-cand-ab` to active", approved_resp["data"]["content"])
        self.assertEqual(approved_resp["data"]["flags"], 64)
        self.assertEqual(self.store.get_lesson("lsn-cand-ab")["status"], "active")

        # /lesson list and /lesson retire work ephemerally
        list_resp = interactions.handle_interaction(
            self.cfg,
            self.store,
            {**mod_payload, "data": {"name": "lesson", "options": [{"name": "action", "value": "list"}]}},
        )
        self.assertIn("lsn-cand-ab", list_resp["data"]["content"])

        retire_resp = interactions.handle_interaction(
            self.cfg,
            self.store,
            {
                **mod_payload,
                "data": {
                    "name": "lesson",
                    "options": [{"name": "action", "value": "retire"}, {"name": "id", "value": "lsn-cand-ab"}],
                },
            },
        )
        self.assertIn("retired `lsn-cand-ab`", retire_resp["data"]["content"])
        self.assertEqual(self.store.get_lesson("lsn-cand-ab")["status"], "retired")

        # Kill switch disables /lesson command, run_ab, and guild registration
        with mock.patch.dict(os.environ, {"LESSONS_ENABLED": "false", "LENS_URL": "https://lens.example.com", "LENS_ADMIN_TOKEN": "tok"}, clear=False):
            ks_resp = interactions.handle_interaction(self.cfg, self.store, mod_payload)
            self.assertIn("disabled", ks_resp["data"]["content"].lower())
            self.assertNotIn("lesson", [c["name"] for c in gateway.commands_for_guild(self.cfg)])


if __name__ == "__main__":
    unittest.main()
