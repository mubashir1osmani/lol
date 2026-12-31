"""Regression tests for Round 4 Aria PR-review fixes (R2-R9) and end-to-end self-improvement (G1-G6).

All tests run strictly offline with stdlib unittest and mocks only.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from aria.core import gateway, interactions, internal_api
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
    review_recheck,
    reviews,
)

REPO = "BerriAI/litellm"
HEAD_SHA = "a" * 40
BASE_SHA = "b" * 40


def _cfg(**overrides) -> Config:
    base = Config(
        discord_token="tok",
        contributions_channel_id="111",
        announcements_channel_id="222",
        discord_application_id="123456789012345678",
        discord_public_key="00" * 32,
        discord_guild_id="999999999999999999",
        github_repository=REPO,
        github_token="ghp_test_token",
        review_model="anthropic/claude-opus-4-7",
        review_bot_logins=("cursor[bot]",),
        maintainer_logins=("krrishdholakia", "ishaan-jaff"),
        pr_review_enabled=True,
        review_max_cost_usd=1.0,
        review_dry_run=True,
    )
    return replace(base, **overrides) if overrides else base


def _snap(**overrides) -> review_github.Snapshot:
    defaults = dict(
        number=54147,
        title="fix: sample pr",
        head_sha=HEAD_SHA,
        base_sha=BASE_SHA,
        draft=False,
        merged=False,
        merged_at="",
        state="open",
        mergeable=True,
        mergeable_state="clean",
        author_login="ext-contrib",
        author_id=42,
        author_association="CONTRIBUTOR",
        reviews=[{"user": {"login": "cursor[bot]"}, "commit_id": HEAD_SHA, "state": "COMMENTED"}],
        comments=[],
        threads=[],
        check_runs=[{"name": "ci", "status": "completed", "conclusion": "success"}],
        combined_state="success",
        workflow_runs=[{"name": "CI", "status": "completed", "conclusion": "success"}],
    )
    defaults.update(overrides)
    return review_github.Snapshot(**defaults)


def _green_gate() -> reviews.Gate:
    return reviews.assess_gate(
        bots=("cursor[bot]",),
        head_sha=HEAD_SHA,
        draft=False,
        merged=False,
        state="open",
        mergeable=True,
        mergeable_state="clean",
        reviews=[{"user": {"login": "cursor[bot]"}, "commit_id": HEAD_SHA, "state": "COMMENTED"}],
        comments=[],
        threads=[],
        check_runs=[{"name": "ci", "status": "completed", "conclusion": "success"}],
        combined_state="success",
        workflow_runs=[{"name": "CI", "status": "completed", "conclusion": "success"}],
    )


class _FakeHTTPResponse:
    def __init__(self, payload: object) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *_exc) -> bool:
        return False


class Round4PRReviewFixesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = Store(Path(self.tmp.name) / "state.db")
        self.addCleanup(self.store.close)
        self.cfg = _cfg()

    # R2: suggestion / nit / maintainer_question never drive needs work (9d81eae5, 4177186c, f563d209)
    def test_r2_suggestion_nit_and_maintainer_question_never_flip_to_needs_work(self) -> None:
        gate = _green_gate()
        suggestion_only = [
            {
                "severity": "suggestion",
                "path": "litellm/llms/openai/chat/transformation.py",
                "line": 42,
                "text": "Consider adding an extra test case for empty metadata dictionaries to lock in this edge case.",
            }
        ]
        verdict, ready, bullets = reviews.resolve_verdict(
            gate,
            requested_verdict=reviews.VERDICT_NEEDS_WORK,
            findings=suggestion_only,
        )
        self.assertEqual(verdict, reviews.VERDICT_LOOKS_GOOD)
        self.assertTrue(ready)
        self.assertEqual(len(bullets), 1)

        # Even if model requested doesn't meet our standards with only a suggestion, still looks good.
        v2, r2, _ = reviews.resolve_verdict(
            gate,
            requested_verdict=reviews.VERDICT_BELOW_STANDARDS,
            findings=suggestion_only,
        )
        self.assertEqual(v2, reviews.VERDICT_LOOKS_GOOD)
        self.assertTrue(r2)

        # maintainer_question kind without bug/blocker severity never drives needs work.
        q_only = [
            {
                "kind": reviews.KIND_MAINTAINER_QUESTION,
                "path": "litellm/proxy/proxy_server.py",
                "line": 12,
                "text": "Should this new setting be opt-in behind a feature flag for self-hosted deployments?",
            }
        ]
        vq, rq, _ = reviews.resolve_verdict(gate, requested_verdict=reviews.VERDICT_NEEDS_WORK, findings=q_only)
        self.assertEqual(vq, reviews.VERDICT_LOOKS_GOOD)
        self.assertTrue(rq)

        # Real bug still drives needs work.
        bug_finding = [
            {
                "severity": "bug",
                "path": "litellm/proxy/proxy_server.py",
                "line": 12,
                "text": "Dereferencing user_api_key_dict without checking None crashes unauthenticated health calls; guard on None first.",
            }
        ]
        vb, rb, _ = reviews.resolve_verdict(gate, requested_verdict=reviews.VERDICT_LOOKS_GOOD, findings=bug_finding)
        self.assertEqual(vb, reviews.VERDICT_NEEDS_WORK)
        self.assertFalse(rb)

        # End-to-end via tool_submit_verdict: suggestion-only downgrades to looks good and reply_matches_verdict accepts approval.
        patch = "@@ -10,3 +10,5 @@ def foo():\n     x = 1\n+    y = 2\n+    return x + y\n"
        ctx = review_agent.ReviewContext(
            config=self.cfg,
            store=self.store,
            number=55001,
            thread_id="t1",
            snapshot=_snap(number=55001),
            files=[{"filename": "litellm/foo.py", "status": "modified", "patch": patch}],
            post_to_discord=False,
        )
        ctx.model_read_paths.add("litellm/foo.py")
        out = json.loads(
            review_agent.tool_submit_verdict(
                ctx,
                {
                    "verdict": reviews.VERDICT_NEEDS_WORK,
                    "findings": [
                        {
                            "severity": "suggestion",
                            "kind": "advisory",
                            "path": "litellm/foo.py",
                            "line": 12,
                            "text": "Consider adding a quick edge-case test for negative inputs in foo so future edits preserve this behavior.",
                        }
                    ],
                },
            )
        )
        self.assertEqual(out["verdict"], reviews.VERDICT_LOOKS_GOOD)
        self.assertTrue(out["ready"])
        self.assertIsNotNone(ctx.verdict_reply)
        self.assertEqual(ctx.verdict_reply["findings"][0]["severity"], "suggestion")
        neutral = citations.render_minimal_neutral_reply(ctx.verdict_reply)
        self.assertIn("look good", neutral.lower())
        self.assertNotIn("one optional note", neutral.lower())
        ok, problem = citations.reply_matches_verdict(neutral, ctx.verdict_reply)
        self.assertTrue(ok, problem)

        # Regression: f563d209 T0 (suggestion-rated concrete behavioral defect: overwrites last user prompt) -> MUST stay needs work!
        f563_patch = "@@ -1945,3 +1945,6 @@ def apply_sanitized(messages, resp):\n+    if resp.get('sanitized_text'):\n+        messages[-1]['content'] = resp['sanitized_text']\n"
        f563_files = [{"filename": "litellm/proxy/guardrails/guardrail_hooks/cisco_ai_defense/cisco_ai_defense.py", "status": "modified", "patch": f563_patch}]
        ctx_f563 = review_agent.ReviewContext(
            config=self.cfg,
            store=self.store,
            number=56011,
            thread_id="t1",
            snapshot=_snap(number=56011),
            files=f563_files,
            post_to_discord=False,
        )
        ctx_f563.model_read_paths.add(f563_files[0]["filename"])
        out_f563 = json.loads(
            review_agent.tool_submit_verdict(
                ctx_f563,
                {
                    "verdict": reviews.VERDICT_NEEDS_WORK,
                    "findings": [
                        {
                            "severity": "suggestion",
                            "kind": "defect",
                            "failure_mode": "data_corruption",
                            "path": f563_files[0]["filename"],
                            "line": 1946,
                            "text": "The sanitized_text-only fallback overwrites the last user prompt unconditionally when no structured field is returned; guard the target field and add a unit test.",
                        }
                    ],
                },
            )
        )
        self.assertEqual(out_f563["verdict"], reviews.VERDICT_NEEDS_WORK)

        # Regression: 3b7c3885 T1 (suggestion-rated unbounded concurrency defect) -> MUST stay needs work!
        trend_patch = "@@ -256,3 +256,6 @@ async def check_batch(items):\n+    return await asyncio.gather(*[scan(i) for i in items])\n"
        trend_files = [{"filename": "litellm/proxy/guardrails/guardrail_hooks/trendai.py", "status": "modified", "patch": trend_patch}]
        ctx_trend = review_agent.ReviewContext(
            config=self.cfg,
            store=self.store,
            number=55678,
            thread_id="t1",
            snapshot=_snap(number=55678),
            files=trend_files,
            post_to_discord=False,
        )
        ctx_trend.model_read_paths.add(trend_files[0]["filename"])
        out_trend = json.loads(
            review_agent.tool_submit_verdict(
                ctx_trend,
                {
                    "verdict": reviews.VERDICT_NEEDS_WORK,
                    "findings": [
                        {
                            "severity": "suggestion",
                            "kind": "defect",
                            "failure_mode": "resource_exhaustion",
                            "path": trend_files[0]["filename"],
                            "line": 256,
                            "text": "Launching parallel scans for every item creates unbounded concurrency and can exhaust upstream connections; bound the fan-out with a semaphore.",
                        }
                    ],
                },
            )
        )
        self.assertEqual(out_trend["verdict"], reviews.VERDICT_NEEDS_WORK)

        # Precedence: kind=maintainer_question with explicit blocker severity stays verdict-driving!
        self.assertTrue(
            reviews.is_verdict_driving_finding(
                {
                    "severity": "blocker",
                    "kind": "maintainer_question",
                    "path": "litellm/foo.py",
                    "line": 12,
                    "text": "Missing auth check allows unauthenticated access.",
                }
            )
        )

    # R3: Merged PRs report pr_state='merged', omit mergeable_state, and reject closed/conflict text (926a96bf, cbdc1530)
    def test_r3_merged_pr_state_omits_mergeable_and_blocks_closed_or_conflict_replies(self) -> None:
        raw_pull = {
            "number": 40655,
            "title": "fix: already merged change",
            "state": "closed",
            "merged": True,
            "merged_at": "2026-12-01T12:00:00Z",
            "draft": False,
            "mergeable": False,
            "mergeable_state": "dirty",
            "head": {"sha": HEAD_SHA},
            "base": {"sha": BASE_SHA},
            "user": {"login": "alice", "id": 10},
            "author_association": "CONTRIBUTOR",
            "body": "Fixes bug",
        }
        with mock.patch("aria.pr_review.review_github.github_get_json", return_value=raw_pull):
            snap = review_github.gather_snapshot(REPO, 40655, "ghp_tok")
        self.assertTrue(snap.merged)
        self.assertEqual(snap.merged_at, "2026-12-01T12:00:00Z")

        ctx = review_agent.ReviewContext(
            config=self.cfg,
            store=self.store,
            number=40655,
            thread_id="t1",
            snapshot=snap,
            files=[{"filename": "litellm/a.py", "status": "modified", "patch": "@@ -1 +1 @@\n-a\n+b\n"}],
            post_to_discord=False,
        )
        bundle = json.loads(review_agent.tool_review_bundle(ctx, {}))
        self.assertEqual(bundle["pr_state"], "merged")
        self.assertTrue(bundle["merged"])
        self.assertEqual(bundle["merged_at"], "2026-12-01T12:00:00Z")
        self.assertNotIn("mergeable", bundle)
        self.assertNotIn("mergeable_state", bundle)

        pr_info = json.loads(review_agent.tool_get_pr(ctx, {}))
        self.assertEqual(pr_info["pr_state"], "merged")
        self.assertTrue(pr_info["merged"])
        self.assertNotIn("mergeable", pr_info)
        self.assertNotIn("mergeable_state", pr_info)

        # reply_matches_verdict rejects calling a merged PR closed or claiming merge conflicts
        reply_meta = {
            "repository": REPO,
            "number": 40655,
            "verdict": reviews.VERDICT_LOOKS_GOOD,
            "code_verdict": reviews.VERDICT_LOOKS_GOOD,
            "merged": True,
            "pr_state": "merged",
            "findings": [],
            "gate_reasons": ["already merged"],
            "status_notes": ["already merged"],
        }
        ok_closed, prob_closed = citations.reply_matches_verdict(
            "Thanks for the PR. The code looks good, though this PR shows as closed on my side (if it was merged through another branch).",
            reply_meta,
        )
        self.assertFalse(ok_closed)
        self.assertIn("closed", prob_closed.lower())

        ok_conflict, prob_conflict = citations.reply_matches_verdict(
            "Thanks for the PR. Already merged, though please resolve the merge conflicts with main.",
            reply_meta,
        )
        self.assertFalse(ok_conflict)
        self.assertIn("conflict", prob_conflict.lower())

        ok_good, prob_good = citations.reply_matches_verdict(
            "Thanks for the PR. The code looks good; noting this PR is already merged.",
            reply_meta,
        )
        self.assertTrue(ok_good, prob_good)

    # R4: Truncated diff reads never count as full coverage and support ranged follow-up reads
    def test_r4_truncated_diff_coverage_and_ranged_followup_reads(self) -> None:
        hunk1 = "@@ -1,2 +1,220 @@\n" + "\n".join(f"+variable_alpha_{i:03d} = compute_something({i})" for i in range(1, 221))
        hunk2 = "@@ -300,2 +520,80 @@\n" + "\n".join(f"+variable_beta_{i:03d} = compute_other({i})" for i in range(520, 600))
        big_patch = f"{hunk1}\n{hunk2}\n"

        first = difftool.compact_unified_patch(big_patch, max_chars=900)
        self.assertTrue(first["truncated"])
        self.assertGreaterEqual(first["omitted_hunks"], 1)
        self.assertTrue(first["omitted_line_ranges"])

        files = [
            {"filename": "litellm/big_module.py", "status": "modified", "patch": big_patch},
            {"filename": "tests/unit/test_big_module.py", "status": "added", "patch": "@@ -0,0 +1,2 @@\n+def test_big():\n+    assert True\n"},
        ]
        ctx = review_agent.ReviewContext(
            config=self.cfg,
            store=self.store,
            number=55002,
            thread_id="t1",
            snapshot=_snap(number=55002),
            files=files,
            post_to_discord=False,
        )
        r1 = json.loads(review_agent.tool_pr_hunks(ctx, {"path": "litellm/big_module.py"}))
        self.assertTrue(r1["truncated"])
        self.assertIn("litellm/big_module.py", ctx.truncated_reads)

        missing = review_agent._missing_coverage_checks(ctx, files)
        self.assertTrue(any(m.startswith("unread_hunks:litellm/big_module.py") for m in missing), missing)

        # If budget/final turn cuts off before reading omitted hunks, submit_verdict marks review_incomplete
        ctx_cut = review_agent.ReviewContext(
            config=self.cfg,
            store=self.store,
            number=55002,
            thread_id="t1",
            snapshot=_snap(number=55002),
            files=files,
            post_to_discord=False,
        )
        ctx_cut.model_read_paths.add("litellm/big_module.py")
        ctx_cut.truncated_reads["litellm/big_module.py"] = {
            "omitted_hunks": 1,
            "omitted_line_ranges": [[520, 600]],
        }
        ctx_cut.forced_final_turn = True
        cut_out = json.loads(review_agent.tool_submit_verdict(ctx_cut, {"verdict": reviews.VERDICT_LOOKS_GOOD, "findings": []}))
        self.assertTrue(cut_out.get("incomplete"))
        self.assertEqual(cut_out.get("verdict"), "incomplete")
        self.assertTrue(any("unread_hunks:litellm/big_module.py" in n for n in cut_out.get("reviewer_notes") or ()))

        # Reading the omitted ranges clears ctx.truncated_reads!
        for _ in range(6):
            if "litellm/big_module.py" not in ctx.truncated_reads:
                break
            omitted = list(ctx.truncated_reads["litellm/big_module.py"]["omitted_line_ranges"])
            lo, hi = omitted[0]
            r_follow = json.loads(
                review_agent.tool_pr_hunks(ctx, {"path": "litellm/big_module.py", "start_line": lo, "end_line": min(hi, lo + 80)})
            )
            self.assertFalse(r_follow.get("error"))
        self.assertNotIn("litellm/big_module.py", ctx.truncated_reads)

    # R5: Skeptic trigger on arithmetic/round_trip, round_trip inverse symbol check, concurrency_bound, blast-radius ranking, trace-claim validator
    def test_r5_skeptic_round_trip_concurrency_ranking_and_trace_claims(self) -> None:
        # 1. Skeptic triggers on arithmetic/token-budget lines even on small 1-file PR
        arith_files = [
            {
                "filename": "litellm/proxy/compress.py",
                "status": "modified",
                "patch": "@@ -338,4 +338,5 @@ def compress_messages(msgs, max_tokens):\n-    remaining = max_tokens\n+    remaining = max_tokens - token_count\n",
            }
        ]
        ctx_arith = review_agent.ReviewContext(
            config=self.cfg,
            store=self.store,
            number=56004,
            thread_id="t1",
            snapshot=_snap(number=56004),
            files=arith_files,
            risk_map={"pr_type": [], "checks_required": []},
        )
        self.assertTrue(review_agent._should_run_skeptic_pass(ctx_arith, arith_files))

        # 2. round_trip requires symbol() on an inverse helper (NOT any unrelated symbol() call!)
        ctx_rt = review_agent.ReviewContext(
            config=self.cfg,
            store=self.store,
            number=56010,
            thread_id="t1",
            snapshot=_snap(number=56010),
            files=[{"filename": "litellm/proxy/creds.py", "status": "modified", "patch": "@@ -1 +1 @@\n+mask_sensitive_values(d)\n"}],
            risk_map={"pr_type": [], "checks_required": ["round_trip"], "inverse_paths_hint": ["update", "restore", "_kept_value"]},
        )
        ctx_rt.model_read_paths.add("litellm/proxy/creds.py")
        ctx_rt.called_tools.add("symbol")
        ctx_rt.inspected_symbols.add("unrelated_helper")
        missing_rt = review_agent._missing_coverage_checks(ctx_rt, ctx_rt.files)
        self.assertIn("round_trip", missing_rt)
        ctx_rt.inspected_symbols.add("update_credential")
        missing_rt_after = review_agent._missing_coverage_checks(ctx_rt, ctx_rt.files)
        self.assertNotIn("round_trip", missing_rt_after)

        # 2b. Narrowed _ROUND_TRIP_HINT_RE & arithmetic trigger don't fire on clean PRs mentioning secret/credential/limit
        clean_secret_files = [
            {
                "filename": "litellm/proxy/client_helper.py",
                "status": "modified",
                "patch": "@@ -1,2 +1,4 @@\n+def load_key(secret_name, limit):\n+    next_limit = limit + 1\n+    return secret_name, next_limit\n",
            }
        ]
        clean_rmap = reviews.deterministic_risk_map("chore: add helper for credential label", clean_secret_files)
        self.assertNotIn("round_trip", clean_rmap["checks_required"])
        self.assertFalse(review_agent._has_arithmetic_or_budget_diff(clean_secret_files))

        # 3. concurrency_bound detected in deterministic_risk_map & analyze_pr_files; suggestion calibrated to bug
        conc_files = [
            {
                "filename": "litellm/proxy/batch_runner.py",
                "status": "modified",
                "patch": "@@ -10,2 +10,5 @@ async def run_all(items):\n+    results = await asyncio.gather(*[fetch(i) for i in items])\n+    return results\n",
            }
        ]
        rmap = reviews.deterministic_risk_map("feat: parallelize batch calls", conc_files)
        self.assertIn("concurrency_bound", rmap["checks_required"])
        analysis = reviews.analyze_pr_files(conc_files)
        self.assertEqual(len(analysis["concurrency_signals"]), 1)

        verified = reviews.verify_findings(
            [
                {
                    "severity": "suggestion",
                    "kind": "defect",
                    "failure_mode": "resource_exhaustion",
                    "path": "litellm/proxy/batch_runner.py",
                    "line": 11,
                    "text": "Calling asyncio.gather over all items causes unbounded concurrency and can exhaust upstream rate limits; bound with an asyncio.Semaphore.",
                }
            ],
            diff_files=conc_files,
        )
        self.assertEqual(len(verified["kept"]), 1)
        self.assertEqual(verified["kept"][0]["severity"], reviews.SEVERITY_BUG)

        # 4. Blast-radius ranking puts runtime production bug ahead of duplicate-comprehension style item of same severity
        ranked = reviews.verify_findings(
            [
                {
                    "severity": "bug",
                    "path": "litellm/proxy/batch_runner.py",
                    "line": 11,
                    "text": "Duplicate comprehension builds the same list twice; compute it once for readability.",
                },
                {
                    "severity": "bug",
                    "path": "litellm/proxy/batch_runner.py",
                    "line": 12,
                    "text": "Missing error handling drops partial failures and crashes the request; wrap with return_exceptions=True.",
                },
            ],
            diff_files=conc_files,
        )
        self.assertIn("return_exceptions", ranked["kept"][0]["text"])

        # 5. Unverified first-person trace claim ("I traced unread.py") is rejected
        reply_meta = {
            "repository": REPO,
            "number": 56004,
            "verdict": reviews.VERDICT_LOOKS_GOOD,
            "code_verdict": reviews.VERDICT_LOOKS_GOOD,
            "findings": [],
            "gate_reasons": [],
            "status_notes": [],
            "checked": ["litellm/proxy/compress.py"],
        }
        ok_unread, prob_unread = citations.reply_matches_verdict(
            "Thanks for the PR. I traced litellm/proxy/auth_checks.py and the changes look good.",
            reply_meta,
        )
        self.assertFalse(ok_unread)
        self.assertIn("auth_checks.py", prob_unread)

    # R6: Opus avoids forced tool_choice='submit_verdict', retries same model on UnsupportedParamsError, scales budget on large PRs
    def test_r6_opus_tool_choice_and_dynamic_budget_scaling(self) -> None:
        self.assertFalse(review_agent._supports_forced_tool_choice("anthropic/claude-opus-5-5"))
        self.assertFalse(review_agent._supports_forced_tool_choice("anthropic/claude-opus-4-7"))
        self.assertTrue(review_agent._supports_forced_tool_choice("anthropic/claude-sonnet-4-5"))

        class _DummySettings:
            def __init__(self, tool_choice=None):
                self.tool_choice = tool_choice

        opus_agent = SimpleNamespace(
            tools=[SimpleNamespace(name="pr_hunks"), SimpleNamespace(name="submit_verdict")],
            model=SimpleNamespace(model="anthropic/claude-opus-5-5"),
            model_settings=_DummySettings(),
        )
        review_agent._force_agent_submit_only(SimpleNamespace(), opus_agent)
        self.assertEqual([t.name for t in opus_agent.tools], ["submit_verdict"])
        self.assertEqual(opus_agent.model_settings.tool_choice, "auto")

        sonnet_agent = SimpleNamespace(
            tools=[SimpleNamespace(name="pr_hunks"), SimpleNamespace(name="submit_verdict")],
            model=SimpleNamespace(model="anthropic/claude-sonnet-4-5"),
            model_settings=_DummySettings(),
        )
        review_agent._force_agent_submit_only(SimpleNamespace(), sonnet_agent)
        self.assertEqual(sonnet_agent.model_settings.tool_choice, "submit_verdict")

        # Dynamic budget scaling with changed files and hard upper cap (default $4.00)
        self.assertEqual(review_agent.effective_review_budget_usd(1.0, changed_files=3), 1.0)
        self.assertGreater(review_agent.effective_review_budget_usd(1.0, changed_files=10), 1.0)
        self.assertEqual(review_agent.effective_review_budget_usd(0.05, changed_files=1), 0.05)
        self.assertGreater(review_agent.effective_review_budget_usd(1.0, changed_files=29), 1.0)
        self.assertLessEqual(review_agent.effective_review_budget_usd(1.0, changed_files=80), 4.0)

        # Non-SDK run_agent_loop also never sends forced tool_choice='submit_verdict' to Opus
        loop_choices: list[object] = []

        def fake_loop_complete(model, messages, tools, *, timeout=60.0, tool_choice=None):
            loop_choices.append((model, tool_choice))
            return review_agent.Completion(content="done", tool_calls=[], total_tokens=10)

        loop_res = review_agent.run_agent_loop(
            [{"role": "system", "content": "system"}, {"role": "user", "content": "review #54147"}],
            model="anthropic/claude-opus-5-5",
            complete=fake_loop_complete,
            execute=lambda _name, _args: "{}",
            max_steps=1,
            max_tokens=4000,
            timeout_seconds=30.0,
            force_submit_on_last_turn=True,
            tools=[{"type": "function", "function": {"name": "submit_verdict", "parameters": {"type": "object"}}}],
        )
        self.assertEqual(loop_res.text, "done")
        self.assertEqual(loop_choices, [("anthropic/claude-opus-5-5", None)])

        # UnsupportedParamsError retries SAME model with tool_choice='auto' instead of rebuilding on Sonnet!
        class UnsupportedParamsError(Exception):
            pass

        calls: list[tuple[str, str | None]] = []

        class _FakeModelSettings:
            def __init__(self, **kw):
                self.tool_choice = kw.get("tool_choice")
                self.kw = kw

        class _FakeAgent:
            def __init__(self, **kw):
                self.tools = kw.get("tools", [])
                self.model = kw.get("model")
                self.model_settings = kw.get("model_settings")

        class _FakeRunner:
            @staticmethod
            async def run(agent_obj, _prompt, *, context, max_turns, hooks):
                model_name = agent_obj.model.model
                tc = getattr(agent_obj.model_settings, "tool_choice", None)
                calls.append((model_name, tc))
                if len(calls) == 1:
                    raise UnsupportedParamsError("Anthropic does not support forced tool_choice")
                context.verdict_posted = True
                context.verdict = reviews.VERDICT_LOOKS_GOOD
                context.verdict_ready = True
                return SimpleNamespace(final_output="done")

        fake_sdk = SimpleNamespace(
            Agent=_FakeAgent,
            Runner=_FakeRunner,
            ModelSettings=_FakeModelSettings,
            LitellmModel=lambda model: SimpleNamespace(model=model),
            RunHooks=object,
            function_tool=lambda fn, **_kw: SimpleNamespace(name=fn.__name__),
            set_tracing_disabled=lambda _v: None,
        )
        ctx = review_agent.ReviewContext(config=self.cfg, store=self.store, number=54147, thread_id="t1", post_to_discord=False)
        with (
            mock.patch.object(review_agent, "_load_sdk", return_value=fake_sdk),
            mock.patch.object(review_agent, "_prefetch_review_context", return_value=""),
            mock.patch.object(review_agent, "_sdk_tools", return_value=[SimpleNamespace(name="submit_verdict")]),
        ):
            res = review_agent._run_sdk_session(ctx, "review #54147", self.cfg)
        self.assertTrue(res.verdict_posted)
        self.assertFalse(ctx.fallback_used)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][0], calls[1][0])  # stayed on Opus, never rebuilt on Sonnet
        self.assertEqual(calls[1][1], "auto")

    # R7: GitHub /search/code 401 fails fast without unauthenticated retry, find_callers falls back to PR files
    def test_r7_search_code_and_find_callers_no_unauth_retry(self) -> None:
        review_agent._SEARCH_SCOPE_WARNED = False
        seen_tokens: list[str | None] = []

        def fake_get(_url: str, token: str | None, **_kw):
            seen_tokens.append(token)
            raise RuntimeError("GitHub HTTP 401: Bad credentials")

        ctx = review_agent.ReviewContext(
            config=self.cfg,
            store=self.store,
            number=35492,
            thread_id="t1",
            snapshot=_snap(number=35492),
            files=[
                {
                    "filename": "litellm/proxy/auth.py",
                    "status": "modified",
                    "patch": "@@ -1,2 +1,4 @@\n+def helper():\n+    return get_team_object()\n",
                }
            ],
            post_to_discord=False,
        )
        with mock.patch.object(review_agent, "github_get_json", side_effect=fake_get):
            sr_hit = json.loads(review_agent.tool_search_code(ctx, {"query": "get_team_object"}))
            sr_miss = json.loads(review_agent.tool_search_code(ctx, {"query": "symbol_not_in_pr"}))
            fc = json.loads(review_agent.tool_find_callers(ctx, {"symbol": "get_team_object"}))

        self.assertEqual(seen_tokens, ["ghp_test_token", "ghp_test_token", "ghp_test_token"])
        self.assertTrue(sr_hit["available"])
        self.assertEqual(sr_hit["source"], "pr_files_fallback")
        self.assertEqual(sr_hit["hits"][0]["path"], "litellm/proxy/auth.py")
        self.assertFalse(sr_miss["available"])
        self.assertEqual(sr_miss["error_code"], "search_code_unavailable")
        self.assertNotIn("reason", sr_miss)
        self.assertEqual(sr_miss["hits"], [])
        self.assertEqual(fc["source"], "pr_diff_fallback")
        self.assertEqual(fc["error_code"], "search_code_unavailable")
        self.assertNotIn("reason", fc)
        self.assertEqual(fc["callers"][0]["path"], "litellm/proxy/auth.py")

        # Multi-token _git_grep_search_paths uses --all-match -e tok1 -e tok2
        recorded_cmds: list[list[str]] = []

        def fake_run(cmd, **_kw):
            recorded_cmds.append(list(cmd))
            return SimpleNamespace(returncode=0, stdout=f"{BASE_SHA}:litellm/proxy/auth.py\n")

        with (
            mock.patch("pathlib.Path.exists", return_value=True),
            mock.patch("subprocess.run", side_effect=fake_run),
        ):
            ghits = review_agent._git_grep_search_paths("/tmp/mirror", BASE_SHA, "get_team_object UI_TEAM_ID")
        self.assertEqual(ghits, [{"path": "litellm/proxy/auth.py"}])
        self.assertIn("--all-match", recorded_cmds[0])
        self.assertIn("get_team_object", recorded_cmds[0])
        self.assertIn("UI_TEAM_ID", recorded_cmds[0])

    # R8: Recheck bot alias detection, specific inline-import notes, and resolved/remaining counts (09750351)
    def test_r8_recheck_bot_alias_specific_notes_and_counts(self) -> None:
        self.assertEqual(
            review_recheck.is_bot_review_gate_issue({"id": 1, "summary": "veria hasn't reviewed the latest commit"}),
            "veria-ai",
        )
        self.assertEqual(
            review_recheck.is_bot_review_gate_issue({"id": 2, "text": "waiting on bugbot re-review"}),
            "cursor",
        )
        diff_ctx = {
            "hunks": [
                {
                    "path": "litellm/proxy/alpha.py",
                    "diff": "@@ -1,4 +1,4 @@\n+import json\n def f():\n-    import json\n     return json.dumps({})\n",
                },
                {
                    "path": "litellm/proxy/beta.py",
                    "diff": "@@ -1,4 +1,4 @@\n+from datetime import datetime\n def g():\n-    from datetime import datetime\n     return datetime.now()\n",
                },
            ]
        }
        res = internal_api.run_eval_request(
            {
                "mode": "recheck_step",
                "repository": REPO,
                "pr_number": 54147,
                "base_sha": "1111111" + "0" * 33,
                "head_sha": "2222222" + "0" * 33,
                "raised_issues": [
                    {"id": 1, "path": "", "summary": "veria hasn't reviewed latest commit"},
                    {"id": 2, "path": "litellm/proxy/alpha.py", "line": 3, "summary": "inline import json inside f"},
                    {"id": 3, "path": "litellm/proxy/beta.py", "line": 3, "summary": "inline import datetime inside g"},
                ],
                "diff": diff_ctx,
                "bot_reviews": [{"user": {"login": "veria-ai[bot]", "type": "Bot"}, "commit_id": "1111111" + "0" * 33}],
            },
            config=self.cfg,
            store=self.store,
            default_repository=REPO,
            recheck_complete_fn=lambda _m: self.fail("deterministic items should not call LLM"),
        )
        out = json.loads(res["output"])
        self.assertEqual(out["resolved_count"], 2)
        self.assertEqual(out["remaining_count"], 1)
        self.assertEqual(res["resolved_count"], 2)
        self.assertEqual(res["remaining_count"], 1)
        self.assertEqual(out["items"][0]["note"], "veria-ai hasn't reviewed head 2222222 yet")
        note2 = out["items"][1]["note"]
        note3 = out["items"][2]["note"]
        self.assertNotEqual(note2, note3)
        self.assertIn("alpha.py", note2)
        self.assertIn("json", note2)
        self.assertIn("beta.py", note3)
        self.assertIn("datetime", note3)

    # R9: Reply hygiene rejects 'I didn't check...' leaks and praise next to needs work (cbdc1530, f563d209)
    def test_r9_reply_hygiene_rejects_unverified_leaks_and_needs_work_praise(self) -> None:
        ok_leak, prob_leak = reviews.check_contributor_prose_rules(
            "Thanks for the PR. I didn't check the streaming tests, so please take a look.",
            check_thank_you=True,
        )
        self.assertFalse(ok_leak)
        self.assertIn("unverified", prob_leak.lower())

        reply_nw = {
            "repository": REPO,
            "number": 55100,
            "verdict": reviews.VERDICT_NEEDS_WORK,
            "code_verdict": reviews.VERDICT_NEEDS_WORK,
            "findings": [
                {
                    "path": "litellm/foo.py",
                    "line": 12,
                    "severity": "bug",
                    "text": "Guard None before indexing payload.",
                }
            ],
            "gate_reasons": [],
            "status_notes": [],
        }
        ok_praise, prob_praise = citations.reply_matches_verdict(
            "Thanks for the PR. Nice regression guard on the empty-dict case. One issue to fix:\n\n- litellm/foo.py:12: Guard None before indexing payload.",
            reply_nw,
        )
        self.assertFalse(ok_praise)
        self.assertIn("praise", prob_praise.lower())

        # Incomplete reviews allow honest partial disclosure (consistent with R4) while still rejecting false trace claims
        reply_inc = {
            "repository": REPO,
            "number": 55101,
            "verdict": "incomplete",
            "code_verdict": "incomplete",
            "review_incomplete": True,
            "findings": [],
            "gate_reasons": [],
            "status_notes": [],
            "checked": ["litellm/foo.py"],
        }
        ok_inc, prob_inc = citations.reply_matches_verdict(
            "Thanks for the PR. I reviewed litellm/foo.py; I didn't review the remaining files yet so this needs a follow-up pass.",
            reply_inc,
        )
        self.assertTrue(ok_inc, prob_inc)
        ok_false_trace, prob_false_trace = citations.reply_matches_verdict(
            "Thanks for the PR. I traced litellm/unread.py and this needs a follow-up pass.",
            reply_inc,
        )
        self.assertFalse(ok_false_trace)
        self.assertIn("unread.py", prob_false_trace)


class Round4SelfImprovementTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = Store(Path(self.tmp.name) / "state.db")
        self.addCleanup(self.store.close)
        self.cfg = _cfg()

    # G1 + G3: Scheduled A/B job, /lesson ab, /lesson approve with table, safe auto-promote, active injection
    def test_g1_g3_ab_job_slash_ab_auto_promote_and_injection(self) -> None:
        seeded = lesson_distiller.seed_candidate_lessons(self.store)
        self.assertEqual(len(seeded), 4)
        first_seed_id = seeded[0]["id"]

        cases = [
            {"id": f"c{i}", "input": {"pr_number": 50000 + i}}
            for i in range(4)
        ]

        def fake_eval(parsed: dict) -> dict:
            has_seed = first_seed_id in (parsed.get("active_lesson_ids") or [])
            pr_num = parsed["pr_numbers"][0]
            if pr_num == 50003:
                return {"passed": has_seed}
            return {"passed": True}

        # Skips when an external eval is in progress
        now = datetime(2026, 12, 9, 10, 0, 0, tzinfo=UTC)
        skipped_eval = lesson_ab_job.run_scheduled_lesson_ab(
            self.cfg,
            self.store,
            now=now,
            cases=cases,
            eval_fn=fake_eval,
            eval_in_progress_fn=lambda: True,
        )
        self.assertTrue(skipped_eval["skipped"])
        self.assertEqual(skipped_eval["reason"], "eval_in_progress")

        # Runs 1 unevaluated seed candidate and records A/B scores (no auto-promote when env false)
        with mock.patch.dict(os.environ, {"LESSON_AUTO_PROMOTE": "false"}, clear=False):
            ran = lesson_ab_job.run_scheduled_lesson_ab(
                self.cfg,
                self.store,
                now=now,
                cases=cases,
                eval_fn=fake_eval,
                eval_in_progress_fn=lambda: False,
            )
        self.assertFalse(ran["skipped"])
        self.assertEqual(ran["lesson_id"], first_seed_id)
        self.assertTrue(ran["eligible"])
        self.assertFalse(ran["auto_promoted"])
        self.assertEqual(self.store.get_lesson(first_seed_id)["status"], "candidate")

        # 24h cooldown blocks immediate rerun
        cooldown = lesson_ab_job.run_scheduled_lesson_ab(
            self.cfg,
            self.store,
            now=now + timedelta(hours=3),
            cases=cases,
            eval_fn=fake_eval,
            eval_in_progress_fn=lambda: False,
        )
        self.assertTrue(cooldown["skipped"])
        self.assertEqual(cooldown["reason"], "cooldown")

        # Maintainer /lesson action:ab refuses while /internal/eval is active
        second_seed_id = seeded[1]["id"]
        mod_payload = {
            "type": 2,
            "guild_id": self.cfg.discord_guild_id,
            "application_id": self.cfg.discord_application_id,
            "channel_id": "444444444444444444",
            "token": "fake-interaction-token",
            "member": {"user": {"id": "222222222222222222", "username": "krrishdholakia"}, "permissions": str(1 << 13)},
            "data": {
                "name": "lesson",
                "options": [
                    {"name": "action", "value": "ab"},
                    {"name": "id", "value": second_seed_id},
                ],
            },
        }
        ab_eval_busy = lesson_ab_job.handle_lesson_command(
            self.cfg,
            self.store,
            mod_payload,
            ab_cases=cases,
            ab_eval_in_progress_fn=lambda: True,
            now=now + timedelta(hours=3),
        )
        self.assertIn("/internal/eval", ab_eval_busy["data"]["content"].lower())

        # Manual /lesson action:ab is EXEMPT from the 24h cooldown, runs in the background,
        # and delivers the A/B table notification upon completion
        notifications: list[tuple[str, dict]] = []
        threads: list[threading.Thread] = []
        ab_resp = lesson_ab_job.handle_lesson_command(
            self.cfg,
            self.store,
            mod_payload,
            ab_cases=cases,
            ab_eval_fn=lambda parsed: {"passed": (second_seed_id in (parsed.get("active_lesson_ids") or [])) or parsed["pr_numbers"][0] != 50003},
            ab_eval_in_progress_fn=lambda: False,
            ab_notify_fn=lambda msg, res: notifications.append((msg, dict(res))),
            ab_thread_out=threads,
            now=now + timedelta(hours=3),
        )
        self.assertEqual(ab_resp["data"]["flags"], 64)
        self.assertIn("started background", ab_resp["data"]["content"].lower())
        self.assertEqual(len(threads), 1)
        threads[0].join(timeout=10.0)
        self.assertFalse(threads[0].is_alive())
        self.assertEqual(len(notifications), 1)
        notif_text, _notif_res = notifications[0]
        self.assertIn("A/B results", notif_text)
        self.assertIn("2 trials/arm", notif_text)
        self.assertIn("3/4", notif_text)
        self.assertIn("4/4", notif_text)

        # /lesson is deferred ephemerally in Discord gateway so 3s window never expires
        self.assertTrue(gateway._DEFERRED_COMMAND_EPHEMERAL.get("lesson"))

        # Safe auto-promote stays blocked until LLM judge calibration is recorded
        uncal_dec, _ = lesson_ab_job.auto_promote_eligible_lesson(self.store, first_seed_id, now=now)
        self.assertFalse(uncal_dec.promoted)
        self.assertIn("uncalibrated", uncal_dec.reason.lower())

        # Once judge calibration meets threshold (>=80% on >=20 cases), auto-promote activates first seed
        lesson_ab_job.record_judge_calibration(
            self.store,
            {"total": 20, "agreed": 18, "agreement_rate": 0.90},
            source="unit_test_calibration",
            now=now,
        )
        auto_dec, _ = lesson_ab_job.auto_promote_eligible_lesson(self.store, first_seed_id, now=now)
        self.assertTrue(auto_dec.promoted)
        self.assertEqual(self.store.get_lesson(first_seed_id)["status"], "active")

        # Active lesson injects ONLY for matching path_glob (`tests/*`) and logs injection
        with self.assertLogs("aria.pr_review.lesson_distiller", level="INFO") as logs:
            block_match = lesson_distiller.build_lessons_prompt(self.store, "review", paths=["tests/unit/test_a.py"])
        self.assertIn(first_seed_id, block_match)
        self.assertTrue(any("Lessons injected" in m for m in logs.output))
        block_nomatch = lesson_distiller.build_lessons_prompt(self.store, "review", paths=["litellm/main.py"])
        self.assertNotIn(first_seed_id, block_nomatch)

        # /lesson approve on second seed promotes and includes A/B table
        approve_payload = {
            **mod_payload,
            "data": {
                "name": "lesson",
                "options": [
                    {"name": "action", "value": "approve"},
                    {"name": "id", "value": second_seed_id},
                ],
            },
        }
        app_resp = interactions.handle_interaction(self.cfg, self.store, approve_payload)
        self.assertIn(f"promoted `{second_seed_id}` to active", app_resp["data"]["content"])
        self.assertIn("A/B results", app_resp["data"]["content"])

        # /lesson slash command advertises 'ab' action
        lesson_cmd = next(c for c in gateway.commands_for_guild(self.cfg) if c["name"] == "lesson") if False else lesson_ab_job.LESSON_SLASH_COMMANDS[0]
        action_choices = [ch["value"] for ch in lesson_cmd["options"][0]["choices"]]
        self.assertIn("ab", action_choices)

    # G2: Human-confirmed outcome-auto signals feed distillation; merge-only & bot outcomes stay rejected
    def test_g2_human_confirmed_outcome_signals_feed_distillation_and_reject_merge_only(self) -> None:
        # Merge-only outcome MUST be rejected (rule: human PR comments only, never merge status alone)
        merge_only_row = {
            "dedupe_key": "oc-1001",
            "source": "outcome-auto",
            "pr_number": 1001,
            "kind": "pr_review",
            "case_json": json.dumps({
                "id": "oc-1001",
                "input": {"repository": REPO, "pr_number": 1001},
                "expected": "[source: outcome-auto 2026-12-08 label=correct_approval outcome=merged_clean]\n\nPR merged cleanly.",
            }),
        }
        self.assertIsNone(lesson_distiller.signal_from_queue_row(merge_only_row))

        # Bot-only commenter MUST be rejected
        bot_row = {
            "dedupe_key": "oc-1002",
            "source": "outcome-auto",
            "pr_number": 1002,
            "kind": "pr_review",
            "case_json": json.dumps({
                "id": "oc-1002",
                "input": {"repository": REPO, "pr_number": 1002},
                "expected": "[source: outcome-auto 2026-12-08 label=correct_catch outcome=human_confirmed]\n\nhuman agreed/repeated finding (cursor[bot])",
            }),
        }
        self.assertIsNone(lesson_distiller.signal_from_queue_row(bot_row))

        # 3 human-confirmed outcome-auto rows from 1 author -> waits for >=2 distinct authors
        def _outcome_row(pr_num: int, author: str, label: str = "correct_catch", outcome: str = "human_confirmed") -> dict:
            return {
                "dedupe_key": f"oc-{pr_num}",
                "source": "outcome-auto",
                "pr_number": pr_num,
                "kind": "pr_review",
                "maintainer": author,
                "case_json": json.dumps({
                    "id": f"oc-{pr_num}",
                    "input": {"repository": REPO, "pr_number": pr_num, "file_paths": ["litellm/proxy/auth.py"]},
                    "expected": (
                        f"[source: outcome-auto 2026-12-08 label={label} outcome={outcome}]\n\n"
                        f"Evidence: human agreed/repeated finding ({author})\n"
                        f"PR comments:\n- {author} (litellm/proxy/auth.py:42): Always guard UI_TEAM_ID."
                    ),
                }),
            }

        # Outside non-maintainer commenter MUST be rejected!
        outsider_row = _outcome_row(2099, "random-outsider")
        self.assertIsNone(lesson_distiller.signal_from_queue_row(outsider_row, config=self.cfg))

        # PR author (even if a maintainer!) and contributor_fixes MUST be rejected!
        author_self_row = {**_outcome_row(2098, "krrishdholakia"), "pr_author": "krrishdholakia"}
        self.assertIsNone(lesson_distiller.signal_from_queue_row(author_self_row, config=self.cfg))
        contrib_fix_row = _outcome_row(2097, "krrishdholakia", label="correct_catch", outcome="contributor_fixes")
        self.assertIsNone(lesson_distiller.signal_from_queue_row(contrib_fix_row, config=self.cfg))

        sig1 = lesson_distiller.signal_from_queue_row(_outcome_row(2001, "krrishdholakia"), config=self.cfg)
        self.assertIsNotNone(sig1)
        self.assertEqual(sig1["source"], "human_confirmed_eval")
        self.assertEqual(sig1["author"], "krrishdholakia")
        self.assertNotIn("[source:", sig1["text"])

        lesson_distiller.record_pending_lesson_signals(
            self.store,
            [_outcome_row(2001, "krrishdholakia"), _outcome_row(2002, "krrishdholakia"), _outcome_row(2003, "krrishdholakia")],
            config=self.cfg,
        )
        now = datetime(2026, 12, 9, 12, 0, 0, tzinfo=UTC)
        single_author_res = lesson_distiller.run_lesson_cycle(
            self.cfg,
            self.store,
            complete_fn=lambda _m: self.fail("should require >=2 distinct authors for outcome-auto batch"),
            now=now,
        )
        self.assertTrue(single_author_res["skipped"])
        self.assertEqual(single_author_res["reason"], "insufficient_distinct_authors")

        # Add a 2nd human maintainer author -> distillation runs and creates candidate lesson!
        lesson_distiller.record_pending_lesson_signals(self.store, [_outcome_row(2004, "ishaan-jaff")], config=self.cfg)
        distill_res = lesson_distiller.run_lesson_cycle(
            self.cfg,
            self.store,
            complete_fn=lambda _m: json.dumps({
                "candidates": [{
                    "scope": "review",
                    "path_glob": "litellm/proxy/*",
                    "rule": "Exempt UI_TEAM_ID before looking up LiteLLM_TeamTable rows so Admin UI requests never 404.",
                    "source_pr": f"{REPO}#2001",
                    "evidence_indices": [0, 3],
                }]
            }),
            now=now,
        )
        self.assertTrue(distill_res["ok"])
        self.assertFalse(distill_res["skipped"])
        self.assertEqual(len(distill_res["created"]), 1)

    # G4 + G5 + G6: Always-on INFO logging, /internal/lessons/status, backfill command, weekly digest, lessons eval spec
    def test_g4_g5_g6_logging_status_endpoint_backfill_and_eval_spec(self) -> None:
        lesson_distiller.seed_candidate_lessons(self.store)
        now = datetime(2026, 12, 9, 14, 0, 0, tzinfo=UTC)

        # G4: Skipped run_lesson_cycle logs INFO reason + signal_count
        with self.assertLogs("aria.pr_review.lesson_distiller", level="INFO") as logs:
            res = lesson_distiller.run_lesson_cycle(self.cfg, self.store, now=now)
        self.assertTrue(res["skipped"])
        self.assertEqual(res["reason"], "insufficient_signals")
        self.assertTrue(any("insufficient_signals" in m for m in logs.output))

        # G4: GET /internal/lessons/status returns counts + last_cycle + counters
        code, body = internal_api.dispatch_internal_request(
            self.store,
            REPO,
            "secret-tok",
            method="GET",
            target="/internal/lessons/status",
            authorization="Bearer secret-tok",
            body=b"",
        )
        self.assertEqual(code, 200)
        self.assertTrue(body["enabled"])
        self.assertEqual(body["counts"]["candidate"], 4)
        self.assertEqual(body["last_cycle"]["reason"], "insufficient_signals")
        self.assertIn("eval_in_progress", body)

        # G5: Historical backfill reads aria-train read-only, keeps human signals, skips traces & merge-only
        def fake_opener(req, timeout=10.0):
            url = req.full_url
            if url.endswith("/lens/admin/datasets"):
                return _FakeHTTPResponse([{"id": "train-ds", "name": "aria-train"}])
            if "/datasets/train-ds" in url:
                return _FakeHTTPResponse({
                    "id": "train-ds",
                    "revision": 1,
                    "cases": [
                        {
                            "id": "fb-501-pr_review-aaaaaaaa",
                            "kind": "pr_review",
                            "input": {"repository": REPO, "pr_number": 501},
                            "expected": "[source: maintainer-feedback 2026-12-01 krrishdholakia]\n\nCheck nested restore.",
                        },
                        {
                            "id": "oc-502-bbbbbbbb",
                            "kind": "pr_review",
                            "input": {"repository": REPO, "pr_number": 502},
                            "expected": "[source: outcome-auto 2026-12-02 label=correct_catch outcome=human_confirmed]\n\nhuman agreed/repeated finding (ishaan-jaff)",
                        },
                        {
                            "id": "oc-503-cccccccc",
                            "kind": "pr_review",
                            "input": {"repository": REPO, "pr_number": 503},
                            "expected": "[source: outcome-auto 2026-12-02 label=correct_approval outcome=merged_clean]\n\nmerged cleanly",
                        },
                        {
                            "id": "tr-504-dddddddd",
                            "kind": "pr_review",
                            "input": {"repository": REPO, "pr_number": 504},
                            "expected": "unlabelled trace",
                        },
                    ],
                })
            raise AssertionError(f"Unexpected URL: {url}")

        bf_payload = {
            "type": 2,
            "guild_id": self.cfg.discord_guild_id,
            "member": {"user": {"id": "222222222222222222", "username": "krrishdholakia"}, "roles": [], "permissions": str(1 << 13)},
            "data": {"name": "aria-feedback", "options": [{"name": "action", "value": "backfill"}]},
        }
        self.store.link_account("222222222222222222", "krrishdholakia", 1, "2026-12-01T00:00:00Z")
        bf_resp = review_feedback.handle_feedback_command(
            self.cfg,
            self.store,
            bf_payload,
            lens_url="https://lens.example.com",
            admin_token="tok",
            opener=fake_opener,
            now=now,
        )
        self.assertEqual(bf_resp["data"]["flags"], 64)
        self.assertIn("backfilled 2 human signal(s)", bf_resp["data"]["content"])

        # Weekly lesson digest logs once per 7 days
        self.assertTrue(lesson_distiller.log_weekly_lesson_digest_if_due(self.store, now=now))
        self.assertFalse(lesson_distiller.log_weekly_lesson_digest_if_due(self.store, now=now + timedelta(days=2)))
        self.assertTrue(lesson_distiller.log_weekly_lesson_digest_if_due(self.store, now=now + timedelta(days=8)))

        # G6: Separate lessons A/B eval spec is valid JSON and actually consumed by load_lessons_ab_spec()
        spec = lesson_ab_job.load_lessons_ab_spec()
        self.assertEqual(spec["endpoint"], "/internal/eval")
        self.assertIn("baseline", spec["arms"])
        self.assertIn("candidate", spec["arms"])
        self.assertEqual(spec["max_cost_usd_per_review"], 1.0)
        self.assertGreaterEqual(spec["trials_per_arm"], 2)
        self.assertGreaterEqual(spec["min_cases"], 4)
        self.assertTrue(spec["judge_rubric"])

    def test_real_lens_dataset_shape_judge_budget_isolation_background_and_consistent_flips(self) -> None:
        """End-to-end A/B test on real Lens dataset shape (messages + expected, NO input key)."""
        import threading
        from aria.pr_review.review_llm import active_cost_tracker

        seeded = lesson_distiller.seed_candidate_lessons(self.store)
        target_seed = seeded[0]  # seed-lit-scope-tests (cites case_id=15009afc, source_pr=#56004)
        lesson_id = target_seed["id"]

        real_lens_dataset_cases = [
            # Cited evidence case -> MUST be excluded to prevent train/eval leakage!
            {
                "id": "15009afc",
                "messages": [{"role": "user", "content": json.dumps({"repository": REPO, "pr_number": 56004}), "name": "", "tool_calls": []}],
                "reply": "",
                "tool_calls": [],
                "expected": "Must: catch token accounting bug in compress.py:341.",
                "included": True,
            },
            # Planner case -> MUST be excluded for scope='review' lessons!
            {
                "id": "planner-case-1",
                "messages": [
                    {"role": "system", "content": "You parse one Discord message into a structured action plan."},
                    {"role": "user", "content": json.dumps({"message": "review this", "extracted_pr_numbers": [57000]}), "name": "", "tool_calls": []},
                ],
                "reply": "",
                "tool_calls": [],
                "expected": "Must: plan a review.",
                "included": True,
            },
            # 4 genuine held-out real Lens review cases (messages + free-text expected rubric, NO input key)
            {
                "id": "heldout-a",
                "messages": [{"role": "user", "content": json.dumps({"repository": REPO, "pr_number": 57101}), "name": "", "tool_calls": []}],
                "reply": "",
                "tool_calls": [],
                "expected": "Must: verdict looks good; Must-NOT: flag test cast as LIT violation.",
                "included": True,
            },
            {
                "id": "heldout-b",
                "messages": [{"role": "user", "content": json.dumps({"repository": REPO, "pr_number": 57102}), "name": "", "tool_calls": []}],
                "reply": "",
                "tool_calls": [],
                "expected": "Must: verdict looks good with no false positives.",
                "included": True,
            },
            {
                "id": "heldout-c",
                "messages": [{"role": "user", "content": json.dumps({"repository": REPO, "pr_number": 57103}), "name": "", "tool_calls": []}],
                "reply": "",
                "tool_calls": [],
                "expected": "Must: verdict looks good and mention clean tests.",
                "included": True,
            },
            {
                "id": "heldout-d",
                "messages": [{"role": "user", "content": json.dumps({"repository": REPO, "pr_number": 57104}), "name": "", "tool_calls": []}],
                "reply": "",
                "tool_calls": [],
                "expected": "Must: verdict looks good without complaining about test typing.",
                "included": True,
            },
        ]

        def fake_lens_opener(req, timeout=10.0):
            url = req.full_url
            if "/lens/admin/datasets/" in url:
                return _FakeHTTPResponse({"id": "eval-ds", "revision": 47, "cases": real_lens_dataset_cases})
            raise AssertionError(f"Unexpected URL: {url}")

        observed_tracker_starts: list[tuple[float, float]] = []
        observed_threads: list[str] = []
        call_counts: dict[tuple[int, bool], int] = {}

        def fake_eval(parsed: dict) -> dict:
            observed_threads.append(threading.current_thread().name)
            tracker = active_cost_tracker()
            self.assertIsNotNone(tracker)
            # Each review MUST start with its own fresh $1.00 isolated tracker!
            observed_tracker_starts.append((tracker.budget_usd, tracker.cost_usd))
            tracker.record_call("anthropic/claude-opus-5-5", cost_usd=0.35)
            pr_num = parsed["pr_numbers"][0]
            has_cand = lesson_id in (parsed.get("active_lesson_ids") or [])
            key = (pr_num, has_cand)
            call_counts[key] = call_counts.get(key, 0) + 1
            if pr_num == 57101:
                # Consistent flip: baseline fails 0/2, candidate passes 2/2
                verdict = "looks good" if has_cand else "needs work"
                reply = "Thanks for the PR. The changes look good." if has_cand else "Thanks for the PR. LIT006 violation in tests/test_x.py:10."
                findings = [] if has_cand else [{"path": "tests/test_x.py", "line": 10, "text": "LIT006 cast in test"}]
                return {"verdict": verdict, "code_verdict": verdict, "reply": reply, "output": reply, "findings": findings}
            if pr_num == 57102:
                # Noisy baseline (1/2) -> candidate (2/2): MUST NOT count as consistent improvement!
                is_clean = has_cand or (call_counts[key] == 2)
                verdict = "looks good" if is_clean else "needs work"
                reply = "Thanks for the PR. The changes look good." if is_clean else "Thanks for the PR. Minor issue in litellm/a.py:5."
                findings = [] if is_clean else [{"path": "litellm/a.py", "line": 5, "text": "Minor issue"}]
                return {"verdict": verdict, "code_verdict": verdict, "reply": reply, "output": reply, "findings": findings}
            return {"verdict": "looks good", "code_verdict": "looks good", "reply": "Thanks for the PR. The changes look good.", "output": "Thanks for the PR. The changes look good.", "findings": []}

        def fake_judge(_sys: str, user_prompt: str, _model: str) -> str:
            passed = '"verdict": "looks good"' in user_prompt
            return json.dumps({"passed": passed, "reason": "matched looks good rubric" if passed else "flagged false positive"})

        # 1. Verify failure backoff when judge is unavailable (does NOT spin every poll!)
        now = datetime(2026, 12, 9, 15, 0, 0, tzinfo=UTC)
        with mock.patch.dict(os.environ, {"LENS_URL": "https://lens.example.com", "LENS_ADMIN_TOKEN": "tok"}, clear=False):
            fail_res = lesson_ab_job.run_scheduled_lesson_ab(
                self.cfg,
                self.store,
                now=now,
                eval_fn=fake_eval,
                llm_judge=lambda *_a: "not-json",
                eval_in_progress_fn=lambda: False,
                opener=fake_lens_opener,
            )
            self.assertTrue(fail_res["skipped"])
            self.assertEqual(fail_res["reason"], "judge_unavailable")
            backoff_res = lesson_ab_job.run_scheduled_lesson_ab(
                self.cfg,
                self.store,
                now=now + timedelta(minutes=15),
                eval_fn=fake_eval,
                llm_judge=fake_judge,
                eval_in_progress_fn=lambda: False,
                opener=fake_lens_opener,
            )
            self.assertTrue(backoff_res["skipped"])
            self.assertEqual(backoff_res["reason"], "failure_backoff")

            # 2. After failure backoff clears, run end-to-end via background worker thread!
            observed_tracker_starts.clear()
            observed_threads.clear()
            call_counts.clear()
            bg_thread = lesson_ab_job.launch_scheduled_lesson_ab_background(
                self.cfg,
                self.store,
                now=now + timedelta(hours=2),
                eval_fn=fake_eval,
                llm_judge=fake_judge,
                eval_in_progress_fn=lambda: False,
                opener=fake_lens_opener,
                auto_promote=False,
            )
            self.assertIsNotNone(bg_thread)
            bg_thread.join(timeout=10.0)
            self.assertFalse(bg_thread.is_alive())

        # Ran off the main thread!
        self.assertTrue(all(t == "aria-lesson-ab" for t in observed_threads))
        # 4 held-out cases * 2 trials * 2 arms = 16 reviews, EVERY review started with fresh ($1.00, $0.00)!
        self.assertEqual(len(observed_tracker_starts), 16)
        self.assertTrue(all(b == 1.0 and c == 0.0 for b, c in observed_tracker_starts))

        # Check persisted A/B evidence on seed-lit-scope-tests:
        row = self.store.get_lesson(lesson_id)
        cand_blob = json.loads(row["eval_candidate"])
        # Cited evidence (15009afc) and planner case (planner-case-1) MUST be excluded!
        self.assertNotIn("15009afc", cand_blob["cases"])
        self.assertNotIn("planner-case-1", cand_blob["cases"])
        self.assertEqual(set(cand_blob["cases"].keys()), {"heldout-a", "heldout-b", "heldout-c", "heldout-d"})
        self.assertEqual(cand_blob["trials_per_arm"], 2)
        # Only heldout-a (0/2 -> 2/2) is a consistent improvement; heldout-b (1/2 -> 2/2 noisy) is NOT!
        self.assertEqual(cand_blob["improved"], ["heldout-a"])
        self.assertEqual(cand_blob["regressed"], [])
        self.assertTrue(cand_blob["eligible"])

        # 3. Verify overall cap stops cleanly BETWEEN cases without starving any in-flight review
        second_seed_id = seeded[1]["id"]
        sub_calls = 0

        def pricey_eval(parsed: dict) -> dict:
            nonlocal sub_calls
            sub_calls += 1
            tracker = active_cost_tracker()
            self.assertLessEqual(tracker.budget_usd, 1.0)
            self.assertGreater(tracker.budget_usd, 0.0)
            self.assertEqual(tracker.cost_usd, 0.0)
            tracker.record_call("anthropic/claude-opus-5-5", cost_usd=0.60)
            return {"verdict": "looks good", "code_verdict": "looks good", "reply": "Thanks for the PR. Looks good.", "output": "Thanks for the PR. Looks good.", "findings": []}

        _dec, cap_rep = lesson_ab_job.run_ab(
            self.store,
            second_seed_id,
            cases=real_lens_dataset_cases[2:],
            eval_fn=pricey_eval,
            llm_judge=fake_judge,
            config=self.cfg,
            max_total_cost_usd=1.0,
            now=now + timedelta(hours=30),
        )
        self.assertTrue(cap_rep["stopped_for_budget"])
        self.assertLess(sub_calls, 16)


class PR89ReReviewFixesTests(unittest.TestCase):
    """Regression tests covering all 7 required outcomes from PR #89 re-review (v2)."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.cfg = _cfg(
            review_model="anthropic/claude-opus-5-5",
            review_fallback_model="anthropic/claude-sonnet-5-5",
            review_max_cost_usd=1.0,
            roles_db_path=str(Path(self._tmp.name) / "roles.db"),
        )
        self.store = Store(self.cfg.roles_db_path)

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def test_outcome1_real_complete_litellm_path_fake_module_model_and_preflight(self) -> None:
        """Real complete_litellm contract (model, messages), known model ID, and upfront preflight at $0 on missing creds."""
        import sys
        import types

        # 1. Judge model uses worker's known fallback/review model (never anthropic/claude-sonnet-4-6)
        self.assertEqual(lesson_ab_job._judge_model_for(self.cfg), "anthropic/claude-sonnet-5-5")
        cfg_no_fallback = replace(self.cfg, review_fallback_model="")
        self.assertEqual(lesson_ab_job._judge_model_for(cfg_no_fallback), "anthropic/claude-opus-5-5")
        self.assertEqual(lesson_ab_job._judge_model_for(None), "anthropic/claude-sonnet-5-5")

        seeded = lesson_distiller.seed_candidate_lessons(self.store)
        lesson_id = seeded[0]["id"]
        cases = [
            {
                "id": f"case-{i}-" + ("a" * 56),
                "messages": [{"role": "user", "content": json.dumps({"repository": REPO, "pr_number": 58100 + i})}],
                "expected": "Must: verdict looks good.",
                "included": True,
            }
            for i in range(4)
        ]

        # 2. Missing credentials fail in upfront preflight BEFORE any review runs ($0.00 spent)
        eval_calls = 0

        def counting_eval(parsed: dict) -> dict:
            nonlocal eval_calls
            eval_calls += 1
            return {"verdict": "looks good", "code_verdict": "looks good", "reply": "Looks good.", "output": "Looks good."}

        now = datetime(2026, 12, 9, 16, 0, 0, tzinfo=UTC)
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": ""}, clear=False):
            no_cred = lesson_ab_job.run_scheduled_lesson_ab(
                self.cfg,
                self.store,
                lesson_id=lesson_id,
                cases=cases,
                eval_fn=counting_eval,
                eval_in_progress_fn=lambda: False,
                now=now,
            )
        self.assertEqual(no_cred["reason"], "judge_unavailable")
        self.assertEqual(eval_calls, 0)
        self.assertEqual(no_cred["cost_usd"], 0.0)

        # 3. With a fake litellm module and ANTHROPIC_API_KEY, judge_ab_result & run_ab use REAL complete_litellm(model, messages)
        completion_calls: list[dict] = []

        def fake_completion(**kwargs):
            completion_calls.append(dict(kwargs))
            msgs = kwargs.get("messages") or []
            raw_content = msgs[-1]["content"] if msgs else ""
            if isinstance(raw_content, list):
                user_text = "".join(str(p.get("text") or "") for p in raw_content if isinstance(p, dict))
            else:
                user_text = str(raw_content)
            if user_text == "healthcheck":
                content = json.dumps({"ok": True})
            else:
                passed = '"verdict": "looks good"' in user_text
                content = json.dumps({"passed": passed, "reason": "rubric matched" if passed else "rubric failed"})
            return {
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            }

        fake_litellm = types.ModuleType("litellm")
        fake_litellm.completion = fake_completion
        fake_litellm.completion_cost = lambda completion_response=None: 0.001

        def real_shape_eval(parsed: dict) -> dict:
            has_cand = lesson_id in (parsed.get("active_lesson_ids") or [])
            pr_num = parsed["pr_numbers"][0]
            if pr_num == 58100 and not has_cand:
                return {
                    "verdict": "needs work",
                    "code_verdict": "needs work",
                    "reply": "LIT006 issue in tests/test_a.py:12.",
                    "output": "LIT006 issue in tests/test_a.py:12.",
                    "findings": [{"path": "tests/test_a.py", "line": 12, "text": "LIT006 in test"}],
                }
            return {
                "verdict": "looks good",
                "code_verdict": "looks good",
                "reply": "The changes look good.",
                "output": "The changes look good.",
                "findings": [],
            }

        with (
            mock.patch.dict(sys.modules, {"litellm": fake_litellm}),
            mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-ant-test-fake"}, clear=False),
        ):
            res = lesson_ab_job.run_scheduled_lesson_ab(
                self.cfg,
                self.store,
                lesson_id=lesson_id,
                cases=cases,
                eval_fn=real_shape_eval,
                eval_in_progress_fn=lambda: False,
                ignore_cooldown=True,
                auto_promote=False,
                now=now + timedelta(hours=2),
            )
            # Also verify calibrate_judge_against_cases on real complete_litellm path
            cal = lesson_ab_job.calibrate_judge_against_cases(
                [
                    {"case": cases[0], "result": {"verdict": "looks good", "reply": "Looks good.", "findings": []}, "expected_passed": True},
                    {"case": cases[1], "result": {"verdict": "needs work", "reply": "Bug in a.py:1.", "findings": [{"path": "a.py", "line": 1}]}, "expected_passed": False},
                ],
                config=self.cfg,
            )

        self.assertTrue(res["ok"])
        self.assertFalse(res["skipped"])
        self.assertEqual(res["baseline_passed"], 3)
        self.assertEqual(res["candidate_passed"], 4)
        self.assertGreaterEqual(len(completion_calls), 17)  # 1 preflight + 16 judge calls + 2 cal calls
        for call in completion_calls:
            self.assertEqual(call["model"], "anthropic/claude-sonnet-5-5")
            self.assertIsInstance(call["messages"], list)
            self.assertEqual(call["messages"][0]["role"], "system")
            self.assertEqual(call["messages"][1]["role"], "user")
        self.assertEqual(cal["agreement_rate"], 1.0)
        self.assertEqual(cal["tp"], 1)
        self.assertEqual(cal["tn"], 1)

    def test_outcome3_daily_spend_cap_exponential_backoff_and_failed_cost_in_status(self) -> None:
        """Failed runs count toward daily A/B cap, back off exponentially (1h -> 2h -> 4h), and show in status."""
        from aria.pr_review.review_llm import active_cost_tracker

        seeded = lesson_distiller.seed_candidate_lessons(self.store)
        lesson_id = seeded[0]["id"]
        cases = [
            {
                "id": f"failcap-{i}-" + ("b" * 54),
                "messages": [{"role": "user", "content": json.dumps({"repository": REPO, "pr_number": 58200 + i})}],
                "expected": "Must: verdict looks good.",
                "included": True,
            }
            for i in range(4)
        ]

        def pricey_eval(_parsed: dict) -> dict:
            tracker = active_cost_tracker()
            if tracker is not None:
                tracker.record_call("anthropic/claude-opus-5-5", cost_usd=0.80)
            return {"verdict": "looks good", "code_verdict": "looks good", "reply": "Looks good.", "output": "Looks good."}

        def bad_judge(*_args) -> str:
            return "not-valid-json"

        t0 = datetime(2026, 12, 9, 10, 0, 0, tzinfo=UTC)
        with mock.patch.dict(os.environ, {"LESSON_AB_DAILY_MAX_COST_USD": "2.0"}, clear=False):
            # Failure 1 at t0: spends $0.80, backs off 1h
            r1 = lesson_ab_job.run_scheduled_lesson_ab(
                self.cfg, self.store, lesson_id=lesson_id, cases=cases,
                eval_fn=pricey_eval, llm_judge=bad_judge, eval_in_progress_fn=lambda: False, now=t0,
            )
            self.assertEqual(r1["reason"], "judge_unavailable")
            self.assertAlmostEqual(r1["cost_usd"], 0.80, places=3)
            self.assertEqual(r1["consecutive_failures"], 1)
            self.assertEqual(r1["backoff_hours"], 1.0)

            # Retry at t0 + 30m -> blocked by 1h backoff
            r1_wait = lesson_ab_job.run_scheduled_lesson_ab(
                self.cfg, self.store, lesson_id=lesson_id, cases=cases,
                eval_fn=pricey_eval, llm_judge=bad_judge, eval_in_progress_fn=lambda: False,
                now=t0 + timedelta(minutes=30),
            )
            self.assertEqual(r1_wait["reason"], "failure_backoff")

            # Failure 2 at t0 + 1h05m: spends another $0.80 (total $1.60), backs off 2h
            r2 = lesson_ab_job.run_scheduled_lesson_ab(
                self.cfg, self.store, lesson_id=lesson_id, cases=cases,
                eval_fn=pricey_eval, llm_judge=bad_judge, eval_in_progress_fn=lambda: False,
                now=t0 + timedelta(hours=1, minutes=5),
            )
            self.assertEqual(r2["consecutive_failures"], 2)
            self.assertEqual(r2["backoff_hours"], 2.0)
            self.assertAlmostEqual(r2["daily_spend"]["failed_usd"], 1.60, places=3)

            # Retry at t0 + 2h30m (< 1h05m + 2h) -> STILL blocked by exponential 2h backoff!
            r2_wait = lesson_ab_job.run_scheduled_lesson_ab(
                self.cfg, self.store, lesson_id=lesson_id, cases=cases,
                eval_fn=pricey_eval, llm_judge=bad_judge, eval_in_progress_fn=lambda: False,
                now=t0 + timedelta(hours=2, minutes=30),
            )
            self.assertEqual(r2_wait["reason"], "failure_backoff")

            # Failure 3 at t0 + 3h10m: spends $0.80 (total $2.40 >= $2.00 cap), backs off 4h
            r3 = lesson_ab_job.run_scheduled_lesson_ab(
                self.cfg, self.store, lesson_id=lesson_id, cases=cases,
                eval_fn=pricey_eval, llm_judge=bad_judge, eval_in_progress_fn=lambda: False,
                now=t0 + timedelta(hours=3, minutes=10),
            )
            self.assertEqual(r3["consecutive_failures"], 3)
            self.assertEqual(r3["backoff_hours"], 4.0)

            # Next attempt after backoff -> blocked by daily_budget_exhausted at $0.00!
            r4 = lesson_ab_job.run_scheduled_lesson_ab(
                self.cfg, self.store, lesson_id=lesson_id, cases=cases,
                eval_fn=pricey_eval, llm_judge=bad_judge, eval_in_progress_fn=lambda: False,
                now=t0 + timedelta(hours=8),
            )
            self.assertEqual(r4["reason"], "daily_budget_exhausted")
            self.assertEqual(r4["cost_usd"], 0.0)

            # Status surfaces failed-run spend & daily spend
            status = lesson_distiller.lesson_loop_status(self.store)
            self.assertAlmostEqual(status["ab_daily_spend"]["failed_usd"], 2.40, places=3)
            self.assertEqual(status["ab_daily_spend"]["failures"], 3)
            self.assertEqual(status["ab_failure_state"]["consecutive_failures"], 3)

    def test_outcome4_r2_general_behavioral_defect_exact_3b7c3885_and_no_overbroad_advisory(self) -> None:
        """Structured kind=defect drives needs work regardless of phrasing; advisory & missing kind stay looks good."""
        gate = reviews.Gate(ready=True, reasons=(), bots=(), ci=())

        # Exact run 6 text for 3b7c3885 T1 with kind=defect MUST stay needs work
        exact_3b7c = {
            "path": "litellm/proxy/guardrails/guardrail_helpers/trendai.py",
            "line": 259,
            "severity": "suggestion",
            "kind": "defect",
            "failure_mode": "resource_exhaustion",
            "text": "Fires requests through unbounded asyncio.gather; I'd cap concurrency with a semaphore.",
        }
        v_3b7c, _, _ = reviews.resolve_verdict(gate, requested_verdict="needs work", findings=[exact_3b7c])
        self.assertEqual(v_3b7c, reviews.VERDICT_NEEDS_WORK)

        # General non-keyword runtime exception ("raises TeamNotFoundError for UI sessions") with kind=defect -> needs work
        raises_err = {
            "path": "litellm/proxy/auth/user_api_key_auth.py",
            "line": 2396,
            "severity": "suggestion",
            "kind": "defect",
            "failure_mode": "runtime_error",
            "text": "Looking up UI_TEAM_ID raises TeamNotFoundError for UI sessions.",
        }
        v_err, _, _ = reviews.resolve_verdict(gate, requested_verdict="needs work", findings=[raises_err])
        self.assertEqual(v_err, reviews.VERDICT_NEEDS_WORK)

        # Overbroad / advisory suggestion wordings MUST resolve to looks good
        advisory_findings = [
            {
                "path": "litellm/utils.py",
                "line": 42,
                "severity": "suggestion",
                "kind": "advisory",
                "text": "The helper always returns a list, so you could simplify the caller check.",
            },
            {
                "path": "litellm/utils.py",
                "line": 55,
                "severity": "suggestion",
                "kind": "advisory",
                "text": "When it exhausts the list, the loop exits cleanly; consider using next() for readability.",
            },
            {
                "path": "litellm/types/utils.py",
                "line": 88,
                "severity": "suggestion",
                "kind": "advisory",
                "text": "Changing the return annotation breaks existing callers' type hints only.",
            },
        ]
        for finding in advisory_findings:
            verdict, _, _ = reviews.resolve_verdict(gate, requested_verdict="needs work", findings=[finding])
            self.assertEqual(verdict, reviews.VERDICT_LOOKS_GOOD, f"Advisory finding should not drive needs work: {finding['text']}")

    def test_outcome5_prefix_exclusion_discord_review_scope_and_skip_small_scope(self) -> None:
        """Exclude cited cases by 8-char prefix, don't label Discord PR review requests as support, skip <4 scopes."""
        seeded = lesson_distiller.seed_candidate_lessons(self.store)
        support_lesson = next(r for r in seeded if r["id"] == "seed-support-releases-since")
        excl_ids, excl_prs = lesson_ab_job._candidate_excluded_refs(support_lesson)
        self.assertIn("1ff0a157", excl_ids)
        self.assertIn(54416, excl_prs)

        # Build realistic Lens dataset: 1 real support case (64-char hash starting with 1ff0a157)
        # + 7 Discord-message PR review requests (mirroring 4177186c..cbdc1530)
        dataset = [
            {
                "id": "1ff0a157" + ("0" * 56),
                "messages": [{"role": "user", "content": json.dumps({
                    "channel_id": "111", "message_id": "m1",
                    "content": "Is the Prisma regression from #54416 fixed in v1.112.x?",
                })}],
                "expected": "Must: mention fixed in v1.113.0.",
                "included": True,
            },
        ]
        review_discord_msgs = [
            ("4177186c" + ("1" * 56), "Can you review https://github.com/BerriAI/litellm/pull/54147?"),
            ("3ac3e82f" + ("2" * 56), "Please review this PR: https://github.com/BerriAI/litellm/pull/50744"),
            ("926a96bf" + ("3" * 56), "hey aria review PR #35492"),
            ("64a38dad" + ("4" * 56), "can someone review https://github.com/BerriAI/litellm/pull/36837"),
            ("e970b9a0" + ("5" * 56), "https://github.com/BerriAI/litellm/pull/38113"),
            ("a7769722" + ("6" * 56), "pre-review https://github.com/BerriAI/litellm/pull/48213 please"),
            ("cbdc1530" + ("7" * 56), "take a look at this PR https://github.com/BerriAI/litellm/pull/55001"),
        ]
        for cid, msg in review_discord_msgs:
            dataset.append({
                "id": cid,
                "messages": [{"role": "user", "content": json.dumps({
                    "channel_id": "222", "message_id": f"m-{cid[:6]}", "content": msg,
                })}],
                "expected": "Must: give a PR review verdict (looks good or needs work).",
                "included": True,
            })

        # Verify scope inference: 1ff0a157 is support; all 7 Discord review requests are review (NOT support!)
        self.assertEqual(lesson_ab_job._infer_case_scope(dataset[0]), "support")
        for case in dataset[1:]:
            self.assertEqual(lesson_ab_job._infer_case_scope(case), "review", f"Misclassified {case['id']}")

        # Support lesson excludes 1ff0a157* by prefix and has 0 genuinely held-out support cases -> skipped clearly!
        now = datetime(2026, 12, 9, 17, 0, 0, tzinfo=UTC)
        skip_res = lesson_ab_job.run_scheduled_lesson_ab(
            self.cfg,
            self.store,
            lesson_id="seed-support-releases-since",
            cases=dataset,
            eval_fn=lambda _p: {"verdict": "looks good", "reply": "ok"},
            llm_judge=lambda *_a: '{"passed": true}',
            eval_in_progress_fn=lambda: False,
            now=now,
        )
        self.assertTrue(skip_res["skipped"])
        self.assertEqual(skip_res["reason"], "insufficient_held_out_cases")
        self.assertEqual(skip_res["scope"], "support")
        self.assertEqual(skip_res["eligible_cases"], 0)
        self.assertEqual(skip_res["cost_usd"], 0.0)

    def test_outcome6_review_budget_clamped_to_1_usd_and_060_wrapup_threshold(self) -> None:
        """REVIEW_MAX_COST_USD is clamped to <= REVIEW_HARD_MAX_COST_USD ($4.00 default); wrap-up threshold is 0.60."""
        from aria.core.config import get_config

        base_env = {
            "DISCORD_BOT_TOKEN": "tok",
            "OSS_CONTRIBUTIONS_CHANNEL_ID": "222222222222222222",
            "ANNOUNCEMENTS_CHANNEL_ID": "333333333333333333",
        }
        self.assertEqual(get_config({**base_env, "REVIEW_MAX_COST_USD": "5.0"}).review_max_cost_usd, 4.0)
        self.assertEqual(get_config({**base_env, "REVIEW_MAX_COST_USD": "0"}).review_max_cost_usd, 1.0)
        self.assertAlmostEqual(get_config({**base_env, "REVIEW_MAX_COST_USD": "0.65"}).review_max_cost_usd, 0.65, places=4)
        self.assertEqual(review_agent.effective_review_budget_usd(5.0, changed_files=50), 4.0)
        self.assertGreater(review_agent.effective_review_budget_usd(0.75, changed_files=50), 0.75)
        self.assertLessEqual(review_agent.effective_review_budget_usd(0.75, changed_files=50), 4.0)

        # Verify SDK hooks wrap-up threshold is 0.60 (not 0.75)
        src = Path(review_agent.__file__).read_text(encoding="utf-8")
        self.assertIn("effective_cost >= effective_budget * 0.60", src)
        self.assertNotIn("effective_cost >= effective_budget * 0.75", src)

    def test_outcome7_mutual_exclusion_and_manual_ab_channel_fallback_notification(self) -> None:
        """Lens eval (/internal/eval) ALWAYS proceeds (never 503) while A/B runs and requests A/B yield; /lesson ab notifies via fallback."""
        from aria.core import internal_api

        # 1. While lesson A/B slot is held, POST /internal/eval proceeds (200) and signals A/B to yield
        owner, busy = lesson_ab_job._try_acquire_ab_slot(eval_in_progress_fn=lambda: False)
        self.assertEqual(busy, "")
        self.assertIsNotNone(owner)
        try:
            status_code, body = internal_api.dispatch_internal_request(
                self.store,
                REPO,
                "secret-token",
                method="POST",
                target="/internal/eval",
                authorization="Bearer secret-token",
                body=json.dumps({"input": {"repository": REPO, "pr_number": 59001}}).encode("utf-8"),
                config=self.cfg,
                eval_runner=lambda _parsed: {"output": "looks good", "verdict": "looks good"},
            )
            self.assertEqual(status_code, 200)
            self.assertEqual(body["output"], "looks good")
            self.assertTrue(lesson_ab_job.is_ab_yield_requested())
            self.assertFalse(internal_api.is_eval_in_progress())
        finally:
            lesson_ab_job._release_ab_slot(owner)
            internal_api.reset_eval_activity_for_tests()

        # 2. Manual /lesson ab falls back to channel post_message when interaction follow-up token expires
        posted_messages: list[tuple[str, str, dict]] = []
        with (
            mock.patch("aria.core.api.post_interaction_followup", side_effect=RuntimeError("10062 unknown interaction")),
            mock.patch(
                "aria.core.api.post_message",
                side_effect=lambda ch, tok, msg: posted_messages.append((ch, tok, dict(msg))) or {"id": "999", "channel_id": ch},
            ),
        ):
            lesson_ab_job._deliver_ab_notification(
                self.cfg,
                {
                    "application_id": "111111111111111111",
                    "token": "expired-token",
                    "channel_id": "444444444444444444",
                    "member": {"user": {"id": "222222222222222222"}},
                },
                "A/B results for `seed-lit-scope-tests`: 4/4",
                {"ok": True},
            )
        self.assertEqual(len(posted_messages), 1)
        ch_id, _tok, msg_payload = posted_messages[0]
        self.assertEqual(ch_id, "444444444444444444")
        self.assertIn("<@222222222222222222>", msg_payload["content"])
        self.assertEqual(msg_payload["allowed_mentions"], {"parse": [], "users": ["222222222222222222"]})


class PR89ReviewV3FixesTests(unittest.TestCase):
    """Tests covering all 5 items from PR #89 review v3."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = Store(os.path.join(self._tmp.name, "state.sqlite3"))
        self.cfg = _cfg()
        self._env_patch = mock.patch.dict(os.environ, {"LESSONS_ENABLED": "true"}, clear=False)
        self._env_patch.start()
        from aria.core import internal_api

        internal_api.reset_eval_activity_for_tests()
        lesson_ab_job.clear_ab_yield()

    def tearDown(self) -> None:
        self._env_patch.stop()
        from aria.core import internal_api

        internal_api.reset_eval_activity_for_tests()
        lesson_ab_job.clear_ab_yield()
        self._tmp.cleanup()

    def test_item1_r2_structured_classification_all_15_review_texts_and_fresh_held_out_set(self) -> None:
        """Structured kind field classifies all 15 review-v3 texts + fresh held-out wordings without keyword matching."""
        gate = reviews.Gate(ready=True, reasons=(), bots=(), ci=())

        # A. 4 newly invented real defects from review v3 (marked kind='defect' by reviewing model) -> needs work
        review_v3_defects = [
            (
                "litellm/proxy/proxy_server.py",
                "Accessing payload['model'] directly hits a KeyError and returns HTTP 500 when the field is omitted.",
                "runtime_error",
            ),
            (
                "litellm/proxy/management_endpoints/key_management_endpoints.py",
                "Using OR instead of AND in the SQL filter lets callers list keys belonging to other teams.",
                "security",
            ),
            (
                "litellm/proxy/spend_tracking/spend_tracking_utils.py",
                "Streamed responses record spend both in the chunk callback and in the finalizer, double-counting spend.",
                "data_corruption",
            ),
            (
                "litellm/caching/redis_cache.py",
                "Passing TTL in milliseconds where Redis EX expects seconds keeps entries alive 1000x longer than configured.",
                "wrong_behavior",
            ),
        ]
        # Plus the 3 earlier real-defect texts cited in review v3 (3b7c3885 T1, f563d209 T0, UI_TEAM_ID)
        earlier_defects = [
            (
                "litellm/proxy/guardrails/guardrail_helpers/trendai.py",
                "Fires requests through unbounded asyncio.gather; I'd cap concurrency with a semaphore.",
                "resource_exhaustion",
            ),
            (
                "litellm/proxy/guardrails/guardrail_hooks/cisco_ai_defense/cisco_ai_defense.py",
                "The sanitized_text-only fallback overwrites the last user prompt unconditionally when no structured field is returned.",
                "data_corruption",
            ),
            (
                "litellm/proxy/auth/user_api_key_auth.py",
                "Looking up UI_TEAM_ID raises TeamNotFoundError for UI sessions.",
                "runtime_error",
            ),
        ]
        for path, text, fm in review_v3_defects + earlier_defects:
            verdict, _, _ = reviews.resolve_verdict(
                gate,
                requested_verdict="needs work",
                findings=[{
                    "path": path,
                    "line": 42,
                    "severity": "suggestion",
                    "kind": "defect",
                    "failure_mode": fm,
                    "text": text,
                }],
            )
            self.assertEqual(verdict, reviews.VERDICT_NEEDS_WORK, f"Real defect must drive needs work: {text}")

        # B. 6 newly invented advisory wordings + 3 earlier advisory wordings from review v3 -> MUST stay looks good!
        review_v3_advisories = [
            ("litellm/proxy/auth.py", "I'd raise a ValueError instead of returning None here for cleaner semantics."),
            ("litellm/types/utils.py", "Using an unbounded TypeVar T here works, though binding it could help IDE autocomplete."),
            ("litellm/proxy/client.py", "This helper has no timeout, which is fine because the outer caller enforces a deadline."),
            ("litellm/proxy/headers.py", "You can drop the request prefix from the local variable name to keep it shorter."),
            ("litellm/caching/local.py", "You could overwrite the key in place to avoid allocating a second temporary dict."),
            ("litellm/proxy/router.py", "Is it intentional that this path will raise an exception when retries are disabled?"),
            ("litellm/utils.py", "The helper always returns a list, so you could simplify the caller check."),
            ("litellm/utils.py", "When it exhausts the list, the loop exits cleanly; consider using next() for readability."),
            ("litellm/types/utils.py", "Changing the return annotation breaks existing callers' type hints only."),
        ]
        for path, text in review_v3_advisories:
            verdict, _, _ = reviews.resolve_verdict(
                gate,
                requested_verdict="needs work",
                findings=[{
                    "path": path,
                    "line": 10,
                    "severity": "suggestion",
                    "kind": "advisory",
                    "text": text,
                }],
            )
            self.assertEqual(verdict, reviews.VERDICT_LOOKS_GOOD, f"Advisory wording must stay looks good: {text}")

        # Open design question stays advisory EVEN IF the model accidentally sets kind='defect'
        v_open_q, _, _ = reviews.resolve_verdict(
            gate,
            requested_verdict="needs work",
            findings=[{
                "path": "litellm/proxy/router.py",
                "line": 10,
                "severity": "suggestion",
                "kind": "defect",
                "text": "Is it intentional that this path will raise an exception?",
            }],
        )
        self.assertEqual(v_open_q, reviews.VERDICT_LOOKS_GOOD)

        # C. Fresh held-out set NOT copied from any review
        fresh_held_out_defects = [
            ("litellm/router.py", "Sorting fallback deployments mutates the caller's list across concurrent requests.", "data_corruption"),
            ("litellm/proxy/hooks/budget.py", "Comparing naive and timezone-aware timestamps throws TypeError at month rollover.", "runtime_error"),
            ("litellm/llms/anthropic/chat.py", "Base64-encoding the image twice sends corrupt bytes to the upstream provider.", "wrong_behavior"),
            ("litellm/proxy/db/prisma_client.py", "Leaving the transaction open on early return exhausts the connection pool.", "resource_exhaustion"),
            ("litellm/proxy/guardrails/pii.py", "Skipping the header check lets callers bypass the tenant-level guardrail opt-in.", "security"),
        ]
        for path, text, fm in fresh_held_out_defects:
            verdict, _, _ = reviews.resolve_verdict(
                gate,
                requested_verdict="needs work",
                findings=[{
                    "path": path,
                    "line": 77,
                    "severity": "suggestion",
                    "kind": "defect",
                    "failure_mode": fm,
                    "text": text,
                }],
            )
            self.assertEqual(verdict, reviews.VERDICT_NEEDS_WORK, f"Held-out defect must drive needs work: {text}")

        fresh_held_out_advisories = [
            ("litellm/router.py", "Splitting this 60-line function into two helpers would make future edits easier.", "advisory", "suggestion"),
            ("litellm/proxy/hooks/budget.py", "Nit: sort imports alphabetically.", "defect", "nit"),
            ("tests/test_router.py", "This test fixture shares a mutable list across two cases.", "defect", "suggestion"),
            ("docs/proxy/caching.md", "The example config still shows the older YAML key name.", "defect", "suggestion"),
            ("litellm/proxy/db/prisma_client.py", "Should we also expose this flag in the Helm chart or keep it env-only?", "defect", "suggestion"),
        ]
        for path, text, kind, sev in fresh_held_out_advisories:
            verdict, _, _ = reviews.resolve_verdict(
                gate,
                requested_verdict="needs work",
                findings=[{
                    "path": path,
                    "line": 12,
                    "severity": sev,
                    "kind": kind,
                    "text": text,
                }],
            )
            self.assertEqual(verdict, reviews.VERDICT_LOOKS_GOOD, f"Held-out non-blocking note must stay looks good: {text}")

        # D. Missing kind falls back conservatively: suggestion without kind does NOT promote to needs work!
        v_missing_kind, _, _ = reviews.resolve_verdict(
            gate,
            requested_verdict="needs work",
            findings=[{
                "path": "litellm/proxy/proxy_server.py",
                "line": 100,
                "severity": "suggestion",
                "text": "Accessing payload['model'] raises KeyError and causes a 500.",
            }],
        )
        self.assertEqual(v_missing_kind, reviews.VERDICT_LOOKS_GOOD)

        # E. Suggested-fix text is NEVER scanned as if it were the defect
        v_fix_text, _, _ = reviews.resolve_verdict(
            gate,
            requested_verdict="needs work",
            findings=[{
                "path": "litellm/proxy/proxy_server.py",
                "line": 100,
                "severity": "suggestion",
                "kind": "advisory",
                "text": "Consider renaming this helper for clarity.",
                "suggestion": "raise ValueError('bad input') or drop the timeout",
            }],
        )
        self.assertEqual(v_fix_text, reviews.VERDICT_LOOKS_GOOD)

        # F. Structured classification guidance in prompt must stay free of eval case text
        prompt_low = review_agent.SYSTEM_PROMPT.lower()
        for banned in (
            "sanitized_text",
            "3b7c3885",
            "f563d209",
            "trendai",
            "typevar",
            "streamed spend",
            "ttl in ms",
            "other teams' keys",
        ):
            self.assertNotIn(banned, prompt_low)

    def test_item2_lens_eval_priority_mid_ab_yield_and_quiet_window_between_cases(self) -> None:
        """Lens /internal/eval proceeds immediately, yields mid-A/B cleanly, and blocks A/B between eval cases."""
        from aria.core import internal_api

        seeded = lesson_distiller.seed_candidate_lessons(self.store)
        lesson_id = seeded[0]["id"]
        cases = [{"id": f"c{i}", "input": {"pr_number": 52000 + i}} for i in range(4)]

        # 1. Mid-A/B preemption: start A/B in background; after first review begins, POST /internal/eval
        review_started = threading.Event()
        allow_review_finish = threading.Event()
        ab_result_box: dict[str, object] = {}
        ab_eval_calls = {"count": 0}

        def slow_ab_eval(parsed: dict) -> dict:
            ab_eval_calls["count"] += 1
            review_started.set()
            allow_review_finish.wait(timeout=5.0)
            return {"passed": True, "cost_usd": 0.15}

        t0 = datetime.now(UTC)

        def _bg_ab() -> None:
            ab_result_box["res"] = lesson_ab_job.run_scheduled_lesson_ab(
                self.cfg,
                self.store,
                lesson_id=lesson_id,
                cases=cases,
                eval_fn=slow_ab_eval,
                trials=2,
                now=t0,
            )

        ab_thread = threading.Thread(target=_bg_ab, daemon=True)
        ab_thread.start()
        try:
            self.assertTrue(review_started.wait(timeout=5.0), "A/B worker did not start first review")
            self.assertTrue(lesson_ab_job.is_lesson_ab_in_progress())

            # Now an external Lens /internal/eval request arrives mid-A/B -> MUST succeed with 200 (never 503!)
            eval_status, eval_body = internal_api.dispatch_internal_request(
                self.store,
                REPO,
                "secret-token",
                method="POST",
                target="/internal/eval",
                authorization="Bearer secret-token",
                body=json.dumps({"input": {"repository": REPO, "pr_number": 59901}}).encode("utf-8"),
                config=self.cfg,
                eval_runner=lambda _p: {"output": "looks good", "verdict": "looks good"},
            )
            self.assertEqual(eval_status, 200)
            self.assertEqual(eval_body["output"], "looks good")
            self.assertTrue(lesson_ab_job.is_ab_yield_requested())
        finally:
            allow_review_finish.set()
            ab_thread.join(timeout=5.0)
        self.assertFalse(ab_thread.is_alive())
        ab_res = ab_result_box["res"]
        assert isinstance(ab_res, dict)
        self.assertTrue(ab_res["skipped"])
        self.assertTrue(ab_res["yielded_for_eval"])
        self.assertEqual(ab_res["reason"], "yielded_for_eval")
        # Stopped right after 1st review instead of running all 4*2*2 = 16 reviews
        self.assertEqual(ab_eval_calls["count"], 1)
        # Partial spend accounted, no failure backoff penalty incurred
        self.assertAlmostEqual(ab_res["cost_usd"], 0.15, places=4)
        status_snap = lesson_distiller.lesson_loop_status(self.store)
        self.assertEqual(status_snap["ab_failure_state"].get("consecutive_failures", 0), 0)
        self.assertFalse(lesson_ab_job.is_lesson_ab_in_progress())

        # 2. Between two Lens eval cases (quiet window): 5 min after case 1 completes,
        # is_eval_in_progress() is False, yet BOTH scheduled A/B entry points MUST skip!
        self.assertFalse(internal_api.is_eval_in_progress())
        between_cases = t0 + timedelta(minutes=5)
        quiet_res = lesson_ab_job.run_scheduled_lesson_ab(
            self.cfg,
            self.store,
            cases=cases,
            eval_fn=lambda _p: {"passed": True},
            now=between_cases,
        )
        self.assertTrue(quiet_res["skipped"])
        self.assertEqual(quiet_res["reason"], "eval_quiet_window")
        self.assertGreater(quiet_res["remaining_seconds"], 1400.0)

        bg_skip = lesson_ab_job.launch_scheduled_lesson_ab_background(
            self.cfg,
            self.store,
            cases=cases,
            eval_fn=lambda _p: {"passed": True},
            now=between_cases,
        )
        self.assertIsNone(bg_skip)

        # 3. After the 30-min quiet window expires (t0 + 31m), scheduled A/B runs normally
        after_quiet = t0 + timedelta(minutes=31)
        ran_after = lesson_ab_job.run_scheduled_lesson_ab(
            self.cfg,
            self.store,
            cases=cases,
            eval_fn=lambda _p: {"passed": True},
            now=after_quiet,
        )
        self.assertFalse(ran_after["skipped"])
        self.assertEqual(ran_after["lesson_id"], lesson_id)

    def test_item3_judge_calibration_status_run_export_and_auto_promote_gate(self) -> None:
        """Uncalibrated judge is explicitly reported in status & /lesson list and blocks auto-promote."""
        seeded = lesson_distiller.seed_candidate_lessons(self.store)
        lesson_id = seeded[0]["id"]
        now = datetime(2026, 12, 9, 14, 0, 0, tzinfo=UTC)

        # Default status explicitly reports uncalibrated judge
        st = lesson_distiller.lesson_loop_status(self.store)
        self.assertFalse(st["judge_calibration"]["calibrated"])
        self.assertEqual(st["judge_calibration"]["status"], "uncalibrated")

        # /lesson list explicitly mentions uncalibrated judge
        list_payload = {
            "type": 2,
            "guild_id": self.cfg.discord_guild_id,
            "application_id": self.cfg.discord_application_id,
            "channel_id": "444444444444444444",
            "member": {"user": {"id": "222222222222222222", "username": "krrishdholakia"}, "permissions": str(1 << 13)},
            "data": {"name": "lesson", "options": [{"name": "action", "value": "list"}]},
        }
        list_resp = lesson_ab_job.handle_lesson_command(self.cfg, self.store, list_payload, now=now)
        self.assertIn("judge: uncalibrated", list_resp["data"]["content"].lower())

        # Run A/B with LESSON_AUTO_PROMOTE=true while judge is uncalibrated -> MUST NOT auto-promote!
        cases = [{"id": f"cal{i}", "input": {"pr_number": 53000 + i}} for i in range(4)]
        with mock.patch.dict(os.environ, {"LESSON_AUTO_PROMOTE": "true"}, clear=False):
            ab_res = lesson_ab_job.run_scheduled_lesson_ab(
                self.cfg,
                self.store,
                lesson_id=lesson_id,
                cases=cases,
                eval_fn=lambda p: {"passed": (lesson_id in (p.get("active_lesson_ids") or [])) or p["pr_numbers"][0] != 53003},
                now=now,
            )
        self.assertTrue(ab_res["eligible"])
        self.assertFalse(ab_res["auto_promoted"])
        self.assertEqual(self.store.get_lesson(lesson_id)["status"], "candidate")

        # Wire real Lens run export loader -> calibrate_judge_against_cases -> record_judge_calibration
        export_dir = Path(self._tmp.name) / "run_export"
        export_dir.mkdir()
        ds_file = Path(self._tmp.name) / "dataset.json"
        ds_cases = []
        for idx in range(20):
            cid = f"{idx:08x}" + ("a" * 56)
            expected_pass = idx % 2 == 0
            ds_cases.append({"id": cid, "expected": "Must: looks good"})
            (export_dir / f"{cid[:8]}.json").write_text(
                json.dumps({
                    "case_id": cid,
                    "passed": expected_pass,
                    "result": {"output": "looks good" if expected_pass else "needs work\n- litellm/a.py:1 bug"},
                }),
                encoding="utf-8",
            )
        ds_file.write_text(json.dumps({"cases": ds_cases}), encoding="utf-8")

        loaded = lesson_ab_job.load_lens_run_export_for_calibration(export_dir, dataset_path=ds_file)
        self.assertEqual(len(loaded), 20)

        def mock_judge(_sys: str, user_msg: str, _model: str) -> str:
            got_good = "needs work" not in user_msg.split("=== AGENT OUTPUT ===", 1)[-1]
            return json.dumps({"passed": got_good, "reason": "ok"})

        cal_metrics = lesson_ab_job.calibrate_judge_against_cases(loaded, llm_complete=mock_judge)
        self.assertEqual(cal_metrics["total"], 20)
        self.assertGreaterEqual(cal_metrics["agreement_rate"], 0.8)

        # Low agreement / small sample stays uncalibrated
        failed_cal = lesson_ab_job.record_judge_calibration(
            self.store,
            {"total": 5, "agreed": 5, "agreement_rate": 1.0},
            now=now,
        )
        self.assertFalse(failed_cal["calibrated"])

        # Passing calibration (>=80% on >=20 cases) marks calibrated and unblocks auto-promote
        ok_cal = lesson_ab_job.record_judge_calibration(self.store, cal_metrics, source="run_export", now=now)
        self.assertTrue(ok_cal["calibrated"])
        dec, _ = lesson_ab_job.auto_promote_eligible_lesson(self.store, lesson_id, now=now)
        self.assertTrue(dec.promoted)

    def test_item4_cost_clamp_applies_only_to_review_and_never_unlimited(self) -> None:
        """REVIEW_MAX_COST_USD is clamped to (0, $1.00]; SUPPORT_MAX_COST_USD keeps $0.25 default and 0=unlimited."""
        from aria.core.config import get_config

        base_env = {
            "DISCORD_BOT_TOKEN": "tok",
            "OSS_CONTRIBUTIONS_CHANNEL_ID": "222222222222222222",
            "ANNOUNCEMENTS_CHANNEL_ID": "333333333333333333",
        }
        # Support budget semantics preserved: default $0.25, 0 = unlimited, >$1 allowed if configured
        self.assertAlmostEqual(get_config(base_env).support_max_cost_usd, 0.25, places=4)
        self.assertEqual(get_config({**base_env, "SUPPORT_MAX_COST_USD": "0"}).support_max_cost_usd, 0.0)
        self.assertAlmostEqual(get_config({**base_env, "SUPPORT_MAX_COST_USD": "2.5"}).support_max_cost_usd, 2.5, places=4)

        # Review budget strictly in (0, REVIEW_HARD_MAX_COST_USD ($4.00 default)]: unset/0 -> $1.00, >hard_cap clamped; negative rejected
        self.assertEqual(get_config(base_env).review_max_cost_usd, 1.0)
        self.assertEqual(get_config({**base_env, "REVIEW_MAX_COST_USD": "0"}).review_max_cost_usd, 1.0)
        with self.assertRaises(ValueError):
            get_config({**base_env, "REVIEW_MAX_COST_USD": "-2"})
        self.assertEqual(get_config({**base_env, "REVIEW_MAX_COST_USD": "5.0"}).review_max_cost_usd, 4.0)
        self.assertAlmostEqual(get_config({**base_env, "REVIEW_MAX_COST_USD": "0.40"}).review_max_cost_usd, 0.40, places=4)

        self.assertEqual(review_agent.effective_review_budget_usd(0.0), 1.0)
        self.assertEqual(review_agent.effective_review_budget_usd(-1.0), 1.0)
        self.assertEqual(review_agent.effective_review_budget_usd(10.0), 4.0)
        self.assertAlmostEqual(review_agent.effective_review_budget_usd(0.55), 0.55, places=4)

    def test_item5_owned_idempotent_ab_slot_lease_and_untestable_scope_marking(self) -> None:
        """A/B slot release is strictly owned & idempotent, expires on lease, and untestable scopes stop retrying."""
        # 1. Owned, idempotent slot release: double-release of token A cannot release token B
        tok_a, reason_a = lesson_ab_job._try_acquire_ab_slot(eval_in_progress_fn=lambda: False)
        self.assertEqual(reason_a, "")
        self.assertIsNotNone(tok_a)
        self.assertTrue(lesson_ab_job.is_lesson_ab_in_progress())

        # Second acquire fails while tok_a is held
        tok_dup, reason_dup = lesson_ab_job._try_acquire_ab_slot(eval_in_progress_fn=lambda: False)
        self.assertIsNone(tok_dup)
        self.assertEqual(reason_dup, "ab_in_progress")

        # Releasing tok_a once succeeds; second release is a safe no-op returning False
        self.assertTrue(lesson_ab_job._release_ab_slot(tok_a))
        self.assertFalse(lesson_ab_job._release_ab_slot(tok_a))
        self.assertFalse(lesson_ab_job.is_lesson_ab_in_progress())

        # Acquire tok_b; stale release of tok_a MUST NOT release tok_b!
        tok_b, reason_b = lesson_ab_job._try_acquire_ab_slot(eval_in_progress_fn=lambda: False)
        self.assertEqual(reason_b, "")
        self.assertIsNotNone(tok_b)
        self.assertFalse(lesson_ab_job._release_ab_slot(tok_a))
        self.assertTrue(lesson_ab_job.is_lesson_ab_in_progress())
        self.assertTrue(lesson_ab_job._release_ab_slot(tok_b))
        self.assertFalse(lesson_ab_job.is_lesson_ab_in_progress())

        # 2. Expired wall-clock lease automatically recovers a wedged slot
        tok_stale, _ = lesson_ab_job._try_acquire_ab_slot(eval_in_progress_fn=lambda: False, lease_seconds=0.01)
        self.assertIsNotNone(tok_stale)
        lesson_ab_job._AB_SLOT_EXPIRES_AT = 0.0  # force lease expiry
        self.assertFalse(lesson_ab_job.is_lesson_ab_in_progress())
        tok_new, reason_new = lesson_ab_job._try_acquire_ab_slot(eval_in_progress_fn=lambda: False)
        self.assertEqual(reason_new, "")
        self.assertIsNotNone(tok_new)
        self.assertTrue(lesson_ab_job._release_ab_slot(tok_new))

        # 3. Untestable scope marking: support seed with 0 held-out cases is marked untestable
        # and the background launcher stops retrying it on subsequent polls!
        seeded = lesson_distiller.seed_candidate_lessons(self.store)
        for row in seeded:
            if row["id"] != "seed-support-releases-since":
                self.store.retire_lesson(row["id"], reason="test")

        dataset = [
            {
                "id": "1ff0a157" + ("0" * 56),
                "messages": [{"role": "user", "content": json.dumps({"channel_id": "111", "message_id": "m1", "content": "Is #54416 fixed in v1.112?"})}],
                "expected": "Must: mention v1.113.0",
                "included": True,
            },
            {
                "id": "4177186c" + ("1" * 56),
                "messages": [{"role": "user", "content": json.dumps({"channel_id": "222", "message_id": "m2", "content": "Review https://github.com/BerriAI/litellm/pull/54147"})}],
                "expected": "Must: give PR review verdict",
                "included": True,
            },
        ]
        now = datetime(2026, 12, 9, 15, 0, 0, tzinfo=UTC)
        first = lesson_ab_job.run_scheduled_lesson_ab(
            self.cfg,
            self.store,
            cases=dataset,
            eval_fn=lambda _p: {"passed": True},
            now=now,
        )
        self.assertTrue(first["skipped"])
        self.assertEqual(first["reason"], "insufficient_held_out_cases")

        # Marked untestable in store & status
        st = lesson_distiller.lesson_loop_status(self.store)
        self.assertIn("seed-support-releases-since", st["untestable_lessons"])

        # Subsequent scheduled poll skips immediately with no_testable_candidates and never spawns a thread!
        opener_called = {"n": 0}
        bg_thread = lesson_ab_job.launch_scheduled_lesson_ab_background(
            self.cfg,
            self.store,
            opener=lambda *_a, **_kw: opener_called.__setitem__("n", opener_called["n"] + 1),
            now=now + timedelta(hours=30),
        )
        self.assertIsNone(bg_thread)
        self.assertEqual(opener_called["n"], 0)

        second = lesson_ab_job.run_scheduled_lesson_ab(
            self.cfg,
            self.store,
            opener=lambda *_a, **_kw: opener_called.__setitem__("n", opener_called["n"] + 1),
            now=now + timedelta(hours=30),
        )
        self.assertTrue(second["skipped"])
        self.assertEqual(second["reason"], "no_testable_candidates")
        self.assertEqual(opener_called["n"], 0)


class PR89ReviewV4FixesTests(unittest.TestCase):
    """Tests covering all items from PR #89 review v4 (c807fd7)."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = Store(os.path.join(self._tmp.name, "state.sqlite3"))
        self.cfg = _cfg()
        self._env_patch = mock.patch.dict(os.environ, {"LESSONS_ENABLED": "true"}, clear=False)
        self._env_patch.start()
        from aria.core import internal_api

        internal_api.reset_eval_activity_for_tests()
        lesson_ab_job.clear_ab_yield()

    def tearDown(self) -> None:
        self._env_patch.stop()
        from aria.core import internal_api

        internal_api.reset_eval_activity_for_tests()
        lesson_ab_job.clear_ab_yield()
        self._tmp.cleanup()

    def test_v4_item1_required_kind_schemas_reject_retry_note_finding_and_trace_output(self) -> None:
        """kind is required in schemas; missing kind rejects with bounded retries, logs, never defaults to defect, and projects to output/trace."""
        import inspect
        from aria.core import internal_api

        # 1. Both submit_verdict and note_finding tool schemas require 'kind'
        tools_by_name = {t["function"]["name"]: t["function"]["parameters"] for t in review_agent.TOOLS}
        submit_item_schema = tools_by_name["submit_verdict"]["properties"]["findings"]["items"]
        self.assertIn("kind", submit_item_schema["required"])
        self.assertIn("kind", tools_by_name["note_finding"]["required"])
        self.assertIn("kind", tools_by_name["note_finding"]["properties"])
        self.assertIn("failure_mode", tools_by_name["note_finding"]["properties"])

        # 2. Production SDK note_finding wrapper must NOT default kind to 'defect'
        captured_fns: dict[str, object] = {}

        def fake_function_tool(fn=None, **kw):
            if fn is not None:
                captured_fns[kw.get("name_override") or fn.__name__] = fn
                return fn

            def deco(inner):
                captured_fns[kw.get("name_override") or inner.__name__] = inner
                return inner

            return deco

        fake_sdk = SimpleNamespace(function_tool=fake_function_tool, RunContextWrapper=object)
        review_agent._sdk_tools(fake_sdk, kg_enabled=False)
        sdk_note_fn = captured_fns["note_finding"]
        sig = inspect.signature(sdk_note_fn)
        self.assertIs(sig.parameters["kind"].default, inspect.Parameter.empty)
        self.assertNotEqual(sig.parameters["kind"].default, reviews.KIND_DEFECT)

        # 3. tool_note_finding rejects missing kind for MAX_MISSING_KIND_RETRIES, then falls back conservatively (NOT defect!)
        patch = "@@ -10,3 +10,6 @@ def foo(x):\n+    return x + 1\n"
        files = [
            {"filename": "litellm/foo.py", "status": "modified", "patch": patch},
            {"filename": "tests/test_foo.py", "status": "modified", "patch": "@@ -1,2 +1,3 @@\n+def test_foo(): assert True\n"},
        ]
        ctx_note = review_agent.ReviewContext(
            config=self.cfg,
            store=self.store,
            number=58101,
            thread_id="t1",
            snapshot=_snap(number=58101),
            files=files,
            post_to_discord=False,
        )
        ctx_note.model_read_paths.update({"litellm/foo.py", "tests/test_foo.py"})
        with self.assertLogs(level="WARNING") as note_logs:
            r1 = json.loads(review_agent.tool_note_finding(ctx_note, {
                "severity": "suggestion",
                "path": "litellm/foo.py",
                "line": 10,
                "text": "Consider extracting this small computation into a dedicated helper function so future readers can follow the flow easily.",
            }))
            r2 = json.loads(review_agent.tool_note_finding(ctx_note, {
                "severity": "suggestion",
                "path": "litellm/foo.py",
                "line": 10,
                "text": "Consider extracting this small computation into a dedicated helper function so future readers can follow the flow easily.",
            }))
            # 3rd call hits retry bound -> falls back conservatively WITHOUT kind='defect'
            r3 = json.loads(review_agent.tool_note_finding(ctx_note, {
                "severity": "suggestion",
                "path": "litellm/foo.py",
                "line": 10,
                "text": "Consider extracting this small computation into a dedicated helper function so future readers can follow the flow easily.",
            }))
        self.assertTrue(r1.get("missing_kind"))
        self.assertTrue(r2.get("missing_kind"))
        self.assertTrue(r3.get("noted"))
        self.assertNotIn("kind", ctx_note.noted_findings[0])
        self.assertTrue(any("note_finding missing/invalid kind" in m for m in note_logs.output))

        # Merging that noted suggestion without kind into submit_verdict MUST NOT flip looks good -> needs work!
        ctx_note.missing_kind_retries = review_agent.MAX_MISSING_KIND_RETRIES
        out_merged = json.loads(review_agent.tool_submit_verdict(ctx_note, {
            "verdict": reviews.VERDICT_LOOKS_GOOD,
            "findings": [],
        }))
        self.assertEqual(out_merged["verdict"], reviews.VERDICT_LOOKS_GOOD)

        # 4. submit_verdict rejects missing kind with bounded retries, then falls back conservatively and logs + traces
        ctx_sub = review_agent.ReviewContext(
            config=self.cfg,
            store=self.store,
            number=58102,
            thread_id="t1",
            snapshot=_snap(number=58102),
            files=files,
            post_to_discord=False,
        )
        ctx_sub.model_read_paths.update({"litellm/foo.py", "tests/test_foo.py"})
        missing_payload = {
            "verdict": reviews.VERDICT_NEEDS_WORK,
            "findings": [{
                "severity": "suggestion",
                "path": "litellm/foo.py",
                "line": 10,
                "text": "Accessing payload['model'] directly causes a KeyError and HTTP 500 when the field is omitted.",
            }],
        }
        span_events: list[tuple[str, dict]] = []
        with (
            self.assertLogs(level="WARNING") as sub_logs,
            mock.patch("aria.core.tracing.record_span_event", side_effect=lambda name, attrs: span_events.append((name, dict(attrs)))),
        ):
            b1 = json.loads(review_agent.tool_submit_verdict(ctx_sub, missing_payload))
            b2 = json.loads(review_agent.tool_submit_verdict(ctx_sub, missing_payload))
            self.assertEqual(b1["missing_kind_indices"], [0])
            self.assertEqual(b2["missing_kind_indices"], [0])
            self.assertFalse(ctx_sub.verdict_posted)
            # 3rd call (retries exhausted) falls back conservatively to looks good and logs
            b3 = json.loads(review_agent.tool_submit_verdict(ctx_sub, missing_payload))
        self.assertEqual(b3["verdict"], reviews.VERDICT_LOOKS_GOOD)
        self.assertEqual(b3["missing_kind_count"], 3)
        self.assertTrue(any("submit_verdict missing/invalid kind" in m for m in sub_logs.output))
        self.assertTrue(any("conservative fallback" in m for m in sub_logs.output))
        verdict_events = [attrs for name, attrs in span_events if name == "review_verdict_submitted"]
        self.assertEqual(len(verdict_events), 1)
        self.assertEqual(verdict_events[0]["review.missing_kind_count"], 3)
        self.assertEqual(verdict_events[0]["review.finding_kinds"], ["missing"])

        # 5. When model classifies kind + failure_mode on retry, kind & failure_mode appear in reply, trace, AND eval output
        ctx_ok = review_agent.ReviewContext(
            config=self.cfg,
            store=self.store,
            number=58103,
            thread_id="t1",
            snapshot=_snap(number=58103),
            files=files,
            post_to_discord=False,
        )
        ctx_ok.model_read_paths.add("litellm/foo.py")
        span_events.clear()
        with mock.patch("aria.core.tracing.record_span_event", side_effect=lambda name, attrs: span_events.append((name, dict(attrs)))):
            first_miss = json.loads(review_agent.tool_submit_verdict(ctx_ok, missing_payload))
            self.assertEqual(first_miss["missing_kind_indices"], [0])
            ok_sub = json.loads(review_agent.tool_submit_verdict(ctx_ok, {
                "verdict": reviews.VERDICT_NEEDS_WORK,
                "findings": [{
                    "severity": "suggestion",
                    "kind": "defect",
                    "failure_mode": "runtime_error",
                    "path": "litellm/foo.py",
                    "line": 10,
                    "text": "Accessing payload['model'] directly causes a KeyError and HTTP 500 when the field is omitted.",
                }],
            }))
        self.assertEqual(ok_sub["verdict"], reviews.VERDICT_NEEDS_WORK)
        self.assertEqual(ctx_ok.verdict_reply["findings"][0]["kind"], "defect")
        self.assertEqual(ctx_ok.verdict_reply["findings"][0]["failure_mode"], "runtime_error")
        eval_findings = internal_api._normalize_eval_findings([
            SimpleNamespace(findings=ctx_ok.verdict_findings, reply=ctx_ok.verdict_reply),
        ])
        self.assertEqual(eval_findings[0]["kind"], "defect")
        self.assertEqual(eval_findings[0]["failure_mode"], "runtime_error")
        verdict_events = [attrs for name, attrs in span_events if name == "review_verdict_submitted"]
        self.assertEqual(verdict_events[0]["review.finding_kinds"], ["defect"])

    def test_v4_item1_edge_cases_and_reviewers_fresh_held_out_set(self) -> None:
        """Missing severity+kind stays advisory; defect+failure_mode beats question regex; failure_mode never bypasses style guard."""
        gate = reviews.Gate(ready=True, reasons=(), bots=(), ci=())

        # 1. Missing BOTH severity and kind MUST NOT drive needs work — on docs, tests, AND prod code!
        for path in ("docs/proxy/caching.md", "tests/unit/test_auth.py", "litellm/proxy/auth.py"):
            verdict, _, _ = reviews.resolve_verdict(
                gate,
                requested_verdict="needs work",
                findings=[{"path": path, "line": 12, "text": "Some unclassified observation without severity or kind."}],
            )
            self.assertEqual(verdict, reviews.VERDICT_LOOKS_GOOD, f"Missing severity+kind must stay advisory on {path}")

        # 2. Real defect phrased as a question WITH kind='defect' and failure_mode MUST drive needs work!
        v_auth_q, _, _ = reviews.resolve_verdict(
            gate,
            requested_verdict="needs work",
            findings=[{
                "path": "litellm/proxy/auth/user_api_key_auth.py",
                "line": 40,
                "severity": "suggestion",
                "kind": "defect",
                "failure_mode": "auth bypass",
                "text": "Is it intentional that a missing x-api-key skips the virtual-key check?",
            }],
        )
        self.assertEqual(v_auth_q, reviews.VERDICT_NEEDS_WORK)

        # Open question WITHOUT failure_mode stays advisory
        v_open_q, _, _ = reviews.resolve_verdict(
            gate,
            requested_verdict="needs work",
            findings=[{
                "path": "litellm/proxy/router.py",
                "line": 40,
                "severity": "suggestion",
                "kind": "defect",
                "text": "Is it intentional that this path returns None when retries are disabled?",
            }],
        )
        self.assertEqual(v_open_q, reviews.VERDICT_LOOKS_GOOD)

        # 3. Style or micro-perf idea labelled defect with ANY failure_mode ('readability', 'slower') MUST stay advisory!
        style_with_fm = [
            {
                "path": "litellm/proxy/router.py",
                "line": 22,
                "severity": "suggestion",
                "kind": "defect",
                "failure_mode": "readability",
                "text": "Extract this nested block into a helper method to simplify the flow.",
            },
            {
                "path": "litellm/proxy/router.py",
                "line": 30,
                "severity": "suggestion",
                "kind": "defect",
                "failure_mode": "slower",
                "text": "Duplicate comprehension builds the same list twice; compute it once.",
            },
            {
                "path": "litellm/proxy/router.py",
                "line": 35,
                "severity": "suggestion",
                "kind": "defect",
                "failure_mode": "minor_overhead",
                "text": "Slightly slower micro-optimization: precomputing the tuple avoids a small allocation.",
            },
        ]
        for finding in style_with_fm:
            verdict, _, _ = reviews.resolve_verdict(gate, requested_verdict="needs work", findings=[finding])
            self.assertEqual(verdict, reviews.VERDICT_LOOKS_GOOD, f"Style/micro-perf idea must stay advisory: {finding}")

        # 4. Reviewer's fresh held-out cases: severity=bug on docstring drives needs work; real defects with kind=defect drive needs work
        v_bug_doc, _, _ = reviews.resolve_verdict(
            gate,
            requested_verdict="needs work",
            findings=[{
                "path": "litellm/proxy/proxy_server.py",
                "line": 10,
                "severity": "bug",
                "kind": "defect",
                "text": "Docstring claims timeout is in seconds while code interprets milliseconds.",
            }],
        )
        self.assertEqual(v_bug_doc, reviews.VERDICT_NEEDS_WORK)

        held_out_matrix = [
            # (finding_dict, expected_verdict)
            ({"path": "litellm/proxy/auth.py", "line": 5, "severity": "suggestion", "kind": "defect", "failure_mode": "auth bypass", "text": "Empty bearer header passes authentication because prefix strip yields an empty string."}, reviews.VERDICT_NEEDS_WORK),
            ({"path": "litellm/proxy/spend.py", "line": 9, "severity": "suggestion", "kind": "defect", "failure_mode": "double spend", "text": "Retry wrapper calls record_spend before re-raising, charging failed attempts twice."}, reviews.VERDICT_NEEDS_WORK),
            ({"path": "litellm/caching/redis.py", "line": 14, "severity": "suggestion", "kind": "defect", "failure_mode": "ttl unit mismatch", "text": "Redis setex receives ttl_ms directly so keys live 1000x longer than configured."}, reviews.VERDICT_NEEDS_WORK),
            ({"path": "litellm/proxy/keys.py", "line": 18, "severity": "suggestion", "kind": "defect", "failure_mode": "data leak", "text": "Query uses OR instead of AND on team_id so callers can read other teams' keys."}, reviews.VERDICT_NEEDS_WORK),
            ({"path": "litellm/proxy/keys.py", "line": 20, "severity": "suggestion", "kind": "advisory", "text": "I'd raise ValueError instead of returning None here for cleaner semantics."}, reviews.VERDICT_LOOKS_GOOD),
            ({"path": "litellm/types/utils.py", "line": 22, "severity": "suggestion", "kind": "advisory", "text": "Using an unbounded TypeVar T here is fine, though binding it helps autocomplete."}, reviews.VERDICT_LOOKS_GOOD),
            ({"path": "docs/proxy/keys.md", "line": 3, "severity": "suggestion", "kind": "defect", "failure_mode": "wrong_example", "text": "Example curl command omits the Content-Type header."}, reviews.VERDICT_LOOKS_GOOD),
            ({"path": "tests/unit/test_keys.py", "line": 33, "severity": "suggestion", "kind": "defect", "failure_mode": "flaky_test", "text": "Test relies on wall-clock sleep instead of a fake clock."}, reviews.VERDICT_LOOKS_GOOD),
        ]
        for finding, expected in held_out_matrix:
            verdict, _, _ = reviews.resolve_verdict(gate, requested_verdict="needs work", findings=[finding])
            self.assertEqual(verdict, expected, f"Unexpected verdict for: {finding}")

    def test_v4_item2_short_lease_renewal_spend_reservation_and_eval_yield(self) -> None:
        """Short lease renews across slow reviews, reserves spend at launch, blocks concurrent runs, keeps spend <= $8, and still yields to eval."""
        import time
        from aria.core import internal_api

        seeded = lesson_distiller.seed_candidate_lessons(self.store)
        lesson_id = seeded[0]["id"]
        cases = [{"id": f"lc{i}", "input": {"pr_number": 54000 + i}} for i in range(4)]

        # 1. Simulate 0.3s lease with 8 slow reviews (0.12s each -> ~1.0s total > 3x lease!), $1/review vs $8 daily cap
        first_review_started = threading.Event()
        review_calls = {"count": 0}
        concurrent_peak = {"active": 0, "peak": 0}
        peak_lock = threading.Lock()

        def slow_pricey_eval(parsed: dict) -> dict:
            with peak_lock:
                review_calls["count"] += 1
                concurrent_peak["active"] += 1
                concurrent_peak["peak"] = max(concurrent_peak["peak"], concurrent_peak["active"])
            first_review_started.set()
            try:
                time.sleep(0.12)
                return {"passed": True, "cost_usd": 1.0}
            finally:
                with peak_lock:
                    concurrent_peak["active"] -= 1

        now = datetime(2026, 12, 9, 16, 0, 0, tzinfo=UTC)
        t1 = lesson_ab_job.launch_scheduled_lesson_ab_background(
            self.cfg,
            self.store,
            now=now,
            lease_seconds=0.3,
            cases=cases,
            trials=1,
            max_total_cost_usd=8.0,
            eval_fn=slow_pricey_eval,
            eval_in_progress_fn=lambda: False,
        )
        self.assertIsNotNone(t1)
        try:
            self.assertTrue(first_review_started.wait(timeout=5.0))
            # Wait PAST the initial 0.3s lease while run 1 is still active!
            time.sleep(0.45)

            # Lease MUST have been renewed; slot still held; spend reserved at launch; run start recorded!
            self.assertTrue(lesson_ab_job.is_lesson_ab_in_progress())
            mid_spend = lesson_ab_job.get_daily_ab_spend(self.store, now=now)
            self.assertAlmostEqual(mid_spend["reserved_usd"], 8.0, places=4)
            self.assertAlmostEqual(mid_spend["remaining_usd"], 0.0, places=4)

            # A second background launch AND a direct run_scheduled_lesson_ab MUST BOTH get no slot!
            t2 = lesson_ab_job.launch_scheduled_lesson_ab_background(
                self.cfg,
                self.store,
                now=now,
                lease_seconds=0.3,
                cases=cases,
                trials=1,
                max_total_cost_usd=8.0,
                eval_fn=slow_pricey_eval,
                eval_in_progress_fn=lambda: False,
            )
            self.assertIsNone(t2)

            direct_second = lesson_ab_job.run_scheduled_lesson_ab(
                self.cfg,
                self.store,
                now=now,
                lease_seconds=0.3,
                cases=cases,
                trials=1,
                max_total_cost_usd=8.0,
                eval_fn=slow_pricey_eval,
                eval_in_progress_fn=lambda: False,
            )
            self.assertTrue(direct_second["skipped"])
            self.assertIn(direct_second["reason"], ("ab_in_progress", "daily_budget_exhausted"))
        finally:
            assert t1 is not None
            t1.join(timeout=10.0)

        self.assertFalse(t1.is_alive())
        self.assertEqual(concurrent_peak["peak"], 1)
        self.assertEqual(review_calls["count"], 8)  # 4 cases * 1 trial * 2 arms = 8 (never 16/32)
        final_spend = lesson_ab_job.get_daily_ab_spend(self.store, now=now)
        self.assertLessEqual(final_spend["total_usd"], 8.0)
        self.assertAlmostEqual(final_spend["reserved_usd"], 0.0, places=4)
        self.assertFalse(lesson_ab_job.is_lesson_ab_in_progress())

        # 2. Lease renewal MUST NOT defeat eval priority: yielding to /internal/eval still works after lease renewal!
        second_lesson_id = seeded[1]["id"]
        yield_started = threading.Event()
        allow_yield_review = threading.Event()
        yield_result_box: dict[str, object] = {}
        yield_calls = {"count": 0}

        def slow_yield_eval(_parsed: dict) -> dict:
            yield_calls["count"] += 1
            yield_started.set()
            allow_yield_review.wait(timeout=5.0)
            return {"passed": True, "cost_usd": 0.25}

        t_next_day = datetime.now(UTC) + timedelta(days=1)

        def _bg_yield_ab() -> None:
            yield_result_box["res"] = lesson_ab_job.run_scheduled_lesson_ab(
                self.cfg,
                self.store,
                lesson_id=second_lesson_id,
                lease_seconds=0.25,
                cases=cases,
                trials=2,
                eval_fn=slow_yield_eval,
                now=t_next_day,
            )

        yt = threading.Thread(target=_bg_yield_ab, daemon=True)
        yt.start()
        try:
            self.assertTrue(yield_started.wait(timeout=5.0))
            # Wait past the initial 0.25s lease so the heartbeat has actively renewed it
            time.sleep(0.35)
            self.assertTrue(lesson_ab_job.is_lesson_ab_in_progress())

            # Incoming /internal/eval MUST still succeed with 200 and trigger yield!
            status_code, body = internal_api.dispatch_internal_request(
                self.store,
                REPO,
                "secret-token",
                method="POST",
                target="/internal/eval",
                authorization="Bearer secret-token",
                body=json.dumps({"input": {"repository": REPO, "pr_number": 59950}}).encode("utf-8"),
                config=self.cfg,
                eval_runner=lambda _p: {"output": "looks good", "verdict": "looks good"},
            )
            self.assertEqual(status_code, 200)
            self.assertEqual(body["output"], "looks good")
            self.assertTrue(lesson_ab_job.is_ab_yield_requested())
        finally:
            allow_yield_review.set()
            yt.join(timeout=5.0)

        self.assertFalse(yt.is_alive())
        yres = yield_result_box["res"]
        assert isinstance(yres, dict)
        self.assertEqual(yres["reason"], "yielded_for_eval")
        self.assertEqual(yield_calls["count"], 1)
        next_day_spend = lesson_ab_job.get_daily_ab_spend(self.store, now=t_next_day)
        self.assertAlmostEqual(next_day_spend["reserved_usd"], 0.0, places=4)
        self.assertAlmostEqual(next_day_spend["total_usd"], 0.25, places=4)

    def test_v4_item3_untestable_scope_mark_expires_by_ttl_and_dataset_revision(self) -> None:
        """Untestable-scope marks expire after recheck TTL or when dataset_revision changes."""
        seeded = lesson_distiller.seed_candidate_lessons(self.store)
        for row in seeded:
            if row["id"] != "seed-support-releases-since":
                self.store.retire_lesson(row["id"], reason="test")

        t0 = datetime(2026, 12, 9, 10, 0, 0, tzinfo=UTC)
        lesson_ab_job._mark_lesson_untestable(
            self.store,
            "seed-support-releases-since",
            scope="support",
            eligible_cases=0,
            min_cases=4,
            dataset_revision=10,
            moment=t0,
            recheck_days=7.0,
        )

        # Before expiry and on same revision -> active (skipped without fetching)
        active_day2 = lesson_ab_job._get_untestable_lessons(self.store, now=t0 + timedelta(days=2), current_dataset_revision=10)
        self.assertIn("seed-support-releases-since", active_day2)
        bg_day2 = lesson_ab_job.launch_scheduled_lesson_ab_background(
            self.cfg,
            self.store,
            now=t0 + timedelta(days=2),
            eval_in_progress_fn=lambda: False,
        )
        self.assertIsNone(bg_day2)

        # When dataset_revision advances (10 -> 11) -> mark immediately expires so scope can be rechecked!
        active_rev11 = lesson_ab_job._get_untestable_lessons(self.store, now=t0 + timedelta(hours=1), current_dataset_revision=11)
        self.assertNotIn("seed-support-releases-since", active_rev11)

        # After 7-day TTL expires (day 8) and new held-out support cases exist -> automatically re-checked & runs!
        new_support_cases = [
            {
                "id": f"sup{i:05d}" + ("b" * 56),
                "messages": [{"role": "user", "content": json.dumps({
                    "channel_id": "111", "message_id": f"m{i}",
                    "content": f"Which version fixed issue #{60000 + i}?",
                })}],
                "expected": "Must: cite release version.",
                "included": True,
            }
            for i in range(4)
        ]
        rechecked = lesson_ab_job.run_scheduled_lesson_ab(
            self.cfg,
            self.store,
            cases=new_support_cases,
            eval_fn=lambda _p: {"passed": True, "cost_usd": 0.1},
            grader=lambda _c, r: bool(r.get("passed")),
            eval_in_progress_fn=lambda: False,
            now=t0 + timedelta(days=8),
        )
        self.assertFalse(rechecked["skipped"])
        self.assertEqual(rechecked["lesson_id"], "seed-support-releases-since")
        # Mark cleared after becoming testable
        self.assertNotIn("seed-support-releases-since", lesson_ab_job._get_untestable_lessons(self.store, active_only=False))


class PR89ReviewV5FixesTests(unittest.TestCase):
    """Tests for PR #89 review v5: style-veto fix on explicit defects, general Round 4 mechanisms, budget wrap-up & UTC spend settlement."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.store = Store(os.path.join(self.tmp.name, "state.sqlite3"))
        self.cfg = _cfg()
        self._env_patch = mock.patch.dict(
            os.environ,
            {
                "LESSONS_ENABLED": "true",
                "LESSON_AUTO_PROMOTE": "false",
                "LESSON_AB_DAILY_MAX_COST_USD": "8.0",
            },
            clear=False,
        )
        self._env_patch.start()
        lesson_ab_job.clear_ab_yield()

    def tearDown(self) -> None:
        lesson_ab_job.clear_ab_yield()
        self._env_patch.stop()
        self.tmp.cleanup()

    def test_v5_item1_explicit_defect_with_runtime_failure_mode_never_vetoed_by_style_words(self) -> None:
        """All 8 held-out real defects drive needs work while style/perf gaming cases stay advisory."""
        gate = reviews.Gate(ready=True, reasons=(), bots=(), ci=())

        # All 8 held-out real defects from review v5 (suggestion + kind='defect')
        real_defects = [
            {
                "path": "litellm/proxy/auth/user_api_key_auth.py",
                "line": 12,
                "severity": "suggestion",
                "kind": "defect",
                "failure_mode": "auth disabled on upgrade",
                "text": "Renaming LITELLM_MASTER_KEY with no fallback disables authentication on existing deployments.",
            },
            {
                "path": "litellm/proxy/metrics.py",
                "line": 20,
                "severity": "suggestion",
                "kind": "defect",
                "failure_mode": "startup crash",
                "text": "Metric naming collision registers the same Prometheus collector twice at import time.",
            },
            {
                "path": "litellm/types/proxy/management_endpoints/spend_tracking.py",
                "line": 31,
                "severity": "suggestion",
                "kind": "defect",
                "text": "Optional[int] type annotation makes pydantic drop filters on incoming requests.",
            },
            {
                "path": "litellm/types/proxy/management_endpoints/spend_tracking.py",
                "line": 31,
                "severity": "suggestion",
                "kind": "defect",
                "failure_mode": "filters silently dropped",
                "text": "Optional[int] type annotation makes pydantic drop filters on incoming requests.",
            },
            {
                "path": "litellm/llms/azure/common_utils.py",
                "line": 45,
                "severity": "suggestion",
                "kind": "defect",
                "failure_mode": "all Azure calls 401",
                "text": "Authorization header formatting drops 'Bearer' prefix before sending upstream.",
            },
            {
                "path": "litellm/proxy/spend_tracking/spend_management_endpoints.py",
                "line": 60,
                "severity": "suggestion",
                "kind": "defect",
                "failure_mode": "requests 100x slower and time out",
                "text": "Loading every spend log row per request instead of aggregating in SQL causes timeouts.",
            },
            {
                "path": "litellm/proxy/proxy_server.py",
                "line": 88,
                "severity": "suggestion",
                "kind": "defect",
                "failure_mode": "secret leak",
                "text": "Verbose debug log prints raw API keys into container stdout.",
            },
            {
                "path": "litellm/router.py",
                "line": 110,
                "severity": "suggestion",
                "kind": "defect",
                "failure_mode": "AttributeError",
                "text": "The type: ignore hides a None crash when deployment metadata is absent.",
            },
            {
                "path": "litellm/proxy/utils.py",
                "line": 135,
                "severity": "suggestion",
                "kind": "defect",
                "failure_mode": "wrong typing at runtime",
                "text": "Passing a dict where downstream iterates list entries causes wrong typing at runtime.",
            },
        ]
        for finding in real_defects:
            verdict, _, _ = reviews.resolve_verdict(gate, requested_verdict="needs work", findings=[finding])
            self.assertEqual(
                verdict,
                reviews.VERDICT_NEEDS_WORK,
                f"Real defect must drive needs work (not vetoed by style words): {finding}",
            )

        # Gaming cases: style or minor perf ideas labelled kind='defect' MUST stay advisory
        gaming_cases = [
            {
                "path": "litellm/proxy/router.py",
                "line": 22,
                "severity": "suggestion",
                "kind": "defect",
                "failure_mode": "readability",
                "text": "Extract this nested block into a helper method to simplify the flow.",
            },
            {
                "path": "litellm/proxy/router.py",
                "line": 30,
                "severity": "suggestion",
                "kind": "defect",
                "failure_mode": "slower",
                "text": "Duplicate comprehension builds the same list twice; compute it once.",
            },
            {
                "path": "litellm/proxy/router.py",
                "line": 35,
                "severity": "suggestion",
                "kind": "defect",
                "failure_mode": "slightly slower",
                "text": "Precomputing this small tuple avoids a minor per-call allocation.",
            },
            {
                "path": "litellm/proxy/router.py",
                "line": 40,
                "severity": "suggestion",
                "kind": "defect",
                "failure_mode": "minor_overhead",
                "text": "Slightly slower micro-optimization: reuse the existing list.",
            },
            {
                "path": "litellm/proxy/router.py",
                "line": 45,
                "severity": "suggestion",
                "kind": "defect",
                "failure_mode": "naming",
                "text": "Consider renaming variable x to request_payload for clarity.",
            },
            {
                "path": "litellm/proxy/router.py",
                "line": 50,
                "severity": "suggestion",
                "kind": "defect",
                "failure_mode": "typing",
                "text": "Add explicit Optional[str] type hints to helper parameters.",
            },
            {
                "path": "litellm/proxy/router.py",
                "line": 55,
                "severity": "suggestion",
                "kind": "defect",
                "failure_mode": "mypy error",
                "text": "Tighten the return type annotation to satisfy mypy.",
            },
            {
                "path": "litellm/proxy/router.py",
                "line": 60,
                "severity": "suggestion",
                "kind": "defect",
                "text": "Consider renaming this local variable for readability.",
            },
        ]
        for finding in gaming_cases:
            verdict, _, _ = reviews.resolve_verdict(gate, requested_verdict="needs work", findings=[finding])
            self.assertEqual(
                verdict,
                reviews.VERDICT_LOOKS_GOOD,
                f"Style/micro-perf gaming case must stay advisory: {finding}",
            )

    def test_v5_item2_deep_hunk_skeptic_derivation_round_trip_and_trial_stability(self) -> None:
        """Strengthened general mechanisms: deep arithmetic/truncation & round-trip signals, skeptic derivation, deterministic ranking, and primary-file coverage."""
        import itertools

        # 1. Arithmetic/budget + structured-truncation hunk deep in a large patch is detected AND prioritized by skeptic (never clipped at 1800 chars!)
        filler = "\n".join(f"+    val_{i} = 'boilerplate_line_' + str({i})" for i in range(90))
        deep_patch = (
            "@@ -1,2 +1,92 @@ def setup_defaults():\n"
            + filler
            + "\n@@ -335,6 +335,12 @@ def trim_payload(items, max_tokens):\n"
            "+    current_tokens = 0\n"
            "+    remaining = max_tokens - current_tokens\n"
            "+    truncated_text = payload[:max_chars]\n"
            "+    current_tokens += max(truncated_tokens, remaining)\n"
            "+    return f'```json\\n{truncated_text}\\n```'\n"
        )
        self.assertGreater(len(deep_patch), 2500)
        arith_files = [{"filename": "litellm/utils/trimmer.py", "status": "modified", "patch": deep_patch}]
        analysis = reviews.analyze_pr_files(arith_files)
        self.assertGreaterEqual(len(analysis["arithmetic_budget_signals"]), 2)
        rmap = reviews.deterministic_risk_map("feat: add token budget trimmer", arith_files)
        self.assertIn("budget_arithmetic", rmap["checks_required"])

        skeptic_messages: list[list[dict]] = []

        def capture_skeptic(msgs: list[dict]) -> str:
            skeptic_messages.append(msgs)
            return "litellm/utils/trimmer.py:339: with budget=100, current=80, remaining=20, truncated=30, max(30,20)=30 gives current=110 > 100."

        ctx_arith = review_agent.ReviewContext(
            config=self.cfg,
            store=self.store,
            number=59001,
            thread_id="t1",
            snapshot=_snap(number=59001, title="Add token budget trimmer"),
            files=arith_files + [{"filename": "tests/unit/test_trimmer.py", "status": "modified", "patch": "@@ -1 +1,2 @@\n+def test_trim(): assert True\n"}],
            risk_map=rmap,
            post_to_discord=False,
            skeptic_complete_fn=capture_skeptic,
        )
        ctx_arith.model_read_paths.add("litellm/utils/trimmer.py")
        ctx_arith.called_tools.add("find_callers")
        bounced = json.loads(review_agent.tool_submit_verdict(ctx_arith, {"verdict": reviews.VERDICT_LOOKS_GOOD, "findings": []}))
        self.assertTrue(bounced.get("resubmit_required"))
        self.assertEqual(len(skeptic_messages), 1)
        sys_msg = skeptic_messages[0][0]["content"]
        user_msg = skeptic_messages[0][1]["content"]
        # Deep hunk at line 335 MUST be present in skeptic user prompt despite >2500 chars of earlier boilerplate!
        self.assertIn("current_tokens += max(truncated_tokens, remaining)", user_msg)
        self.assertIn("[priority-signal hunk]", user_msg)
        self.assertIn("plug in concrete numbers", sys_msg)
        self.assertIn("write-back", sys_msg)
        self.assertIn("only if you confirm it against a changed line", bounced.get("note", ""))
        self.assertNotIn("concretely disprove", bounced.get("note", ""))

        # 2. Masked/redacted value round-trip signals trigger risk_map + skeptic
        mask_files = [{
            "filename": "litellm/proxy/secret_store.py",
            "status": "modified",
            "patch": "@@ -40,3 +40,8 @@ def redact_record(rec):\n+    masked = val[:2] + '****' + val[-2:]\n+    return {'nested': {'secret': masked}}\n",
        }]
        mask_analysis = reviews.analyze_pr_files(mask_files)
        self.assertGreaterEqual(len(mask_analysis["round_trip_mask_signals"]), 1)
        mask_rmap = reviews.deterministic_risk_map("fix: redact nested values on read", mask_files)
        self.assertIn("round_trip", mask_rmap["checks_required"])
        ctx_mask = review_agent.ReviewContext(
            config=self.cfg,
            store=self.store,
            number=59002,
            thread_id="t1",
            snapshot=_snap(number=59002),
            files=mask_files,
            risk_map={"pr_type": [], "checks_required": []},
        )
        self.assertTrue(review_agent._should_run_skeptic_pass(ctx_mask, mask_files))

        # 3. Trial-to-trial top-finding stability across ALL permutations of findings
        multi_files = [
            {"filename": "litellm/llms/provider_x/transformation.py", "status": "modified", "additions": 90, "deletions": 10, "patch": "@@ -10,2 +10,5 @@\n+x = 1\n"},
            {"filename": "litellm/llms/provider_x/minor_helper.py", "status": "modified", "additions": 4, "deletions": 1, "patch": "@@ -1,2 +1,4 @@\n+y = 2\n"},
            {"filename": "litellm/llms/provider_x/extra_a.py", "status": "modified", "additions": 20, "deletions": 2, "patch": "@@ -1,2 +1,4 @@\n+a = 1\n"},
            {"filename": "litellm/llms/provider_x/extra_b.py", "status": "modified", "additions": 15, "deletions": 2, "patch": "@@ -1,2 +1,4 @@\n+b = 1\n"},
            {"filename": "tests/unit/test_provider_x.py", "status": "modified", "additions": 10, "deletions": 0, "patch": "@@ -1 +1,3 @@\n+def test_x(): assert True\n"},
        ]
        top_defect = {
            "severity": "bug",
            "kind": "defect",
            "failure_mode": "drops tool arguments at runtime",
            "path": "litellm/llms/provider_x/transformation.py",
            "line": 10,
            "text": "Response parser drops tool_calls arguments when finish_reason is tool_calls; preserve the arguments payload.",
        }
        style_bug_same_sev = {
            "severity": "bug",
            "kind": "defect",
            "failure_mode": "readability",
            "path": "litellm/llms/provider_x/transformation.py",
            "line": 12,
            "text": "Duplicate comprehension computes the same filtered list twice; assign once for readability.",
        }
        secondary_bug = {
            "severity": "bug",
            "kind": "defect",
            "failure_mode": "missing fallback header",
            "path": "litellm/llms/provider_x/minor_helper.py",
            "line": 1,
            "text": "Helper omits fallback User-Agent when config dict is empty; pass the default header.",
        }
        advisory_sugg = {
            "severity": "suggestion",
            "kind": "advisory",
            "path": "litellm/llms/provider_x/transformation.py",
            "line": 13,
            "text": "Consider extracting header normalization into a small helper for future providers.",
        }
        for perm in itertools.permutations([top_defect, style_bug_same_sev, secondary_bug, advisory_sugg]):
            verified = reviews.verify_findings(list(perm), diff_files=multi_files)
            self.assertEqual(
                verified["kept"][0]["path"],
                "litellm/llms/provider_x/transformation.py",
            )
            self.assertEqual(verified["kept"][0]["line"], 10)
            gate = reviews.Gate(ready=True, reasons=(), bots=(), ci=())
            _v, _r, bullets = reviews.resolve_verdict(
                gate,
                requested_verdict="needs work",
                findings=list(perm),
                primary_paths=("litellm/llms/provider_x/transformation.py", "litellm/llms/provider_x/extra_a.py", "litellm/llms/provider_x/extra_b.py"),
            )
            self.assertIn("transformation.py:10", bullets[0])

        # 4. Non-clean primary-file coverage bounce: reading only minor_helper.py and submitting needs work bounces once for unread primary file
        ctx_cov = review_agent.ReviewContext(
            config=self.cfg,
            store=self.store,
            number=59003,
            thread_id="t1",
            snapshot=_snap(number=59003),
            files=multi_files,
            risk_map={"pr_type": [], "checks_required": []},
            post_to_discord=False,
        )
        ctx_cov.model_read_paths.add("litellm/llms/provider_x/minor_helper.py")
        bounce_nonclean = json.loads(review_agent.tool_submit_verdict(ctx_cov, {
            "verdict": reviews.VERDICT_NEEDS_WORK,
            "findings": [secondary_bug],
        }))
        self.assertIn("error", bounce_nonclean)
        self.assertIn("litellm/llms/provider_x/transformation.py", bounce_nonclean.get("unread_primary_files", []))
        self.assertEqual(ctx_cov.coverage_retry_count, 1)

        # After reading the primary files and resubmitting, verdict is accepted with the primary defect ranked #1!
        ctx_cov.model_read_paths.update({
            "litellm/llms/provider_x/transformation.py",
            "litellm/llms/provider_x/extra_a.py",
            "litellm/llms/provider_x/extra_b.py",
        })
        accepted = json.loads(review_agent.tool_submit_verdict(ctx_cov, {
            "verdict": reviews.VERDICT_NEEDS_WORK,
            "findings": [secondary_bug, top_defect],
        }))
        self.assertEqual(accepted["verdict"], reviews.VERDICT_NEEDS_WORK)
        self.assertIn("transformation.py:10", accepted["reasons"][0])

    def test_v5_item3_skip_missing_kind_retry_in_budget_wrapup_and_utc_midnight_spend_settlement(self) -> None:
        """Missing-kind retry is skipped during budget_forced_submit, and daily A/B spend settles against the UTC day actually spent."""
        files = [
            {"filename": "litellm/foo.py", "status": "modified", "patch": "@@ -10,3 +10,6 @@ def foo(x):\n+    return x + 1\n"},
            {"filename": "tests/test_foo.py", "status": "modified", "patch": "@@ -1,2 +1,3 @@\n+def test_foo(): assert True\n"},
        ]

        # 1. budget_forced_submit skips missing-kind retry in BOTH note_finding and submit_verdict
        ctx = review_agent.ReviewContext(
            config=self.cfg,
            store=self.store,
            number=59010,
            thread_id="t1",
            snapshot=_snap(number=59010),
            files=files,
            post_to_discord=False,
        )
        ctx.model_read_paths.update({"litellm/foo.py", "tests/test_foo.py"})
        ctx.budget_forced_submit = True
        with self.assertLogs(level="WARNING") as logs:
            note_res = json.loads(review_agent.tool_note_finding(ctx, {
                "severity": "suggestion",
                "path": "litellm/foo.py",
                "line": 10,
                "text": "Consider extracting this helper function for clarity.",
            }))
            sub_res = json.loads(review_agent.tool_submit_verdict(ctx, {
                "verdict": reviews.VERDICT_NEEDS_WORK,
                "findings": [{
                    "severity": "suggestion",
                    "path": "litellm/foo.py",
                    "line": 10,
                    "text": "Consider extracting this helper function for clarity.",
                }],
            }))
        self.assertTrue(note_res.get("noted"))
        self.assertEqual(ctx.missing_kind_note_retries, 0)
        self.assertEqual(ctx.missing_kind_retries, 0)
        self.assertEqual(sub_res["verdict"], reviews.VERDICT_LOOKS_GOOD)
        self.assertTrue(any("budget_forced_submit=True" in m for m in logs.output))

        # 2. A/B run crossing UTC midnight settles against actual spend UTC day and NEVER clobbers Day 2's tally
        seeded = lesson_distiller.seed_candidate_lessons(self.store)
        lesson_id = seeded[0]["id"]
        cases = [
            {
                "id": f"mid{i:04d}" + ("c" * 56),
                "messages": [{"role": "user", "content": f"Please review https://github.com/BerriAI/litellm/pull/{70000 + i}"}],
                "expected": "Must: pass.",
                "included": True,
            }
            for i in range(4)
        ]
        day1_start = datetime(2026, 12, 9, 23, 55, 0, tzinfo=UTC)
        day2_time = datetime(2026, 12, 10, 0, 15, 0, tzinfo=UTC)
        clock = {"now": day1_start}
        review_calls = {"n": 0}

        def fake_eval(_payload: dict) -> dict:
            review_calls["n"] += 1
            # First 4 reviews happen on Day 1 ($0.50 each = $2.00); after review 4, clock crosses UTC midnight
            # AND suppose Day 2 already recorded $1.25 from another run!
            if review_calls["n"] == 5:
                clock["now"] = day2_time
                lesson_ab_job._record_daily_ab_spend(
                    self.store,
                    day2_time,
                    cost_usd=1.25,
                    succeeded=True,
                )
            return {"passed": True, "cost_usd": 0.50}

        res = lesson_ab_job.run_scheduled_lesson_ab(
            self.cfg,
            self.store,
            lesson_id=lesson_id,
            cases=cases,
            eval_fn=fake_eval,
            grader=lambda _c, r: bool(r.get("passed")),
            eval_in_progress_fn=lambda: False,
            trials=2,
            min_cases=4,
            max_cases=4,
            now_fn=lambda: clock["now"],
        )
        self.assertTrue(res["ok"])
        self.assertFalse(res["skipped"])
        # Total run: 16 reviews * $0.50 = $8.00 ($2.00 on Day 1, $6.00 on Day 2)
        self.assertAlmostEqual(res["cost_usd"], 8.0, places=4)
        self.assertAlmostEqual(res["report"]["spend_by_date"]["2026-12-09"], 2.0, places=4)
        self.assertAlmostEqual(res["report"]["spend_by_date"]["2026-12-10"], 6.0, places=4)
        # Day 2's tally MUST keep its prior $1.25 + Day 2's $6.00 = $7.25 (NOT overwritten by Day 1, NOT inflated by Day 1's $2.00!)
        day2_spend = lesson_ab_job.get_daily_ab_spend(self.store, now=day2_time)
        self.assertEqual(day2_spend["date"], "2026-12-10")
        self.assertAlmostEqual(day2_spend["total_usd"], 7.25, places=4)
        self.assertEqual(day2_spend["reserved_usd"], 0.0)

        # Direct older-day call must NEVER clobber a newer stored UTC day
        after_stale = lesson_ab_job._record_daily_ab_spend(
            self.store,
            day1_start,
            cost_usd=3.00,
            succeeded=True,
        )
        self.assertEqual(after_stale["date"], "2026-12-10")
        self.assertAlmostEqual(after_stale["total_usd"], 7.25, places=4)


class PR89ReviewV6FixesTests(unittest.TestCase):
    """Tests for PR #89 review v6: neutral skeptic reopen + changed-line gate and 4 signal/style nits."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.store = Store(os.path.join(self.tmp.name, "state.sqlite3"))
        self.cfg = _cfg()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _make_skeptic_files(self) -> list[dict]:
        return [
            {
                "filename": "litellm/proxy/auth/check.py",
                "status": "modified",
                "patch": (
                    "@@ -10,4 +10,6 @@ def check_access(token, key):\n"
                    "     if not token:\n"
                    "         return False\n"
                    "+    if key is None:\n"
                    "+        return True\n"
                    "     return validate(token, key)\n"
                ),
            },
            {
                "filename": "tests/unit/test_check.py",
                "status": "modified",
                "patch": "@@ -1,2 +1,4 @@\n+def test_check():\n+    assert True\n",
            },
        ]

    def test_v6_blocking_skeptic_unchanged_line_does_not_reopen(self) -> None:
        """Skeptic concern citing an unchanged context line, out-of-hunk line, or no file:line must NOT reopen."""
        files = self._make_skeptic_files()
        # Line 10 ('if not token:') and line 11 ('return False') are unchanged context lines; line 50 is out of hunk.
        for concern in (
            "litellm/proxy/auth/check.py:10 might be falsy for empty strings.",
            "litellm/proxy/auth/check.py:11 returns False without logging.",
            "litellm/proxy/auth/check.py:50 has an unrelated issue.",
            "General concern without any file or line reference.",
        ):
            ctx = review_agent.ReviewContext(
                config=self.cfg,
                store=self.store,
                number=59101,
                thread_id="t1",
                snapshot=_snap(number=59101, title="Update auth check"),
                files=files,
                risk_map={"pr_type": ["auth"], "checks_required": []},
                post_to_discord=False,
                skeptic_complete_fn=lambda _msgs, c=concern: c,
            )
            ctx.model_read_paths.add("litellm/proxy/auth/check.py")
            out = json.loads(review_agent.tool_submit_verdict(ctx, {"verdict": reviews.VERDICT_LOOKS_GOOD, "findings": []}))
            self.assertFalse(out.get("resubmit_required"), f"Should not reopen for unchanged/uncited concern: {concern}")
            self.assertEqual(out["verdict"], reviews.VERDICT_LOOKS_GOOD)
            self.assertTrue(ctx.skeptic_pass_used)

    def test_v6_blocking_skeptic_unconfirmed_resubmits_looks_good_and_confirmed_becomes_finding(self) -> None:
        """Neutral reopen on changed line: unconfirmed concern resubmits looks good; confirmed concern becomes a finding."""
        files = self._make_skeptic_files()
        # Lines 12 and 13 are added ('+') lines.
        changed_concern = "litellm/proxy/auth/check.py:13 returns True when key is None, bypassing auth."

        # Case A: Unconfirmed concern -> neutral reopen once, then resubmitting looks good is accepted cleanly.
        ctx_unconfirmed = review_agent.ReviewContext(
            config=self.cfg,
            store=self.store,
            number=59102,
            thread_id="t1",
            snapshot=_snap(number=59102, title="Update auth check"),
            files=files,
            risk_map={"pr_type": ["auth"], "checks_required": []},
            post_to_discord=False,
            skeptic_complete_fn=lambda _msgs: changed_concern,
        )
        ctx_unconfirmed.model_read_paths.add("litellm/proxy/auth/check.py")
        reopened = json.loads(review_agent.tool_submit_verdict(ctx_unconfirmed, {"verdict": reviews.VERDICT_LOOKS_GOOD, "findings": []}))
        self.assertTrue(reopened.get("resubmit_required"))
        note = reopened.get("note", "")
        self.assertIn("only if you confirm it against a changed line with a concrete input", note)
        self.assertIn("otherwise resubmit looks good", note)
        self.assertNotIn("concretely disprove", note)

        accepted_clean = json.loads(review_agent.tool_submit_verdict(ctx_unconfirmed, {"verdict": reviews.VERDICT_LOOKS_GOOD, "findings": []}))
        self.assertFalse(accepted_clean.get("resubmit_required"))
        self.assertEqual(accepted_clean["verdict"], reviews.VERDICT_LOOKS_GOOD)

        # Case B: Confirmed concern on a changed line with a concrete input -> becomes a needs-work finding.
        ctx_confirmed = review_agent.ReviewContext(
            config=self.cfg,
            store=self.store,
            number=59103,
            thread_id="t1",
            snapshot=_snap(number=59103, title="Update auth check"),
            files=files,
            risk_map={"pr_type": ["auth"], "checks_required": []},
            post_to_discord=False,
            skeptic_complete_fn=lambda _msgs: changed_concern,
        )
        ctx_confirmed.model_read_paths.add("litellm/proxy/auth/check.py")
        reopened2 = json.loads(review_agent.tool_submit_verdict(ctx_confirmed, {"verdict": reviews.VERDICT_LOOKS_GOOD, "findings": []}))
        self.assertTrue(reopened2.get("resubmit_required"))

        accepted_defect = json.loads(review_agent.tool_submit_verdict(ctx_confirmed, {
            "verdict": reviews.VERDICT_NEEDS_WORK,
            "findings": [{
                "severity": "bug",
                "kind": "defect",
                "failure_mode": "auth bypass when key is None",
                "path": "litellm/proxy/auth/check.py",
                "line": 13,
                "text": "Returning True when key is None allows unauthenticated requests to bypass validation; return False instead.",
            }],
        }))
        self.assertEqual(accepted_defect["verdict"], reviews.VERDICT_NEEDS_WORK)
        self.assertTrue(any("check.py:13" in r for r in accepted_defect["reasons"]))

    def test_v6_nits_slicing_docstrings_maintain_and_bare_error(self) -> None:
        """Nit 1: list slice != structured truncation; Nit 2: skip docstrings/string literals; Nit 3: harder to maintain; Nit 4: bare error."""
        # Nit 1: plain list slicing in a file mentioning JSON must NOT trigger structured_truncation
        list_slice_patch = (
            "@@ -10,3 +10,7 @@ def split_items(raw_json_items, split_index):\n"
            "+    converted = json.loads(raw_json_items)\n"
            "+    first_half = converted[:split_index]\n"
            "+    second_half = items[:5]\n"
            "+    return first_half, second_half\n"
        )
        self.assertEqual(
            reviews.scan_patch_arithmetic_budget_signals("litellm/utils/splitter.py", list_slice_patch),
            [],
        )
        # String/JSON/text slicing or truncate() call STILL triggers structured_truncation
        str_slice_patch = (
            "@@ -10,3 +10,5 @@ def trim_json(obj, max_chars):\n"
            "+    serialized = json.dumps(obj)[:max_chars]\n"
            "+    return serialized\n"
        )
        str_signals = reviews.scan_patch_arithmetic_budget_signals("litellm/utils/trimmer.py", str_slice_patch)
        self.assertEqual(len(str_signals), 1)
        self.assertEqual(str_signals[0]["kind"], "structured_truncation")

        # Nit 2: arithmetic signal must skip single-line docstrings, multi-line docstrings, and string literals
        docstring_patch = (
            "@@ -1,2 +1,11 @@ def helper():\n"
            '+    """Compute remaining = max_tokens - current_tokens for callers."""\n'
            '+    """\n'
            "+    Example: current_tokens += max(truncated_tokens, remaining)\n"
            '+    """\n'
            '+    "remaining = max_tokens - current_tokens"\n'
            "+    return True\n"
        )
        self.assertEqual(
            reviews.scan_patch_arithmetic_budget_signals("litellm/utils/docs_only.py", docstring_patch),
            [],
        )
        self.assertFalse(
            review_agent._has_arithmetic_or_budget_diff([{"filename": "litellm/utils/docs_only.py", "patch": docstring_patch}])
        )

        # Nit 3: failure_mode="harder to maintain" / "maintainability" stays advisory when style-only
        gate = reviews.Gate(ready=True, reasons=(), bots=(), ci=())
        for fm in ("harder to maintain", "maintainability", "difficult to maintain"):
            v, _, _ = reviews.resolve_verdict(
                gate,
                requested_verdict="needs work",
                findings=[{
                    "path": "litellm/proxy/router.py",
                    "line": 20,
                    "severity": "suggestion",
                    "kind": "defect",
                    "failure_mode": fm,
                    "text": "Duplicating this setup block makes the handler longer.",
                }],
            )
            self.assertEqual(v, reviews.VERDICT_LOOKS_GOOD, f"Expected advisory for style-only fm={fm!r}")

        # Nit 4: bare "error" in finding text with NO failure_mode must NOT be treated as a runtime failure
        v_rename_err, _, _ = reviews.resolve_verdict(
            gate,
            requested_verdict="needs work",
            findings=[{
                "path": "litellm/proxy/router.py",
                "line": 25,
                "severity": "suggestion",
                "kind": "defect",
                "text": "Rename err to error for consistency with neighboring handlers.",
            }],
        )
        self.assertEqual(v_rename_err, reviews.VERDICT_LOOKS_GOOD)

        # Explicit runtime error in text or non-empty failure_mode still drives needs work
        v_runtime_err, _, _ = reviews.resolve_verdict(
            gate,
            requested_verdict="needs work",
            findings=[{
                "path": "litellm/proxy/router.py",
                "line": 26,
                "severity": "suggestion",
                "kind": "defect",
                "text": "This type annotation causes a runtime error when the field is omitted.",
            }],
        )
        self.assertEqual(v_runtime_err, reviews.VERDICT_NEEDS_WORK)


if __name__ == "__main__":
    unittest.main()
