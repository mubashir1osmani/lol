"""Regression tests for Round 4 Aria PR-review fixes (R2-R9) and end-to-end self-improvement (G1-G6).

All tests run strictly offline with stdlib unittest and mocks only.
"""

from __future__ import annotations

import json
import os
import tempfile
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

        # maintainer_question kind never drives needs work even without severity="suggestion".
        q_only = [
            {
                "kind": reviews.KIND_MAINTAINER_QUESTION,
                "severity": "bug",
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
        ok, problem = citations.reply_matches_verdict(neutral, ctx.verdict_reply)
        self.assertTrue(ok, problem)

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

        # 2. round_trip requires symbol() on an inverse helper
        ctx_rt = review_agent.ReviewContext(
            config=self.cfg,
            store=self.store,
            number=56010,
            thread_id="t1",
            snapshot=_snap(number=56010),
            files=[{"filename": "litellm/proxy/creds.py", "status": "modified", "patch": "@@ -1 +1 @@\n+mask_secret(d)\n"}],
            risk_map={"pr_type": [], "checks_required": ["round_trip"], "inverse_paths_hint": ["update", "restore", "_kept_value"]},
        )
        ctx_rt.model_read_paths.add("litellm/proxy/creds.py")
        missing_rt = review_agent._missing_coverage_checks(ctx_rt, ctx_rt.files)
        self.assertIn("round_trip", missing_rt)
        ctx_rt.inspected_symbols.add("update_credential")
        missing_rt_after = review_agent._missing_coverage_checks(ctx_rt, ctx_rt.files)
        self.assertNotIn("round_trip", missing_rt_after)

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

        # Dynamic budget scaling: <=10 files stays $1.00, small test caps preserved, >10 files scales up to $2.50
        self.assertEqual(review_agent.effective_review_budget_usd(1.0, changed_files=5), 1.0)
        self.assertEqual(review_agent.effective_review_budget_usd(1.0, changed_files=10), 1.0)
        self.assertEqual(review_agent.effective_review_budget_usd(0.05, changed_files=29), 0.05)
        self.assertEqual(review_agent.effective_review_budget_usd(1.0, changed_files=29), 2.16)
        self.assertEqual(review_agent.effective_review_budget_usd(1.0, changed_files=80), 2.5)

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
            sr = json.loads(review_agent.tool_search_code(ctx, {"query": "get_team_object"}))
            fc = json.loads(review_agent.tool_find_callers(ctx, {"symbol": "get_team_object"}))

        self.assertEqual(seen_tokens, ["ghp_test_token", "ghp_test_token"])
        self.assertFalse(sr["available"])
        self.assertEqual(sr["error_code"], "search_code_unavailable")
        self.assertEqual(sr["hits"], [])
        self.assertEqual(fc["source"], "pr_diff_fallback")
        self.assertEqual(fc["error_code"], "search_code_unavailable")
        self.assertEqual(fc["callers"][0]["path"], "litellm/proxy/auth.py")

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

        # Maintainer /lesson action:ab runs on second seed and returns A/B table ephemerally
        second_seed_id = seeded[1]["id"]
        mod_payload = {
            "type": 2,
            "guild_id": self.cfg.discord_guild_id,
            "application_id": self.cfg.discord_application_id,
            "member": {"user": {"id": "222222222222222222", "username": "krrishdholakia"}, "permissions": str(1 << 13)},
            "data": {
                "name": "lesson",
                "options": [
                    {"name": "action", "value": "ab"},
                    {"name": "id", "value": second_seed_id},
                ],
            },
        }
        ab_resp = lesson_ab_job.handle_lesson_command(
            self.cfg,
            self.store,
            mod_payload,
            ab_cases=cases,
            ab_eval_fn=lambda parsed: {"passed": (second_seed_id in (parsed.get("active_lesson_ids") or [])) or parsed["pr_numbers"][0] != 50003},
        )
        self.assertEqual(ab_resp["data"]["flags"], 64)
        self.assertIn("A/B results", ab_resp["data"]["content"])
        self.assertIn("3/4", ab_resp["data"]["content"])
        self.assertIn("4/4", ab_resp["data"]["content"])

        # Safe auto-promote activates first seed once enabled (seed + >=4 cases + 0 regressions + >=1 improvement)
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

        sig1 = lesson_distiller.signal_from_queue_row(_outcome_row(2001, "krrishdholakia"))
        self.assertIsNotNone(sig1)
        self.assertEqual(sig1["source"], "human_confirmed_eval")
        self.assertEqual(sig1["author"], "krrishdholakia")
        self.assertNotIn("[source:", sig1["text"])

        lesson_distiller.record_pending_lesson_signals(
            self.store,
            [_outcome_row(2001, "krrishdholakia"), _outcome_row(2002, "krrishdholakia"), _outcome_row(2003, "krrishdholakia")],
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

        # Add a 2nd human author -> distillation runs and creates candidate lesson!
        lesson_distiller.record_pending_lesson_signals(self.store, [_outcome_row(2004, "ishaan-jaff")])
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

        # G6: Separate lessons A/B eval spec exists and is valid JSON
        spec_path = Path(__file__).resolve().parent.parent / "evals" / "lens_lessons_eval_spec.json"
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        self.assertEqual(spec["endpoint"], "/internal/eval")
        self.assertIn("baseline", spec["arms"])
        self.assertIn("candidate", spec["arms"])


if __name__ == "__main__":
    unittest.main()
