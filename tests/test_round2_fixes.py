"""Offline mock-only unit tests covering Round 2 review (R1-R10), eval harness (H1-H7), and support (S1-S2) fixes."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError

from aria.core import api as core_api
from aria.core.config import Config
from aria.core.internal_api import _handle_eval_request, parse_eval_input
from aria.core.store import Store
from aria.core.tracing import capture_trace_id
from aria.pr_review import review_agent, review_examples, review_github
from aria.pr_review.citations import cite_findings, render_finding_bullet, render_verdict_reply
from aria.pr_review.review_github import Snapshot, gather_snapshot
from aria.pr_review.review_planner import ReviewPlan
from aria.pr_review.review_recheck import evaluate_recheck_llm
from aria.pr_review.reviews import (
    VERDICT_LOOKS_GOOD,
    VERDICT_NEEDS_WORK,
    _format_looks_good_status_reply,
    analyze_pr_files,
    assess_gate,
    contains_banned_stock_phrase,
    has_genuine_thank_you,
    is_staff_pr_author,
    resolve_verdict,
    verify_findings,
)
from aria.support.support_agent import _run_support_question, get_releases_since

SHA_BASE = "a" * 40
SHA_HEAD = "b" * 40
SHA_PINNED = "c" * 40


def _make_config(db_path: Path, **overrides: object) -> Config:
    base = Config(
        discord_token="test-discord-token",
        contributions_channel_id="100000000000000001",
        announcements_channel_id="100000000000000002",
        github_repository="BerriAI/litellm",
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
    )
    return replace(base, **overrides) if overrides else base


def _make_snapshot(**overrides: object) -> Snapshot:
    defaults: dict[str, object] = {
        "number": 26000,
        "title": "fix(proxy): guard empty key",
        "head_sha": SHA_HEAD,
        "base_sha": SHA_BASE,
        "draft": False,
        "merged": False,
        "state": "open",
        "mergeable": True,
        "mergeable_state": "clean",
        "author_login": "contributor",
        "author_id": 42,
        "author_association": "NONE",
        "reviews": [],
        "comments": [],
        "threads": [],
        "check_runs": [],
        "combined_state": None,
    }
    defaults.update(overrides)
    return Snapshot(**defaults)  # type: ignore[arg-type]


def _call_eval(cfg: Config, store: Store, payload: dict) -> tuple[int, dict]:
    return _handle_eval_request(
        store,
        cfg.github_repository,
        json.dumps(payload).encode("utf-8"),
        idempotency_key=None,
        now_fn=lambda: datetime(2026, 4, 2, 12, 0, tzinfo=timezone.utc),
        config=cfg,
        eval_runner=None,
    )


class ReviewFixesR1ToR10Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "state.db"
        self.store = Store(self.db_path)
        self.cfg = _make_config(self.db_path)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    # R1: Merged PRs and no "the remaining checks" fallback
    def test_r1_merged_pr_clean_and_followup_copy_without_remaining_checks_fallback(self) -> None:
        clean_merged = _format_looks_good_status_reply(["PR is already merged"])
        self.assertIn("already merged", clean_merged.lower())
        self.assertNotIn("remaining checks", clean_merged.lower())
        self.assertNotIn("ready to merge", clean_merged.lower())

        merged_with_findings = render_verdict_reply(
            {
                "repository": "BerriAI/litellm",
                "number": 25884,
                "verdict": VERDICT_NEEDS_WORK,
                "code_verdict": VERDICT_NEEDS_WORK,
                "findings": [
                    {
                        "path": "litellm/proxy/foo.py",
                        "line": 10,
                        "text": "Missing guard causes KeyError; add a None check.",
                        "link": "https://github.com/BerriAI/litellm/pull/25884/changes#diff-1R10",
                    }
                ],
                "status_notes": ["PR is already merged"],
            }
        )
        self.assertIn("already merged", merged_with_findings.lower())
        self.assertIn("follow-up pr", merged_with_findings.lower())

        unknown_note_msg = _format_looks_good_status_reply(["custom unmapped status"])
        self.assertNotIn("the remaining checks", unknown_note_msg.lower())

    # R2: Merge conflicts and unresolved bot threads are status notes, never needs_work
    def test_r2_merge_conflicts_and_unresolved_bot_threads_are_status_notes_only(self) -> None:
        gate = assess_gate(
            bots=("coderabbitai[bot]",),
            head_sha=SHA_HEAD,
            draft=False,
            merged=False,
            state="open",
            mergeable=False,
            mergeable_state="dirty",
            reviews=[],
            comments=[],
            threads=[
                {
                    "isResolved": False,
                    "comments": {"nodes": [{"author": {"login": "coderabbitai[bot]"}, "body": "nit"}]},
                }
            ],
            check_runs=[],
            combined_state=None,
        )
        verdict, ready, bullets = resolve_verdict(
            gate,
            requested_verdict=VERDICT_LOOKS_GOOD,
            findings=[],
            deterministic_findings=[],
        )
        self.assertEqual(verdict, VERDICT_LOOKS_GOOD)
        self.assertFalse(ready)
        self.assertEqual(list(bullets), [])

        reply = render_verdict_reply(
            {
                "repository": "BerriAI/litellm",
                "number": 26100,
                "verdict": VERDICT_LOOKS_GOOD,
                "code_verdict": VERDICT_LOOKS_GOOD,
                "findings": [],
                "gate_reasons": list(gate.reasons),
                "status_notes": list(gate.reasons),
            }
        )
        self.assertIn("looks good", reply.lower())
        self.assertNotIn("rebase onto the latest main", reply.lower())
        self.assertNotIn("unresolved bot review threads", reply.lower())
        self.assertNotIn("waiting on", reply.lower())

    # R3: LIT### type-discipline checks scoped strictly to non-test litellm/ source files
    def test_r3_lint_delta_and_verifier_scope_lit_rules_to_litellm_source(self) -> None:
        patch = "@@ -1,2 +1,4 @@\n+from typing import Any\n+def f(x: Any) -> Any:\n+    return x\n"
        ctx = review_agent.ReviewContext(
            config=self.cfg,
            store=self.store,
            number=26101,
            thread_id="t1",
            post_to_discord=False,
        )
        ctx.snapshot = _make_snapshot(number=26101)
        ctx.files = [
            {"filename": "tests/litellm/test_foo.py", "status": "modified", "patch": patch},
            {"filename": "scripts/helper.py", "status": "modified", "patch": patch},
            {"filename": "litellm/proxy/helper.py", "status": "modified", "patch": patch},
        ]
        for p in ("tests/litellm/test_foo.py", "scripts/helper.py", "litellm/proxy/helper.py"):
            ctx.raw_file_cache[(p, "head")] = ("def f(x):\n    return x\n", None)
            ctx.raw_file_cache[(p, "base")] = ("", None)

        def fake_fetch(_ctx: object, script_path: str) -> str:
            return f"# fake {script_path}"

        def fake_run_script(script_text: str, _path: str, _code: str, **_kw: object) -> dict[str, int]:
            if "check_type_discipline" in script_text:
                return {"LIT001": 1}
            if "check_test_quality" in script_text:
                return {"TQ001": 1}
            return {}

        with (
            mock.patch.object(review_agent, "_fetch_rule_file_cached", side_effect=fake_fetch),
            mock.patch.object(review_agent, "_run_python_lint_script", side_effect=fake_run_script),
            mock.patch.object(review_agent.shutil, "which", return_value=None),
        ):
            test_out = json.loads(review_agent.tool_lint_delta(ctx, {"path": "tests/litellm/test_foo.py"}))
            scripts_out = json.loads(review_agent.tool_lint_delta(ctx, {"path": "scripts/helper.py"}))
            litellm_out = json.loads(review_agent.tool_lint_delta(ctx, {"path": "litellm/proxy/helper.py"}))

        self.assertEqual(test_out["tools_run"], ["check_test_quality"])
        self.assertEqual(scripts_out["tools_run"], [])
        self.assertEqual(litellm_out["tools_run"], ["check_type_discipline"])

        verified = verify_findings(
            [
                {
                    "path": "tests/litellm/test_foo.py",
                    "line": 2,
                    "rule": "LIT001",
                    "severity": "major",
                    "detail": "Avoid Any in signature.",
                    "suggestion": "Use a concrete type.",
                },
                {
                    "path": "scripts/helper.py",
                    "line": 2,
                    "rule": "LIT001",
                    "severity": "major",
                    "detail": "Avoid Any in signature.",
                    "suggestion": "Use a concrete type.",
                },
            ],
            diff_files=ctx.files,
        )
        self.assertEqual(verified["kept"], [])
        self.assertEqual(len(verified["dropped"]), 2)

    # R4: verdict and code_verdict never disagree on the same submit_verdict result
    def test_r4_verdict_and_code_verdict_agree(self) -> None:
        ctx = review_agent.ReviewContext(
            config=self.cfg,
            store=self.store,
            number=26102,
            thread_id="t1",
            post_to_discord=False,
        )
        ctx.snapshot = _make_snapshot(number=26102, mergeable=False, mergeable_state="dirty")
        ctx.files = [
            {
                "filename": "litellm/proxy/clean.py",
                "status": "modified",
                "patch": "@@ -1,2 +1,3 @@\n def ok():\n+    return 1\n",
            },
            {
                "filename": "tests/unit/test_clean.py",
                "status": "modified",
                "patch": "@@ -1,2 +1,3 @@\n def test_ok():\n+    assert True\n",
            },
        ]
        ctx.model_read_paths.update({"litellm/proxy/clean.py", "tests/unit/test_clean.py"})
        ctx.read_diff_paths.update({"litellm/proxy/clean.py", "tests/unit/test_clean.py"})
        ctx.called_tools.add("read_file")

        out = json.loads(review_agent.tool_submit_verdict(ctx, {"verdict": VERDICT_LOOKS_GOOD, "findings": []}))
        self.assertEqual(out["verdict"], VERDICT_LOOKS_GOOD)
        self.assertEqual(out["code_verdict"], VERDICT_LOOKS_GOOD)
        self.assertEqual(ctx.verdict_reply["verdict"], ctx.verdict_reply["code_verdict"])

    # R5: Findings render clickable markdown links when diff links are available
    def test_r5_findings_render_clickable_markdown_links(self) -> None:
        diff_files = [
            {
                "filename": "litellm/proxy/auth.py",
                "status": "modified",
                "patch": "@@ -10,3 +10,4 @@\n def auth():\n+    return None\n",
            }
        ]
        cited = cite_findings(
            [
                {
                    "path": "litellm/proxy/auth.py",
                    "line": 11,
                    "text": "Returning None bypasses auth; raise HTTPException(401).",
                }
            ],
            repository="BerriAI/litellm",
            number=26103,
            diff_files=diff_files,
            strict=True,
        )
        self.assertEqual(len(cited.cited), 1)
        bullet = render_finding_bullet(cited.cited[0])
        self.assertRegex(
            bullet,
            r"^- \[litellm/proxy/auth\.py:11\]\(https://github\.com/BerriAI/litellm/pull/26103/(?:changes|files)#diff-[0-9a-f]+R11\) ",
        )

    # R6: Stock lead-in phrasing is banned and replaced by model-drafted or minimal neutral prose
    def test_r6_banned_stock_lead_in_is_rejected_and_never_emitted(self) -> None:
        one_finding_reply = render_verdict_reply(
            {
                "repository": "BerriAI/litellm",
                "number": 26104,
                "verdict": VERDICT_NEEDS_WORK,
                "code_verdict": VERDICT_NEEDS_WORK,
                "findings": [
                    {
                        "path": "litellm/proxy/x.py",
                        "line": 5,
                        "text": "Guard missing key before indexing.",
                        "link": "https://github.com/BerriAI/litellm/pull/26104/changes#diff-1R5",
                    }
                ],
            }
        )
        self.assertTrue(has_genuine_thank_you(one_finding_reply))
        self.assertFalse(contains_banned_stock_phrase(one_finding_reply))
        self.assertIn("Guard missing key before indexing.", one_finding_reply)

        self.assertTrue(
            contains_banned_stock_phrase(
                "Thank you for the PR! Here are a couple things I'd want this PR to do better:\n\n"
                "- [litellm/proxy/x.py:5](https://github.com/BerriAI/litellm/pull/26104/changes#diff-1R5) Guard missing key."
            )
        )
        self.assertTrue(
            contains_banned_stock_phrase(
                "Thank you for the PR! Here's one thing I'd want this PR to do better:\n\n"
                "- [litellm/proxy/x.py:5](https://github.com/BerriAI/litellm/pull/26104/changes#diff-1R5) Guard missing key."
            )
        )

    # R7: Coverage guard bounces unread zero-finding looks_good once, carries noted_findings, emits checked
    def test_r7_coverage_guard_noted_findings_carryover_and_checked_list(self) -> None:
        files_with_test = [
            {
                "filename": "litellm/proxy/spend.py",
                "status": "modified",
                "patch": "@@ -1,2 +1,3 @@\n def track():\n+    return 0\n",
            },
            {
                "filename": "tests/unit/test_spend.py",
                "status": "modified",
                "patch": "@@ -1,2 +1,3 @@\n def test_track():\n+    assert True\n",
            },
        ]
        ctx = review_agent.ReviewContext(
            config=self.cfg,
            store=self.store,
            number=26105,
            thread_id="t1",
            post_to_discord=False,
        )
        ctx.snapshot = _make_snapshot(number=26105)
        ctx.files = list(files_with_test)
        # Prefetch alone populates read_diff_paths + prefetched_diff_paths, NOT model_read_paths
        ctx.read_diff_paths.add("litellm/proxy/spend.py")
        ctx.prefetched_diff_paths.append("litellm/proxy/spend.py")

        bounced = json.loads(review_agent.tool_submit_verdict(ctx, {"verdict": VERDICT_LOOKS_GOOD, "findings": []}))
        self.assertIn("error", bounced)
        self.assertTrue(bounced.get("missing_checks"))
        self.assertTrue(ctx.coverage_retry_used)

        # Now model actually reads the file
        ctx.model_read_paths.add("litellm/proxy/spend.py")
        ctx.called_tools.add("read_file")
        accepted = json.loads(review_agent.tool_submit_verdict(ctx, {"verdict": VERDICT_LOOKS_GOOD, "findings": []}))
        self.assertEqual(accepted["verdict"], VERDICT_LOOKS_GOOD)
        self.assertEqual(accepted["checked"], ["litellm/proxy/spend.py"])

        # Separate context: noted_findings carry over even when submit_verdict passes findings=[]
        ctx2 = review_agent.ReviewContext(
            config=self.cfg,
            store=self.store,
            number=26106,
            thread_id="t2",
            post_to_discord=False,
        )
        ctx2.snapshot = _make_snapshot(number=26106)
        ctx2.files = list(files_with_test)
        ctx2.model_read_paths.add("litellm/proxy/spend.py")
        ctx2.noted_findings.append(
            {
                "path": "litellm/proxy/spend.py",
                "line": 2,
                "severity": "major",
                "kind": "defect",
                "detail": "Returning 0 drops spend tracking.",
                "suggestion": "Return the computed spend amount.",
            }
        )
        carried = json.loads(review_agent.tool_submit_verdict(ctx2, {"verdict": VERDICT_LOOKS_GOOD, "findings": []}))
        self.assertEqual(carried["verdict"], VERDICT_NEEDS_WORK)
        self.assertEqual(len(ctx2.verdict_findings), 1)

    # R8: Budget-forced zero-finding submit with incomplete coverage -> incomplete, never looks_good
    def test_r8_budget_forced_incomplete_never_emits_looks_good(self) -> None:
        ctx = review_agent.ReviewContext(
            config=self.cfg,
            store=self.store,
            number=26107,
            thread_id="t1",
            post_to_discord=False,
        )
        ctx.snapshot = _make_snapshot(number=26107)
        ctx.files = [
            {
                "filename": "litellm/proxy/router.py",
                "status": "modified",
                "patch": "@@ -1,2 +1,3 @@\n def route():\n+    return None\n",
            },
            {
                "filename": "tests/unit/test_router.py",
                "status": "modified",
                "patch": "@@ -1,2 +1,3 @@\n def test_route():\n+    assert True\n",
            },
        ]
        ctx.budget_forced_submit = True
        ctx.forced_final_turn = True

        out = json.loads(review_agent.tool_submit_verdict(ctx, {"verdict": VERDICT_LOOKS_GOOD, "findings": []}))
        self.assertEqual(out["verdict"], "incomplete")
        self.assertEqual(out["code_verdict"], "incomplete")
        self.assertTrue(out["incomplete"])
        self.assertFalse(out["ready"])
        self.assertNotIn("looks good", (ctx.verdict_posted_body or "").lower())

    # R9: Recheck evaluates inline-import issues deterministically instead of dropping them
    def test_r9_recheck_evaluates_inline_import_issues_deterministically(self) -> None:
        raised = [
            {
                "id": 1,
                "path": "litellm/proxy/handler.py",
                "line": 2,
                "summary": "Move inline import of json to module top level.",
            },
            {
                "id": 2,
                "path": "litellm/proxy/handler.py",
                "line": 12,
                "summary": "Guard None key before indexing.",
            },
        ]
        head_still_inline = {
            "litellm/proxy/handler.py": "def handle(x):\n    import json\n    return json.dumps(x)\n"
        }
        head_fixed_top_level = {
            "litellm/proxy/handler.py": "import json\n\ndef handle(x):\n    return json.dumps(x)\n"
        }
        llm_seen: list[list[dict]] = []

        def fake_llm(messages: list[dict]) -> str:
            llm_seen.append(messages)
            return json.dumps({"items": [{"id": 2, "status": "resolved", "note": "Guard added."}]})

        # Unresolved inline import
        res_open = evaluate_recheck_llm(
            self.cfg,
            repository="BerriAI/litellm",
            number=26108,
            base_sha=SHA_BASE,
            head_sha=SHA_HEAD,
            raised_issues=raised,
            diff_context={
                "hunks": [{"path": "litellm/proxy/handler.py", "patch": "@@ -1,2 +1,3 @@\n+    import json\n"}]
            },
            head_files=head_still_inline,
            complete=fake_llm,
        )
        by_id_open = {item["id"]: item for item in res_open["items"]}
        self.assertEqual(by_id_open[1]["status"], "remaining")
        self.assertTrue(by_id_open[1]["nit"])
        self.assertEqual(by_id_open[2]["status"], "resolved")
        self.assertEqual([i["id"] for i in res_open["remaining"]], [1])
        self.assertEqual([i["id"] for i in res_open["resolved"]], [2])
        self.assertEqual(len(llm_seen), 1)
        self.assertNotIn("inline import", llm_seen[0][1]["content"].lower())

        # Resolved inline import (moved to module top level)
        res_fixed = evaluate_recheck_llm(
            self.cfg,
            repository="BerriAI/litellm",
            number=26108,
            base_sha=SHA_BASE,
            head_sha=SHA_HEAD,
            raised_issues=[raised[0]],
            diff_context={"hunks": []},
            head_files=head_fixed_top_level,
            complete=lambda *_a, **_k: self.fail("LLM should not be called when only inline-import issues exist"),
        )
        self.assertEqual(res_fixed["items"][0]["status"], "resolved")
        self.assertEqual(len(res_fixed["resolved"]), 1)
        self.assertEqual(res_fixed["remaining"], [])

    # R10: Staff PR authors exempt from .md house rule; community authors still flagged
    def test_r10_staff_pr_author_exempt_from_md_house_rule(self) -> None:
        self.assertTrue(is_staff_pr_author("ishaan-berri", "NONE"))
        self.assertTrue(is_staff_pr_author("alice-berriai", "NONE"))
        self.assertTrue(is_staff_pr_author("someone", "MEMBER"))
        self.assertTrue(is_staff_pr_author("maintainer1", "NONE", maintainer_logins=("maintainer1",)))
        self.assertFalse(is_staff_pr_author("external-dev", "CONTRIBUTOR"))

        md_files = [{"filename": "NOTES.md", "status": "added", "patch": "@@ -0,0 +1,2 @@\n+# Notes\n"}]
        staff_analysis = analyze_pr_files(md_files, author_login="alice-berri", author_association="MEMBER")
        self.assertTrue(staff_analysis["is_staff_author"])
        self.assertEqual(staff_analysis["deterministic_findings"], [])

        community_analysis = analyze_pr_files(md_files, author_login="external-dev", author_association="CONTRIBUTOR")
        self.assertFalse(community_analysis["is_staff_author"])
        # .md edits are house-rule nits and no longer emitted as verdict-driving deterministic findings.
        self.assertFalse(any(f.get("rule") == "no_md_files" for f in community_analysis["deterministic_findings"]))

        verified_staff = verify_findings(
            [
                {
                    "path": "NOTES.md",
                    "line": 1,
                    "severity": "major",
                    "detail": "Remove markdown file NOTES.md.",
                    "suggestion": "Delete NOTES.md.",
                }
            ],
            diff_files=md_files,
            is_staff_author=True,
        )
        self.assertEqual(verified_staff["kept"], [])


class EvalHarnessH1ToH7Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "state.db"
        self.store = Store(self.db_path)
        self.cfg = _make_config(self.db_path)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    # H1: Planner JSON with PR number routes to planner, not PR review
    def test_h1_planner_json_routes_to_planner(self) -> None:
        payload = json.dumps(
            {
                "message": "thanks! I'll push a fix for #25912 shortly",
                "extracted_pr_numbers": [25912],
                "thread_pr_numbers": [25912],
            }
        )
        spec = parse_eval_input(payload, default_repository="BerriAI/litellm")
        self.assertEqual(spec["mode"], "planner")
        self.assertEqual(spec["extracted_pr_numbers"], [25912])

    # H2: Plain-text fallback extracts embedded JSON for recheck/planner before PR-number regex
    def test_h2_plain_text_fallback_extracts_embedded_json(self) -> None:
        embedded_recheck = (
            'Please run recheck with payload: {"kind": "recheck", "pr_number": 25920, '
            '"raised_issue_count": 1, "raised_issues": [{"id": 1, "path": "litellm/a.py", "line": 3, "summary": "bug"}]}'
        )
        spec = parse_eval_input(embedded_recheck, default_repository="BerriAI/litellm")
        self.assertEqual(spec["mode"], "recheck_step")
        self.assertEqual(spec["pr_number"], 25920)

        embedded_planner = 'Route this message: {"message": "please review #25921", "extracted_pr_numbers": [25921]}'
        spec2 = parse_eval_input(embedded_planner, default_repository="BerriAI/litellm")
        self.assertEqual(spec2["mode"], "planner")

    # H3: Eval response includes cost_usd, findings, checked, plan, incomplete
    def test_h3_eval_pr_review_returns_cost_findings_checked_plan_incomplete(self) -> None:
        fake_result = review_agent.AgentResult(
            text="Thank you for the PR! Here's one thing I'd want this PR to do better:\n- litellm/a.py:3: fix bug",
            verdict=VERDICT_NEEDS_WORK,
            posted_message_ids=["1"],
            cost_usd=0.0123,
            findings=[
                {
                    "path": "litellm/a.py",
                    "line": 3,
                    "severity": "major",
                    "detail": "Bug here.",
                    "suggestion": "Fix it.",
                }
            ],
            checked=["litellm/a.py"],
            plan="Check litellm/a.py",
            incomplete=False,
        )
        with mock.patch("aria.pr_review.review_agent.run_review_session", return_value=fake_result):
            status, body = _call_eval(
                self.cfg,
                self.store,
                {"input": json.dumps({"kind": "pr_review", "pr_number": 25930})},
            )
        self.assertEqual(status, 200)
        self.assertAlmostEqual(body["cost_usd"], 0.0123)
        self.assertEqual(body["checked"], ["litellm/a.py"])
        self.assertIsInstance(body["plan"], dict)
        self.assertEqual(body["plan"]["pr_numbers"], [25930])
        self.assertFalse(body["incomplete"])
        self.assertEqual(len(body["findings"]), 1)
        self.assertEqual(body["findings"][0]["path"], "litellm/a.py")
        self.assertEqual(body["findings"][0]["line"], 3)
        parsed_out = json.loads(body["output"])
        self.assertEqual(parsed_out["checked"], ["litellm/a.py"])
        self.assertAlmostEqual(parsed_out["cost_usd"], 0.0123)
        self.assertEqual(len(parsed_out["findings"]), 1)

    # H4: Recheck rejects raised_issue_count>0 with empty raised_issues via needs_input
    def test_h4_recheck_returns_needs_input_when_raised_issues_missing(self) -> None:
        status, body = _call_eval(
            self.cfg,
            self.store,
            {
                "input": json.dumps(
                    {
                        "kind": "recheck",
                        "pr_number": 25940,
                        "raised_issue_count": 2,
                        "raised_issues": [],
                    }
                )
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(body["error"], "needs_input")
        self.assertIn("raised_issue_count>0", body["detail"])

    # H5: Every /internal/eval request gets a fresh, distinct trace_id
    def test_h5_each_eval_request_gets_unique_fresh_trace_id(self) -> None:
        t1 = capture_trace_id(fresh=True)
        t2 = capture_trace_id(fresh=True)
        self.assertTrue(t1)
        self.assertTrue(t2)
        self.assertNotEqual(t1, t2)

        with mock.patch("aria.pr_review.review_planner.plan_review_request") as mock_plan:
            mock_plan.return_value = ReviewPlan(
                intent="ignore",
                pr_numbers=(25950,),
                specific_asks=(),
                should_act=False,
                reason="ack",
                model_id="test",
                source="heuristic",
            )
            _, b1 = _call_eval(
                self.cfg,
                self.store,
                {"input": json.dumps({"message": "thanks!", "extracted_pr_numbers": [25950]})},
            )
            _, b2 = _call_eval(
                self.cfg,
                self.store,
                {"input": json.dumps({"message": "thanks!", "extracted_pr_numbers": [25950]})},
            )
        self.assertTrue(b1["trace_id"])
        self.assertTrue(b2["trace_id"])
        self.assertNotEqual(b1["trace_id"], b2["trace_id"])

    # H6: Pinned head_sha validated against PR commits and diff fetched via /compare
    def test_h6_pinned_head_sha_validated_and_used_for_compare_diff(self) -> None:
        spec = parse_eval_input(
            json.dumps({"kind": "pr_review", "pr_number": 25960, "head_sha": SHA_PINNED}),
            default_repository="BerriAI/litellm",
        )
        self.assertEqual(spec["head_sha"], SHA_PINNED)

        def fake_gh(url: str, _token: str | None, **_kw: object) -> object:
            if url.endswith("/pulls/25960"):
                return {
                    "number": 25960,
                    "title": "feat: test",
                    "state": "open",
                    "draft": False,
                    "merged": False,
                    "mergeable": True,
                    "mergeable_state": "clean",
                    "author_association": "CONTRIBUTOR",
                    "user": {"login": "dev", "id": 7},
                    "head": {"sha": SHA_HEAD},
                    "base": {"sha": SHA_BASE},
                }
            if "/pulls/25960/commits" in url:
                return [{"sha": SHA_PINNED}, {"sha": SHA_HEAD}]
            if f"/compare/{SHA_BASE}...{SHA_PINNED}" in url:
                return {
                    "files": [{"filename": "litellm/pinned.py", "status": "modified", "patch": "@@ -1 +1 @@\n+x\n"}]
                }
            return []

        with mock.patch.object(review_github, "github_get_json", side_effect=fake_gh):
            with mock.patch.object(review_github, "_threads", return_value=[]):
                snap = gather_snapshot("BerriAI/litellm", 25960, "tok", pinned_head_sha=SHA_PINNED)
                self.assertEqual(snap.head_sha, SHA_PINNED)

                with self.assertRaises(ValueError):
                    gather_snapshot("BerriAI/litellm", 25960, "tok", pinned_head_sha="d" * 40)

        ctx = review_agent.ReviewContext(
            config=self.cfg,
            store=self.store,
            number=25960,
            thread_id="t1",
            post_to_discord=False,
            pinned_head_sha=SHA_PINNED,
        )
        ctx.snapshot = snap
        with mock.patch.object(review_agent, "github_get_json", side_effect=fake_gh):
            files = review_agent._files(ctx)
        self.assertEqual([f["filename"] for f in files], ["litellm/pinned.py"])

    # H7: Few-shot retrieval excludes PR under review and is disabled during /internal/eval
    def test_h7_few_shot_excludes_same_pr_and_eval_scope_disables_injection(self) -> None:
        examples = (
            review_examples.ReviewExample(
                case_id="case-same",
                kind=review_examples.KIND_PR_REVIEW,
                input_text="PR #25970: fix router",
                input_summary="PR #25970: fix router",
                expected="Expected review for PR 25970",
                tokens=frozenset({"fix", "router"}),
                pr_numbers=frozenset({25970}),
                repositories=frozenset({"berriai/litellm"}),
            ),
            review_examples.ReviewExample(
                case_id="case-other",
                kind=review_examples.KIND_PR_REVIEW,
                input_text="PR #25971: fix router",
                input_summary="PR #25971: fix router",
                expected="Expected review for PR 25971",
                tokens=frozenset({"fix", "router"}),
                pr_numbers=frozenset({25971}),
                repositories=frozenset({"berriai/litellm"}),
            ),
        )
        selected = review_examples.select_similar_examples(
            examples,
            review_examples.ExampleQuery(
                kind=review_examples.KIND_PR_REVIEW,
                title="fix router",
                exclude_pr=("BerriAI/litellm", 25970),
            ),
        )
        self.assertEqual([e.case_id for e in selected], ["case-other"])

        with review_examples.eval_few_shot_scope(True):
            prompt = review_examples.build_few_shot_prompt(
                review_examples.ExampleQuery(kind=review_examples.KIND_PR_REVIEW, title="fix router"),
                examples=examples,
            )
        self.assertEqual(prompt, "")

        seen_disabled: list[bool] = []

        def fake_run_review(*_args: object, **_kwargs: object) -> review_agent.AgentResult:
            seen_disabled.append(review_examples.few_shot_disabled())
            return review_agent.AgentResult(text="looks good", verdict=VERDICT_LOOKS_GOOD)

        with mock.patch("aria.pr_review.review_agent.run_review_session", side_effect=fake_run_review):
            _call_eval(
                self.cfg,
                self.store,
                {"input": json.dumps({"kind": "pr_review", "pr_number": 25970})},
            )
        self.assertEqual(seen_disabled, [True])


class SupportFixesS1ToS2Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "state.db"
        self.store = Store(self.db_path)
        self.cfg = _make_config(self.db_path)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    # S1: HTTP error includes response body snippet; search retries once unauthenticated & logs once
    def test_s1_github_error_body_and_search_unauthenticated_retry_once(self) -> None:
        with mock.patch.object(
            core_api,
            "_http",
            return_value=(403, {}, b'{"message": "Resource not accessible by integration"}'),
        ):
            with self.assertRaises(RuntimeError) as ctx_err:
                core_api.github_get_json("https://api.github.com/repos/BerriAI/litellm/issues/1", "ghp_tok")
        self.assertIn("403", str(ctx_err.exception))
        self.assertIn("Resource not accessible by integration", str(ctx_err.exception))

        tokens_seen: list[str | None] = []

        def fake_get_json(_url: str, token: str | None, **_kw: object) -> dict:
            tokens_seen.append(token)
            if token:
                raise RuntimeError("GitHub HTTP 403: Resource not accessible by integration")
            return {
                "items": [
                    {
                        "number": 100,
                        "title": "Test issue",
                        "state": "open",
                        "html_url": "https://github.com/BerriAI/litellm/issues/100",
                        "body": "Body text",
                    }
                ]
            }

        from aria.support import support_agent

        support_agent._SUPPORT_SEARCH_SCOPE_WARNED = False
        with self.assertLogs(level="WARNING") as logs:
            r1 = support_agent.search_github_issues(
                "timeout",
                repository="BerriAI/litellm",
                token="ghp_tok",
                get_json=fake_get_json,
            )
            r2 = support_agent.search_github_issues(
                "timeout2",
                repository="BerriAI/litellm",
                token="ghp_tok",
                get_json=fake_get_json,
            )
        self.assertEqual(len(r1), 1)
        self.assertEqual(len(r2), 1)
        self.assertEqual(tokens_seen, ["ghp_tok", None, "ghp_tok", None])
        scope_warns = [m for m in logs.output if "token_search_scope_problem" in m]
        self.assertEqual(len(scope_warns), 1)

        review_agent._SEARCH_SCOPE_WARNED = False
        code_tokens: list[str | None] = []

        def fake_review_get(_url: str, token: str | None, **_kw: object) -> dict:
            code_tokens.append(token)
            raise RuntimeError("GitHub HTTP 401: Requires authentication")

        ctx = review_agent.ReviewContext(
            config=self.cfg,
            store=self.store,
            number=26200,
            thread_id="t1",
            post_to_discord=False,
        )
        with mock.patch.object(review_agent, "github_get_json", side_effect=fake_review_get):
            res = json.loads(review_agent.tool_search_code(ctx, {"query": "Router"}))
        # /search/code always requires auth: never retry unauthenticated, return structured unavailable.
        self.assertEqual(code_tokens, ["ghp_test_token"])
        self.assertFalse(res.get("available"))
        self.assertEqual(res.get("error_code"), "search_code_unavailable")
        self.assertEqual(res["hits"], [])

    # S2: get_releases_since covers prereleases/RCs, filters by version, ranks by keywords
    def test_s2_get_releases_since_includes_prereleases_and_ranks_by_keywords(self) -> None:
        fake_releases = [
            {
                "tag_name": "v1.83.0-nightly",
                "name": "v1.83.0-nightly",
                "prerelease": True,
                "published_at": "2026-04-02T00:00:00Z",
                "html_url": "https://github.com/BerriAI/litellm/releases/tag/v1.83.0-nightly",
                "body": "Fixed bedrock guardrails streaming timeout crash in router.",
            },
            {
                "tag_name": "v1.82.5-rc.1",
                "name": "v1.82.5-rc.1",
                "prerelease": True,
                "published_at": "2026-04-01T00:00:00Z",
                "html_url": "https://github.com/BerriAI/litellm/releases/tag/v1.82.5-rc.1",
                "body": "Added bedrock guardrails support and fixed streaming timeout.",
            },
            {
                "tag_name": "v1.82.4",
                "name": "v1.82.4",
                "prerelease": False,
                "published_at": "2026-03-20T00:00:00Z",
                "html_url": "https://github.com/BerriAI/litellm/releases/tag/v1.82.4",
                "body": "General UI polish.",
            },
            {
                "tag_name": "v1.80.0",
                "name": "v1.80.0",
                "prerelease": False,
                "published_at": "2026-02-01T00:00:00Z",
                "html_url": "https://github.com/BerriAI/litellm/releases/tag/v1.80.0",
                "body": "Old release before v1.82.0 with bedrock guardrails.",
            },
        ]
        matches = get_releases_since(
            "v1.82.0",
            keywords=["bedrock", "guardrails", "timeout"],
            repository="BerriAI/litellm",
            token="ghp_tok",
            get_json=lambda _u, _t, **_k: fake_releases,
        )
        tags = [m["tag"] for m in matches]
        self.assertNotIn("v1.80.0", tags)
        self.assertIn("v1.82.5-rc.1", tags)
        self.assertIn("v1.83.0-nightly", tags)
        self.assertTrue(all(len(m["excerpt"]) <= 600 for m in matches))

        from aria.pr_review.review_llm import parse_responses_output
        from aria.support.support_agent import LiteLLMKnowledgeBase

        seen_tools: list[str] = []

        def fake_responses(*_args: object, **_kwargs: object) -> object:
            if not seen_tools:
                return parse_responses_output(
                    {
                        "id": "resp_1",
                        "output": [
                            {
                                "type": "function_call",
                                "id": "fc_rel_1",
                                "call_id": "call_rel_1",
                                "name": "get_releases_since",
                                "arguments": json.dumps({"version": "v1.82.0", "keywords": "bedrock"}),
                            }
                        ],
                    }
                )
            return parse_responses_output(
                {
                    "id": "resp_2",
                    "output": [
                        {
                            "type": "function_call",
                            "id": "fc_dec_1",
                            "call_id": "call_dec_1",
                            "name": "submit_support_decision",
                            "arguments": json.dumps(
                                {
                                    "action": "reply",
                                    "reply": "Fixed in v1.82.5-rc.1 (prerelease).",
                                    "confidence": 0.95,
                                    "citations": ["https://github.com/BerriAI/litellm/releases/tag/v1.82.5-rc.1"],
                                }
                            ),
                        }
                    ],
                }
            )

        def fake_releases_fn(version: str, keywords: str | list[str] = "", **_kw: object) -> list[dict]:
            seen_tools.append(f"{version}:{keywords}")
            return [{"tag": "v1.82.5-rc.1", "prerelease": True, "excerpt": "bedrock fix"}]

        kb = LiteLLMKnowledgeBase(
            store=None,
            llms_txt_fetcher=lambda: "- [Bedrock](https://docs.litellm.ai/docs/providers/bedrock): Bedrock guide",
            blog_rss_fetcher=lambda: "",
            readme_fetcher=lambda: "",
            doc_page_fetcher=lambda _u: "# Bedrock",
        )
        kb.refresh()
        outcome = _run_support_question(
            self.cfg,
            "100000000000000999",
            "Was the bedrock issue fixed since v1.82.0?",
            store=self.store,
            kb=kb,
            responses_fn=fake_responses,
            releases_since_fn=fake_releases_fn,
            rerank_fn=lambda _s, _u: '{"indices":[1]}',
            poster=lambda _ch, _body: {"id": "msg-1"},
            fetch_pages=False,
            bypass_cooldown=True,
        )
        self.assertEqual(seen_tools, ["v1.82.0:bedrock"])
        self.assertIn("v1.82.5-rc.1", outcome.reply or "")


if __name__ == "__main__":
    unittest.main()
