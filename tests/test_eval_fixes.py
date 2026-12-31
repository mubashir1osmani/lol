"""Mock-only offline unit tests covering eval fixes A through E and G."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from aria.core.config import get_config
from aria.core.internal_api import (
    dispatch_internal_request,
    parse_eval_input,
    run_eval_request,
)
from aria.core.store import Store
from aria.core.tracing import agent_span, configure_litellm_tracing
from aria.pr_review.citations import render_verdict_reply, reply_matches_verdict
from aria.pr_review.review_agent import (
    ReviewContext,
    _append_rules_corpus,
    _build_verdict_reply,
    _preload_rules_corpus,
    tool_submit_verdict,
)
from aria.pr_review.review_feedback import (
    build_posted_review_trace_case,
    merge_dataset_cases,
)
from aria.pr_review.review_planner import (
    PRReviewOutcome,
    _strip_single_pr_artifacts,
    _verify_reply_matches_verdicts,
)
from aria.pr_review.review_recheck import evaluate_recheck_llm
from aria.pr_review.reviews import (
    VERDICT_BELOW_STANDARDS,
    VERDICT_LOOKS_GOOD,
    VERDICT_NEEDS_WORK,
    Gate,
    assess_gate,
    is_inline_import_issue,
    normalize_raised_issues,
    render_review,
    resolve_verdict,
    scan_missing_tests,
    verify_findings,
)
from aria.support import repro_sandbox
from aria.support.support_agent import (
    LiteLLMKnowledgeBase,
    answer_support_question,
    get_release_notes,
    is_pr_review_request,
    search_github_issues,
)
from evals.review_evals import score_verdict_text_agreement


def _base_env(**extra: str) -> dict[str, str]:
    env = {
        "DISCORD_BOT_TOKEN": "test-discord-token",
        "OSS_CONTRIBUTIONS_CHANNEL_ID": "111111111111111111",
        "ANNOUNCEMENTS_CHANNEL_ID": "222222222222222222",
        "GITHUB_REPOSITORY": "BerriAI/litellm",
    }
    env.update(extra)
    return env


def _assess(**overrides) -> Gate:
    kwargs = {
        "bots": (),
        "head_sha": "a" * 40,
        "draft": False,
        "merged": False,
        "state": "open",
        "mergeable": True,
        "mergeable_state": "clean",
        "reviews": [],
        "comments": [],
        "threads": [],
        "check_runs": [{"name": "unit-tests", "status": "completed", "conclusion": "success"}],
        "combined_state": "success",
        "workflow_runs": [{"name": "CI", "status": "completed", "conclusion": "success"}],
    }
    kwargs.update(overrides)
    return assess_gate(**kwargs)


def _snapshot_obj(**overrides):
    data = {
        "number": 55001,
        "title": "fix: small cleanup",
        "body": "",
        "state": "open",
        "draft": False,
        "merged": False,
        "head_sha": "a" * 40,
        "base_ref": "main",
        "mergeable": True,
        "mergeable_state": "clean",
        "reviews": [],
        "comments": [],
        "threads": [],
        "check_runs": [{"name": "unit-tests", "status": "completed", "conclusion": "success"}],
        "combined_state": "success",
        "workflow_runs": [],
        "author_id": 42,
        "author_login": "contrib",
        "equivalent_head_shas": (),
    }
    data.update(overrides)
    return SimpleNamespace(**data)


class SectionA1VerdictGateSplitTests(unittest.TestCase):
    def test_resolve_verdict_table_separates_code_verdict_from_status_reasons(self) -> None:
        cases = [
            (
                "clean_code_green_gate",
                _assess(),
                VERDICT_LOOKS_GOOD,
                [],
                VERDICT_LOOKS_GOOD,
                True,
                0,
                0,
            ),
            (
                "clean_code_ci_failing",
                _assess(check_runs=[{"name": "unit-tests", "status": "completed", "conclusion": "failure"}]),
                VERDICT_LOOKS_GOOD,
                [],
                VERDICT_LOOKS_GOOD,
                False,
                0,
                1,
            ),
            (
                "clean_code_ci_pending",
                _assess(check_runs=[{"name": "unit-tests", "status": "in_progress", "conclusion": None}]),
                VERDICT_LOOKS_GOOD,
                [],
                VERDICT_LOOKS_GOOD,
                False,
                0,
                1,
            ),
            (
                "clean_code_ci_action_required",
                _assess(workflow_runs=[{"name": "CI", "status": "action_required", "conclusion": "action_required"}]),
                VERDICT_LOOKS_GOOD,
                [],
                VERDICT_LOOKS_GOOD,
                False,
                0,
                1,
            ),
            (
                "clean_code_draft",
                _assess(draft=True),
                VERDICT_LOOKS_GOOD,
                [],
                VERDICT_LOOKS_GOOD,
                False,
                0,
                1,
            ),
            (
                "clean_code_merged_live",
                _assess(state="closed", merged=True, ignore_live_gate=False),
                VERDICT_LOOKS_GOOD,
                [],
                VERDICT_LOOKS_GOOD,
                False,
                0,
                1,
            ),
            (
                "clean_code_merged_eval_ignore_live_gate",
                _assess(state="closed", merged=True, ignore_live_gate=True),
                VERDICT_LOOKS_GOOD,
                [],
                VERDICT_LOOKS_GOOD,
                True,
                0,
                1,
            ),
            (
                "clean_code_unresolved_bot",
                _assess(
                    bots=("coderabbitai[bot]",),
                    reviews=[{"user": {"login": "coderabbitai[bot]"}, "commit_id": "a" * 40, "state": "COMMENTED"}],
                    threads=[
                        {
                            "isResolved": False,
                            "comments": {
                                "nodes": [{"author": {"login": "coderabbitai[bot]"}, "body": "fix null check"}]
                            },
                        }
                    ],
                ),
                VERDICT_LOOKS_GOOD,
                [],
                VERDICT_LOOKS_GOOD,
                False,
                0,
                1,
            ),
            (
                "clean_code_merge_conflicts",
                _assess(mergeable=False, mergeable_state="dirty"),
                VERDICT_LOOKS_GOOD,
                [],
                VERDICT_LOOKS_GOOD,
                False,
                0,
                1,
            ),
            (
                "code_bug_green_gate",
                _assess(),
                VERDICT_LOOKS_GOOD,
                [{"path": "litellm/main.py", "line": 10, "severity": "bug", "text": "missing None check"}],
                VERDICT_NEEDS_WORK,
                False,
                0,
                0,
            ),
            (
                "code_blocker_green_gate",
                _assess(),
                VERDICT_LOOKS_GOOD,
                [{"path": "litellm/main.py", "line": 10, "severity": "blocker", "text": "drops auth check"}],
                VERDICT_BELOW_STANDARDS,
                False,
                0,
                0,
            ),
            (
                "below_standards_finding",
                _assess(),
                VERDICT_BELOW_STANDARDS,
                [{"path": "litellm/main.py", "line": 10, "severity": "blocker", "text": "unmodified template"}],
                VERDICT_BELOW_STANDARDS,
                False,
                0,
                0,
            ),
        ]
        for label, gate, req, findings, exp_verdict, exp_ready, exp_block, exp_status in cases:
            with self.subTest(case=label):
                self.assertEqual(len(gate.blocking_reasons), exp_block)
                self.assertEqual(len(gate.status_reasons), exp_status)
                verdict, ready, _bullets = resolve_verdict(gate, requested_verdict=req, findings=findings)
                self.assertEqual(verdict, exp_verdict)
                self.assertEqual(ready, exp_ready)

    def test_verdict_text_agreement_property_and_contradiction_rejection(self) -> None:
        variants = [
            (VERDICT_LOOKS_GOOD, True, (), []),
            (VERDICT_LOOKS_GOOD, False, ("ci failing: unit-tests",), []),
            (VERDICT_LOOKS_GOOD, False, ("still a draft", "GitHub Actions workflows require maintainer approval before CI runs."), []),
            (VERDICT_NEEDS_WORK, False, (), [{"path": "litellm/main.py", "line": 12, "text": "guard None before indexing."}]),
            (VERDICT_BELOW_STANDARDS, False, (), [{"path": "README.md", "line": 1, "text": "remove extra markdown file."}]),
        ]
        for verdict, _ready, status_notes, findings in variants:
            body_review = render_review(
                verdict,
                [f["text"] for f in findings],
                status_notes=status_notes,
            )
            ok, reason = score_verdict_text_agreement(
                verdict,
                body_review,
                findings=findings,
                status_notes=status_notes,
                code_verdict=verdict,
            )
            self.assertTrue(ok, reason)

            reply_struct = {
                "repository": "BerriAI/litellm",
                "number": 55001,
                "verdict": verdict,
                "code_verdict": verdict,
                "findings": [
                    {
                        "path": f["path"],
                        "line": f["line"],
                        "side": "RIGHT",
                        "text": f["text"],
                        "link": f"https://github.com/BerriAI/litellm/pull/55001/files#diff-{'a'*64}R{f['line']}",
                    }
                    for f in findings
                ],
                "status_notes": list(status_notes),
                "gate_reasons": [],
                "other_bullets": [],
                "reviewer_notes": [],
                "review_incomplete": False,
                "reviewed_files": [],
                "praise": "",
            }
            rendered = render_verdict_reply(reply_struct)
            self.assertTrue(reply_matches_verdict(rendered, reply_struct)[0])
            ok2, reason2 = score_verdict_text_agreement(
                verdict,
                rendered,
                findings=findings,
                status_notes=status_notes,
                code_verdict=verdict,
            )
            self.assertTrue(ok2, reason2)

        # Contradictions must fail
        ok_bad, _ = score_verdict_text_agreement(
            VERDICT_NEEDS_WORK,
            "Everything looks good on my end, I'll ping a maintainer to review.",
            findings=[],
        )
        self.assertFalse(ok_bad)

        ok_status, _ = score_verdict_text_agreement(
            VERDICT_LOOKS_GOOD,
            "Everything looks good on my end, ready for a maintainer.",
            status_notes=("ci failing: unit-tests",),
        )
        self.assertFalse(ok_status)

    def test_submit_verdict_clean_code_with_action_required_ci_returns_looks_good_not_ready(self) -> None:
        cfg = get_config(_base_env())
        snap = _snapshot_obj(
            workflow_runs=[{"name": "CI", "status": "action_required", "conclusion": "action_required"}]
        )
        store = Store(":memory:")
        try:
            ctx = ReviewContext(
                config=cfg,
                store=store,
                number=55001,
                thread_id="123456789012345678",
                mode="review",
                post_to_discord=False,
                snapshot=snap,
                files=[
                    {"filename": "litellm/foo.py", "status": "modified", "patch": "@@ -1,1 +1,2 @@\n x = 1\n+y = 2\n"},
                    {"filename": "tests/test_foo.py", "status": "modified", "patch": "@@ -1,1 +1,2 @@\n def test_x():\n+    assert True\n"},
                ],
                pr_title="fix: small cleanup",
                read_diff_paths={"litellm/foo.py", "tests/test_foo.py"},
            )
            out = json.loads(tool_submit_verdict(ctx, {"verdict": VERDICT_LOOKS_GOOD, "findings": []}))
        finally:
            store.close()
        self.assertEqual(out["verdict"], VERDICT_LOOKS_GOOD)
        self.assertEqual(out["code_verdict"], VERDICT_LOOKS_GOOD)
        self.assertFalse(out["ready"])
        self.assertTrue(out["status_notes"])
        self.assertTrue(ctx.verdict_posted)
        self.assertIn("code looks good", ctx.verdict_posted_body.lower())
        self.assertNotIn("ci approval", ctx.verdict_posted_body.lower())
        self.assertNotIn("waiting on", ctx.verdict_posted_body.lower())
        self.assertNotIn("everything looks good on my end", ctx.verdict_posted_body.lower())
        self.assertNotIn("**", ctx.verdict_posted_body)


class SectionA2VerifierAndScannerTests(unittest.TestCase):
    def test_unverified_rule_strips_rule_but_keeps_anchored_finding(self) -> None:
        files = [
            {
                "filename": "litellm/proxy/auth.py",
                "status": "modified",
                "patch": "@@ -10,2 +10,3 @@\n def check(key):\n+    return cast(str, key)\n     return key\n",
            }
        ]
        findings = [
            {
                "path": "litellm/proxy/auth.py",
                "line": 11,
                "severity": "blocker",
                "text": "Avoid bare cast(str, key) without narrowing.",
                "evidence": {
                    "quote": "return cast(str, key)",
                    "rule": "some paraphrased rule not literally in corpus",
                },
            }
        ]
        res = verify_findings(findings, diff_files=files, rules_corpus="unrelated corpus")
        kept, dropped = res["kept"], res["dropped"]
        self.assertEqual(len(kept), 1)
        self.assertEqual(len(dropped), 0)
        self.assertNotIn("rule", kept[0].get("evidence", {}))

    def test_line_drift_reanchors_to_quote_line_or_nearest_diff_line(self) -> None:
        files = [
            {
                "filename": "litellm/router.py",
                "status": "modified",
                "patch": "@@ -38,4 +38,5 @@\n def pick():\n     a = 1\n+    return secret_value\n     b = 2\n",
            }
        ]
        full_file = "\n".join([f"line_{i} = {i}" for i in range(1, 40)] + ["    return secret_value", "    b = 2"])
        findings = [
            {
                "path": "litellm/router.py",
                "line": 15,
                "severity": "blocker",
                "text": "Do not return secret_value directly.",
                "evidence": {"quote": "return secret_value"},
            }
        ]
        res = verify_findings(
            findings,
            diff_files=files,
            head_files={"litellm/router.py": full_file},
        )
        kept, dropped = res["kept"], res["dropped"]
        self.assertEqual(len(kept), 1)
        self.assertEqual(len(dropped), 0)
        self.assertEqual(kept[0]["line"], 40)

    def test_inline_import_issues_filtered_out_of_recheck(self) -> None:
        self.assertTrue(is_inline_import_issue({"text": "Move inline import to top of module"}))
        self.assertFalse(is_inline_import_issue({"text": "Guard None before indexing payload"}))
        issues = normalize_raised_issues(
            bullets=[
                "litellm/utils.py:42 - move inline import to module top",
                "litellm/utils.py:55 - handle None payload",
            ]
        )
        self.assertEqual(len(issues), 1)
        self.assertIn("None payload", issues[0]["summary"])

        called = False

        def fail_if_called(_msgs):
            nonlocal called
            called = True
            return "{}"

        cfg = get_config(_base_env())
        res = evaluate_recheck_llm(
            cfg,
            repository="BerriAI/litellm",
            number=123,
            base_sha="a" * 40,
            head_sha="b" * 40,
            raised_issues=[{"id": 1, "path": "litellm/utils.py", "summary": "move inline import to top of file"}],
            diff_context={},
            complete=fail_if_called,
        )
        self.assertFalse(called)
        self.assertEqual(len(res["items"]), 1)
        self.assertEqual(res["items"][0]["status"], "remaining")
        self.assertTrue(res["items"][0]["nit"])

    def test_non_code_regex_only_demotes_unanchored_items(self) -> None:
        files = [
            {
                "filename": "litellm/proxy/auth.py",
                "status": "modified",
                "patch": "@@ -40,2 +40,3 @@\n def auth():\n+    return token\n     pass\n",
            }
        ]
        anchored = {
            "path": "litellm/proxy/auth.py",
            "line": 41,
            "severity": "blocker",
            "text": "CI workflow test token leak: returning raw token exposes credentials.",
            "evidence": {"quote": "return token"},
        }
        unanchored = {
            "path": "litellm/proxy/auth.py",
            "line": None,
            "severity": "blocker",
            "text": "CI pending approval before checks run.",
        }
        res = verify_findings([anchored, unanchored], diff_files=files)
        kept, summary = res["kept"], res["summary_items"]
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["path"], "litellm/proxy/auth.py")
        self.assertEqual(len(summary), 1)

    def test_scan_missing_tests_anchors_to_first_changed_line_and_md_rule_kept(self) -> None:
        files = [
            {
                "filename": "litellm/proxy/new_handler.py",
                "status": "added",
                "additions": 25,
                "patch": "@@ -0,0 +1,4 @@\n+def handle():\n+    return 1\n",
            }
        ]
        missing = scan_missing_tests(files)
        self.assertEqual(len(missing), 1)
        self.assertEqual(missing[0]["path"], "litellm/proxy/new_handler.py")
        self.assertEqual(missing[0]["line"], 1)

        # House-rule .md nits are dropped and never count as findings or drive the verdict.
        from aria.pr_review.reviews import _is_md_house_rule_item

        md_item = {
            "path": "NEW_NOTES.md",
            "line": 1,
            "severity": "blocker",
            "text": "Remove extra .md file NEW_NOTES.md — contributor PRs must not add markdown files.",
        }
        self.assertTrue(_is_md_house_rule_item(md_item))
        md_res = verify_findings(
            [md_item],
            diff_files=[{"filename": "NEW_NOTES.md", "status": "added", "additions": 10, "patch": "@@ -0,0 +1,2 @@\n+# Notes\n"}],
        )
        self.assertEqual(len(md_res["kept"]), 0)

    def test_rules_corpus_preload_and_append_never_drops_head(self) -> None:
        cfg = get_config(_base_env())
        ctx = ReviewContext(
            config=cfg,
            store=None,
            number=55001,
            thread_id="123",
            mode="review",
            post_to_discord=False,
        )
        _append_rules_corpus(ctx, ["FIRST_RULE_MARKER"])
        _append_rules_corpus(ctx, ["x" * 100_000])
        self.assertIn("FIRST_RULE_MARKER", ctx.rules_corpus)

        with mock.patch(
            "aria.pr_review.review_agent._fetch_rule_file_cached",
            side_effect=lambda _ctx, path: f"rule_content_for:{path}",
        ):
            _preload_rules_corpus(ctx)
        self.assertIn("rule_content_for:AGENTS.md", ctx.rules_corpus)
        self.assertIn("rule_content_for:litellm/scripts/check_type_discipline.py", ctx.rules_corpus)
        self.assertIn("rule_content_for:.github/linters/ruff-strict.toml", ctx.rules_corpus)


class SectionBAndDEvalHarnessTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.store = Store(str(Path(self.tmp.name) / "state.db"))

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def test_parse_eval_input_covers_all_eight_shapes_and_seven_discord_cases(self) -> None:
        repo = "BerriAI/litellm"
        # 1. Planner messages list
        p_plan = parse_eval_input(
            [
                {"role": "system", "content": "You parse one Discord message into a structured review plan."},
                {"role": "user", "content": json.dumps({"message": "please review #56004", "thread_pr_numbers": [56004]})},
            ],
            default_repository=repo,
        )
        self.assertEqual(p_plan["mode"], "planner")
        self.assertEqual(p_plan["thread_pr_numbers"], [56004])

        # 2. Recheck step messages list with plain text + embedded JSON
        p_recheck_msg = parse_eval_input(
            [
                {"role": "system", "content": "You check whether new commits resolved previously raised review issues."},
                {
                    "role": "user",
                    "content": "Check each raised issue against the new diff:\n"
                    + json.dumps({
                        "repository": repo,
                        "pr_number": 56004,
                        "reviewed_sha": "a" * 40,
                        "new_head_sha": "b" * 40,
                        "raised_issues": [{"id": 1, "path": "litellm/a.py", "summary": "fix bug"}],
                        "diff": {"hunks": []},
                    }),
                },
            ],
            default_repository=repo,
        )
        self.assertEqual(p_recheck_msg["mode"], "recheck_step")
        self.assertEqual(p_recheck_msg["pr_number"], 56004)
        self.assertEqual(len(p_recheck_msg["raised_issues"]), 1)

        # 3. Structured recheck step
        p_recheck_struct = parse_eval_input(
            {
                "repository": repo,
                "pr_number": 56004,
                "base_sha": "a" * 40,
                "head_sha": "b" * 40,
                "raised_issues": [],
            },
            default_repository=repo,
        )
        self.assertEqual(p_recheck_struct["mode"], "recheck_step")

        # 4. source == "recheck" without diff payload -> pr_review (9d81eae5)
        p_recheck_pr = parse_eval_input(
            {"repository": repo, "pr_number": 56004, "source": "recheck"},
            default_repository=repo,
        )
        self.assertEqual(p_recheck_pr["mode"], "pr_review")

        # 5. thread_followup
        p_thread = parse_eval_input(
            {
                "repository": repo,
                "pr_numbers": [56004],
                "thread_id": "1578059371357675610",
                "content": "<@999> can you add unit tests for this?",
            },
            default_repository=repo,
        )
        self.assertEqual(p_thread["mode"], "thread_followup")

        # 6. 7 Discord message review requests -> discord_message
        for pr_num in (38113, 40655, 51974, 54805, 55901, 56004, 56100):
            p_disc = parse_eval_input(
                {
                    "channel_id": "1391835163780186154",
                    "message_id": f"eval-{pr_num}",
                    "content": f"<@123456789012345678> review https://github.com/BerriAI/litellm/pull/{pr_num}",
                },
                default_repository=repo,
            )
            self.assertEqual(p_disc["mode"], "discord_message")
            self.assertEqual(p_disc["channel_id"], "1391835163780186154")

        # 7. Plain PR review
        p_pr = parse_eval_input({"repository": repo, "pr_number": 40655}, default_repository=repo)
        self.assertEqual(p_pr["mode"], "pr_review")

        # 8. Support question
        p_sup = parse_eval_input("No module named 'prisma.builder' in 1.112.1", default_repository=repo)
        self.assertEqual(p_sup["mode"], "support")

    def test_planner_and_recheck_step_eval_modes_return_bare_json(self) -> None:
        cfg = get_config(_base_env())
        plan_res = run_eval_request(
            {
                "mode": "planner",
                "repository": "BerriAI/litellm",
                "message": "please review https://github.com/BerriAI/litellm/pull/56004",
                "thread_pr_numbers": [],
                "thread_history": "",
            },
            config=cfg,
            store=self.store,
            default_repository="BerriAI/litellm",
        )
        self.assertNotIn("```", plan_res["output"])
        parsed_plan = json.loads(plan_res["output"])
        self.assertEqual(parsed_plan["pr_numbers"], [56004])
        self.assertIn("intent", parsed_plan)

        recheck_res = run_eval_request(
            {
                "mode": "recheck_step",
                "repository": "BerriAI/litellm",
                "pr_number": 56004,
                "base_sha": "a" * 40,
                "head_sha": "b" * 40,
                "raised_issues": [{"id": 1, "path": "litellm/a.py", "summary": "guard None"}],
                "diff": {"hunks": [{"path": "litellm/a.py", "hunks": "+if x is None: return"}]},
            },
            config=cfg,
            store=self.store,
            default_repository="BerriAI/litellm",
            recheck_complete_fn=lambda _msgs: json.dumps({
                "items": [{"id": 1, "status": "resolved", "note": "added None guard"}]
            }),
        )
        parsed_recheck = json.loads(recheck_res["output"])
        self.assertEqual(parsed_recheck["items"][0]["status"], "resolved")

        empty_recheck = run_eval_request(
            {
                "mode": "recheck_step",
                "repository": "BerriAI/litellm",
                "pr_number": 56004,
                "base_sha": "a" * 40,
                "head_sha": "b" * 40,
                "raised_issues": [],
                "diff": {},
            },
            config=cfg,
            store=self.store,
            default_repository="BerriAI/litellm",
        )
        self.assertEqual(json.loads(empty_recheck["output"]), {"items": [], "reason": "no_raised_issues"})

    def test_thread_followup_maintainer_to_contributor_is_silent(self) -> None:
        cfg = get_config(_base_env(DISCORD_APPLICATION_ID="100000000000000001"))
        with mock.patch(
            "aria.pr_review.review_agent.run_review_session",
            side_effect=AssertionError("must not review on silent thread chatter"),
        ):
            res = run_eval_request(
                {
                    "mode": "thread_followup",
                    "repository": "BerriAI/litellm",
                    "pr_numbers": [56004],
                    "thread_id": "1578059371357675610",
                    "content": "<@999888777666555444> please add a unit test for the retry path",
                    "mentions": [{"id": "999888777666555444"}],
                },
                config=cfg,
                store=self.store,
                default_repository="BerriAI/litellm",
            )
        self.assertEqual(res["action"], "silent")
        parsed = json.loads(res["output"])
        self.assertEqual(parsed["action"], "silent")

    def test_discord_message_routes_pr_review_and_attaches_trace_id(self) -> None:
        from aria.pr_review.review_agent import AgentResult

        cfg = get_config(
            _base_env(
                INTERNAL_API_TOKEN="tok-internal-12345",
                ARIA_EVAL_TOKEN="tok-eval-12345",
                DISCORD_APPLICATION_ID="100000000000000001",
            )
        )
        seen_ignore_live: list[bool] = []

        def fake_review_session(eval_cfg, _store, number, _tid, **_kw):
            seen_ignore_live.append(bool(eval_cfg.eval_ignore_live_gate))
            with agent_span("pr_review_agent", input_value={"pr": number}):
                return AgentResult(
                    text="done",
                    verdict=VERDICT_LOOKS_GOOD,
                    verdict_posted=True,
                    ready=True,
                    findings=[],
                    bullets=[],
                    head_sha="a" * 40,
                    pr_title="clean fix",
                    model_used="mock",
                    posted_body="Thank you for the PR! Everything looks good on my end, I'll ping a maintainer to review.",
                    reply={
                        "repository": "BerriAI/litellm",
                        "number": number,
                        "verdict": VERDICT_LOOKS_GOOD,
                        "code_verdict": VERDICT_LOOKS_GOOD,
                        "status_notes": [],
                        "findings": [],
                        "gate_reasons": [],
                        "other_bullets": [],
                        "reviewer_notes": [],
                        "review_incomplete": False,
                        "reviewed_files": [],
                        "praise": "",
                    },
                )

        body = json.dumps({
            "input": {
                "channel_id": "1391835163780186154",
                "message_id": "eval-38113",
                "content": "<@100000000000000001> review https://github.com/BerriAI/litellm/pull/38113",
            },
            "request_id": "req-38113",
        }).encode("utf-8")

        with mock.patch("aria.pr_review.review_agent.run_review_session", side_effect=fake_review_session):
            status, payload = dispatch_internal_request(
                self.store,
                "BerriAI/litellm",
                "tok-internal-12345",
                eval_token="tok-eval-12345",
                config=cfg,
                method="POST",
                target="/internal/eval",
                authorization="Bearer tok-eval-12345",
                body=body,
            )

        self.assertEqual(status, 200)
        self.assertEqual(seen_ignore_live, [True])
        self.assertEqual(payload["verdict"], VERDICT_LOOKS_GOOD)
        self.assertEqual(payload["code_verdict"], VERDICT_LOOKS_GOOD)
        self.assertEqual(payload["route"]["target"], "aria-pr-review")
        self.assertEqual(payload["plan"]["pr_numbers"], [38113])
        out = json.loads(payload["output"])
        self.assertEqual(out["code_verdict"], VERDICT_LOOKS_GOOD)
        self.assertEqual(out["status_notes"], [])
        self.assertTrue(out["ready"])

    def test_support_agent_defense_in_depth_silences_pr_review_asks(self) -> None:
        cfg = get_config(_base_env())
        self.assertTrue(is_pr_review_request("review https://github.com/BerriAI/litellm/pull/38113"))
        self.assertFalse(is_pr_review_request("How do I configure router fallbacks in LiteLLM?"))
        outcome = answer_support_question(
            cfg,
            "1391835163780186154",
            "<@100000000000000001> review https://github.com/BerriAI/litellm/pull/38113",
            bypass_cooldown=True,
        )
        self.assertEqual(outcome.action, "silent")
        self.assertEqual(outcome.reason, "not_support")


class SectionCSupportGithubAndSandboxTests(unittest.TestCase):
    def test_search_github_issues_and_release_notes_sanitize_and_skip_bots(self) -> None:
        def fake_get_json(url, _token, **_kw):
            if "/search/issues?" in url:
                return {
                    "items": [
                        {
                            "number": 19999,
                            "title": "Proxy startup fails with No module named 'prisma.builder' @everyone",
                            "state": "closed",
                            "html_url": "https://github.com/BerriAI/litellm/issues/19999",
                            "labels": [{"name": "bug"}],
                            "body": "broken with token ghp_1234567890abcdefghij1234567890",
                            "comments": 2,
                        },
                        {
                            "number": 20000,
                            "title": "Foreign repo should be ignored",
                            "state": "open",
                            "html_url": "https://github.com/other/repo/issues/20000",
                            "labels": [],
                            "body": "ignored",
                            "comments": 0,
                        },
                    ]
                }
            if "/issues/19999/comments" in url:
                return [
                    {"user": {"login": "human-maintainer", "type": "User"}, "body": "Fixed in PR #20123; run `prisma generate` as workaround."},
                    {"user": {"login": "github-actions[bot]", "type": "Bot"}, "body": "stale bot comment"},
                ]
            if "/releases?" in url:
                return [
                    {
                        "tag_name": "v1.112.2",
                        "name": "v1.112.2",
                        "published_at": "2026-12-01T00:00:00Z",
                        "html_url": "https://github.com/BerriAI/litellm/releases/tag/v1.112.2",
                        "body": "Fixes prisma.builder packaging issue.",
                    }
                ]
            raise AssertionError(f"unexpected URL: {url}")

        issues = search_github_issues("prisma.builder 1.112.1", get_json=fake_get_json)
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0]["number"], 19999)
        self.assertNotIn("@everyone", issues[0]["title"])
        self.assertIn("prisma generate", issues[0]["snippet"])
        self.assertEqual(issues[0]["closing_pr"], 20123)

        releases = get_release_notes(get_json=fake_get_json)
        self.assertEqual(len(releases), 1)
        self.assertEqual(releases[0]["tag"], "v1.112.2")

    def test_prisma_regression_grounds_reply_from_preseeded_github_issue_without_kb_hits(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        try:
            store = Store(str(Path(tmp.name) / "state.db"))
            cfg = get_config(_base_env(SUPPORT_REPRO_ENABLED="false"))
            kb = LiteLLMKnowledgeBase(
                store=store,
                llms_txt_fetcher=lambda: "",
                blog_rss_fetcher=lambda: "",
                readme_fetcher=lambda: "",
                doc_page_fetcher=lambda _u: "",
            )

            gh_hits = [
                {
                    "number": 19999,
                    "title": "No module named 'prisma.builder' on proxy startup in 1.112.1",
                    "state": "closed",
                    "is_pr": False,
                    "url": "https://github.com/BerriAI/litellm/issues/19999",
                    "labels": ["bug"],
                    "snippet": "Known packaging regression in 1.112.1; upgrade to 1.112.2 or run prisma generate.",
                    "closing_pr": 20123,
                }
            ]

            from aria.pr_review.review_llm import ResponseToolCall, ResponsesResult

            def fake_responses(_model, _inp, **_kw):
                return ResponsesResult(
                    id="resp_gh_1",
                    text="",
                    tool_calls=(
                        ResponseToolCall(
                            call_id="call_dec",
                            name="submit_support_decision",
                            arguments=json.dumps({
                                "action": "reply",
                                "confidence": 0.9,
                                "reply": (
                                    "that's a known packaging regression in 1.112.1 fixed in 1.112.2; "
                                    "upgrade to 1.112.2 or run `prisma generate` as a workaround. "
                                    "https://github.com/BerriAI/litellm/issues/19999"
                                ),
                                "citations": ["https://github.com/BerriAI/litellm/issues/19999"],
                            }),
                        ),
                    ),
                )

            outcome = answer_support_question(
                cfg,
                "444444444444444444",
                "Hey team, I'm getting No module named 'prisma.builder' on proxy startup in 1.112.1.",
                store=store,
                kb=kb,
                responses_fn=fake_responses,
                github_issue_search_fn=lambda _q, **_kw: gh_hits,
                poster=lambda _c, _t: {"id": "m1"},
                bypass_cooldown=True,
                fetch_pages=False,
            )
            self.assertEqual(outcome.action, "reply")
            self.assertIn("https://github.com/BerriAI/litellm/issues/19999", outcome.reply)
            self.assertEqual(outcome.citations, ("https://github.com/BerriAI/litellm/issues/19999",))
            store.close()
        finally:
            tmp.cleanup()

    def test_pip_install_uses_512mb_fsize_while_user_scripts_default_to_32mb(self) -> None:
        seen_fsize: list[int] = []

        def fake_run_bounded(_cmd, **kwargs):
            seen_fsize.append(int(kwargs.get("fsize_mb", 32)))
            return (0, "", "", 10.0, False, False)

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(repro_sandbox, "_installed_litellm_version", return_value="1.70.0"),
            mock.patch.object(repro_sandbox, "_run_bounded_subprocess", side_effect=fake_run_bounded),
        ):
            _py, ver, err = repro_sandbox._prepare_subprocess_python(
                tmp,
                "1.112.1",
                allow_pip_install=True,
                timeout_seconds=30.0,
                memory_limit_mb=256,
            )
        self.assertEqual(err, "")
        self.assertEqual(ver, "1.112.1")
        self.assertEqual(seen_fsize, [512])

        # Verify default fsize_mb on _run_bounded_subprocess is 32 MiB
        import inspect

        sig = inspect.signature(repro_sandbox._run_bounded_subprocess)
        self.assertEqual(sig.parameters["fsize_mb"].default, 32)


class SectionEAndGTests(unittest.TestCase):
    def test_outcome_merge_fills_unlabelled_trace_case_in_place(self) -> None:
        tr = build_posted_review_trace_case(
            pr_number=56004,
            posted_body="Thank you for the PR!",
            verdict=VERDICT_NEEDS_WORK,
            trace_id="a087a7fc5f758a54e481dab39552ab7e",
        )
        self.assertFalse(tr["included"])
        self.assertEqual(tr["expected"], "")

        oc = {
            "id": "oc-56004-merged_clean",
            "messages": [{"role": "user", "content": "PR #56004", "name": "", "tool_calls": []}],
            "reply": "Aria verdict: needs work",
            "tool_calls": [],
            "expected": "[source: outcome-learning 2026-12-08 label=good outcome=merged_clean]\n\nGood catch on cast().",
            "included": True,
        }
        merged, added = merge_dataset_cases([tr], [oc], max_cases=50)
        self.assertEqual(added, 1)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["id"], tr["id"])
        self.assertTrue(merged[0]["included"])
        self.assertIn("Good catch on cast()", merged[0]["expected"])

    def test_single_pr_strips_bold_artifacts_and_no_focused_on_leak(self) -> None:
        cleaned = _strip_single_pr_artifacts("**PR #56004**\nThank you for the PR! **Everything** looks good.", multi_pr=False)
        self.assertNotIn("**", cleaned)
        self.assertNotIn("PR #56004", cleaned)

        cfg = get_config(_base_env())
        outcome = PRReviewOutcome(
            number=56004,
            status="reviewed",
            verdict=VERDICT_LOOKS_GOOD,
            ready=True,
            reply={
                "repository": "BerriAI/litellm",
                "number": 56004,
                "verdict": VERDICT_LOOKS_GOOD,
                "code_verdict": VERDICT_LOOKS_GOOD,
                "status_notes": [],
                "findings": [],
                "gate_reasons": [],
                "other_bullets": [],
                "reviewer_notes": [],
                "review_incomplete": False,
                "reviewed_files": [],
                "praise": "",
            },
        )
        ok_bold, _reason = _verify_reply_matches_verdicts("**PR #56004** looks good", [outcome])
        self.assertFalse(ok_bold)
        ok_focused, _reason = _verify_reply_matches_verdicts("I focused on litellm/a.py and it looks good.", [outcome])
        self.assertFalse(ok_focused)

        # Forced final turn with clean looks good must NOT set review_incomplete=True
        ctx = ReviewContext(
            config=cfg,
            store=None,
            number=56004,
            thread_id="123",
            mode="review",
            post_to_discord=False,
            forced_final_turn=True,
            read_diff_paths={"litellm/a.py"},
        )
        reply = _build_verdict_reply(
            ctx,
            verdict=VERDICT_LOOKS_GOOD,
            code_verdict=VERDICT_LOOKS_GOOD,
            code_findings=[],
            kept_findings=[],
            bullets=(),
            gate_reasons=[],
            status_notes=(),
            reviewer_notes=[],
            praise="",
            files_for_checks=[],
        )
        self.assertFalse(reply["review_incomplete"])
        self.assertNotIn("I focused on", render_verdict_reply(reply))

    def test_otel_attribute_count_limit_default_and_lens_spec_scorers(self) -> None:
        import sys
        import types
        from aria.core import tracing as tracing_mod

        fake_litellm = types.ModuleType("litellm")
        fake_litellm.callbacks = []
        fake_litellm.trace_agent = lambda *a, **kw: None
        fake_lens_mod = types.ModuleType("litellm.integrations.lens")
        fake_lens_mod.LensLogger = object

        saved_configured = tracing_mod._configured
        saved_native = tracing_mod._native_lens_enabled
        try:
            tracing_mod._configured = False
            tracing_mod._native_lens_enabled = False
            with (
                mock.patch.dict(
                    os.environ,
                    {"LENS_URL": "https://lens.example.com", "LENS_TRACING_KEY": "lens-key-123"},
                    clear=False,
                ),
                mock.patch.dict(
                    sys.modules,
                    {"litellm": fake_litellm, "litellm.integrations.lens": fake_lens_mod},
                ),
                mock.patch.object(tracing_mod, "_litellm_supports_native_lens", return_value=True),
            ):
                os.environ.pop("OTEL_ATTRIBUTE_COUNT_LIMIT", None)
                self.assertTrue(configure_litellm_tracing())
                self.assertEqual(os.environ.get("OTEL_ATTRIBUTE_COUNT_LIMIT"), "512")
        finally:
            tracing_mod._configured = saved_configured
            tracing_mod._native_lens_enabled = saved_native

        spec = json.loads(Path("evals/lens_eval_spec.json").read_text(encoding="utf-8"))
        scorer_ids = [s.get("id") for s in spec.get("deterministic_scorers") or ()]
        self.assertIn("verdict_text_agreement", scorer_ids)


if __name__ == "__main__":
    unittest.main()
