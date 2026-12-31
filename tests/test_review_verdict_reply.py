"""The contributor reply must match the verdict and cite real changed lines.

Regression for #51974 (2026-11-30): the reviewer submitted "looks good" with no findings
and a "cut short" note, the gate turned it into "needs work" (CI approval + bot reviews),
and Discord still got "Everything looks good on my end".
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

from aria.core.config import Config
from aria.core.store import Store
from aria.pr_review import review_agent, review_job
from aria.pr_review.citations import (
    cite_findings,
    citable_lines,
    diff_anchor,
    hunk_line_sets,
    pr_diff_link,
    render_verdict_reply,
    mentions_review_limits,
    reply_matches_verdict,
)
from aria.pr_review.review_agent import ReviewContext, execute_tool, tool_submit_verdict
from aria.pr_review.review_planner import PRReviewOutcome, ReviewPlan, compose_consolidated_review
from aria.pr_review.reviews import (
    VERDICT_LOOKS_GOOD,
    VERDICT_NEEDS_WORK,
    contains_banned_stock_phrase,
    has_genuine_thank_you,
)

REPO = "BerriAI/litellm"
NO_KEYS = {"ANTHROPIC_API_KEY": "", "OPENAI_API_KEY": ""}

ENV_PATCH = (
    "@@ -20,4 +20,7 @@ def load():\n"
    "     cfg = {}\n"
    "+    cfg['A'] = os.getenv('LITELLM_EXTRA_A')\n"
    "+    cfg['B'] = os.getenv('LITELLM_EXTRA_B')\n"
    "-    cfg['old'] = 1\n"
    "     return cfg\n"
    "+\n"
    "+# trailing\n"
)
DEPLOY_PATCH = "@@ -1,2 +1,3 @@\n replicas: 1\n+image: custom\n tag: x\n"
FILES = [
    {"filename": "litellm/proxy/config_loader.py", "status": "modified", "additions": 4, "deletions": 1, "changes": 5, "patch": ENV_PATCH},
    {"filename": "deploy/charts/litellm/values.yaml", "status": "modified", "additions": 1, "deletions": 0, "changes": 1, "patch": DEPLOY_PATCH},
]
GATE_51974 = (
    "github actions awaiting maintainer approval (11 workflow runs action_required: Conventional PR Title, "
    "Keep Handwritten PR Description, smoke, Terraform Provider, lint (+6 more))",
    "greptile-apps[bot] has not reviewed this pr",
    "veria-ai[bot] has not re-reviewed the latest commit",
)
CUT_SHORT_NOTE = (
    "Review was cut short by the step and cost limit. I only read the PR file summary. I did not read the diffs, "
    "linked issues, CI state or bot reviews, and I did not run lint_delta or the risk_map checks. I found no confirmed "
    "defects, but this is not a full review. A maintainer should check CI and bot status and read the streaming.py, "
    "cooldown_handlers.py and health.py changes by hand before merging."
)


def _config(db_path: str) -> Config:
    return replace(
        Config("tok", "111111111111111111", "222222222222222222", github_token="gh"),
        github_repository=REPO,
        pr_review_enabled=True,
        review_channel_ids=("1391835163780186154",),
        review_model="anthropic/claude-opus-5-5",
        roles_db_path=db_path,
    )


def _snapshot(number: int):
    return SimpleNamespace(
        number=number, title="t", head_sha="ab" * 20, base_sha="cd" * 20, draft=False, merged=False, state="open",
        mergeable=True, mergeable_state="clean", reviews=[], comments=[], threads=[], check_runs=[],
        combined_state=None, workflow_runs=None, equivalent_head_shas=(), author_id=None, diff="",
        pr_template_kept_lines=(),
    )


def _gate(reasons=()):
    return SimpleNamespace(ready=not reasons, reasons=tuple(reasons), bots=(), ci="green" if not reasons else "pending")


class LinkAndLineValidationTests(unittest.TestCase):
    def test_link_uses_sha256_of_path_and_side_marker(self) -> None:
        path = "litellm/proxy/config_loader.py"
        anchor = hashlib.sha256(path.encode()).hexdigest()
        self.assertEqual(diff_anchor(path), anchor)
        self.assertEqual(
            pr_diff_link(REPO, 50839, path, 25),
            f"https://github.com/BerriAI/litellm/pull/50839/changes#diff-{anchor}R25",
        )
        self.assertTrue(pr_diff_link(REPO, 50839, path, 22, "LEFT").endswith(f"#diff-{anchor}L22"))

    def test_hunk_lines_split_right_and_left_sides(self) -> None:
        right, left = hunk_line_sets(ENV_PATCH)
        self.assertEqual(right, {20, 21, 22, 23, 24, 25})
        self.assertEqual(left, {20, 21, 22})
        self.assertEqual(citable_lines(ENV_PATCH), {"right": "20-25", "left": "20-22"})

    def test_citations_validate_against_changed_hunks(self) -> None:
        findings = [
            {"path": "litellm/proxy/config_loader.py", "line": 21, "text": "These env variables are unnecessary for this fix."},
            {"path": "litellm/proxy/config_loader.py", "line": 22, "side": "LEFT", "text": "Removing cfg['old'] breaks callers."},
            {"path": "litellm/proxy/config_loader.py", "line": 300, "text": "Out-of-hunk line."},
            {"path": "litellm/not_in_pr.py", "line": 3, "text": "Not in the PR."},
            {"path": "deploy/", "text": "I'd argue the deploy/ folder should not be changed in this PR", "maintainer_call": True},
            {"path": "litellm/proxy/config_loader.py", "text": "No line at all."},
        ]
        with self.assertLogs(level="WARNING") as logs:
            res = cite_findings(findings, repository=REPO, number=50839, diff_files=FILES)
        self.assertEqual([f["index"] for f in res.cited], [0, 1])
        self.assertTrue(res.cited[0]["link"].endswith("R21"))
        self.assertTrue(res.cited[1]["link"].endswith("L22"))
        # Out-of-hunk line is downgraded to an unlinked file note, never a broken link.
        downgraded = [f for f in res.uncited if f["index"] == 2][0]
        self.assertIsNone(downgraded["line"])
        self.assertNotIn("link", downgraded)
        # Folder judgment call is kept; a file outside the PR is dropped.
        self.assertIn(4, [f["index"] for f in res.uncited])
        self.assertNotIn(3, [f["index"] for f in res.cited + res.uncited])
        self.assertEqual({p["index"] for p in res.problems}, {2, 3, 5})
        self.assertTrue(any("not inside a changed hunk" in line for line in logs.output))
        self.assertTrue(any("not a file in this PR" in line for line in logs.output))


class VerdictAwareRenderingTests(unittest.TestCase):
    def test_approval_only_for_complete_looks_good(self) -> None:
        clean = render_verdict_reply({"verdict": VERDICT_LOOKS_GOOD})
        self.assertTrue(has_genuine_thank_you(clean))
        self.assertIn("look good", clean.lower())
        self.assertFalse(contains_banned_stock_phrase(clean))
        cut = render_verdict_reply({"verdict": VERDICT_LOOKS_GOOD, "review_incomplete": True, "reviewed_files": ["a.py"]})
        self.assertNotIn("looks good", cut.lower())
        self.assertNotIn("didn't spot any code issues", cut.lower())
        self.assertFalse(contains_banned_stock_phrase(cut))
        self.assertIn("`a.py`", cut)

    def test_gate_only_needs_work_is_rejected_and_clean_code_notes_ci(self) -> None:
        # Gate-only needs-work without code findings or code_verdict="looks good" is rejected.
        empty_reply = {"verdict": VERDICT_NEEDS_WORK, "gate_reasons": list(GATE_51974)}
        text = render_verdict_reply(empty_reply)
        self.assertTrue(has_genuine_thank_you(text))
        self.assertFalse(contains_banned_stock_phrase(text))
        self.assertNotIn("didn't spot any code issues", text.lower())
        self.assertNotIn("looks good", text.lower())
        ok, reason = reply_matches_verdict(text, empty_reply)
        self.assertFalse(ok)
        self.assertIn("no code-grounded findings", reason)

        # When code itself was reviewed and looks good, CI/bot gate status stays out of contributor reply
        # while internal gate tracking still prevents full-approval / ready-for-maintainer claims.
        clean_code_reply = {
            "verdict": VERDICT_NEEDS_WORK,
            "code_verdict": VERDICT_LOOKS_GOOD,
            "gate_reasons": list(GATE_51974),
        }
        clean_text = render_verdict_reply(clean_code_reply)
        self.assertIn("code looks fine", clean_text.lower())
        self.assertNotIn("waiting on", clean_text.lower())
        self.assertNotIn("ci approval", clean_text.lower())
        self.assertNotIn("bot reviews", clean_text.lower())
        self.assertFalse(contains_banned_stock_phrase(clean_text))
        self.assertTrue(reply_matches_verdict(clean_text, clean_code_reply)[0])
        self.assertFalse(
            reply_matches_verdict("Thank you for the PR! Everything looks good, ready for maintainer.", clean_code_reply)[0]
        )

    def test_partial_review_names_focus_files_without_limit_talk(self) -> None:
        reply = {
            "verdict": VERDICT_NEEDS_WORK,
            "gate_reasons": list(GATE_51974),
            "review_incomplete": True,
            "reviewed_files": ["litellm/router_rust/invoke/streaming.py", "litellm/router_utils/cooldown_handlers.py"],
        }
        text = render_verdict_reply(reply)
        self.assertTrue(has_genuine_thank_you(text))
        self.assertIn("`litellm/router_rust/invoke/streaming.py`", text)
        self.assertIn("`litellm/router_utils/cooldown_handlers.py`", text)
        self.assertNotIn("waiting on", text.lower())
        self.assertNotIn("ci approval", text.lower())
        self.assertNotIn("bot reviews", text.lower())
        self.assertFalse(contains_banned_stock_phrase(text))
        self.assertFalse(mentions_review_limits(text))
        self.assertNotIn("looks good", text.lower())
        self.assertNotIn("didn't spot any code issues", text.lower())
        self.assertTrue(reply_matches_verdict(text, reply)[0])

    def test_partial_review_with_findings_has_no_maintainer_handoff(self) -> None:
        text = render_verdict_reply({
            "verdict": VERDICT_NEEDS_WORK,
            "review_incomplete": True,
            "reviewed_files": ["a.py"],
            "findings": [{"path": "a.py", "line": 3, "text": "This drops the retry when the router is None."}],
        })
        self.assertTrue(has_genuine_thank_you(text))
        self.assertIn("a.py:3: This drops the retry", text)
        self.assertFalse(contains_banned_stock_phrase(text))
        self.assertFalse(mentions_review_limits(text))
        self.assertNotIn("maintainer should", text)

    def test_every_partial_variant_avoids_limit_language(self) -> None:
        for gate in ((), tuple(GATE_51974)):
            for files in ((), ("a.py",), ("a.py", "b.py", "c.py")):
                for verdict in (VERDICT_LOOKS_GOOD, VERDICT_NEEDS_WORK):
                    text = render_verdict_reply({"verdict": verdict, "gate_reasons": list(gate),
                                                 "review_incomplete": True, "reviewed_files": list(files)})
                    self.assertFalse(mentions_review_limits(text), text)
                    self.assertNotIn("looks good", text.lower())
                    self.assertNotIn("budget", text.lower())

    def test_self_check_rejects_limit_language(self) -> None:
        for bad in (
            "Thank you for the PR! I ran out of review budget before I could finish a full pass.",
            "A maintainer should read `a.py` by hand.",
            "The review was cut short.",
        ):
            ok, why = reply_matches_verdict(bad, {"verdict": VERDICT_NEEDS_WORK, "review_incomplete": True})
            self.assertFalse(ok, bad)
            self.assertIn("review limits", why)

    def test_needs_work_findings_render_linked_bullets(self) -> None:
        cited = cite_findings(
            [
                {"path": "litellm/proxy/config_loader.py", "line": 21, "text": "These env variables are unnecessary, the loader already reads LITELLM_* settings."},
                {"path": "deploy/", "text": "I'd argue the deploy/ folder should not be changed in this PR", "maintainer_call": True},
            ],
            repository=REPO, number=50839, diff_files=FILES,
        )
        text = render_verdict_reply({"verdict": VERDICT_NEEDS_WORK, "findings": cited.cited + cited.uncited})
        link = pr_diff_link(REPO, 50839, "litellm/proxy/config_loader.py", 21)
        self.assertTrue(has_genuine_thank_you(text))
        self.assertFalse(contains_banned_stock_phrase(text))
        self.assertIn(
            f"- [litellm/proxy/config_loader.py:21]({link}) These env variables are unnecessary, the loader already reads LITELLM_* settings.",
            text,
        )
        self.assertIn(
            "- I'd argue the deploy/ folder should not be changed in this PR, but I'd let a maintainer make the call.",
            text,
        )


class ComposeSelfCheckTests(unittest.TestCase):
    def _plan(self) -> ReviewPlan:
        return ReviewPlan(
            intent="review", pr_numbers=(51974,), specific_asks=(), should_act=True, reason="t",
            model_id="t", source="t", raw_text="review 51974", user_id="",
        )

    def _make_outcome(self, reply: dict) -> PRReviewOutcome:
        return PRReviewOutcome(number=51974, status="reviewed", verdict=VERDICT_NEEDS_WORK, ready=False,
                               bullets=tuple(GATE_51974), reply=reply)

    def test_self_check_rejects_looks_good_tone_on_needs_work(self) -> None:
        reply = {"verdict": VERDICT_NEEDS_WORK, "gate_reasons": list(GATE_51974), "review_incomplete": True,
                 "reviewed_files": ["litellm/router_utils/cooldown_handlers.py"], "reviewer_notes": [CUT_SHORT_NOTE]}
        seen: list[str] = []

        def fake_complete(_model, messages, **_kw):
            seen.append(messages[-1]["content"])
            return "Thank you for the PR! This looks good to me, and I'm happy to pass it along to a maintainer for the next look."

        with mock.patch.dict(os.environ, NO_KEYS):
            composed = compose_consolidated_review(SimpleNamespace(), self._plan(), [self._make_outcome(reply)], complete_fn=fake_complete)
        self.assertFalse(composed.self_check_passed)
        self.assertNotIn("looks good", composed.text.lower())
        self.assertIn("`litellm/router_utils/cooldown_handlers.py`", composed.text)
        self.assertFalse(mentions_review_limits(composed.text))
        # Compose now receives the real verdict, notes and incomplete flag.
        payload = json.loads(seen[0][seen[0].index("{\"pr_numbers_in_order\""):])
        facts = payload["reviews"][0]
        self.assertEqual(facts["verdict"], VERDICT_NEEDS_WORK)
        self.assertTrue(facts["review_incomplete"])
        self.assertEqual(facts["reviewer_notes"], [CUT_SHORT_NOTE])

    def test_self_check_appends_dropped_finding_link_instead_of_replacing_reply(self) -> None:
        link = pr_diff_link(REPO, 51974, "litellm/proxy/config_loader.py", 21)
        reply = {"verdict": VERDICT_NEEDS_WORK, "findings": [
            {"path": "litellm/proxy/config_loader.py", "line": 21, "text": "Drop the env vars.", "link": link},
        ]}
        with mock.patch.dict(os.environ, NO_KEYS):
            composed = compose_consolidated_review(
                SimpleNamespace(), self._plan(), [self._make_outcome(reply)],
                complete_fn=lambda *_a, **_k: "Thank you for the PR! I'd drop the extra env vars before merging.",
            )
        self.assertTrue(composed.self_check_passed)
        self.assertTrue(composed.rewritten)
        self.assertIn("I'd drop the extra env vars before merging.", composed.text)
        self.assertIn(link, composed.text)
        self.assertIn("Drop the env vars.", composed.text)


class SubmitVerdictCitationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.store = Store(os.path.join(self.tmp.name, "t.db"))
        self.config = _config(os.path.join(self.tmp.name, "t.db"))

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def _ctx(self, number: int = 50839) -> ReviewContext:
        ctx = ReviewContext(config=self.config, store=self.store, number=number, thread_id="900", post_to_discord=False)
        ctx.files = list(FILES)
        ctx.snapshot = _snapshot(number)
        return ctx

    def test_diff_tools_feed_citable_lines_and_track_reads(self) -> None:
        ctx = self._ctx()
        out = json.loads(execute_tool(ctx, "read_file_diff", {"path": "litellm/proxy/config_loader.py"}))
        self.assertIn("os.getenv('LITELLM_EXTRA_A')", out["patch"])
        self.assertEqual(out["citable_lines"], {"right": "20-25", "left": "20-22"})
        hunks = json.loads(execute_tool(ctx, "pr_hunks", {"path": "deploy/charts/litellm/values.yaml"}))
        self.assertEqual(hunks["citable_lines"]["right"], "1-3")
        self.assertEqual(ctx.read_diff_paths, {"litellm/proxy/config_loader.py", "deploy/charts/litellm/values.yaml"})

    def test_prefetch_puts_diffs_with_citable_lines_in_first_prompt(self) -> None:
        ctx = self._ctx()
        with mock.patch.object(review_agent, "tool_review_bundle", return_value=json.dumps({"files": []})):
            prefetched = review_agent._prefetch_review_context(ctx)
        self.assertIn("read_file_diff litellm/proxy/config_loader.py (already called)", prefetched)
        self.assertIn("LITELLM_EXTRA_A", prefetched)
        self.assertIn('"citable_lines"', prefetched)
        self.assertIn("litellm/proxy/config_loader.py", ctx.read_diff_paths)

    def test_needs_work_without_cited_findings_is_sent_back_once(self) -> None:
        ctx = self._ctx()
        with mock.patch.object(review_agent, "assess_gate", return_value=_gate()):
            first = json.loads(tool_submit_verdict(ctx, {"verdict": VERDICT_NEEDS_WORK, "findings": []}))
            self.assertTrue(first["resubmit_required"])
            self.assertIn("raise the concrete issues you read in the diff", first["note"])
            self.assertFalse(ctx.verdict_posted)
            second = json.loads(tool_submit_verdict(ctx, {
                "verdict": VERDICT_NEEDS_WORK,
                "findings": [{
                    "path": "litellm/proxy/config_loader.py", "line": 21, "severity": "suggestion", "kind": "defect",
                    "text": "These two new env variables are unnecessary for this fix; I'd drop them and reuse the existing settings.",
                    "suggestion": "Drop them.",
                }],
            }))
        self.assertEqual(second["verdict"], VERDICT_NEEDS_WORK)
        self.assertTrue(ctx.verdict_posted)
        self.assertEqual(len(ctx.verdict_reply["findings"]), 1)
        self.assertTrue(ctx.verdict_reply["findings"][0]["link"].endswith("#diff-" + diff_anchor("litellm/proxy/config_loader.py") + "R21"))
        body = render_verdict_reply(ctx.verdict_reply)
        self.assertIn(ctx.verdict_reply["findings"][0]["link"], body)

    def test_only_bad_citations_are_sent_back_with_valid_ranges(self) -> None:
        ctx = self._ctx()
        with mock.patch.object(review_agent, "assess_gate", return_value=_gate()):
            first = json.loads(tool_submit_verdict(ctx, {
                "verdict": VERDICT_NEEDS_WORK,
                "findings": [{"path": "litellm/proxy/config_loader.py", "line": 400, "severity": "bug", "kind": "defect",
                              "text": "This loader change drops the old key and breaks callers that still read cfg['old'] today.",
                              "suggestion": "Keep it."}],
            }))
        self.assertTrue(first["resubmit_required"])
        self.assertIn("valid RIGHT lines: 20-25", first["citation_problems"][0]["reason"])

    def test_51974_replay_no_longer_renders_approval(self) -> None:
        ctx = self._ctx(51974)
        ctx.files = [
            {"filename": "litellm/router_rust/invoke/streaming.py", "patch": "@@ -1,1 +1,2 @@\n a\n+b\n"},
            {"filename": "litellm/router_utils/cooldown_handlers.py", "patch": "@@ -1,1 +1,2 @@\n a\n+b\n"},
            {"filename": "litellm/router_rust/surface/health.py", "patch": "@@ -1,1 +1,2 @@\n a\n+b\n"},
        ]
        # Prefetch read these diffs before the session (health.py was not read).
        ctx.read_diff_paths.update({"litellm/router_utils/cooldown_handlers.py", "litellm/router_rust/invoke/streaming.py"})
        with mock.patch.object(review_agent, "assess_gate", return_value=_gate(GATE_51974)):
            out = json.loads(tool_submit_verdict(ctx, {
                "verdict": VERDICT_LOOKS_GOOD,
                "findings": [],
                "summary": "The change comes with unit tests across the router, cooldown, streaming and pre-call paths.",
                "reviewer_notes": [CUT_SHORT_NOTE],
                "blocking": [],
            }))
        self.assertEqual(out["verdict"], VERDICT_NEEDS_WORK)
        reply = ctx.verdict_reply
        self.assertTrue(reply["review_incomplete"])
        self.assertEqual(
            reply["reviewed_files"],
            ["litellm/router_rust/invoke/streaming.py", "litellm/router_utils/cooldown_handlers.py"],
        )
        self.assertFalse(out["ready"])
        body = render_verdict_reply(reply)
        self.assertTrue(has_genuine_thank_you(body))
        self.assertFalse(contains_banned_stock_phrase(body))
        self.assertIn("`litellm/router_rust/invoke/streaming.py`", body)
        self.assertIn("`litellm/router_utils/cooldown_handlers.py`", body)
        self.assertNotIn("waiting on", body.lower())
        self.assertNotIn("ci approval", body.lower())
        self.assertNotIn("bot reviews", body.lower())
        self.assertFalse(mentions_review_limits(body))
        self.assertNotIn("didn't spot any code issues", body.lower())
        # Honest partial review names the unread file instead of pretending it's clean.
        self.assertIn("`litellm/router_rust/surface/health.py`", body)

        # Same result through the plan path (collect -> compose -> post), with compose's draft.
        outcome = PRReviewOutcome(number=51974, status="reviewed", verdict=out["verdict"], ready=False,
                                  bullets=tuple(out["reasons"]), findings=[], reply=reply)
        from aria.pr_review.review_planner import build_structured_review_draft

        plan = ReviewPlan(intent="review", pr_numbers=(51974,), specific_asks=(), should_act=True, reason="t",
                          model_id="t", source="t", raw_text="", user_id="")
        self.assertEqual(build_structured_review_draft(plan, [outcome]), body)


class FindingsCountTests(unittest.TestCase):
    def test_review_pr_span_counts_real_findings_not_gate_bullets(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        store = Store(os.path.join(tmp.name, "t.db"))
        self.addCleanup(store.close)
        cfg = _config(os.path.join(tmp.name, "t.db"))
        review_job.reset_plan_dedupe_for_tests()
        recorded: list[dict] = []

        class _Span:
            def set_attributes(self, attrs):
                recorded.append(dict(attrs))

            def set_output(self, _o):
                pass

        from contextlib import contextmanager

        @contextmanager
        def fake_child_span(*_a, **_k):
            yield _Span()

        def fake_perform(_cfg, _store, number, **_kw):
            return {
                "status": "reviewed",
                "verdict": VERDICT_NEEDS_WORK,
                "verdict_posted": True,
                "ready": False,
                "bullets": list(GATE_51974),
                "findings": [],
                "reply": {
                    "verdict": VERDICT_NEEDS_WORK,
                    "gate_reasons": list(GATE_51974),
                    "review_incomplete": True,
                },
            }

        plan = ReviewPlan(intent="review", pr_numbers=(51974,), specific_asks=(), should_act=True, reason="t",
                          model_id="t", source="t", raw_text="", user_id="")
        with (
            mock.patch.dict(os.environ, NO_KEYS),
            mock.patch("aria.core.tracing.child_span", fake_child_span),
            mock.patch.object(review_job, "start_public_thread", return_value={"id": "1577065169773928458"}),
            mock.patch.object(review_job, "perform_review", side_effect=fake_perform),
            mock.patch.object(review_job, "post_message", side_effect=lambda ch, _t, p, **_k: {"id": "1577065402721374260", "channel_id": ch, "content": p["content"]}) as post,
        ):
            result = review_job.execute_review_plan(cfg, store, plan, channel_id="1391835163780186154",
                                                    message_id="1577065169773928458",
                                                    compose_complete_fn=lambda *_a, **_k: "Thank you for the PR! Looks good!")
        pr_attrs = [a for a in recorded if "review.findings_count" in a]
        self.assertEqual(pr_attrs[0]["review.findings_count"], 0)
        self.assertIs(pr_attrs[0]["review.code_findings"], False)
        self.assertEqual(pr_attrs[0]["review.status_items_count"], 3)
        posted = post.call_args_list[0].args[2]["content"]
        self.assertNotIn("looks good", posted.lower())
        self.assertNotIn("didn't spot any code issues", posted.lower())
        self.assertFalse(contains_banned_stock_phrase(posted))
        self.assertIn("follow-up pass", posted)
        self.assertNotIn("waiting on", posted.lower())
        self.assertNotIn("ci approval", posted.lower())
        self.assertEqual(result["status"], "posted")


class ProductionFailureTraceRegressions(unittest.TestCase):
    """Regressions for PR #56004 (dropped LIT006 lint finding) and PR #40655 (.md house rule)."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.store = Store(os.path.join(self.tmp.name, "t.db"))
        self.config = _config(os.path.join(self.tmp.name, "t.db"))

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def _ctx(self, number: int, files: list[dict]) -> ReviewContext:
        ctx = ReviewContext(
            config=self.config,
            store=self.store,
            number=number,
            thread_id="1578059371357675610",
            post_to_discord=False,
        )
        ctx.files = list(files)
        ctx.snapshot = _snapshot(number)
        return ctx

    def test_56004_lit006_finding_kept_with_suppression_rule_quote_or_paraphrase(self) -> None:
        """Verified LIT006 0 -> 3 finding under litellm/ must not be dropped when rule quotes # cast-ok or paraphrases."""
        test_path = "litellm/compression/compress.py"
        patch = (
            "@@ -270,3 +270,7 @@ def test_compress_payload():\n"
            "     payload = build()\n"
            "+    a = cast(str, payload['a'])\n"
            "+    b = cast(str, payload['b'])\n"
            "+    c = cast(str, payload['c'])\n"
            "     assert a and b and c\n"
        )
        files = [{"filename": test_path, "status": "modified", "patch": patch}]
        head_text = "\n" * 270 + (
            "    payload = build()\n"
            "    a = cast(str, payload['a'])\n"
            "    b = cast(str, payload['b'])\n"
            "    c = cast(str, payload['c'])\n"
            "    assert a and b and c\n"
        )
        rules_corpus = (
            "litellm/scripts/check_type_discipline.py\n"
            "LIT006: Avoid bare typing.cast() calls. Suppress with `# cast-ok: <reason>` when justified.\n"
        )
        lint_deltas = {
            test_path: {
                "path": test_path,
                "counts": {"LIT006": {"base": 0, "head": 3, "delta": 3}},
                "increased": {"LIT006": {"base": 0, "head": 3, "delta": 3}},
            }
        }
        gate_56004 = (
            "github actions awaiting maintainer approval (workflow runs action_required)",
            "cursor[bot] has not reviewed this pr",
            "greptile-apps[bot] has not reviewed this pr",
            "veria-ai[bot] has not reviewed this pr",
        )
        finding_text = (
            "New tests add three bare cast(str, ...) calls which raise LIT006 from 0 to 3; "
            "use narrow assertions or add `# cast-ok: <reason>` on each call."
        )

        # Case 1: quoted rule text includes "Suppress with `# cast-ok: <reason>`"
        # Case 2: paraphrased rule text is not a verbatim substring of rules_corpus
        for rule_quote, delta_evidence in (
            (
                "litellm/scripts/check_type_discipline.py:42 LIT006: Avoid bare typing.cast(). Suppress with `# cast-ok: <reason>`",
                "LIT006 base 0 -> head 3",
            ),
            (
                "Bare cast() calls violate the repository type-discipline rule unless justified.",
                {"counts": {"LIT006": {"base": 0, "head": 3, "delta": 3}}},
            ),
        ):
            with self.subTest(rule_quote=rule_quote[:30]):
                ctx = self._ctx(56004, files)
                ctx.raw_file_cache[(test_path, "head")] = (head_text, None)
                ctx.rules_corpus = rules_corpus
                ctx.lint_deltas = dict(lint_deltas)
                with mock.patch.object(review_agent, "assess_gate", return_value=_gate(gate_56004)):
                    out = json.loads(tool_submit_verdict(ctx, {
                        "verdict": VERDICT_NEEDS_WORK,
                        "findings": [{
                            "severity": "bug",
                            "kind": "defect",
                            "path": test_path,
                            "line": 272,
                            "text": finding_text,
                            "evidence": {
                                "quote": "a = cast(str, payload['a'])",
                                "rule": rule_quote,
                                "lint_delta": delta_evidence,
                            },
                        }],
                    }))
                self.assertFalse(out.get("resubmit_required", False))
                self.assertEqual(out["verdict"], VERDICT_NEEDS_WORK)
                self.assertEqual(out["dropped"], [])
                self.assertEqual(len(ctx.verdict_findings), 1)
                self.assertTrue(ctx.verdict_posted)
                body = render_verdict_reply(ctx.verdict_reply)
                expected_link = pr_diff_link(REPO, 56004, test_path, 272)
                self.assertIn(expected_link, body)
                self.assertIn("cast(str", body)
                self.assertNotIn("looks good", body.lower())
                self.assertNotIn("everything looks good", body.lower())
                self.assertNotIn("didn't spot any code issues", body.lower())
                self.assertFalse(mentions_review_limits(body))
                ok, reason = reply_matches_verdict(body, ctx.verdict_reply)
                self.assertTrue(ok, reason)

    def test_40655_md_house_rule_stays_needs_work_and_blocks_approval_continuation(self) -> None:
        """PR #40655: needs-work with a real code defect must stay needs-work and block approval continuation while .md nits are dropped."""
        code_path = "litellm/router_strategy/complexity_router/router.py"
        code_patch = (
            "@@ -456,3 +456,5 @@ def route_request(key):\n"
            " existing = key\n"
            "+if not key:\n"
            "+    return True\n"
        )
        md_path = "litellm/router_strategy/complexity_router/README.md"
        md_patch = (
            "@@ -1,2 +1,4 @@ ## Notes\n"
            " existing line\n"
            "+added contributor note\n"
        )
        files = [
            {"filename": code_path, "status": "modified", "patch": code_patch},
            {"filename": md_path, "status": "modified", "patch": md_patch},
        ]
        ctx = self._ctx(40655, files)
        ctx.post_to_discord = True
        ctx.model_read_paths.add(code_path)
        ctx.called_tools.add("find_callers")
        posted_msgs: list[str] = []

        def fake_post(_cid, _tok, payload, **_kw):
            posted_msgs.append(payload["content"])
            return {"id": f"msg-{len(posted_msgs)}", "channel_id": _cid}

        with (
            mock.patch.object(review_agent, "assess_gate", return_value=_gate()),
            mock.patch.object(review_agent, "post_message", side_effect=fake_post),
        ):
            out = json.loads(tool_submit_verdict(ctx, {
                "verdict": VERDICT_NEEDS_WORK,
                "summary": "The code change looks correct.",
                "findings": [
                    {
                        "severity": "bug",
                        "kind": "defect",
                        "path": code_path,
                        "line": 457,
                        "text": "Returning True when key is empty bypasses validation; reject empty keys instead.",
                    },
                    {
                        "severity": "suggestion",
                        "kind": "defect",
                        "path": md_path,
                        "line": 2,
                        "text": "Contributor PRs shouldn't add or change .md files; please revert the edits to README.md before merging.",
                    },
                ],
            }))
            # A later model continuation trying to post or overwrite with approval wording is refused.
            cont_post = json.loads(execute_tool(ctx, "post_message", {"content": "The code change looks correct."}))
            cont_edit = json.loads(execute_tool(ctx, "update_message", {
                "message_id": "msg-1",
                "content": "Thank you for the PR! Everything looks good on my end.",
            }))

        self.assertEqual(out["verdict"], VERDICT_NEEDS_WORK)
        self.assertFalse(out["ready"])
        self.assertIn("error", cont_post)
        self.assertIn("error", cont_edit)
        self.assertEqual(len(posted_msgs), 1)
        body = posted_msgs[0]
        self.assertIn(pr_diff_link(REPO, 40655, code_path, 457), body)
        self.assertNotIn("README.md", body)
        for forbidden in ("looks good", "everything looks good", "didn't spot any code issues", "no code issues", "code change looks correct"):
            self.assertNotIn(forbidden, body.lower())

        # Compose self-check must also reject rewrites that say "The code change looks correct" or "didn't spot any code issues".
        plan = ReviewPlan(intent="review", pr_numbers=(40655,), specific_asks=(), should_act=True, reason="t",
                          model_id="t", source="t", raw_text="review 40655", user_id="")
        outcome = PRReviewOutcome(
            number=40655,
            status="reviewed",
            verdict=VERDICT_NEEDS_WORK,
            ready=False,
            bullets=tuple(out["reasons"]),
            findings=list(ctx.verdict_findings),
            reply=ctx.verdict_reply,
        )
        for bad_rewrite in (
            "Thank you for the PR! The code change looks correct, just fix route_request.",
            "Thank you for the PR! I didn't spot any code issues in what I read.",
            "Thank you for the PR! Everything looks good on my end.",
        ):
            with mock.patch.dict(os.environ, NO_KEYS):
                composed = compose_consolidated_review(
                    SimpleNamespace(),
                    plan,
                    [outcome],
                    complete_fn=lambda *_a, _r=bad_rewrite, **_k: _r,
                )
            self.assertFalse(composed.self_check_passed, bad_rewrite)
            self.assertIn(pr_diff_link(REPO, 40655, code_path, 457), composed.text)
            self.assertNotIn("looks good", composed.text.lower())
            self.assertNotIn("didn't spot any code issues", composed.text.lower())
            self.assertNotIn("code change looks correct", composed.text.lower())

    def test_40655_deterministic_md_other_bullet_ignores_approval_praise(self) -> None:
        """Even when .md is caught deterministically with approval praise in summary, reply stays needs-work."""
        reply = {
            "verdict": VERDICT_NEEDS_WORK,
            "findings": [],
            "other_bullets": [
                "litellm/router_strategy/complexity_router/README.md: no .md files in PRs. Remove this markdown file from the PR."
            ],
            "praise": "The code change looks good.",
        }
        body = render_verdict_reply(reply)
        self.assertIn("README.md", body)
        self.assertNotIn("looks good", body.lower())
        self.assertNotIn("didn't spot any code issues", body.lower())
        ok, why = reply_matches_verdict(body, reply)
        self.assertTrue(ok, why)
        # Self-check rejects a rewrite that drops README.md from other_bullets.
        ok_dropped, _ = reply_matches_verdict("Thank you for the PR! Please update this PR before merging.", reply)
        self.assertFalse(ok_dropped)


class EmptyReviewPreventionAndPerPRBudgetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.store = Store(os.path.join(self.tmp.name, "t.db"))
        self.config = _config(os.path.join(self.tmp.name, "t.db"))

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def _ctx(self, number: int = 55901, *, post_to_discord: bool = True) -> ReviewContext:
        ctx = ReviewContext(
            config=self.config,
            store=self.store,
            number=number,
            thread_id="900",
            post_to_discord=post_to_discord,
        )
        ctx.snapshot = _snapshot(number)
        ctx.files = [{"filename": "litellm/proxy/config_loader.py", "patch": ENV_PATCH}]
        return ctx

    def test_zero_finding_needs_work_with_red_ci_is_pushed_back_and_never_posted_as_ci_only(self) -> None:
        ctx = self._ctx(55901, post_to_discord=True)
        red_ci_gate = _gate([
            "ci failing: Spend logs guard, OSV Scan, smoke",
            "waiting on bot reviews",
        ])
        with (
            mock.patch.object(review_agent, "assess_gate", return_value=red_ci_gate),
            mock.patch.object(review_agent, "post_message", side_effect=AssertionError("must never post CI-only reply")) as post,
        ):
            first = json.loads(tool_submit_verdict(ctx, {"verdict": VERDICT_NEEDS_WORK, "findings": []}))
            self.assertTrue(first["resubmit_required"])
            self.assertIn("CI/bot gate status is secondary", first["note"])
            self.assertFalse(ctx.verdict_posted)
            post.assert_not_called()

            # Second attempt still has zero findings: must NOT post a gate-only reply, mark incomplete instead.
            second = json.loads(tool_submit_verdict(ctx, {"verdict": VERDICT_NEEDS_WORK, "findings": []}))
            self.assertTrue(second["review_incomplete"])
            self.assertFalse(second["ready"])
            self.assertEqual(second["posted_message_ids"], [])
            self.assertFalse(ctx.verdict_posted)
            self.assertTrue(ctx.verdict_incomplete)
            self.assertTrue(ctx.verdict_reply["review_incomplete"])
            post.assert_not_called()

    def test_zero_finding_needs_work_recovers_from_noted_findings_on_resubmit(self) -> None:
        ctx = self._ctx(55902, post_to_discord=True)
        ctx.noted_findings = [{
            "path": "litellm/proxy/config_loader.py",
            "line": 21,
            "severity": "bug",
            "kind": "defect",
            "text": "Reading LITELLM_EXTRA_A unconditionally overrides existing config keys; drop this env lookup.",
            "suggestion": "Remove the LITELLM_EXTRA_A env lookup.",
        }]
        posted: list[str] = []
        red_ci_gate = _gate(["ci failing: smoke"])
        with (
            mock.patch.object(review_agent, "assess_gate", return_value=red_ci_gate),
            mock.patch.object(
                review_agent,
                "post_message",
                side_effect=lambda _c, _t, payload, **_k: (posted.append(payload["content"]) or {"id": "msg-1"}),
            ),
        ):
            first = json.loads(tool_submit_verdict(ctx, {"verdict": VERDICT_NEEDS_WORK, "findings": []}))
        self.assertEqual(first["verdict"], VERDICT_NEEDS_WORK)
        self.assertTrue(ctx.verdict_posted)
        self.assertEqual(len(ctx.verdict_findings), 1)
        self.assertEqual(len(posted), 1)
        self.assertIn("LITELLM_EXTRA_A", posted[0])

    def test_incomplete_empty_review_is_not_marked_done_in_store(self) -> None:
        incomplete_result = review_agent.AgentResult(
            text="CI is failing on smoke.",
            verdict=VERDICT_NEEDS_WORK,
            verdict_posted=False,
            ready=False,
            findings=[],
            bullets=["ci failing: smoke"],
            reply={
                "verdict": VERDICT_NEEDS_WORK,
                "findings": [],
                "gate_reasons": ["ci failing: smoke"],
                "review_incomplete": True,
            },
            exhausted="incomplete",
        )
        with (
            mock.patch.dict(os.environ, NO_KEYS),
            mock.patch.object(review_job, "run_review_session", return_value=incomplete_result),
            mock.patch.object(review_job, "start_public_thread", return_value={"id": "900"}),
            mock.patch.object(review_job, "fetch_recent_messages", return_value=[]),
        ):
            out = review_job.perform_review(
                self.config,
                self.store,
                55903,
                channel_id="321",
                message_id="654",
                source="new",
            )
        self.assertEqual(out["status"], "incomplete")
        row = self.store.review_thread(REPO, 55903)
        self.assertTrue(row is None or not row.get("last_reviewed_at"))

    def test_compose_self_check_retries_once_and_accepts_fixed_rewrite(self) -> None:
        link = pr_diff_link(REPO, 50839, "litellm/proxy/config_loader.py", 21)
        reply = {
            "verdict": VERDICT_NEEDS_WORK,
            "findings": [{
                "path": "litellm/proxy/config_loader.py",
                "line": 21,
                "text": "Drops existing config key when LITELLM_EXTRA_A is unset.",
                "link": link,
            }],
        }
        outcome = PRReviewOutcome(
            number=50839,
            status="reviewed",
            verdict=VERDICT_NEEDS_WORK,
            ready=False,
            bullets=("config_loader.py:21",),
            findings=list(reply["findings"]),
            reply=reply,
        )
        plan = ReviewPlan(
            intent="review",
            pr_numbers=(50839,),
            specific_asks=(),
            should_act=True,
            reason="t",
            model_id="t",
            source="t",
            raw_text="review 50839",
            user_id="",
        )
        calls: list[list[dict]] = []

        def flaky_compose(_model, messages, **_kw):
            calls.append(list(messages))
            if len(calls) == 1:
                return "Thank you for the PR! Everything looks good on my end."
            return f"Thank you for the PR! A quick fix before a maintainer can take it:\n\n- {link} — Drops existing config key when LITELLM_EXTRA_A is unset."

        with mock.patch.dict(os.environ, NO_KEYS):
            composed = compose_consolidated_review(SimpleNamespace(), plan, [outcome], complete_fn=flaky_compose)
        self.assertEqual(len(calls), 2)
        self.assertTrue(composed.self_check_passed)
        self.assertTrue(composed.rewritten)
        self.assertIn(link, composed.text)

    def test_multi_pr_plan_sixth_pr_gets_own_full_budget_and_compact_plan_span(self) -> None:
        from contextlib import contextmanager
        from aria.pr_review import review_llm

        review_job.reset_plan_dedupe_for_tests()
        pr_numbers = (60001, 60002, 60003, 60004, 60005, 60006)
        per_pr_start_state: dict[int, tuple[float, float, bool, bool]] = {}
        root_attrs: dict[str, object] = {}

        class _RootSpan:
            active = True

            def set_attributes(self, attrs):
                root_attrs.update(attrs)

            def set_output(self, _o):
                pass

        @contextmanager
        def fake_agent_span(*_a, **_k):
            yield _RootSpan()

        def fake_perform(_cfg, _store, number, **_kw):
            tracker = review_llm.active_cost_tracker()
            assert tracker is not None
            per_pr_start_state[number] = (
                tracker.cost_usd,
                tracker.budget_usd,
                tracker.should_degrade(),
                tracker.is_over_budget(),
            )
            # Each PR spends $0.90 (5 PRs = $4.50, well above $1.00 per-PR cap).
            tracker.record_call("anthropic/claude-opus-5-5", input_tokens=5000, output_tokens=500, cost_usd=0.90)
            link = pr_diff_link(REPO, number, "litellm/router.py", 12)
            finding = {"path": "litellm/router.py", "line": 12, "text": f"Fix bug on #{number}.", "link": link}
            return {
                "status": "reviewed",
                "verdict": VERDICT_NEEDS_WORK,
                "verdict_posted": True,
                "ready": False,
                "bullets": [f"litellm/router.py:12: Fix bug on #{number}."],
                "findings": [finding],
                "reply": {"verdict": VERDICT_NEEDS_WORK, "findings": [finding]},
            }

        plan = ReviewPlan(
            intent="review",
            pr_numbers=pr_numbers,
            specific_asks=(),
            should_act=True,
            reason="multi",
            model_id="t",
            source="t",
            raw_text=" ".join(f"#{n}" for n in pr_numbers),
            user_id="",
        )
        with (
            mock.patch.dict(os.environ, NO_KEYS),
            mock.patch.object(review_job, "MAX_PRS_PER_PLAN", 6),
            mock.patch("aria.core.tracing.agent_span", fake_agent_span),
            mock.patch("aria.core.tracing.current_agent_name", return_value=None),
            mock.patch.object(review_job, "start_public_thread", return_value={"id": "1577065169773928458"}),
            mock.patch.object(review_job, "perform_review", side_effect=fake_perform),
            mock.patch.object(review_job, "post_message", side_effect=lambda ch, _t, p, **_k: {"id": "1577065402721374260", "channel_id": ch}),
        ):
            result = review_job.execute_review_plan(
                self.config,
                self.store,
                plan,
                channel_id="1391835163780186154",
                message_id="1577065169773928499",
            )

        self.assertEqual(result["status"], "posted")
        self.assertEqual(set(per_pr_start_state.keys()), set(pr_numbers))
        # Every PR — specifically the 6th PR after $4.50 spent on PRs 1..5 — starts at $0.00 with full $1.00 budget.
        for num in pr_numbers:
            cost_at_start, budget, degraded, over = per_pr_start_state[num]
            self.assertEqual(cost_at_start, 0.0, f"PR #{num} leaked prior cost")
            self.assertEqual(budget, 1.0, f"PR #{num} did not get $1.00 per-PR cap")
            self.assertFalse(degraded, f"PR #{num} degraded before starting")
            self.assertFalse(over, f"PR #{num} over budget before starting")

        # Plan root span tracks total cost for logging/tracing + compact finding summary, without large lists.
        self.assertAlmostEqual(float(root_attrs.get("review.cost_usd") or 0.0), 5.40, places=2)
        self.assertEqual(root_attrs.get("review.findings_count"), 6)
        self.assertIs(root_attrs.get("review.code_findings"), True)
        self.assertNotIn("review.findings", root_attrs)
        self.assertNotIn("review.bullets", root_attrs)


if __name__ == "__main__":
    unittest.main()
