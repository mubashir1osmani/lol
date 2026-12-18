"""Offline unit and regression tests for the four Aria PR-review quality & reliability fixes
observed in Discord thread 1583420665153716315 (BerriAI/litellm draft PRs #59492-#59496):

1. Clean PR replies must not parrot the diff or emit bulleted walkthroughs ("Here's how it works:",
   "What I looked at:", etc.).
2. Inline live-proof / before-and-after / PR-description process nags must not leak into
   contributor replies (caught by prompt rules, status-commentary validator, and deterministic repair).
3. Clean zero-finding replies on draft PRs must not be bounced with "dropped draft status note",
   while keeping draft PRs gated from maintainer pings.
4. Thread rehydration and Discord reconciliation must never treat non-review bot messages
   ("which pr should i review?", cooldown/skip notices, maintainer-request acks, short acks)
   as completed reviews that put unreviewed PRs on cooldown.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta
from unittest import mock

from aria.core.config import Config
from aria.core.schedule import UTC, iso
from aria.core.store import Store
from aria.pr_review import citations, review_agent, review_job, review_planner, reviews
from aria.pr_review.pr_lookup import ambiguous_reply
from aria.pr_review.review_github import Snapshot

REPO = "BerriAI/litellm"
HEAD_SHA = "a" * 40
NO_KEYS = {"ANTHROPIC_API_KEY": "", "OPENAI_API_KEY": ""}


def _make_config(db_path: str, **overrides) -> Config:
    base = dict(
        discord_token="test-discord-token",
        contributions_channel_id="111111111111111111",
        announcements_channel_id="111111111111111111",
        discord_application_id="999999999999999999",
        github_repository=REPO,
        pr_review_enabled=True,
        review_channel_ids=("111111111111111111",),
        review_classify=True,
        review_dry_run=False,
        review_cooldown_seconds=600,
        review_maintainer_role_id="555555555555555555",
        roles_db_path=db_path,
    )
    base.update(overrides)
    return Config(**base)


def _draft_pr_snapshot(number: int = 59495, *, draft: bool = True) -> Snapshot:
    return Snapshot(
        number=number,
        title="feat(oci): generic chat transformation",
        body="Adds OCI generic chat parsing. Live before/after run against OCI Generative AI is still pending.",
        head_sha=HEAD_SHA,
        base_sha="b" * 40,
        draft=draft,
        merged=False,
        state="open",
        mergeable=True,
        mergeable_state="clean",
        author_login="oci-contributor",
        author_id=4242,
        author_association="CONTRIBUTOR",
        reviews=[{"user": {"login": bot}, "commit_id": HEAD_SHA, "state": "COMMENTED", "body": "ok"} for bot in reviews.DEFAULT_REVIEW_BOTS],
        comments=[],
        threads=[],
        check_runs=[{"name": "unit", "status": "completed", "conclusion": "success"}],
        combined_state="success",
        workflow_runs=[],
    )


def _sample_files() -> list[dict]:
    return [
        {
            "filename": "litellm/llms/oci/chat/generic.py",
            "status": "modified",
            "additions": 25,
            "deletions": 2,
            "patch": "@@ -1,3 +1,5 @@\n def parse(resp):\n+    if not resp:\n+        return {}\n     return resp\n",
        },
        {
            "filename": "tests/test_litellm/llms/oci/test_generic.py",
            "status": "modified",
            "additions": 15,
            "deletions": 0,
            "patch": "@@ -1,2 +1,5 @@\n def test_parse():\n+    assert parse(None) == {}\n     assert parse({'a': 1}) == {'a': 1}\n",
        },
    ]


def _make_review_ctx(config: Config, store: Store, snapshot: Snapshot) -> review_agent.ReviewContext:
    ctx = review_agent.ReviewContext(
        config=config,
        store=store,
        number=snapshot.number,
        thread_id="1583420665153716315",
        snapshot=snapshot,
        files=_sample_files(),
        post_to_discord=True,
    )
    ctx.read_diff_paths = {
        "litellm/llms/oci/chat/generic.py",
        "tests/test_litellm/llms/oci/test_generic.py",
    }
    ctx.tools_called = {"review_bundle", "pr_hunks"}
    return ctx


class CleanReplyNoDiffParrotingTests(unittest.TestCase):
    """Issue 1: Clean PR replies must be short/direct and never parrot the diff."""

    def test_prompts_ban_diff_walkthroughs_and_require_concise_clean_replies(self) -> None:
        for prompt in (review_agent.SYSTEM_PROMPT, review_planner._COMPOSE_SYSTEM_PROMPT):
            low = prompt.lower()
            self.assertIn("here's how it works:", low)
            self.assertIn("what i looked at:", low)
            self.assertIn("1 to 3" if prompt is review_agent.SYSTEM_PROMPT else "1-3", low)

    def test_rejects_heres_how_it_works_6_bullet_walkthrough_from_59495(self) -> None:
        parroted_59495 = (
            "Thanks for adding OCI generic chat support! Here's how it works:\n\n"
            "- Parses the OCI request payload in `litellm/llms/oci/chat/generic.py`\n"
            "- Maps `messages` to OCI generic chat format\n"
            "- Translates tool calls and tool results\n"
            "- Maps response choices back to `ModelResponse`\n"
            "- Handles streaming chunks cleanly\n"
            "- Adds unit tests covering the happy path"
        )
        reply = {
            "repository": REPO,
            "number": 59495,
            "verdict": reviews.VERDICT_LOOKS_GOOD,
            "code_verdict": reviews.VERDICT_LOOKS_GOOD,
            "findings": [],
            "other_bullets": [],
            "gate_reasons": [],
            "status_notes": [],
        }

        ok_prose, prose_problem = reviews.check_contributor_prose_rules(parroted_59495)
        self.assertFalse(ok_prose)
        self.assertIn("walkthrough", prose_problem.lower())

        ok_reply, reply_problem = citations.reply_matches_verdict(parroted_59495, reply)
        self.assertFalse(ok_reply)
        self.assertIn("walkthrough", reply_problem.lower())

    def test_rejects_what_i_looked_at_and_unlabeled_bulleted_walkthrough_on_clean_pr(self) -> None:
        what_i_looked_at = (
            "Thanks for the OCI cleanup!\n\n"
            "What I looked at\n"
            "- Verified `generic.py` handles empty choices\n"
            "- Verified error mapping uses `OCIError`\n"
            "- Verified unit tests cover streaming"
        )
        unlabeled_bullets = (
            "Thanks for the OCI cleanup! The changes look good.\n\n"
            "- `litellm/llms/oci/chat/generic.py` normalizes empty responses to `{}`\n"
            "- `tests/test_litellm/llms/oci/test_generic.py` adds a unit test for `None`"
        )
        clean_reply = {
            "repository": REPO,
            "number": 59493,
            "verdict": reviews.VERDICT_LOOKS_GOOD,
            "code_verdict": reviews.VERDICT_LOOKS_GOOD,
            "findings": [],
            "other_bullets": [],
            "gate_reasons": [],
            "status_notes": [],
        }

        ok1, prob1 = citations.reply_matches_verdict(what_i_looked_at, clean_reply)
        self.assertFalse(ok1)
        self.assertIn("walkthrough", prob1.lower())

        ok2, prob2 = citations.reply_matches_verdict(unlabeled_bullets, clean_reply)
        self.assertFalse(ok2)
        self.assertIn("bulleted diff walkthrough", prob2.lower())

        # render_review's validator enforces the same rule.
        validated, draft_prob = reviews._validate_review_draft(
            unlabeled_bullets,
            is_non_approved=False,
            other_bullets=[],
            md_paths=[],
            merged=False,
            closed=False,
            is_draft_pr=False,
            has_status_notes=False,
        )
        self.assertIsNone(validated)
        self.assertIn("bulleted diff walkthrough", draft_prob.lower())

    def test_allows_short_clean_reply_and_optional_single_non_obvious_question(self) -> None:
        concise = (
            "Thanks for tightening up OCI generic chat parsing. "
            "The transformation and unit tests look clean; one quick question: "
            "does OCI ever return non-JSON `arguments` on failed parallel tool calls?"
        )
        reply = {
            "repository": REPO,
            "number": 59495,
            "verdict": reviews.VERDICT_LOOKS_GOOD,
            "code_verdict": reviews.VERDICT_LOOKS_GOOD,
            "findings": [],
            "other_bullets": [],
            "gate_reasons": [],
            "status_notes": [],
        }
        ok, problem = citations.reply_matches_verdict(concise, reply)
        self.assertTrue(ok, problem)

    def test_submit_verdict_bounces_clean_walkthrough_and_accepts_concise_rewrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir, mock.patch.dict(os.environ, NO_KEYS):
            config = _make_config(os.path.join(tmpdir, "review.db"))
            store = Store(config.roles_db_path)
            snapshot = _draft_pr_snapshot(59495, draft=False)
            ctx = _make_review_ctx(config, store, snapshot)

            walkthrough = (
                "Thanks for the OCI generic chat PR! Here's how it works:\n\n"
                "- Parses empty responses into `{}`\n"
                "- Adds unit test coverage in `test_generic.py`"
            )
            with mock.patch("aria.pr_review.review_agent.post_message", return_value={"id": "10"}) as post:
                first_raw = review_agent.tool_submit_verdict(
                    ctx,
                    {"verdict": reviews.VERDICT_LOOKS_GOOD, "findings": [], "reply_text": walkthrough},
                )
                first = json.loads(first_raw)
                self.assertTrue(first.get("resubmit_required"))
                self.assertIn("walkthrough", str(first.get("draft_problem") or "").lower())
                post.assert_not_called()

                concise = "Thanks for the OCI generic chat guard. The parsing fix and test look clean."
                second_raw = review_agent.tool_submit_verdict(
                    ctx,
                    {"verdict": reviews.VERDICT_LOOKS_GOOD, "findings": [], "reply_text": concise},
                )
                second = json.loads(second_raw)
                self.assertFalse(second.get("resubmit_required", False))
                self.assertTrue(ctx.verdict_posted)
                posted_text = post.call_args_list[0].args[2]["content"]
                self.assertEqual(posted_text, concise)
            store.close()


class LiveProofAndPrBodyProcessNagTests(unittest.TestCase):
    """Issue 2: Inline live-proof / before-and-after / PR-body nags must be blocked."""

    def test_standards_and_prompt_route_missing_live_proof_to_reviewer_notes_only(self) -> None:
        standards = reviews.load_review_standards()
        self.assertIn("reviewer_notes", standards)
        self.assertNotIn("report missing proof in the summary", standards.lower())
        self.assertIn("strictly in reviewer_notes", review_agent.SYSTEM_PROMPT.lower())
        self.assertIn("pr-body", review_planner._COMPOSE_SYSTEM_PROMPT.lower())

    def test_catches_exact_59495_live_proof_and_pr_body_nag_and_repairs_cleanly(self) -> None:
        reply_with_nag = (
            "Thanks for tightening up OCI generic chat parsing. The code and tests look clean. "
            "One request before this leaves draft: the description says the live before/after run "
            "against OCI Generative AI is still pending. Could you add that to the PR body?"
        )
        reply = {
            "repository": REPO,
            "number": 59495,
            "verdict": reviews.VERDICT_LOOKS_GOOD,
            "code_verdict": reviews.VERDICT_LOOKS_GOOD,
            "findings": [],
            "other_bullets": [],
            "gate_reasons": ["still a draft"],
            "status_notes": ["still a draft"],
            "reply_text": reply_with_nag,
        }

        flagged, reason = reviews.mentions_non_code_status_commentary(reply_with_nag, reply=reply)
        self.assertTrue(flagged)
        self.assertIn("PR-body/live-proof/draft", reason)

        ok, problem = citations.reply_matches_verdict(reply_with_nag, reply)
        self.assertFalse(ok)
        self.assertIn("PR-body/live-proof/draft", problem)

        # Deterministic repair strips only the offending process-nag sentences and preserves the review.
        rendered = citations.render_verdict_reply(reply)
        self.assertIn("OCI generic chat parsing", rendered)
        self.assertNotIn("leaves draft", rendered.lower())
        self.assertNotIn("before/after", rendered.lower())
        self.assertNotIn("pr body", rendered.lower())

    def test_catches_pr_description_and_live_run_variants(self) -> None:
        variants = (
            "Thanks for the PR! Please update the PR body with a live-call test once ready.",
            "Thanks for the PR! Could you paste before/after output into the PR description?",
            "Thanks for the PR! Before taking this out of draft, please run a live test against OCI.",
            "Thanks for the PR! The PR description doesn't include live-call proof yet.",
            "Thanks for the PR! Before marking ready, could you share a before/after curl output?",
        )
        for sample in variants:
            with self.subTest(sample=sample):
                flagged, reason = reviews.mentions_non_code_status_commentary(sample)
                self.assertTrue(flagged, f"Expected process nag to be caught: {sample!r}")
                self.assertIn("PR-body/live-proof/draft", reason)

    def test_non_code_gate_status_filter_drops_live_proof_notes_from_status_clause(self) -> None:
        notes = [
            "missing live-call proof in PR body",
            "PR description missing live-call proof",
        ]
        self.assertEqual(reviews._format_status_notes_clause(notes), "")

    def test_submit_verdict_bounces_inline_live_proof_nag_and_accepts_clean_rewrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir, mock.patch.dict(os.environ, NO_KEYS):
            config = _make_config(os.path.join(tmpdir, "live_proof.db"))
            store = Store(config.roles_db_path)
            snapshot = _draft_pr_snapshot(59495, draft=True)
            ctx = _make_review_ctx(config, store, snapshot)

            nag_reply = (
                "Thanks for the OCI generic chat PR. The code looks clean. "
                "One request before this leaves draft: the description says the live before/after run "
                "against OCI Generative AI is still pending. Could you add that to the PR body?"
            )
            with mock.patch("aria.pr_review.review_agent.post_message", return_value={"id": "12"}) as post:
                first_raw = review_agent.tool_submit_verdict(
                    ctx,
                    {
                        "verdict": reviews.VERDICT_LOOKS_GOOD,
                        "findings": [],
                        "reply_text": nag_reply,
                        "reviewer_notes": ["missing live-call proof in PR body"],
                    },
                )
                first = json.loads(first_raw)
                self.assertTrue(first.get("resubmit_required"))
                self.assertIn("PR-body/live-proof/draft", str(first.get("draft_problem") or ""))
                post.assert_not_called()

                clean_rewrite = "Thanks for tightening up OCI generic chat parsing. The code and unit tests look clean."
                second_raw = review_agent.tool_submit_verdict(
                    ctx,
                    {
                        "verdict": reviews.VERDICT_LOOKS_GOOD,
                        "findings": [],
                        "reply_text": clean_rewrite,
                        "reviewer_notes": ["missing live-call proof in PR body"],
                    },
                )
                second = json.loads(second_raw)
                self.assertFalse(second.get("resubmit_required", False))
                self.assertTrue(ctx.verdict_posted)
                posted_text = post.call_args_list[0].args[2]["content"]
                self.assertEqual(posted_text, clean_rewrite)
            store.close()


class DraftStatusNotForcedOnCleanRepliesTests(unittest.TestCase):
    """Issue 3: Clean zero-finding replies on draft PRs must not be forced to mention 'draft'."""

    def test_clean_zero_finding_reply_without_draft_mention_passes_validation(self) -> None:
        clean_text = "Thanks for refactoring the OCI generic chat helper. The code and tests look clean."
        reply = {
            "repository": REPO,
            "number": 59493,
            "verdict": reviews.VERDICT_LOOKS_GOOD,
            "code_verdict": reviews.VERDICT_LOOKS_GOOD,
            "findings": [],
            "other_bullets": [],
            "gate_reasons": ["still a draft"],
            "status_notes": ["still a draft"],
            "reply_text": clean_text,
        }

        ok, problem = citations.reply_matches_verdict(clean_text, reply)
        self.assertTrue(ok, problem)

        rendered = citations.render_verdict_reply(reply)
        self.assertEqual(rendered, clean_text)
        self.assertNotIn("draft", rendered.lower())

        validated, v_problem = reviews._validate_review_draft(
            clean_text,
            is_non_approved=False,
            other_bullets=[],
            md_paths=[],
            merged=False,
            closed=False,
            is_draft_pr=True,
            has_status_notes=True,
        )
        self.assertEqual(validated, clean_text, v_problem)

    def test_submit_verdict_accepts_clean_draft_pr_reply_without_bounce_and_never_pings_maintainer(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir, mock.patch.dict(os.environ, NO_KEYS):
            config = _make_config(os.path.join(tmpdir, "draft.db"))
            store = Store(config.roles_db_path)
            snapshot = _draft_pr_snapshot(59493, draft=True)
            ctx = _make_review_ctx(config, store, snapshot)

            clean_reply = "Thanks for cleaning up the OCI generic chat response parser. The implementation and test look solid."
            with mock.patch("aria.pr_review.review_agent.post_message", return_value={"id": "11"}) as post:
                raw = review_agent.tool_submit_verdict(
                    ctx,
                    {
                        "verdict": reviews.VERDICT_LOOKS_GOOD,
                        "findings": [],
                        "reply_text": clean_reply,
                        "reviewer_notes": ["missing live-call proof in PR body"],
                    },
                )
                result = json.loads(raw)
                self.assertFalse(result.get("resubmit_required", False))
                self.assertFalse(result.get("ready"))
                self.assertTrue(ctx.verdict_posted)
                self.assertFalse(ctx.verdict_ready)
                self.assertEqual(ctx.reply_draft_resubmits, 0)
                posted_texts = [call.args[2]["content"] for call in post.call_args_list]
                self.assertEqual(posted_texts[0], clean_reply)
                # Draft PRs must never ping the maintainer role.
                self.assertTrue(
                    all(call.kwargs.get("mention_roles") in (None, []) for call in post.call_args_list)
                )
                self.assertNotIn("<@&555555555555555555>", "\n".join(posted_texts))
            store.close()

    def test_compose_facts_omit_draft_status_notes_while_preserving_waiting_on_gate(self) -> None:
        outcome = review_planner.PRReviewOutcome(
            number=59493,
            status="reviewed",
            verdict=reviews.VERDICT_LOOKS_GOOD,
            ready=False,
            title="feat(oci): generic chat",
            reply={
                "verdict": reviews.VERDICT_LOOKS_GOOD,
                "code_verdict": reviews.VERDICT_LOOKS_GOOD,
                "findings": [],
                "status_notes": ["still a draft"],
                "gate_reasons": ["still a draft"],
            },
        )
        facts = review_planner._compose_review_facts(outcome)
        self.assertEqual(facts["status_notes"], [])
        self.assertTrue(facts["waiting_on_gate"])

    def test_compose_consolidated_review_accepts_clean_draft_pr_without_draft_mention(self) -> None:
        clean_text = "Thanks for refactoring the OCI generic chat helper. The code and unit tests look clean."
        outcome = review_planner.PRReviewOutcome(
            number=59493,
            status="reviewed",
            verdict=reviews.VERDICT_LOOKS_GOOD,
            ready=False,
            title="feat(oci): generic chat helper",
            reply={
                "repository": REPO,
                "number": 59493,
                "verdict": reviews.VERDICT_LOOKS_GOOD,
                "code_verdict": reviews.VERDICT_LOOKS_GOOD,
                "findings": [],
                "other_bullets": [],
                "status_notes": ["still a draft"],
                "gate_reasons": ["still a draft"],
            },
        )
        plan = review_planner.ReviewPlan(
            intent="review",
            pr_numbers=(59493,),
            specific_asks=(),
            should_act=True,
            reason="explicit",
            model_id="mock",
            source="test",
            raw_text="please review #59493",
        )
        with mock.patch.dict(os.environ, NO_KEYS):
            composed = review_planner.compose_consolidated_review(
                _make_config(":memory:"),
                plan,
                [outcome],
                complete_fn=lambda *_a, **_k: clean_text,
            )
        self.assertTrue(composed.self_check_passed)
        self.assertTrue(composed.rewritten)
        self.assertEqual(composed.text, clean_text)
        self.assertNotIn("draft", composed.text.lower())


class ThreadRehydrationNonReviewMessagesTests(unittest.TestCase):
    """Issue 4: Non-review bot messages must never trigger thread rehydration cooldowns."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.config = _make_config(os.path.join(self.tmp.name, "rehydrate.db"))
        self.store = Store(self.config.roles_db_path)

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def test_disambiguation_prompt_is_excluded_from_bot_reviews_and_never_sets_cooldown(self) -> None:
        now = datetime(2026, 12, 18, 11, 12, 14, tzinfo=UTC)
        prompt_time = now - timedelta(seconds=14)
        thread_id = "1583420665153716315"
        parent_id = "111111111111111111"
        pr_nums = [59492, 59493, 59494, 59495, 59496]

        starter_msg = {
            "id": thread_id,
            "channel_id": parent_id,
            "author": {"id": "777", "bot": False},
            "content": " ".join(f"https://github.com/{REPO}/pull/{n}" for n in pr_nums),
            "timestamp": iso(now - timedelta(minutes=2)),
        }
        bot_disambiguation_msg = {
            "id": "1583420665153716999",
            "channel_id": thread_id,
            "author": {"id": self.config.discord_application_id, "bot": True},
            "content": ambiguous_reply(pr_nums),
            "timestamp": iso(prompt_time),
        }
        user_all_five_msg = {
            "id": "1583420665153717000",
            "channel_id": thread_id,
            "author": {"id": "777", "bot": False},
            "content": "All 5",
            "timestamp": iso(now),
        }
        thread_messages = [user_all_five_msg, bot_disambiguation_msg]

        self.assertEqual(review_job._bot_review_messages(thread_messages), [])
        for num in pr_nums:
            self.assertIsNone(
                review_job._match_bot_review_message(
                    thread_messages, num, multi_pr=True, expected_pr_count=len(pr_nums),
                )
            )

        with mock.patch("aria.pr_review.review_job.fetch_recent_messages", return_value=thread_messages), \
                mock.patch("aria.pr_review.review_job.fetch_message", return_value=starter_msg):
            records = review_job.rehydrate_review_thread(
                self.config, self.store, thread_id, parent_id=parent_id, now=now,
            )

        self.assertEqual(sorted(int(r["number"]) for r in records), pr_nums)
        for rec in records:
            self.assertFalse(rec.get("last_reviewed_at"))
            self.assertEqual(
                reviews.cooldown_remaining(rec, self.config.review_cooldown_seconds, now),
                0,
                f"PR #{rec['number']} was falsely put on cooldown after disambiguation prompt",
            )

    def test_reply_all_5_without_starter_urls_adopts_without_cooldown(self) -> None:
        now = datetime(2026, 12, 18, 11, 12, 14, tzinfo=UTC)
        prompt_time = now - timedelta(seconds=14)
        thread_id = "1583420665153716315"
        parent_id = "222222222222222222"  # non-review channel
        pr_nums = [59492, 59493, 59494, 59495, 59496]

        bot_disambiguation_msg = {
            "id": "1583420665153716999",
            "channel_id": thread_id,
            "author": {"id": self.config.discord_application_id, "bot": True},
            "content": ambiguous_reply(pr_nums),
            "timestamp": iso(prompt_time),
        }
        user_reply = {
            "id": "1583420665153717000",
            "channel_id": thread_id,
            "parent_id": parent_id,
            "author": {"id": "777", "bot": False},
            "content": "All 5",
            "message_reference": {"message_id": bot_disambiguation_msg["id"], "channel_id": thread_id},
            "referenced_message": bot_disambiguation_msg,
            "timestamp": iso(now),
        }

        with mock.patch("aria.pr_review.review_job.fetch_recent_messages", return_value=[user_reply, bot_disambiguation_msg]), \
                mock.patch("aria.pr_review.review_job.fetch_message", return_value=None), \
                mock.patch("aria.pr_review.review_job.fetch_channel", return_value={"id": thread_id, "parent_id": parent_id, "name": "OCI PRs"}), \
                mock.patch("aria.pr_review.pr_lookup.verify_pull_request", return_value=True):
            records = review_job.resolve_thread_review_records(self.config, self.store, user_reply)

        self.assertEqual(sorted(int(r["number"]) for r in records), pr_nums)
        for rec in records:
            self.assertFalse(rec.get("last_reviewed_at"))
            self.assertEqual(reviews.cooldown_remaining(rec, self.config.review_cooldown_seconds, now), 0)

    def test_other_non_review_bot_messages_and_mixed_consolidated_sections(self) -> None:
        non_review_samples = [
            ambiguous_reply([59492, 59493]),
            "<@777> " + ambiguous_reply([59492, 59493]),
            review_job._ASK_FOR_PR_LINK_TEXT,
            "Drop the BerriAI/litellm pull URL and I'll open a review thread.",
            "PR #59492: Checked recently; try again in 10m.\n\nPR #59493: Checked recently; try again in 10m.",
            "#59492 and #59493 were all checked recently — try again in 10m.",
            "i couldn't finish this review. try /recheck in a bit.",
            "Flagging a maintainer to approve the workflow runs on #59492.",
            "Got it.",
            "On it!",
            "<@777> <@&555555555555555555>",
        ]
        for idx, text in enumerate(non_review_samples):
            with self.subTest(sample=text):
                msg = {"id": str(1000 + idx), "author": {"id": "999", "bot": True}, "content": text}
                self.assertEqual(review_job._bot_review_messages([msg]), [])

        # Mixed consolidated message: #59492 was genuinely reviewed, #59493 was on cooldown, #59494 errored.
        mixed_msg = {
            "id": "2000",
            "author": {"id": "999", "bot": True},
            "content": (
                "**PR #59492**\n"
                "Thanks for the OCI provider fix. The changes and unit tests look clean.\n\n"
                "PR #59493: Checked recently; try again in 10m.\n\n"
                "PR #59494: Couldn't complete the review (timeout). Try `/recheck 59494` in a bit."
            ),
            "timestamp": iso(datetime(2026, 12, 18, 11, 0, 0, tzinfo=UTC)),
        }
        self.assertIsNotNone(
            review_job._match_bot_review_message([mixed_msg], 59492, multi_pr=True, expected_pr_count=3)
        )
        self.assertIsNone(
            review_job._match_bot_review_message([mixed_msg], 59493, multi_pr=True, expected_pr_count=3)
        )
        self.assertIsNone(
            review_job._match_bot_review_message([mixed_msg], 59494, multi_pr=True, expected_pr_count=3)
        )

    def test_reconcile_review_from_discord_ignores_disambiguation_prompt(self) -> None:
        now = datetime(2026, 12, 18, 11, 12, 14, tzinfo=UTC)
        prompt_msg = {
            "id": "1583420665153716999",
            "author": {"id": self.config.discord_application_id, "bot": True},
            "content": ambiguous_reply([59492, 59493, 59494, 59495, 59496]),
            "timestamp": iso(now - timedelta(seconds=14)),
        }
        with mock.patch("aria.pr_review.review_job.fetch_recent_messages", return_value=[prompt_msg]):
            healed = review_job.reconcile_review_from_discord(
                self.config,
                self.store,
                59492,
                channel_id="111111111111111111",
                message_id="1583420665153716315",
                thread_id="1583420665153716315",
                candidate_numbers=[59492, 59493, 59494, 59495, 59496],
                channel_messages=[prompt_msg],
                now=now,
            )
        self.assertIsNone(healed)
        self.assertIsNone(self.store.review_thread(REPO, 59492))


if __name__ == "__main__":
    unittest.main()
