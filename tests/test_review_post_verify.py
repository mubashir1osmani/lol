"""Posting a consolidated review must be verified by a real Discord message id.

Regression for #51974 (2026-11-30): the Lens child spans showed
``posted_message_ids=[]`` and nothing proved where the reply went. Aria must only
say "Posted" when Discord returned a message id, fall back to the channel where the
ask was made if the thread post fails, and never mark a review done otherwise.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from dataclasses import replace
from unittest import mock

from aria.core.config import Config
from aria.core.store import Store
from aria.pr_review import review_job
from aria.pr_review.review_planner import ReviewPlan
from aria.pr_review.reviews import VERDICT_NEEDS_WORK

CHANNEL = "1391835163780186154"
ASK_MSG = "1577065169773928458"
THREAD = "1577065169773928458"
REPO = "BerriAI/litellm"


def _config(db_path: str, **overrides) -> Config:
    base = Config(
        discord_token="tok",
        contributions_channel_id="111111111111111111",
        announcements_channel_id="222222222222222222",
        github_repository=REPO,
        pr_review_enabled=True,
        review_channel_ids=(CHANNEL,),
        review_classify=False,
        review_model="anthropic/claude-opus-5-5",
        review_cooldown_seconds=600,
        review_daily_run_budget=0,
        review_max_steps=4,
        review_timeout_seconds=30,
        review_usage_cap=0,
        discord_guild_id="123456789012345678",
        discord_application_id="999999999999999999",
        roles_db_path=db_path,
    )
    return replace(base, **overrides)


def _fake_perform(_cfg, _store, number, **_kw):
    return {
        "status": "reviewed",
        "pr_number": int(number),
        "verdict": VERDICT_NEEDS_WORK,
        "verdict_posted": True,
        "ready": False,
        "bullets": ["fix the thing"],
        "findings": [],
        "head_sha": "a" * 40,
        "pr_title": "a pr",
    }


class ReviewPostVerificationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp.name, "t.db")
        self.store = Store(self.db_path)
        self.config = _config(self.db_path)
        review_job.reset_plan_dedupe_for_tests()

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def _plan(self) -> ReviewPlan:
        return ReviewPlan(
            pr_numbers=(51974,),
            intent="review",
            specific_asks=(),
            should_act=True,
            reason="test",
            model_id="test",
            source="test",
            raw_text="review 51974",
            user_id="222000000000000001",
        )

    def _run(self, post_side_effect, *, config=None):
        calls: list[str] = []

        def fake_post(channel_id, _token, payload, **_kw):
            calls.append(channel_id)
            return post_side_effect(channel_id, payload)

        with (
            mock.patch.object(review_job, "start_public_thread", return_value={"id": THREAD}),
            mock.patch.object(review_job, "perform_review", side_effect=_fake_perform),
            mock.patch.object(review_job, "post_message", side_effect=fake_post),
            mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "", "OPENAI_API_KEY": ""}),
            self.assertLogs(level="INFO") as logs,
        ):
            result = review_job.execute_review_plan(
                config or self.config,
                self.store,
                self._plan(),
                channel_id=CHANNEL,
                message_id=ASK_MSG,
                compose_complete_fn=lambda _model, _messages, **_kw: (
                    "<@222000000000000001>\n\n**#51974** - needs work\n- fix the thing"
                ),
            )
        return result, calls, "\n".join(logs.output)

    def test_success_returns_real_message_ids_and_logs_them(self) -> None:
        result, calls, logs = self._run(lambda ch, _p: {"id": "1577065402721374260", "channel_id": ch})
        self.assertEqual(result["status"], "posted")
        self.assertEqual(result["posted_message_ids"], ["1577065402721374260"])
        self.assertEqual(calls, [THREAD])
        self.assertIn("Posted consolidated review for #51974 in thread", logs)
        self.assertIn("1577065402721374260", logs)
        self.assertTrue((self.store.review_thread(REPO, 51974) or {}).get("last_reviewed_at"))

    def test_thread_post_failure_falls_back_to_ask_channel(self) -> None:
        def side(ch, _p):
            if ch == THREAD:
                raise RuntimeError("Discord HTTP 404: Unknown Channel")
            return {"id": "1577065402721374261", "channel_id": ch}

        result, calls, logs = self._run(side)
        self.assertEqual(calls, [THREAD, CHANNEL])
        self.assertEqual(result["status"], "posted")
        self.assertEqual(result["thread_id"], CHANNEL)
        self.assertEqual(result["posted_message_ids"], ["1577065402721374261"])
        self.assertIn("ERROR", logs)
        self.assertIn("falling back to channel", logs)
        self.assertIn("fallback channel", logs)

    def test_no_message_id_never_logs_posted_and_does_not_mark_done(self) -> None:
        result, calls, logs = self._run(lambda _ch, _p: None)
        self.assertEqual(calls, [THREAD, CHANNEL])
        self.assertEqual(result["status"], "post_failed")
        self.assertEqual(result["posted_message_ids"], [])
        self.assertNotIn("Posted consolidated review", logs)
        self.assertIn("was NOT posted", logs)
        req = self.store.get_review_request(REPO, 51974, ASK_MSG)
        self.assertNotEqual((req or {}).get("status"), "done")
        rec = self.store.review_thread(REPO, 51974) or {}
        self.assertFalse(rec.get("last_reviewed_at"))
        # The message isn't treated as handled, so a re-delivery can retry it.
        self.assertTrue(review_job._claim_plan_post_key(self.store, CHANNEL, ASK_MSG))

    def test_both_thread_and_fallback_raise_reports_failure(self) -> None:
        def side(_ch, _p):
            raise RuntimeError("Discord HTTP 403: Missing Permissions")

        result, _calls, logs = self._run(side)
        self.assertEqual(result["status"], "post_failed")
        self.assertIn("Missing Permissions", result["error"])
        self.assertNotIn("Posted consolidated review", logs)

    def test_dry_run_never_claims_it_posted(self) -> None:
        cfg = replace(self.config, review_dry_run=True)
        result, calls, logs = self._run(lambda ch, _p: {"id": "1", "channel_id": ch}, config=cfg)
        self.assertEqual(calls, [])
        self.assertEqual(result["posted_message_ids"], [])
        self.assertNotIn("Posted consolidated review", logs)
        self.assertIn("Dry run: would post", logs)


if __name__ == "__main__":
    unittest.main()
