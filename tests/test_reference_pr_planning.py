"""Offline unit tests for reference-PR separation, maintainer_request handling,
lifecycle gating & natural copy, boot recovery, and conversational evals.

Runs 100% offline with stdlib unittest and ANTHROPIC_API_KEY/OPENAI_API_KEY unset.
"""

from __future__ import annotations

from datetime import UTC, datetime
import json
import os
import tempfile
import unittest
from unittest import mock

from aria.core.config import Config, get_config
from aria.core.store import Store
from aria.pr_review import pr_review_agent, review_job
from aria.pr_review.review_github import Snapshot
from aria.pr_review.review_planner import (
    _PLAN_MAX_TOKENS,
    _PLAN_RETRY_MAX_TOKENS,
    plan_review_request,
)
from evals.convo_evals import (
    deterministic_naturalness_judge,
    load_convo_cases,
    run_convo_evals,
)


INCIDENT_MESSAGE_TEXT = (
    "We've had a provider PR open since 11 Nov: https://github.com/BerriAI/litellm/pull/51231 — "
    "CLA is signed, and it just needs a maintainer to approve the workflow runs and take a look. "
    "Could someone pick it up, the way #55796 did for Lyceum?"
)


def _config(db_path: str, **overrides) -> Config:
    base = dict(
        discord_token="test-discord-token",
        contributions_channel_id="111111111111111111",
        announcements_channel_id="111111111111111111",
        discord_application_id="999999999999999999",
        github_repository="BerriAI/litellm",
        pr_review_enabled=True,
        review_channel_ids=("111111111111111111",),
        review_classify=True,
        review_dry_run=False,
        review_cooldown_seconds=0,
        review_maintainer_role_id="555555555555555555",
        roles_db_path=db_path,
    )
    base.update(overrides)
    return Config(**base)


def _incident_message(msg_id: str = "1583132573263986688") -> dict:
    return {
        "id": msg_id,
        "channel_id": "111111111111111111",
        "author": {"id": "200000000000000001", "username": "provider_author", "bot": False},
        "content": INCIDENT_MESSAGE_TEXT,
    }


class ReferencePRPlanningTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp.name, "ref_plan.db")
        self.config = _config(self.db_path)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_incident_message_truncated_json_retries_logs_warning_and_falls_back_cleanly(self) -> None:
        seen_calls: list[dict] = []

        def fake_truncated(_cfg, _messages, **kwargs):
            seen_calls.append(dict(kwargs))
            meta_out = kwargs.get("meta_out")
            if isinstance(meta_out, dict):
                meta_out["finish_reason"] = "length"
            # Truncated JSON simulating max_tokens cutoff mid-object
            return '{"should_act": true, "intent": "maintainer_request", "pr_numbers": [51231'

        with self.assertLogs(level="WARNING") as captured_logs:
            plan = plan_review_request(self.config, _incident_message(), complete_fn=fake_truncated)

        # Raised max_tokens >= 1024 on first attempt, retried once with higher budget.
        self.assertEqual(len(seen_calls), 2)
        self.assertGreaterEqual(seen_calls[0]["max_tokens"], 1024)
        self.assertEqual(seen_calls[0]["max_tokens"], _PLAN_MAX_TOKENS)
        self.assertEqual(seen_calls[1]["max_tokens"], _PLAN_RETRY_MAX_TOKENS)
        self.assertGreater(seen_calls[1]["max_tokens"], seen_calls[0]["max_tokens"])

        # Logged a WARNING on heuristic fallback.
        self.assertTrue(
            any("source=heuristic" in line for line in captured_logs.output),
            f"Expected heuristic fallback warning, got: {captured_logs.output}",
        )

        # Heuristic still extracts exact targets, reference_prs, intent, and specific ask.
        self.assertEqual(plan.source, "heuristic")
        self.assertEqual(list(plan.pr_numbers), [51231])
        self.assertEqual(list(plan.reference_prs), [55796])
        self.assertEqual(plan.intent, "maintainer_request")
        self.assertTrue(plan.should_act)
        self.assertTrue(
            any("workflow" in ask.lower() for ask in plan.specific_asks),
            f"Expected workflow approval ask captured, got: {plan.specific_asks}",
        )
        self.assertTrue(
            any("maintainer" in ask.lower() or "look" in ask.lower() or "pick up" in ask.lower() for ask in plan.specific_asks),
            f"Expected maintainer review/pick-up ask captured, got: {plan.specific_asks}",
        )

    def test_incident_message_retry_succeeds_after_first_truncation(self) -> None:
        attempts = {"n": 0}

        def fake_retry_succeeds(_cfg, _messages, **kwargs):
            attempts["n"] += 1
            meta_out = kwargs.get("meta_out")
            if attempts["n"] == 1:
                if isinstance(meta_out, dict):
                    meta_out["finish_reason"] = "length"
                return '{"should_act": true, "intent": "maint'
            if isinstance(meta_out, dict):
                meta_out["finish_reason"] = "stop"
            return json.dumps({
                "should_act": True,
                "intent": "maintainer_request",
                "pr_numbers": [51231],
                "reference_prs": [55796],
                "specific_asks": ["approve workflow runs", "maintainer review / pick up PR"],
                "reason": "asks maintainer to approve workflows and pick up PR 51231",
            })

        plan = plan_review_request(self.config, _incident_message(), complete_fn=fake_retry_succeeds)
        self.assertEqual(attempts["n"], 2)
        self.assertEqual(plan.source, "fast_llm")
        self.assertEqual(list(plan.pr_numbers), [51231])
        self.assertEqual(list(plan.reference_prs), [55796])
        self.assertEqual(plan.intent, "maintainer_request")
        self.assertIn("approve workflow runs", plan.specific_asks)

    def test_incident_message_valid_llm_json(self) -> None:
        def fake_valid(_cfg, _messages, **_kwargs):
            return json.dumps({
                "should_act": True,
                "intent": "maintainer_request",
                "pr_numbers": [51231],
                "reference_prs": [55796],
                "specific_asks": ["approve workflow runs", "maintainer review"],
                "reason": "needs maintainer workflow approval and review on #51231; #55796 is precedent",
            })

        plan = plan_review_request(self.config, _incident_message(), complete_fn=fake_valid)
        self.assertEqual(plan.source, "fast_llm")
        self.assertEqual(list(plan.pr_numbers), [51231])
        self.assertEqual(list(plan.reference_prs), [55796])
        self.assertEqual(plan.intent, "maintainer_request")
        self.assertTrue(plan.specific_asks)

    def test_explicit_url_merge_moves_hash_only_mentions_to_reference_prs(self) -> None:
        # Even if an LLM erroneously returns #55796 in pr_numbers, explicit PR URLs win as targets.
        def fake_wrong_targets(_cfg, _messages, **_kwargs):
            return json.dumps({
                "should_act": True,
                "intent": "maintainer_request",
                "pr_numbers": [51231, 55796],
                "reference_prs": [],
                "specific_asks": ["approve workflow runs"],
                "reason": "mistakenly included hash mention",
            })

        plan = plan_review_request(self.config, _incident_message(), complete_fn=fake_wrong_targets)
        self.assertEqual(list(plan.pr_numbers), [51231])
        self.assertEqual(list(plan.reference_prs), [55796])
        self.assertEqual(plan.intent, "maintainer_request")

    def test_negative_control_direct_release_question_about_cited_pr(self) -> None:
        msg = {
            "id": "1583132573263986700",
            "channel_id": "111111111111111111",
            "author": {"id": "200000000000000001", "bot": False},
            "content": "Did #55796 ship in a LiteLLM release yet, or which version has it?",
        }
        plan = plan_review_request(
            _config(self.db_path, review_classify=False),
            msg,
            thread_history="User: waiting on Lyceum support from #55796",
        )
        self.assertEqual(list(plan.pr_numbers), [55796])
        self.assertEqual(list(plan.reference_prs), [])
        self.assertEqual(plan.intent, "question")


class MaintainerRequestAndThreadTrackingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp.name, "maint_req.db")
        self.store = Store(self.db_path)
        self.config = _config(self.db_path)
        review_job.reset_plan_dedupe_for_tests()

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def test_ensure_plan_thread_tracks_only_targets_and_uses_natural_thread_names(self) -> None:
        created_names: list[str] = []

        def fake_start(_ch, _msg, _tok, name):
            created_names.append(name)
            return {"id": f"90000000000000000{len(created_names)}"}

        with mock.patch.object(review_job, "start_public_thread", side_effect=fake_start):
            tid = review_job._ensure_plan_thread(
                self.config,
                self.store,
                [51231, 55796],
                "111111111111111111",
                "1583132573263986688",
                reference_prs=(55796,),
            )

        self.assertEqual(tid, "900000000000000001")
        self.assertEqual(created_names, ["PR #51231"])
        self.assertIsNotNone(self.store.review_thread("BerriAI/litellm", 51231))
        self.assertIsNone(self.store.review_thread("BerriAI/litellm", 55796))

    def test_maintainer_request_end_to_end_answers_ask_includes_status_flags_maintainer_and_skips_full_review(self) -> None:
        snap_51231 = Snapshot(
            number=51231,
            title="feat: add new provider",
            head_sha="a" * 40,
            draft=False,
            merged=False,
            state="open",
            mergeable=True,
            mergeable_state="clean",
            author_login="provider_author",
            author_id="1",
            author_association="FIRST_TIME_CONTRIBUTOR",
            updated_at="2026-11-11T15:00:00Z",
            workflow_runs=[
                {"name": "Unit Tests", "status": "action_required", "conclusion": "action_required"},
                {"name": "Lint", "status": "action_required", "conclusion": "action_required"},
            ],
            check_runs=[
                {"name": "CLAassistant", "status": "completed", "conclusion": "success"},
            ],
        )

        created_threads: list[str] = []
        posted_calls: list[tuple[str, str, str | None]] = []

        def fake_start(_ch, _msg, _tok, name):
            created_threads.append(name)
            return {"id": "900000000000000010"}

        def fake_post(ch, _tok, content, *, user_id=None, role_id=None):
            posted_calls.append((ch, content, role_id))
            return {"id": "910000000000000010"}

        with (
            mock.patch.object(review_job, "start_public_thread", side_effect=fake_start),
            mock.patch.object(review_job, "_post", side_effect=fake_post),
            mock.patch.object(review_job, "_ack"),
            mock.patch.object(review_job, "perform_review") as mock_perform_review,
        ):
            outcome = review_job.handle_review_channel_message(
                _config(self.db_path, review_classify=False),
                self.store,
                "111111111111111111",
                _incident_message(),
                snapshot_fetcher=lambda _repo, num: snap_51231 if num == 51231 else None,
            )

        mock_perform_review.assert_not_called()
        self.assertEqual(created_threads, ["PR #51231"])
        self.assertEqual(outcome["action"], "flag_maintainer")
        self.assertTrue(outcome["flagged_maintainer"])
        self.assertEqual(outcome["planned"], [51231])
        self.assertEqual(len(posted_calls), 1)
        ch, reply, role_id = posted_calls[0]
        self.assertEqual(ch, "900000000000000010")
        # Security invariant: NEVER ping the maintainer role without a verified looks-good review.
        self.assertIsNone(role_id)
        self.assertNotIn("<@&", reply)
        # Natural sentence case, answers actual ask first, includes real status.
        self.assertTrue(reply[0].isupper())
        self.assertIn("51231", reply)
        self.assertIn("workflow", reply.lower())
        self.assertIn("2 workflow runs awaiting maintainer approval", reply)
        self.assertIn("CLA", reply)
        self.assertIn("Nov 11", reply)
        # Never mentions reference PR #55796 / Lyceum / v1.114.0.
        self.assertNotIn("55796", reply)
        self.assertNotIn("Lyceum", reply)
        self.assertNotIn("v1.114.0", reply)
        # Reference PR is never tracked; target PR has no last_reviewed_at and request is marked done.
        self.assertIsNone(self.store.review_thread("BerriAI/litellm", 55796))
        target_row = self.store.review_thread("BerriAI/litellm", 51231)
        self.assertIsNotNone(target_row)
        self.assertIsNone(target_row["last_reviewed_at"])
        req_row = self.store.get_review_request("BerriAI/litellm", 51231, "1583132573263986688")
        self.assertIsNotNone(req_row)
        self.assertEqual(req_row["status"], "done")
        self.assertEqual(req_row["source"], "maintainer_request")


class LifecyclePollerNaturalCopyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp.name, "lifecycle.db")
        self.store = Store(self.db_path)
        self.config = _config(self.db_path)

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def test_no_post_for_unreviewed_or_pre_merged_reference_pr_55796(self) -> None:
        # Case A: #55796 was tracked without Aria ever reviewing it (last_reviewed_at IS NULL).
        self.store.save_review_thread(
            repository="BerriAI/litellm",
            number=55796,
            channel_id="111111111111111111",
            message_id="1583132573263986688",
            thread_id="900000000000000055",
            created_at="2026-12-01T10:00:00+00:00",
        )
        # Case B: #55797 was already merged BEFORE the thread was first tracked.
        self.store.save_review_thread(
            repository="BerriAI/litellm",
            number=55797,
            channel_id="111111111111111111",
            message_id="1583132573263986689",
            thread_id="900000000000000056",
            created_at="2026-12-01T10:00:00+00:00",
        )
        self.store.mark_review_done("BerriAI/litellm", 55797, "2026-12-01T10:01:00+00:00", "a" * 40)

        posted: list[tuple[str, str]] = []
        pr_state = {
            55796: {
                "number": 55796,
                "state": "closed",
                "merged": True,
                "merged_at": "2026-11-20T18:00:00+00:00",
                "merge_commit_sha": "c" * 40,
            },
            55797: {
                "number": 55797,
                "state": "closed",
                "merged": True,
                "merged_at": "2026-11-20T18:00:00+00:00",
                "merge_commit_sha": "d" * 40,
            },
        }
        gh_releases = [
            {
                "tag_name": "v1.114.0",
                "published_at": "2026-11-21T12:00:00+00:00",
                "html_url": "https://github.com/BerriAI/litellm/releases/tag/v1.114.0",
                "body": "Includes Lyceum (#55796) and (#55797)",
            }
        ]

        res = pr_review_agent.poll_review_thread_lifecycle(
            self.config,
            self.store,
            now=datetime(2026, 12, 2, 12, 0, tzinfo=UTC),
            pull_fetcher=lambda _repo, num: pr_state[num],
            github_releases_fetcher=lambda _repo: gh_releases,
            release_entries_fetcher=dict,
            message_poster=lambda tid, body: posted.append((tid, body)),
        )

        self.assertEqual(posted, [])
        self.assertEqual(res["merged_updates"], 0)
        self.assertEqual(res["release_updates"], 0)
        self.assertEqual(res["skipped_pre_merged"], 1)
        # Pre-merged row is now marked skipped so subsequent ticks won't check it again.
        self.assertEqual(self.store.active_lifecycle_review_threads("BerriAI/litellm"), [])

    def test_merged_and_released_collapse_into_one_natural_message(self) -> None:
        self.store.save_review_thread(
            repository="BerriAI/litellm",
            number=51231,
            channel_id="111111111111111111",
            message_id="1583132573263986688",
            thread_id="900000000000000099",
            created_at="2026-12-01T10:00:00+00:00",
        )
        self.store.mark_review_done("BerriAI/litellm", 51231, "2026-12-01T10:05:00+00:00", "a" * 40)

        posted: list[tuple[str, str]] = []
        pr_state = {
            51231: {
                "number": 51231,
                "state": "closed",
                "merged": True,
                "merged_at": "2026-12-02T09:00:00+00:00",
                "merge_commit_sha": "e" * 40,
            }
        }
        gh_releases = [
            {
                "tag_name": "v1.115.0",
                "published_at": "2026-12-02T11:00:00+00:00",
                "html_url": "https://github.com/BerriAI/litellm/releases/tag/v1.115.0",
                "body": "Provider support (#51231)",
            }
        ]

        res = pr_review_agent.poll_review_thread_lifecycle(
            self.config,
            self.store,
            now=datetime(2026, 12, 2, 12, 0, tzinfo=UTC),
            pull_fetcher=lambda _repo, num: pr_state[num],
            github_releases_fetcher=lambda _repo: gh_releases,
            release_entries_fetcher=dict,
            message_poster=lambda tid, body: posted.append((tid, body)),
        )

        # Collapsed into ONE natural message instead of separate merged + released spam.
        self.assertEqual(len(posted), 1)
        self.assertEqual(res["merged_updates"], 0)
        self.assertEqual(res["release_updates"], 1)
        self.assertEqual(res["combined_updates"], 1)
        tid, body = posted[0]
        self.assertEqual(tid, "900000000000000099")
        self.assertIn("#51231", body)
        self.assertIn("v1.115.0", body)
        self.assertIn("https://github.com/BerriAI/litellm/releases/tag/v1.115.0", body)
        self.assertNotIn("pr #51231 is merged", body.lower())
        self.assertNotIn("—", body)

    def test_standalone_merge_and_release_messages_use_natural_sentence_case(self) -> None:
        self.store.save_review_thread(
            repository="BerriAI/litellm",
            number=51231,
            channel_id="111111111111111111",
            message_id="1583132573263986688",
            thread_id="900000000000000088",
            created_at="2026-12-01T10:00:00+00:00",
        )
        self.store.mark_review_done("BerriAI/litellm", 51231, "2026-12-01T10:05:00+00:00", "a" * 40)

        posted: list[tuple[str, str]] = []
        pr_state = {
            51231: {
                "number": 51231,
                "state": "closed",
                "merged": True,
                "merged_at": "2026-12-02T09:00:00+00:00",
                "merge_commit_sha": "f" * 40,
            }
        }
        gh_releases: list[dict] = []

        pr_review_agent.poll_review_thread_lifecycle(
            self.config,
            self.store,
            now=datetime(2026, 12, 2, 10, 0, tzinfo=UTC),
            pull_fetcher=lambda _repo, num: pr_state[num],
            github_releases_fetcher=lambda _repo: gh_releases,
            release_entries_fetcher=dict,
            message_poster=lambda tid, body: posted.append((tid, body)),
        )
        self.assertEqual(len(posted), 1)
        merge_msg = posted[0][1]
        self.assertTrue(merge_msg.startswith("Merged!"))
        self.assertNotIn("—", merge_msg)

        gh_releases.append({
            "tag_name": "v1.115.0",
            "published_at": "2026-12-02T14:00:00+00:00",
            "html_url": "https://github.com/BerriAI/litellm/releases/tag/v1.115.0",
            "body": "Provider support (#51231)",
        })
        pr_review_agent.poll_review_thread_lifecycle(
            self.config,
            self.store,
            now=datetime(2026, 12, 2, 15, 0, tzinfo=UTC),
            pull_fetcher=lambda _repo, num: pr_state[num],
            github_releases_fetcher=lambda _repo: gh_releases,
            release_entries_fetcher=dict,
            message_poster=lambda tid, body: posted.append((tid, body)),
        )
        self.assertEqual(len(posted), 2)
        release_msg = posted[1][1]
        self.assertEqual(
            release_msg,
            "#51231 shipped in v1.115.0 (https://github.com/BerriAI/litellm/releases/tag/v1.115.0).",
        )


class BootRecoveryDefaultTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp.name, "boot_recovery.db")
        self.store = Store(self.db_path)
        self.config = _config(self.db_path)

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def test_review_boot_recovery_defaults_to_true(self) -> None:
        self.assertTrue(
            Config(
                discord_token="tok",
                contributions_channel_id="111111111111111111",
                announcements_channel_id="111111111111111111",
            ).review_boot_recovery
        )
        loaded = get_config(
            {
                "DISCORD_BOT_TOKEN": "tok",
                "OSS_CONTRIBUTIONS_CHANNEL_ID": "111111111111111111",
                "ANNOUNCEMENTS_CHANNEL_ID": "222222222222222222",
                "GITHUB_REPOSITORY": "BerriAI/litellm",
            }
        )
        self.assertTrue(loaded.review_boot_recovery)
        disabled = get_config(
            {
                "DISCORD_BOT_TOKEN": "tok",
                "OSS_CONTRIBUTIONS_CHANNEL_ID": "111111111111111111",
                "ANNOUNCEMENTS_CHANNEL_ID": "222222222222222222",
                "GITHUB_REPOSITORY": "BerriAI/litellm",
                "REVIEW_BOOT_RECOVERY": "false",
            }
        )
        self.assertFalse(disabled.review_boot_recovery)

    def test_resumes_interrupted_review_only_and_skips_completed_maintainer_requests(self) -> None:
        now = datetime(2026, 12, 2, 12, 0, tzinfo=UTC)
        # 1) Interrupted review: thread created + pending request, never posted.
        self.store.save_review_thread(
            repository="BerriAI/litellm",
            number=51231,
            channel_id="111111111111111111",
            message_id="700000000000000001",
            thread_id="800000000000000001",
            created_at="2026-12-02T11:30:00+00:00",
        )
        self.store.upsert_review_request(
            repository="BerriAI/litellm",
            number=51231,
            channel_id="111111111111111111",
            message_id="700000000000000001",
            status="pending",
            source="new",
            now_iso="2026-12-02T11:30:00+00:00",
        )
        # 2) Completed maintainer_request: thread exists with last_reviewed_at=NULL, request status='done'.
        self.store.save_review_thread(
            repository="BerriAI/litellm",
            number=51232,
            channel_id="111111111111111111",
            message_id="700000000000000002",
            thread_id="800000000000000002",
            created_at="2026-12-02T11:35:00+00:00",
        )
        self.store.upsert_review_request(
            repository="BerriAI/litellm",
            number=51232,
            channel_id="111111111111111111",
            message_id="700000000000000002",
            status="done",
            source="maintainer_request",
            now_iso="2026-12-02T11:35:00+00:00",
        )

        spawned: list[int] = []

        def fake_spawn(number, _fn, **_kw):
            spawned.append(int(number))
            return None

        with (
            mock.patch.object(review_job, "reconcile_review_from_discord", return_value=None),
            mock.patch.object(review_job, "_spawn_review", side_effect=fake_spawn),
        ):
            queued = review_job.recover_pending_reviews(
                self.config,
                self.store,
                now=now,
                scan_channels=False,
            )

        self.assertEqual(queued, [51231])
        self.assertEqual(spawned, [51231])


class ConversationalEvalsOfflineTests(unittest.TestCase):
    def test_offline_convo_evals_suite_passes_all_cases_with_mock_judge(self) -> None:
        cases = load_convo_cases()
        self.assertGreaterEqual(len(cases), 5)
        self.assertEqual(cases[0]["discord_thread_id"], "1583132573263986688")
        self.assertEqual(cases[0]["expected_target_prs"], [51231])
        self.assertEqual(cases[0]["forbidden_pr_mentions"], ["55796", "Lyceum", "v1.114.0"])
        self.assertTrue(cases[0]["must_flag_maintainer"])

        summary = run_convo_evals(cases, live=False)
        self.assertEqual(
            summary["passed"],
            summary["total"],
            f"Some convo evals failed: {json.dumps(summary, indent=2)}",
        )

    def test_naturalness_judge_flags_old_robotic_incident_replies(self) -> None:
        cases = load_convo_cases()
        incident_case = cases[0]

        old_merged = "pr #55796 is merged — i'll post an update here once it's in a litellm release."
        res_merged = deterministic_naturalness_judge(
            incident_case,
            old_merged,
            flagged_maintainer=False,
            target_prs=(51231,),
            reference_prs=(55796,),
        )
        self.assertFalse(res_merged.passed)
        self.assertIn("lowercase_canned_string", res_merged.flags)
        self.assertIn("unrequested_announcement", res_merged.flags)
        self.assertIn("did_not_answer_ask", res_merged.flags)

        old_released = "pr #55796 is out in litellm v1.114.0: https://github.com/BerriAI/litellm/releases/tag/v1.114.0"
        res_released = deterministic_naturalness_judge(
            incident_case,
            old_released,
            flagged_maintainer=False,
            target_prs=(51231,),
            reference_prs=(55796,),
        )
        self.assertFalse(res_released.passed)
        self.assertIn("lowercase_canned_string", res_released.flags)
        self.assertIn("unrequested_announcement", res_released.flags)


if __name__ == "__main__":
    unittest.main()
