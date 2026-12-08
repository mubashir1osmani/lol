import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from urllib.request import Request

from aria.core import api, message_router
from aria.pr_review import pr_review_agent, review_job, review_recheck
from aria.core.config import Config, get_config
from aria.pr_review.review_planner import plan_review_request
from aria.pr_review.reviews import (
    is_contributor_instruction,
    mentions_other_non_bot_user,
    normalize_raised_issues,
    parse_raised_issues,
    thread_message_skip_reason,
    wants_recheck,
)
from aria.core.store import Store

BOT_ID = "999999999999999999"
MAINTAINER_ID = "111111111111111111"
CONTRIBUTOR_ID = "222222222222222222"
REVIEW_CHANNEL_ID = "1391835163780186154"
THREAD_ID = "777000000000000099"
SHA_1 = "1" * 40
SHA_2 = "2" * 40
SHA_3 = "3" * 40


def _make_config(db_path: Path, **overrides) -> Config:
    params = dict(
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
    params.update(overrides)
    return Config(**params)


def _seed_review_thread(
    store: Store,
    *,
    number: int = 55100,
    head_sha: str = SHA_1,
    raised_issues: list[dict] | None = None,
) -> None:
    store.save_review_thread(
        repository="BerriAI/litellm",
        number=number,
        channel_id=REVIEW_CHANNEL_ID,
        message_id="1576292666428100001",
        thread_id=THREAD_ID,
        created_at="2026-11-28T17:00:00+00:00",
    )
    if head_sha:
        store.mark_review_done(
            "BerriAI/litellm",
            number,
            "2026-11-28T17:01:00+00:00",
            head_sha,
            raised_issues=raised_issues,
            verdict="needs work" if raised_issues else "looks good",
        )


class ThreadAddressingGuardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "state.db"
        self.config = _make_config(self.db_path)
        self.store = Store(self.db_path)
        _seed_review_thread(
            self.store,
            raised_issues=[
                {"id": 1, "path": "litellm/utils.py", "line": 42, "summary": "move inline import to module top"},
                {"id": 2, "path": "tests/test_utils.py", "line": 10, "summary": "add unit test for retry path"},
            ],
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_maintainer_mentioning_contributor_triggers_no_reply(self) -> None:
        cases = [
            # Maintainer mentions contributor via Discord mention.
            {
                "id": "880000000000000001",
                "channel_id": THREAD_ID,
                "parent_id": REVIEW_CHANNEL_ID,
                "is_thread": True,
                "author": {"id": MAINTAINER_ID, "bot": False, "username": "maintainer"},
                "content": f"<@{CONTRIBUTOR_ID}> please address these",
                "mentions": [{"id": CONTRIBUTOR_ID, "bot": False, "username": "contributor"}],
            },
            # Maintainer clicks Discord Reply on Aria's review (so Discord adds Aria to mentions
            # without putting <@BOT_ID> in content) and addresses the contributor.
            {
                "id": "880000000000000002",
                "type": 19,
                "channel_id": THREAD_ID,
                "parent_id": REVIEW_CHANNEL_ID,
                "is_thread": True,
                "author": {"id": MAINTAINER_ID, "bot": False, "username": "maintainer"},
                "content": f"<@{CONTRIBUTOR_ID}> please address these",
                "mentions": [
                    {"id": BOT_ID, "bot": True, "username": "Aria"},
                    {"id": CONTRIBUTOR_ID, "bot": False, "username": "contributor"},
                ],
                "message_reference": {"message_id": "1576292666428100002", "author_id": BOT_ID, "author_bot": True},
            },
            # Maintainer uses plain @handle without Discord mention array.
            {
                "id": "880000000000000003",
                "channel_id": THREAD_ID,
                "parent_id": REVIEW_CHANNEL_ID,
                "is_thread": True,
                "author": {"id": MAINTAINER_ID, "bot": False, "username": "maintainer"},
                "content": "@contributor please fix Aria's comments before merge",
            },
            # Maintainer instructs contributor without tagging anyone.
            {
                "id": "880000000000000004",
                "type": 19,
                "channel_id": THREAD_ID,
                "parent_id": REVIEW_CHANNEL_ID,
                "is_thread": True,
                "author": {"id": MAINTAINER_ID, "bot": False, "username": "maintainer"},
                "content": "please address these before we merge",
                "message_reference": {"message_id": "1576292666428100002", "author_id": BOT_ID, "author_bot": True},
            },
            # Maintainer replies directly to the contributor's human message.
            {
                "id": "880000000000000005",
                "type": 19,
                "channel_id": THREAD_ID,
                "parent_id": REVIEW_CHANNEL_ID,
                "is_thread": True,
                "author": {"id": MAINTAINER_ID, "bot": False, "username": "maintainer"},
                "content": "sounds good, let me know when ready",
                "message_reference": {"message_id": "1576292666428100009", "author_id": CONTRIBUTOR_ID, "author_bot": False},
            },
            # Non-question status chatter not addressed to Aria.
            {
                "id": "880000000000000006",
                "channel_id": THREAD_ID,
                "parent_id": REVIEW_CHANNEL_ID,
                "is_thread": True,
                "author": {"id": CONTRIBUTOR_ID, "bot": False, "username": "contributor"},
                "content": "working on this now, will ping when done",
            },
        ]

        for msg in cases:
            with self.subTest(msg_id=msg["id"], content=msg["content"]):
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

    def test_message_router_prefilter_blocks_maintainer_thread_instruction_without_jev_call(self) -> None:
        msg = {
            "id": "880000000000000010",
            "channel_id": THREAD_ID,
            "parent_id": REVIEW_CHANNEL_ID,
            "is_thread": True,
            "author": {"id": MAINTAINER_ID, "bot": False, "username": "maintainer"},
            "content": f"<@{CONTRIBUTOR_ID}> please address these",
            "mentions": [{"id": CONTRIBUTOR_ID, "bot": False, "username": "contributor"}],
        }
        with mock.patch.object(message_router, "decide") as mock_decide:
            decision = message_router.classify_route(self.config, THREAD_ID, msg, store=self.store)
        self.assertEqual(decision.target, message_router.ROUTE_NONE)
        self.assertEqual(decision.source, "prefilter")
        self.assertEqual(decision.reason, "addressed_to_other_user")
        mock_decide.assert_not_called()

    def test_direct_question_to_aria_triggers_followup_reply(self) -> None:
        questions = [
            # Direct question without mention.
            {
                "id": "880000000000000021",
                "channel_id": THREAD_ID,
                "parent_id": REVIEW_CHANNEL_ID,
                "is_thread": True,
                "author": {"id": CONTRIBUTOR_ID, "bot": False, "username": "contributor"},
                "content": "why did you flag litellm/utils.py:42?",
            },
            # Direct question explicitly mentioning Aria (must run followup Q&A, not full re-review).
            {
                "id": "880000000000000022",
                "channel_id": THREAD_ID,
                "parent_id": REVIEW_CHANNEL_ID,
                "is_thread": True,
                "author": {"id": CONTRIBUTOR_ID, "bot": False, "username": "contributor"},
                "content": f"<@{BOT_ID}> how should I fix the inline import?",
                "mentions": [{"id": BOT_ID, "bot": True, "username": "Aria"}],
            },
            # Direct reply to Aria's review message.
            {
                "id": "880000000000000023",
                "type": 19,
                "channel_id": THREAD_ID,
                "parent_id": REVIEW_CHANNEL_ID,
                "is_thread": True,
                "author": {"id": CONTRIBUTOR_ID, "bot": False, "username": "contributor"},
                "content": "can you clarify bullet 2 with an example?",
                "message_reference": {"message_id": "1576292666428100002", "author_id": BOT_ID, "author_bot": True},
            },
            # Question containing Python decorator / review bot handle (must NOT false-positive as human mention).
            {
                "id": "880000000000000024",
                "channel_id": THREAD_ID,
                "parent_id": REVIEW_CHANNEL_ID,
                "is_thread": True,
                "author": {"id": CONTRIBUTOR_ID, "bot": False, "username": "contributor"},
                "content": "why did @greptileai complain about @dataclass here?",
            },
        ]

        for msg in questions:
            with self.subTest(msg_id=msg["id"], content=msg["content"]):
                with (
                    mock.patch.object(review_job, "run_review_session") as mock_session,
                    mock.patch.object(review_job, "perform_review") as mock_review,
                    mock.patch.object(review_job, "acknowledge_message"),
                    mock.patch.object(review_job, "fetch_recent_messages", return_value=[]),
                ):
                    pr_review_agent.handle_thread_followup(self.config, self.store, msg)
                    mock_session.assert_called_once()
                    self.assertEqual(mock_session.call_args.kwargs.get("mode"), "followup")
                    mock_review.assert_not_called()

    def test_planner_skips_llm_on_deterministic_thread_guard(self) -> None:
        msg = {
            "id": "880000000000000030",
            "channel_id": THREAD_ID,
            "author": {"id": MAINTAINER_ID, "bot": False},
            "content": f"<@{CONTRIBUTOR_ID}> please address these",
            "mentions": [{"id": CONTRIBUTOR_ID, "bot": False}],
        }
        called = False

        def fail_if_called(*_args, **_kwargs):
            nonlocal called
            called = True
            return '{"intent":"question","pr_numbers":[55100],"specific_asks":[],"reason":"bad"}'

        plan = plan_review_request(
            self.config,
            msg,
            thread_pr_numbers=(55100,),
            complete_fn=fail_if_called,
        )
        self.assertFalse(called)
        self.assertEqual(plan.intent, "other")
        self.assertFalse(plan.should_act)
        self.assertEqual(plan.reason, "addressed_to_other_user")

    def test_helper_edge_cases(self) -> None:
        self.assertFalse(is_contributor_instruction("how should I address these comments?"))
        self.assertTrue(is_contributor_instruction("please address these"))
        self.assertTrue(is_contributor_instruction("fix the issues Aria raised"))
        self.assertTrue(wants_recheck("is it fixed?"))
        self.assertTrue(wants_recheck("@Aria re-check"))
        self.assertTrue(wants_recheck("are these fixed now?"))
        self.assertFalse(
            mentions_other_non_bot_user(
                self.config,
                {"author": {"id": CONTRIBUTOR_ID}, "content": "check `@pytest.mark.asyncio` and dev@example.com"},
            )
        )
        self.assertIsNone(
            thread_message_skip_reason(
                self.config,
                {"author": {"id": CONTRIBUTOR_ID, "bot": False}, "content": "is it fixed?"},
            )
        )


class CommitRecheckTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "state.db"
        self.config = _make_config(self.db_path)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_new_commits_post_one_status_and_same_sha_never_duplicates_across_restart(self) -> None:
        issues = normalize_raised_issues(
            bullets=[
                "litellm/utils.py:42 - guard None before indexing response payload",
                "tests/test_utils.py:10 - add unit test for retry path",
            ]
        )
        store = Store(self.db_path)
        _seed_review_thread(store, number=55100, head_sha=SHA_1, raised_issues=issues)

        # Simulate process restart by opening a fresh Store on the same SQLite DB.
        restarted_store = Store(self.db_path)
        rec = restarted_store.review_thread("BerriAI/litellm", 55100)
        self.assertEqual(rec["head_sha"], SHA_1)
        self.assertEqual(len(parse_raised_issues(rec)), 2)

        posted: list[tuple[str, dict]] = []
        llm_calls: list[list[dict]] = []

        def fake_fetch_pr(_repo, _num, _token):
            return {"number": 55100, "state": "open", "merged_at": None, "head": {"sha": SHA_2}}

        def fake_fetch_compare(_repo, base_sha, head_sha, _token):
            self.assertEqual(base_sha, SHA_1)
            self.assertEqual(head_sha, SHA_2)
            return {
                "status": "ahead",
                "ahead_by": 1,
                "commits": [{"sha": SHA_2, "commit": {"message": "guard None in utils.py"}}],
                "files": [
                    {
                        "filename": "litellm/utils.py",
                        "status": "modified",
                        "additions": 2,
                        "deletions": 1,
                        "patch": "@@ -40,3 +40,4 @@\n def foo(payload):\n-    return payload['x']\n+    if payload is None:\n+        return None\n+    return payload['x']\n",
                    }
                ],
            }

        def fake_complete(messages):
            llm_calls.append(messages)
            return json.dumps(
                {
                    "items": [
                        {"id": 1, "status": "resolved", "note": "added None guard before indexing payload"},
                        {"id": 2, "status": "remaining", "note": "no test added yet in tests/test_utils.py"},
                    ]
                }
            )

        def fake_post(channel_id, _token, payload):
            posted.append((channel_id, payload))
            return {"id": "990000000000000001"}

        # First poll on new SHA_2 -> posts exactly ONE concise status.
        summary1 = review_recheck.poll_review_thread_commits(
            self.config,
            restarted_store,
            fetch_pr=fake_fetch_pr,
            fetch_compare=fake_fetch_compare,
            complete=fake_complete,
            post_message_fn=fake_post,
        )
        self.assertEqual(summary1, {"checked": 1, "posted": 1, "skipped": 0, "errors": 0})
        self.assertEqual(len(posted), 1)
        self.assertEqual(len(llm_calls), 1)
        channel_id, payload = posted[0]
        self.assertEqual(channel_id, THREAD_ID)
        self.assertEqual(payload["allowed_mentions"], {"parse": [], "users": []})
        content = payload["content"]
        self.assertIn(SHA_2[:7], content)
        self.assertIn("1 resolved, 1 still open", content)
        self.assertIn("still open: tests/test_utils.py:10", content)
        self.assertIn("resolved: litellm/utils.py:42", content)
        self.assertNotIn("—", content)

        # Second poll on SAME SHA_2 -> zero LLM calls, zero duplicate posts!
        summary2 = review_recheck.poll_review_thread_commits(
            self.config,
            restarted_store,
            fetch_pr=fake_fetch_pr,
            fetch_compare=fake_fetch_compare,
            complete=fake_complete,
            post_message_fn=fake_post,
        )
        self.assertEqual(summary2, {"checked": 1, "posted": 0, "skipped": 1, "errors": 0})
        self.assertEqual(len(posted), 1)
        self.assertEqual(len(llm_calls), 1)

        # Restart again and verify same SHA still does NOT duplicate!
        restarted_again = Store(self.db_path)
        res_thread_ask = review_recheck.recheck_pr_issues(
            self.config,
            restarted_again,
            "BerriAI/litellm",
            55100,
            source="thread_ask",
            fetch_pr=fake_fetch_pr,
            fetch_compare=fake_fetch_compare,
            complete=fake_complete,
            post_message_fn=fake_post,
        )
        self.assertEqual(res_thread_ask["skipped"], "already_rechecked")
        self.assertEqual(len(posted), 1)
        self.assertEqual(len(llm_calls), 1)

        # Third commit SHA_3 resolves the remaining issue -> posts one final status, then stops polling.
        def fake_fetch_pr_sha3(_repo, _num, _token):
            return {"number": 55100, "state": "open", "merged_at": None, "head": {"sha": SHA_3}}

        def fake_fetch_compare_sha3(_repo, base_sha, head_sha, _token):
            self.assertEqual(base_sha, SHA_2)
            self.assertEqual(head_sha, SHA_3)
            return {
                "status": "ahead",
                "ahead_by": 1,
                "commits": [{"sha": SHA_3, "commit": {"message": "add retry unit test"}}],
                "files": [
                    {
                        "filename": "tests/test_utils.py",
                        "status": "modified",
                        "additions": 10,
                        "deletions": 0,
                        "patch": "@@ -10,0 +10,5 @@\n+def test_retry_path():\n+    assert True\n",
                    }
                ],
            }

        def fake_complete_sha3(messages):
            llm_calls.append(messages)
            return json.dumps({"items": [{"id": 2, "status": "resolved", "note": "added test_retry_path"}]})

        summary3 = review_recheck.poll_review_thread_commits(
            self.config,
            restarted_again,
            fetch_pr=fake_fetch_pr_sha3,
            fetch_compare=fake_fetch_compare_sha3,
            complete=fake_complete_sha3,
            post_message_fn=fake_post,
        )
        self.assertEqual(summary3, {"checked": 1, "posted": 1, "skipped": 0, "errors": 0})
        self.assertEqual(len(posted), 2)
        self.assertIn("all 1 raised issue looks resolved", posted[1][1]["content"])

        # All issues resolved -> no more candidates to poll.
        self.assertEqual(restarted_again.recheck_candidate_review_threads("BerriAI/litellm"), [])

    def test_thread_ask_is_it_fixed_routes_to_incremental_recheck(self) -> None:
        store = Store(self.db_path)
        _seed_review_thread(
            store,
            number=55101,
            head_sha=SHA_1,
            raised_issues=[{"id": 1, "path": "litellm/router.py", "line": 88, "summary": "handle timeout error"}],
        )

        called: list[tuple[int, str]] = []

        def fake_recheck(_cfg, _st, _repo, num, **kw):
            called.append((num, kw.get("source", "")))
            return {"ok": True, "posted": True, "head_sha": SHA_2, "number": num}

        with (
            mock.patch.object(review_recheck, "recheck_pr_issues", side_effect=fake_recheck),
            mock.patch.object(review_job, "perform_review") as mock_full_review,
            mock.patch.object(review_job, "acknowledge_message"),
        ):
            pr_review_agent.handle_thread_followup(
                self.config,
                store,
                {
                    "id": "880000000000000055",
                    "channel_id": THREAD_ID,
                    "parent_id": REVIEW_CHANNEL_ID,
                    "is_thread": True,
                    "author": {"id": MAINTAINER_ID, "bot": False},
                    "content": "@Aria is it fixed?",
                },
            )
        self.assertEqual(called, [(55101, "thread_ask")])
        mock_full_review.assert_not_called()

    def test_thread_ask_without_new_commits_posts_once_and_dedupes_same_sha(self) -> None:
        store = Store(self.db_path)
        _seed_review_thread(
            store,
            number=55103,
            head_sha=SHA_1,
            raised_issues=[{"id": 1, "path": "litellm/router.py", "line": 88, "summary": "handle timeout error"}],
        )
        posted: list[str] = []
        llm_mock = mock.Mock()

        first = review_recheck.recheck_pr_issues(
            self.config,
            store,
            "BerriAI/litellm",
            55103,
            source="thread_ask",
            fetch_pr=lambda _r, _n, _t: {"state": "open", "head": {"sha": SHA_1}},
            complete=llm_mock,
            post_message_fn=lambda _ch, _tok, payload: posted.append(payload["content"]) or {"id": "1"},
        )
        self.assertTrue(first["ok"])
        self.assertTrue(first["posted"])
        self.assertTrue(first["no_new_commits"])
        self.assertEqual(len(posted), 1)
        self.assertIn("no new commits since", posted[0])
        llm_mock.assert_not_called()

        second = review_recheck.recheck_pr_issues(
            self.config,
            store,
            "BerriAI/litellm",
            55103,
            source="thread_ask",
            fetch_pr=lambda _r, _n, _t: {"state": "open", "head": {"sha": SHA_1}},
            complete=llm_mock,
            post_message_fn=lambda _ch, _tok, payload: posted.append(payload["content"]) or {"id": "2"},
        )
        self.assertEqual(second["skipped"], "already_rechecked")
        self.assertEqual(len(posted), 1)
        llm_mock.assert_not_called()

    def test_compare_404_force_push_falls_back_to_pr_files(self) -> None:
        store = Store(self.db_path)
        _seed_review_thread(
            store,
            number=55102,
            head_sha=SHA_1,
            raised_issues=[{"id": 1, "path": "litellm/main.py", "line": 12, "summary": "guard None response"}],
        )
        posted: list[str] = []

        res = review_recheck.recheck_pr_issues(
            self.config,
            store,
            "BerriAI/litellm",
            55102,
            source="poll",
            fetch_pr=lambda _r, _n, _t: {"state": "open", "head": {"sha": SHA_2}},
            fetch_compare=mock.Mock(side_effect=RuntimeError("HTTP 404")),
            fetch_files=lambda _r, _n, _t: [
                {
                    "filename": "litellm/main.py",
                    "status": "modified",
                    "additions": 2,
                    "deletions": 0,
                    "patch": "@@ -10,2 +10,4 @@\n+if resp is None:\n+    return None\n",
                }
            ],
            complete=lambda _msgs: json.dumps({"items": [{"id": 1, "status": "resolved", "note": "added None guard"}]}),
            post_message_fn=lambda _ch, _tok, payload: posted.append(payload["content"]) or {"id": "1"},
        )
        self.assertTrue(res["ok"])
        self.assertTrue(res["posted"])
        self.assertEqual(len(posted), 1)
        self.assertIn("resolved: litellm/main.py:12", posted[0])

    def test_compare_endpoint_is_read_only_and_strictly_validated(self) -> None:
        response = mock.MagicMock()
        response.__enter__.return_value = response
        response.status, response.headers = 200, {}
        response.read.return_value = b'{"status":"ahead","files":[]}'

        with mock.patch.object(api, "_open_request", return_value=response):
            api._http(Request(f"https://api.github.com/repos/BerriAI/litellm/compare/{SHA_1}...{SHA_2}"))
            with self.assertRaises(ValueError):
                api._http(
                    Request(
                        f"https://api.github.com/repos/BerriAI/litellm/compare/{SHA_1}...{SHA_2}",
                        data=b"{}",
                        method="POST",
                    )
                )
            with self.assertRaises(ValueError):
                api._http(Request("https://api.github.com/repos/BerriAI/litellm/compare/main...feature"))

    def test_commit_poll_env_default_and_override(self) -> None:
        base_env = {
            "DISCORD_BOT_TOKEN": "tok",
            "OSS_CONTRIBUTIONS_CHANNEL_ID": "100000000000000001",
            "ANNOUNCEMENTS_CHANNEL_ID": "100000000000000002",
            "DISCORD_GUILD_ID": "300000000000000001",
            "DISCORD_APPLICATION_ID": BOT_ID,
            "DISCORD_PUBLIC_KEY": "a" * 64,
            "PR_REVIEW_ENABLED": "true",
            "REVIEW_CHANNEL_IDS": REVIEW_CHANNEL_ID,
            "REVIEW_MODEL": "anthropic/claude-sonnet-4-5",
        }
        cfg_default = get_config(base_env)
        self.assertEqual(cfg_default.review_commit_poll_seconds, 180)
        cfg_override = get_config({**base_env, "REVIEW_COMMIT_POLL_SECONDS": "300"})
        self.assertEqual(cfg_override.review_commit_poll_seconds, 300)


if __name__ == "__main__":
    unittest.main()
