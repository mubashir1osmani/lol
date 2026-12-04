"""Aria finds the PR from the conversation before asking "which pr?" (mocked Discord, no keys)."""

from __future__ import annotations

import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest import mock

from aria.core import api
from aria.core.config import Config
from aria.core.store import Store
from aria.pr_review import pr_review_agent, review_job
from aria.pr_review.pr_lookup import (
    clear_pr_verify_cache,
    find_pr_references,
    lookup_conversation_prs,
    verify_pull_request,
)
from aria.pr_review.review_planner import ReviewPlan

REPO = "BerriAI/litellm"
THREAD = "1576940798963089419"
PARENT = "1180582199393787945"
ME = "222000000000000001"
OTHER = "222000000000000009"
ARIA = "999999999999999999"


def _config(db_path: str) -> Config:
    return Config(
        discord_token="tok-test",
        contributions_channel_id="111111111111111111",
        announcements_channel_id="222222222222222222",
        github_repository=REPO,
        roles_db_path=db_path,
        pr_review_enabled=True,
        review_channel_ids=("1391835163780186154",),
        review_watch_all_channels=True,
        review_model="anthropic/claude-sonnet-4-5",
        review_classifier_model="anthropic/claude-haiku-4-5",
        review_classify=False,
        fast_model="anthropic/claude-haiku-4-5",
    )


def _msg(mid: str, author: str, content: str, *, bot: bool = False, embeds=None) -> dict:
    out = {"id": mid, "author": {"id": author, "bot": bot}, "content": content}
    if embeds:
        out["embeds"] = embeds
    return out


class FindPrReferencesTests(unittest.TestCase):
    def test_accepts_full_and_short_forms_and_ignores_noise(self) -> None:
        def nums(text, bare=True):
            return [n for n, _ in find_pr_references(text, REPO, allow_bare=bare)]

        self.assertEqual(nums("https://github.com/BerriAI/litellm/pull/54147/files"), [54147])
        self.assertEqual(nums("see BerriAI/litellm/pull/54147"), [54147])
        self.assertEqual(nums("litellm/pull/54147 pls"), [54147])
        self.assertEqual(nums("BerriAI/litellm#54147"), [54147])
        self.assertEqual(nums("litellm#54147"), [54147])
        self.assertEqual(nums("Fix x · Pull Request #54147 · BerriAI/litellm"), [54147])
        self.assertEqual(nums("can you look at PR 54147"), [54147])
        self.assertEqual(nums("pr #54147 again"), [54147])
        self.assertEqual(nums("pull request 54147"), [54147])
        self.assertEqual(nums("#54147"), [54147])
        self.assertEqual(nums("#54147", bare=False), [])
        self.assertEqual(nums("pull/51831"), [51831])
        self.assertEqual(nums("pull/51831", bare=False), [])
        self.assertEqual(nums("pull/51831/files"), [51831])
        self.assertEqual(nums("src/pull/51831/handler.py"), [])
        self.assertEqual(nums("./pull/51831 and pull/51831.py and pull/51831/head"), [])
        self.assertEqual(nums("other/repo/pull/51831"), [])
        self.assertEqual(nums("https://github.com.evil.test/BerriAI/litellm/pull/51831"), [])
        self.assertEqual(nums("posted in <#1391835163780186154>"), [])
        self.assertEqual(nums("step #2 and pr 5"), [])
        self.assertEqual(nums("https://github.com/other/repo/pull/54147"), [])
        strong = dict(find_pr_references("#54147 and https://github.com/BerriAI/litellm/pull/54147", REPO, allow_bare=True))
        self.assertTrue(strong[54147])

        xinglan_text = (
            "Hi team! Could someone please help review these bug-fix PRs when you have a chance? "
            "All checks passed, clean and mergeable with upstream, and local QA passed:\n"
            "pull/51752 (https://github.com/BerriAI/litellm/pull/51752)\n"
            "pull/51831\n"
            "pull/51818\n"
            "pull/51809\n"
            "pull/51732\n"
            "pull/51720\n"
            "Thanks!"
        )
        self.assertEqual(
            find_pr_references(xinglan_text, REPO, allow_bare=True),
            [(51752, True), (51831, False), (51818, False), (51809, False), (51732, False), (51720, False)],
        )


class _Base(unittest.TestCase):
    def setUp(self) -> None:
        clear_pr_verify_cache()
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tmp.name) / "state.db")
        self.store = Store(self.db_path)
        self.config = _config(self.db_path)
        self.posted: list[tuple[str, str]] = []
        self.reviewed: list[tuple[int, str]] = []
        self.github_calls: list[tuple[str, str | None]] = []

    def tearDown(self) -> None:
        clear_pr_verify_cache()
        self.store.close()
        self.tmp.cleanup()

    def _patch(self, stack: ExitStack, *, history=(), starter=None, name="", by_id=None, github_issues=None):
        by_id = dict(by_id or {})

        def _fetch_message(channel, message_id, _token):
            if message_id in by_id:
                return by_id[message_id]
            if starter is not None and message_id == THREAD:
                return starter
            raise RuntimeError("HTTP 404")

        def _github_get_json(url: str, token: str | None, **_kw):
            self.github_calls.append((url, token))
            if callable(github_issues):
                return github_issues(url, token)
            num = int(url.rstrip("/").rsplit("/", 1)[-1])
            if isinstance(github_issues, dict):
                if num not in github_issues:
                    raise RuntimeError("api.github.com returned HTTP 404")
                outcome = github_issues[num]
                if isinstance(outcome, Exception):
                    raise outcome
                return outcome
            return {"number": num, "pull_request": {"url": f"{api.GITHUB_API}/repos/{REPO}/pulls/{num}"}}

        stack.enter_context(mock.patch.object(api, "github_get_json", side_effect=_github_get_json))
        stack.enter_context(mock.patch.object(review_job, "fetch_channel", return_value={"id": THREAD, "parent_id": PARENT, "name": name}))
        stack.enter_context(mock.patch.object(review_job, "fetch_message", side_effect=_fetch_message))
        stack.enter_context(mock.patch.object(review_job, "fetch_recent_messages", return_value=list(history)))
        stack.enter_context(mock.patch.object(review_job, "acknowledge_message"))
        stack.enter_context(mock.patch.object(
            review_job, "_post", side_effect=lambda ch, _tok, content, **_kw: self.posted.append((ch, content)),
        ))
        stack.enter_context(mock.patch.object(
            review_job, "perform_review",
            side_effect=lambda _cfg, _st, num, **kw: self.reviewed.append((num, kw.get("source", ""))),
        ))

    def _thread_ask(self, content: str, **extra) -> dict:
        return {
            "id": "1577038409489322065",
            "channel_id": THREAD,
            "parent_id": PARENT,
            "guild_id": "1123360753068540065",
            "author": {"id": ME, "bot": False},
            "content": content,
            **extra,
        }


class ThreadConversationLookupTests(_Base):
    def test_bare_pr_number_earlier_in_thread_is_reviewed_instead_of_asking(self) -> None:
        history = [  # newest first, like Discord
            _msg("1577038000000000003", OTHER, "yeah that one is flaky"),
            _msg("1577038000000000002", ME, "the redis fix is PR 54147"),
        ]
        with ExitStack() as stack:
            self._patch(stack, history=history)
            review_job.handle_thread_review_request(self.config, self.store, self._thread_ask("@Aria review it please"))
        self.assertEqual(self.posted, [])
        self.assertEqual(self.reviewed, [(54147, "recheck")])
        self.assertEqual([r["number"] for r in self.store.review_threads_by_discord(THREAD)], [54147])

    def test_aria_own_earlier_message_and_link_embed_count_as_history(self) -> None:
        history = [
            _msg("1577038000000000005", ARIA, "looked at the diff for that one", bot=True,
                 embeds=[{"url": "https://github.com/BerriAI/litellm/pull/54805", "title": "Pull Request #54805 · BerriAI/litellm"}]),
        ]
        with ExitStack() as stack:
            self._patch(stack, history=history)
            review_job.handle_thread_review_request(self.config, self.store, self._thread_ask("@Aria recheck"))
        self.assertEqual(self.reviewed, [(54805, "recheck")])

    def test_reply_to_message_with_short_pr_link_uses_it(self) -> None:
        replied = _msg("1577038000000000007", OTHER, "opened litellm/pull/54147 for this")
        with ExitStack() as stack:
            self._patch(stack, by_id={"1577038000000000007": replied})
            review_job.handle_thread_review_request(self.config, self.store, self._thread_ask(
                "@Aria can you review this",
                message_reference={"message_id": "1577038000000000007", "channel_id": THREAD},
            ))
        self.assertEqual(self.reviewed, [(54147, "recheck")])

    def test_forum_starter_in_thread_is_scanned(self) -> None:
        starter = _msg(THREAD, OTHER, "bug in proxy, fix is in #54852")
        with ExitStack() as stack:
            self._patch(stack, starter=starter)
            review_job.handle_thread_review_request(self.config, self.store, self._thread_ask("@Aria review this"))
        self.assertEqual(self.reviewed, [(54852, "recheck")])

    def test_multiple_prs_prefers_requesters_latest_mention(self) -> None:
        history = [
            _msg("1577038000000000013", OTHER, "also #54900 is related"),
            _msg("1577038000000000012", ME, "my pr is https://github.com/BerriAI/litellm/pull/54147"),
            _msg("1577038000000000011", OTHER, "see #54805"),
        ]
        with ExitStack() as stack:
            self._patch(stack, history=history)
            review_job.handle_thread_review_request(self.config, self.store, self._thread_ask("@Aria review my pr"))
        self.assertEqual(self.reviewed, [(54147, "recheck")])

    def test_multiple_prs_from_others_lists_candidates_instead_of_generic_ask(self) -> None:
        history = [
            _msg("1577038000000000023", OTHER, "#54900 might conflict"),
            _msg("1577038000000000022", "222000000000000010", "and pr 54805 too"),
        ]
        with ExitStack() as stack:
            self._patch(stack, history=history)
            review_job.handle_thread_review_request(self.config, self.store, self._thread_ask("@Aria review this"))
        self.assertEqual(self.reviewed, [])
        self.assertEqual(len(self.posted), 1)
        self.assertIn("#54900", self.posted[0][1])
        self.assertIn("#54805", self.posted[0][1])
        self.assertNotEqual(self.posted[0][1], review_job._ASK_FOR_PR_LINK_TEXT)

    def test_truly_nothing_still_asks_for_link_and_logs(self) -> None:
        with ExitStack() as stack:
            self._patch(stack, history=[_msg("1577038000000000031", OTHER, "hello")])
            with self.assertLogs(level="INFO") as cm:
                review_job.handle_thread_review_request(self.config, self.store, self._thread_ask("@Aria review this"))
        self.assertEqual(self.posted, [(THREAD, review_job._ASK_FOR_PR_LINK_TEXT)])
        self.assertTrue(any("anywhere in the conversation" in line for line in cm.output))

    def test_history_read_failure_is_logged_not_silent(self) -> None:
        with ExitStack() as stack:
            self._patch(stack)
            stack.enter_context(mock.patch.object(review_job, "fetch_recent_messages", side_effect=RuntimeError("HTTP 403")))
            with self.assertLogs(level="WARNING") as cm:
                lookup_conversation_prs(
                    self.config, self._thread_ask("@Aria review"),
                    fetch_recent=review_job.fetch_recent_messages, fetch_one=review_job.fetch_message,
                    fetch_chan=review_job.fetch_channel,
                )
        self.assertTrue(any("Read Message History" in line for line in cm.output))

    def test_gateway_followup_path_uses_conversation_too(self) -> None:
        history = [_msg("1577038000000000041", ME, "pr 54147")]
        with ExitStack() as stack:
            self._patch(stack, history=history)
            pr_review_agent.handle_thread_followup(self.config, self.store, self._thread_ask("@Aria review it"))
        self.assertEqual(self.reviewed, [(54147, "recheck")])


class RecheckSlashCommandLookupTests(_Base):
    def test_recheck_in_untracked_thread_adopts_pr_from_history(self) -> None:
        history = [_msg("1577038000000000051", ME, "https://github.com/BerriAI/litellm/pull/54147")]
        payload = {
            "channel_id": THREAD,
            "channel": {"id": THREAD, "type": 11, "parent_id": PARENT},
            "member": {"user": {"id": ME}},
            "token": "interaction-token",
            "application_id": "123",
        }
        spawned: list[int] = []
        with ExitStack() as stack:
            self._patch(stack, history=history)
            stack.enter_context(mock.patch.object(review_job, "_spawn_review", side_effect=lambda n, fn, **kw: spawned.append(n)))
            response = review_job._recheck_command(self.config, self.store, payload)
        self.assertEqual(spawned, [54147])
        self.assertEqual(response.get("type"), 5)

    def test_recheck_in_untracked_thread_with_nothing_explains(self) -> None:
        payload = {"channel_id": THREAD, "channel": {"id": THREAD, "type": 11, "parent_id": PARENT}, "member": {"user": {"id": ME}}}
        with ExitStack() as stack:
            self._patch(stack, history=[])
            response = review_job._recheck_command(self.config, self.store, payload)
        self.assertEqual(response["data"]["content"], review_job._ASK_FOR_PR_LINK_TEXT)


class ChannelMessageLookupTests(_Base):
    def test_channel_review_ask_without_link_uses_channel_history(self) -> None:
        channel = "1200000000000000077"
        history = [
            _msg("1577038000000000062", OTHER, "lgtm"),
            _msg("1577038000000000061", ME, "just pushed BerriAI/litellm#54147"),
        ]
        plan = ReviewPlan(intent="review", pr_numbers=(), specific_asks=(), should_act=True, reason="ask", model_id="", source="test")
        executed: list[tuple[int, ...]] = []
        with ExitStack() as stack:
            self._patch(stack, history=history)
            stack.enter_context(mock.patch.object(review_job, "plan_review_request", return_value=plan))
            stack.enter_context(mock.patch.object(
                review_job, "execute_review_plan", side_effect=lambda _c, _s, p, **kw: executed.append(tuple(p.pr_numbers)),
            ))
            stack.enter_context(mock.patch.object(review_job, "_spawn_review", side_effect=lambda n, fn, **kw: fn()))
            outcome = review_job.handle_review_channel_message(self.config, self.store, channel, {
                "id": "1577038000000000063", "channel_id": channel, "guild_id": "1123360753068540065",
                "author": {"id": ME, "bot": False}, "content": "@Aria review my pr",
            })
        self.assertEqual(executed, [(54147,)])
        self.assertEqual(outcome["planned"], [54147])
        self.assertEqual(self.posted, [])


class BareNumberVerificationTests(_Base):
    def test_bare_issue_rejected_and_bare_pr_chosen_in_same_message(self) -> None:
        github_issues = {
            12345: {"number": 12345, "title": "bug report"},
            54147: {"number": 54147, "pull_request": {"url": f"{api.GITHUB_API}/repos/{REPO}/pulls/54147"}},
        }
        with ExitStack() as stack:
            self._patch(stack, github_issues=github_issues)
            review_job.handle_thread_review_request(
                self.config,
                self.store,
                self._thread_ask("@Aria fixes #12345, please review PR 54147"),
            )
        self.assertEqual(self.posted, [])
        self.assertEqual(self.reviewed, [(54147, "recheck")])
        self.assertEqual(
            [url for url, _tok in self.github_calls],
            [
                f"{api.GITHUB_API}/repos/{REPO}/issues/12345",
                f"{api.GITHUB_API}/repos/{REPO}/issues/54147",
            ],
        )

    def test_bare_issue_in_ask_falls_through_to_pr_in_thread_history(self) -> None:
        history = [
            _msg("1577038000000000071", ME, "opened https://github.com/BerriAI/litellm/pull/54147"),
        ]
        github_issues = {
            12345: {"number": 12345, "title": "bug report"},
        }
        with ExitStack() as stack:
            self._patch(stack, history=history, github_issues=github_issues)
            review_job.handle_thread_review_request(
                self.config,
                self.store,
                self._thread_ask("@Aria review my fix for #12345"),
            )
        self.assertEqual(self.posted, [])
        self.assertEqual(self.reviewed, [(54147, "recheck")])
        self.assertEqual(len(self.github_calls), 1)

    def test_bare_issue_in_history_is_filtered_out_avoiding_ambiguity(self) -> None:
        history = [
            _msg("1577038000000000082", OTHER, "this tracks #12345"),
            _msg("1577038000000000081", "222000000000000010", "fix is in PR 54147"),
        ]
        github_issues = {
            12345: {"number": 12345, "title": "issue not a pr"},
            54147: {"number": 54147, "pull_request": {"url": f"{api.GITHUB_API}/repos/{REPO}/pulls/54147"}},
        }
        with ExitStack() as stack:
            self._patch(stack, history=history, github_issues=github_issues)
            review_job.handle_thread_review_request(
                self.config,
                self.store,
                self._thread_ask("@Aria review this"),
            )
        self.assertEqual(self.posted, [])
        self.assertEqual(self.reviewed, [(54147, "recheck")])

    def test_only_bare_issues_and_404_numbers_ask_for_pr_link(self) -> None:
        history = [
            _msg("1577038000000000091", ME, "related to #12345 and #999999"),
        ]
        github_issues = {
            12345: {"number": 12345, "title": "issue"},
            12346: {"number": 12346, "title": "thread title issue"},
        }
        with ExitStack() as stack:
            self._patch(stack, history=history, name="Fix #12346", github_issues=github_issues)
            review_job.handle_thread_review_request(
                self.config,
                self.store,
                self._thread_ask("@Aria review this"),
            )
        self.assertEqual(self.reviewed, [])
        self.assertEqual(self.posted, [(THREAD, review_job._ASK_FOR_PR_LINK_TEXT)])

    def test_strong_references_skip_github_verification(self) -> None:
        history = [
            _msg("1577038000000000102", ME, "recheck #54147"),
            _msg("1577038000000000101", ME, "https://github.com/BerriAI/litellm/pull/54147"),
        ]
        with ExitStack() as stack:
            self._patch(stack, history=history)
            review_job.handle_thread_review_request(
                self.config,
                self.store,
                self._thread_ask("@Aria review please"),
            )
        self.assertEqual(self.reviewed, [(54147, "recheck")])
        self.assertEqual(self.github_calls, [])

    def test_verification_results_are_cached_and_respect_ttl(self) -> None:
        calls: list[str] = []
        clock = {"t": 1000.0}

        def _fake_get(url: str, _token: str | None):
            calls.append(url)
            if url.endswith("/54147"):
                return {"number": 54147, "pull_request": {"url": f"{api.GITHUB_API}/repos/{REPO}/pulls/54147"}}
            return {"number": 12345, "title": "bug issue"}

        self.assertTrue(verify_pull_request(REPO, 54147, "tok", github_get=_fake_get, now=lambda: clock["t"]))
        self.assertTrue(verify_pull_request(REPO, 54147, "tok", github_get=_fake_get, now=lambda: clock["t"] + 10.0))
        self.assertFalse(verify_pull_request(REPO, 12345, "tok", github_get=_fake_get, now=lambda: clock["t"]))
        self.assertFalse(verify_pull_request(REPO, 12345, "tok", github_get=_fake_get, now=lambda: clock["t"] + 10.0))
        self.assertEqual(len(calls), 2)

        # After TTL expires, re-queries GitHub.
        clock["t"] += 4000.0
        self.assertTrue(verify_pull_request(REPO, 54147, "tok", github_get=_fake_get, now=lambda: clock["t"]))
        self.assertEqual(len(calls), 3)

    def test_api_failure_falls_back_to_accepting_and_is_not_cached(self) -> None:
        state = {"fail": True}

        def _flaky_github(url: str, _token: str | None):
            if state["fail"]:
                raise api.TransientAPIError("api.github.com returned HTTP 503")
            return {"number": 54147, "title": "actually an issue"}

        history = [_msg("1577038000000000111", ME, "see PR 54147")]
        with ExitStack() as stack:
            self._patch(stack, history=history, github_issues=_flaky_github)
            with self.assertLogs(level="WARNING") as cm:
                lookup_fail = lookup_conversation_prs(
                    self.config,
                    self._thread_ask("@Aria review it"),
                    fetch_recent=review_job.fetch_recent_messages,
                    fetch_one=review_job.fetch_message,
                    fetch_chan=review_job.fetch_channel,
                )
        self.assertEqual(lookup_fail.numbers, [54147])
        self.assertTrue(any("accepting as fallback" in line for line in cm.output))

        # Next lookup after API recovers re-checks GitHub instead of using a cached fallback.
        state["fail"] = False
        with ExitStack() as stack:
            self._patch(stack, history=history, github_issues=_flaky_github)
            lookup_ok = lookup_conversation_prs(
                self.config,
                self._thread_ask("@Aria review it"),
                fetch_recent=review_job.fetch_recent_messages,
                fetch_one=review_job.fetch_message,
                fetch_chan=review_job.fetch_channel,
            )
        self.assertEqual(lookup_ok.numbers, [])
        self.assertEqual(len(self.github_calls), 2)

    def test_uses_configured_github_token_and_verifies_channel_history_bare_numbers(self) -> None:
        from dataclasses import replace as _replace

        cfg = _replace(self.config, github_token="ghp_test_token_value")
        channel = "1200000000000000088"
        history = [
            _msg("1577038000000000122", OTHER, "issue #12345 is annoying"),
            _msg("1577038000000000121", ME, "pushed PR 54147"),
        ]
        github_issues = {
            12345: {"number": 12345, "title": "issue"},
            54147: {"number": 54147, "pull_request": {"url": f"{api.GITHUB_API}/repos/{REPO}/pulls/54147"}},
        }
        with ExitStack() as stack:
            self._patch(stack, history=history, github_issues=github_issues)
            lookup = lookup_conversation_prs(
                cfg,
                {
                    "id": "1577038000000000123",
                    "channel_id": channel,
                    "author": {"id": ME, "bot": False},
                    "content": "@Aria review my pr",
                },
                fetch_recent=review_job.fetch_recent_messages,
                fetch_one=review_job.fetch_message,
                fetch_chan=review_job.fetch_channel,
                history_limit=25,
            )
        self.assertEqual(lookup.numbers, [54147])
        self.assertTrue(all(tok == "ghp_test_token_value" for _url, tok in self.github_calls))

    def test_lookup_and_thread_adoption_select_all_six_mixed_url_and_pull_shorthand_prs(self) -> None:
        xinglan_text = (
            "Hi team! Could someone please help review these bug-fix PRs when you have a chance? "
            "All checks passed, clean and mergeable with upstream, and local QA passed:\n"
            "pull/51752 (https://github.com/BerriAI/litellm/pull/51752)\n"
            "pull/51831\n"
            "pull/51818\n"
            "pull/51809\n"
            "pull/51732\n"
            "pull/51720\n"
            "Thanks!"
        )
        expected = [51752, 51831, 51818, 51809, 51732, 51720]
        with ExitStack() as stack:
            self._patch(stack)
            lookup = lookup_conversation_prs(
                self.config,
                self._thread_ask(xinglan_text),
                fetch_recent=review_job.fetch_recent_messages,
                fetch_one=review_job.fetch_message,
                fetch_chan=review_job.fetch_channel,
            )
            self.assertEqual(lookup.numbers, expected)
            adopted = review_job.adopt_thread_for_review(
                self.config,
                self.store,
                THREAD,
                self._thread_ask(xinglan_text),
                parent_id=PARENT,
            )
            self.assertEqual([int(r["number"]) for r in adopted], sorted(expected))


if __name__ == "__main__":
    unittest.main()
