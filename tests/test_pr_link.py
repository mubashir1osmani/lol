from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from aria.core.api import TransientAPIError
from aria.core.config import Config
from aria.core.gateway import _dispatch_gateway_message, commands_for_guild
from aria.core.interactions import _finish_link_pr, handle_interaction
from aria.core.message_router import ROUTE_PR_LINK, ROUTE_PR_REVIEW, classify_route, route_and_dispatch_message
from aria.core.store import Store
from aria.pr_review.pr_link import (
    extract_pr_numbers_for_link,
    format_pr_link_reply,
    handle_pr_link_request,
    is_pr_link_request,
)
from dashboard.server.todo import load_discord_todo


def _make_config(tmp_dir: str) -> Config:
    return Config(
        discord_token="bot-token",
        contributions_channel_id="300000000000000000",
        announcements_channel_id="300000000000000000",
        github_repository="BerriAI/litellm",
        discord_guild_id="200000000000000001",
        discord_application_id="100000000000000001",
        discord_public_key="0" * 64,
        roles_db_path=str(Path(tmp_dir) / "aria.sqlite3"),
        pr_review_enabled=True,
        review_channel_ids=("300000000000000001",),
        roles_announce_enabled=False,
    )


class PrLinkParsingAndTriggerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.config = _make_config(self.tmp.name)

    def test_extracts_pr_numbers_from_shorthand_urls_embeds_and_reply(self) -> None:
        repo = "BerriAI/litellm"
        self.assertEqual(extract_pr_numbers_for_link({"content": "@Aria link #59495"}, repo), [59495])
        self.assertEqual(extract_pr_numbers_for_link({"content": "@Aria link PR 59495"}, repo), [59495])
        self.assertEqual(
            extract_pr_numbers_for_link({"content": "@Aria link #59495 and #59496"}, repo),
            [59495, 59496],
        )
        self.assertEqual(extract_pr_numbers_for_link({"content": "@Aria link 59495"}, repo), [59495])
        self.assertEqual(
            extract_pr_numbers_for_link(
                {"content": "@Aria link https://github.com/BerriAI/litellm/pull/59495"},
                repo,
            ),
            [59495],
        )
        # Channel mention <#...> must NOT be parsed as a PR number
        self.assertEqual(
            extract_pr_numbers_for_link({"content": "@Aria link <#300000000000000001>"}, repo),
            [],
        )
        # Other-repo GitHub PR URL is ignored
        self.assertEqual(
            extract_pr_numbers_for_link(
                {"content": "@Aria link https://github.com/other/repo/pull/59495"},
                repo,
            ),
            [],
        )
        # Reply context supplies the PR number when message says "link this pr"
        self.assertEqual(
            extract_pr_numbers_for_link(
                {
                    "content": "<@100000000000000001> link this pr",
                    "referenced_message": {"content": "check out #59510"},
                },
                repo,
            ),
            [59510],
        )

    def test_is_pr_link_request_is_strictly_on_demand_and_never_hijacks_reviews(self) -> None:
        base = {
            "id": "900000000000000100",
            "guild_id": self.config.discord_guild_id,
            "channel_id": "300000000000000099",
            "author": {"id": "400000000000000001", "bot": False},
        }
        positives = [
            {"content": "<@100000000000000001> link #59495"},
            {"content": "<@100000000000000001> link PR 59495"},
            {"content": "@aria can you link #59495 and #59496?"},
            {"content": "<@100000000000000001> add #59495 to the todo board"},
            {"content": "<@100000000000000001> link https://github.com/BerriAI/litellm/pull/59495"},
            {
                "content": "<@100000000000000001> link this pr",
                "referenced_message": {"content": "working on PR #59495"},
            },
        ]
        for extra in positives:
            msg = {**base, **extra}
            with self.subTest(positive=extra["content"]):
                self.assertTrue(is_pr_link_request(self.config, msg))

        negatives = [
            # Not addressed to Aria -> never proactively reply
            {"content": "link #59495"},
            {"content": "can someone link PR 59495?"},
            {"content": "https://github.com/BerriAI/litellm/pull/59495"},
            # Review or recheck intent -> stays in review routing!
            {"content": "<@100000000000000001> review #59495"},
            {"content": "<@100000000000000001> review https://github.com/BerriAI/litellm/pull/59495"},
            {"content": "<@100000000000000001> link and review #59495"},
            {"content": "<@100000000000000001> recheck #59495"},
            # Account linking, not a PR number
            {"content": "<@100000000000000001> link my github account"},
            # Bot author
            {"content": "<@100000000000000001> link #59495", "author": {"id": "400000000000000001", "bot": True}},
            # DM (empty guild_id or channel_type == 1)
            {"content": "<@100000000000000001> link #59495", "guild_id": ""},
            {"content": "<@100000000000000001> link #59495", "channel_type": 1},
            # Wrong repo URL
            {"content": "<@100000000000000001> link https://github.com/other/repo/pull/59495"},
        ]
        for extra in negatives:
            msg = {**base, **extra}
            with self.subTest(negative=extra):
                self.assertFalse(is_pr_link_request(self.config, msg))


class PrLinkHandlerAndRoutingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.config = _make_config(self.tmp.name)
        self.store = Store(Path(self.config.roles_db_path))
        self.assertIsNone(os.environ.get("ANTHROPIC_API_KEY"))
        self.assertIsNone(os.environ.get("OPENAI_API_KEY"))

    def test_handle_pr_link_request_replies_sanitizes_records_for_board_and_dedupes(self) -> None:
        posted: list[tuple[str, str, dict]] = []

        def fake_poster(channel_id: str, token: str, payload: dict) -> dict:
            posted.append((channel_id, token, payload))
            return {"id": f"91000000000000000{len(posted)}"}

        def fake_fetch(_repo: str, number: int, _token: str | None) -> dict:
            return {
                "number": number,
                "title": "Fix @everyone bug with sk-ant-secret1234567890",
                "state": "open",
                "merged": False,
                "draft": False,
                "html_url": f"https://github.com/BerriAI/litellm/pull/{number}",
            }

        message = {
            "id": "900000000000000201",
            "guild_id": self.config.discord_guild_id,
            "channel_id": "300000000000000099",
            "author": {"id": "400000000000000001", "bot": False},
            "content": "<@100000000000000001> link #59495",
        }

        result = handle_pr_link_request(
            self.config,
            self.store,
            message,
            pr_fetcher=fake_fetch,
            message_poster=fake_poster,
        )
        self.assertEqual(result["status"], "replied")
        self.assertEqual(len(posted), 1)
        channel_id, _token, payload = posted[0]
        self.assertEqual(channel_id, "300000000000000099")
        self.assertEqual(payload["allowed_mentions"], {"parse": []})
        self.assertEqual(
            payload["message_reference"],
            {"message_id": "900000000000000201", "fail_if_not_exists": False},
        )
        self.assertIn("https://github.com/BerriAI/litellm/pull/59495", payload["content"])
        self.assertIn("(open)", payload["content"])
        self.assertNotIn("@everyone", payload["content"])
        self.assertNotIn("sk-ant-secret1234567890", payload["content"])

        # Recorded in pr_link_posters with channel_id so it appears on Todo Kanban board
        posters = self.store.pr_link_posters_for_pulls(self.config.github_repository, [59495])
        self.assertEqual([row["pr_number"] for row in posters], [59495])
        self.assertEqual(posters[0]["channel_id"], "300000000000000099")
        todo = load_discord_todo(
            self.store,
            self.config.github_repository,
            github_lookup=lambda _r, n: {
                "number": n,
                "title": "Fix bug",
                "state": "open",
                "merged": False,
                "draft": False,
                "created_at": "2026-12-10T00:00:00Z",
                "login": "octocat",
                "avatar_url": "",
            },
            guild_id=self.config.discord_guild_id or "",
        )
        self.assertEqual([item["pr_number"] for item in todo["items"]], [59495])
        self.assertEqual(todo["items"][0]["stage"], "to_test")
        self.assertEqual(
            todo["items"][0]["discord_url"],
            f"https://discord.com/channels/{self.config.discord_guild_id}/300000000000000099/900000000000000201",
        )

        # Duplicate delivery for the same Discord message ID is ignored
        dup = handle_pr_link_request(
            self.config,
            self.store,
            message,
            pr_fetcher=fake_fetch,
            message_poster=fake_poster,
        )
        self.assertEqual(dup["status"], "ignored")
        self.assertEqual(dup["reason"], "already_replied")
        self.assertEqual(len(posted), 1)

    def test_404_not_recorded_and_transient_error_still_links(self) -> None:
        posted: list[dict] = []

        def fake_poster(_channel_id: str, _token: str, payload: dict) -> dict:
            posted.append(payload)
            return {"id": f"91000000000000010{len(posted)}"}

        def raise_404(_repo: str, _number: int, _token: str | None) -> dict:
            raise RuntimeError("HTTP 404 Not Found")

        msg_404 = {
            "id": "900000000000000202",
            "guild_id": self.config.discord_guild_id,
            "channel_id": "300000000000000099",
            "author": {"id": "400000000000000001", "bot": False},
            "content": "<@100000000000000001> link #999999",
        }
        res_404 = handle_pr_link_request(
            self.config,
            self.store,
            msg_404,
            pr_fetcher=raise_404,
            message_poster=fake_poster,
        )
        self.assertEqual(res_404["status"], "replied")
        self.assertIn("Couldn't find PR #999999", posted[0]["content"])
        self.assertEqual(self.store.all_pr_link_posters(self.config.github_repository), [])

        def raise_transient(_repo: str, _number: int, _token: str | None) -> dict:
            raise TransientAPIError("GitHub 503")

        msg_err = {
            "id": "900000000000000203",
            "guild_id": self.config.discord_guild_id,
            "channel_id": "300000000000000099",
            "author": {"id": "400000000000000001", "bot": False},
            "content": "<@100000000000000001> link #59499",
        }
        res_err = handle_pr_link_request(
            self.config,
            self.store,
            msg_err,
            pr_fetcher=raise_transient,
            message_poster=fake_poster,
        )
        self.assertEqual(res_err["status"], "replied")
        self.assertIn("https://github.com/BerriAI/litellm/pull/59499", posted[1]["content"])
        self.assertEqual(
            [row["pr_number"] for row in self.store.pr_link_posters_for_pulls(self.config.github_repository, [59499])],
            [59499],
        )

    def test_gateway_and_message_router_route_pr_link_without_breaking_review(self) -> None:
        link_msg = {
            "id": "900000000000000301",
            "guild_id": self.config.discord_guild_id,
            "channel_id": "300000000000000099",  # non-review channel
            "author": {"id": "400000000000000001", "bot": False},
            "content": "<@100000000000000001> link #59495",
        }
        decision = classify_route(self.config, "300000000000000099", link_msg)
        self.assertEqual(decision.target, ROUTE_PR_LINK)

        # Review mention still goes to review route
        review_msg = {
            "id": "900000000000000302",
            "guild_id": self.config.discord_guild_id,
            "channel_id": self.config.review_channel_ids[0],
            "author": {"id": "400000000000000001", "bot": False},
            "content": "<@100000000000000001> please review https://github.com/BerriAI/litellm/pull/59495",
        }
        self.assertEqual(
            classify_route(self.config, self.config.review_channel_ids[0], review_msg).target,
            ROUTE_PR_REVIEW,
        )

        # route_and_dispatch_message dispatches ROUTE_PR_LINK directly without Jev
        with patch("aria.core.message_router.handle_pr_link_request") as mock_handle:
            dispatched = route_and_dispatch_message(
                self.config,
                self.store,
                "300000000000000099",
                link_msg,
            )
            self.assertEqual(dispatched.target, ROUTE_PR_LINK)
            mock_handle.assert_called_once()

        # Gateway dispatcher handles it in any guild text channel and thread
        started: list[str] = []

        def fake_starter(_fn, _args, label: str) -> None:
            started.append(label)

        handled_kind = _dispatch_gateway_message(
            self.config,
            self.store,
            link_msg,
            is_thread=False,
            channel_type=0,
            worker_starter=fake_starter,
        )
        self.assertEqual(handled_kind, "pr-link")
        self.assertEqual(started, ["pr-link"])

    def test_link_pr_slash_command_registered_and_executes(self) -> None:
        cmd_names = [cmd["name"] for cmd in commands_for_guild(self.config)]
        self.assertIn("link-pr", cmd_names)

        spawned_args: list[tuple] = []

        def capture_thread(*_args, target=None, args=(), **_kwargs):
            spawned_args.append((target, args))

            class _DummyThread:
                def start(self) -> None:
                    pass

            return _DummyThread()

        interaction = {
            "id": "900000000000000401",
            "application_id": self.config.discord_application_id,
            "type": 2,
            "token": "interaction-token-1",
            "guild_id": self.config.discord_guild_id,
            "channel_id": "300000000000000099",
            "member": {"user": {"id": "400000000000000001"}},
            "data": {
                "name": "link-pr",
                "options": [{"name": "pr", "value": "#59495"}],
            },
        }
        with patch("aria.core.interactions.threading.Thread", side_effect=capture_thread):
            response = handle_interaction(self.config, self.store, interaction)

        # Public deferred response (type 5, no ephemeral flag)
        self.assertEqual(response, {"type": 5, "data": {}})
        self.assertEqual(len(spawned_args), 1)

        edited: list[tuple[str, str, dict]] = []
        with patch("aria.core.interactions.edit_original_interaction", side_effect=lambda a, t, p: edited.append((a, t, p))):
            _finish_link_pr(
                self.config,
                self.store,
                "interaction-token-1",
                self.config.discord_application_id or "",
                [59495],
                discord_id="400000000000000001",
                interaction_id="900000000000000401",
                channel_id="300000000000000099",
                raw_input="#59495",
                pr_fetcher=lambda _r, n, _t: {
                    "number": n,
                    "title": "Improve retries",
                    "state": "open",
                    "merged": False,
                    "draft": False,
                },
            )

        self.assertEqual(len(edited), 1)
        _app_id, _tok, edit_payload = edited[0]
        self.assertIn("https://github.com/BerriAI/litellm/pull/59495", edit_payload["content"])
        self.assertIn("Improve retries", edit_payload["content"])
        self.assertEqual(edit_payload["allowed_mentions"], {"parse": []})
        # Recorded in pr_link_posters so it shows on Todo board
        self.assertEqual(
            [row["pr_number"] for row in self.store.pr_link_posters_for_pulls(self.config.github_repository, [59495])],
            [59495],
        )

        # Invalid PR input returns ephemeral error without spawning a thread
        bad_interaction = {
            **interaction,
            "id": "900000000000000402",
            "data": {"name": "link-pr", "options": [{"name": "pr", "value": "not-a-pr"}]},
        }
        bad_resp = handle_interaction(self.config, self.store, bad_interaction)
        self.assertEqual(bad_resp["type"], 4)
        self.assertEqual(bad_resp["data"]["flags"], 64)

    def test_format_pr_link_reply_formats_state_and_sanitizes(self) -> None:
        text = format_pr_link_reply(
            "BerriAI/litellm",
            [
                {
                    "number": 59495,
                    "url": "https://github.com/BerriAI/litellm/pull/59495",
                    "status": "found",
                    "title": "Support Claude fast @here",
                    "state": "draft",
                }
            ],
        )
        self.assertIn("https://github.com/BerriAI/litellm/pull/59495", text)
        self.assertIn("(draft)", text)
        self.assertNotIn("@here", text)


if __name__ == "__main__":
    unittest.main()
