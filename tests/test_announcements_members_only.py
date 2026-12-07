"""Tests verifying Discord announcements credit only current guild members by mention."""

from __future__ import annotations

import re
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from aria.core.config import Config, get_config
from aria.core.interactions import _finish_merged_preview
from aria.core.schedule import new_window
from aria.core.state import load_state
from aria.core.store import Store
from aria.engagement import poller
from aria.engagement.matcher import DiscordMemberInfo, reset_guild_members_cache
from aria.engagement.rewards import announce_pending_role_grants
from aria.engagement.weekly import (
    SUPPRESS_EMBEDS_FLAG,
    WEEKLY_HEADER,
    build_weekly_report,
    chunk_mention_user_ids,
    post_weekly_if_due,
    reset_org_members_cache,
    reset_weekly_scheduler_state,
    run_weekly_repost_once,
    weekly_chunks,
    weekly_repost_marker_path,
)

_GITHUB_PROFILE_LINK = re.compile(r"https://github\.com/[A-Za-z0-9_-]+(?=[>\)\s]|$)")


def _search_item(
    number: int,
    login: str,
    user_id: int,
    *,
    title: str | None = None,
    association: str = "CONTRIBUTOR",
    merged_at: str = "2026-12-03T18:00:00Z",
) -> dict:
    return {
        "number": number,
        "title": title or f"feat: change {number}",
        "html_url": f"https://github.com/BerriAI/litellm/pull/{number}",
        "user": {"login": login, "type": "User", "id": user_id},
        "author_association": association,
        "closed_at": merged_at,
        "pull_request": {"merged_at": merged_at},
    }


def _make_guild(members: list[DiscordMemberInfo], channel_id: int = 1175143623420035123):
    return SimpleNamespace(
        id=333444555666777888,
        members=[
            SimpleNamespace(
                id=int(m.discord_id),
                name=m.username,
                global_name=m.display_name or m.username,
                display_name=m.display_name or m.username,
                nick=None,
                bot=False,
            )
            for m in members
        ],
        chunked=True,
        channels=[SimpleNamespace(id=channel_id, name="announcements", type=0)],
    )


class AnnouncementsMembersOnlyTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_org_members_cache()
        reset_guild_members_cache()
        reset_weekly_scheduler_state()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.db_path = str(Path(self.temp.name) / ".data" / "roles.db")
        self.store = Store(self.db_path)
        self.addCleanup(self.store.close)
        self.channel_id = "1175143623420035123"
        self.friday = datetime(2026, 12, 4, 20, 30, tzinfo=timezone.utc)  # Fri 3:30 PM Toronto

    def tearDown(self) -> None:
        reset_org_members_cache()
        reset_guild_members_cache()
        reset_weekly_scheduler_state()

    def _config(self, **overrides) -> Config:
        kwargs = {
            "discord_token": "discord-token",
            "contributions_channel_id": "123456789012345678",
            "announcements_channel_id": self.channel_id,
            "discord_guild_id": "333444555666777888",
            "discord_application_id": "444555666777888999",
            "roles_db_path": self.db_path,
            "merged_weekly_enabled": True,
            "merged_weekday": 4,
            "merged_time": "10:00",
            "merged_timezone": "America/Toronto",
            "discord_members_intent": True,
        }
        kwargs.update(overrides)
        return Config(**kwargs)

    def test_weekly_credits_only_current_guild_members_by_mention_and_omits_non_members(self) -> None:
        # Guild contains 4 active members (via config_map, link_store, sqlite match, exact login + coauthor).
        # Departed members (still in config_map / link_store / sqlite) and unmatched outsiders are NOT in guild.
        guild_members = [
            DiscordMemberInfo("100000000000000001", username="mapped_member", display_name="Mapped Member"),
            DiscordMemberInfo("100000000000000002", username="linked_member", display_name="Linked Member"),
            DiscordMemberInfo("100000000000000003", username="cached_member", display_name="Cached Member"),
            DiscordMemberInfo("100000000000000004", username="exact-member", display_name="Exact Member"),
            DiscordMemberInfo("100000000000000005", username="coauthor-member", display_name="Coauthor Member"),
        ]
        guild = _make_guild(guild_members)

        # Roles DB links & cached matches: one active member and one departed non-member each.
        self.store.link_account("100000000000000002", "gh-linked-in", 202, "2026-12-01T00:00:00+00:00")
        self.store.link_account("900000000000000002", "gh-linked-left", 902, "2026-11-01T00:00:00+00:00")
        self.store.save_confirmed_match(
            "gh-cached-in", "100000000000000003", method="exact_login", confidence=1.0, matched_at="2026-12-02T00:00:00+00:00"
        )
        self.store.save_confirmed_match(
            "gh-cached-left", "900000000000000003", method="exact_login", confidence=1.0, matched_at="2026-12-02T00:00:00+00:00"
        )

        cfg = self._config(
            github_discord_map={
                "gh-mapped-in": "100000000000000001",
                "gh-mapped-left": "900000000000000001",
            },
            weekly_repost_once="2026-W49",
        )

        items = [
            _search_item(50001, "gh-mapped-in", 201, title="feat: mapped member change"),
            _search_item(50002, "gh-linked-in", 202, title="feat: linked member change"),
            _search_item(50003, "gh-cached-in", 203, title="feat: cached member change"),
            _search_item(50004, "exact-member", 204, title="feat: exact member change"),
            _search_item(50005, "gh-mapped-left", 901, title="feat: departed mapped user"),
            _search_item(50006, "gh-linked-left", 902, title="feat: departed linked user"),
            _search_item(50007, "gh-cached-left", 903, title="feat: departed cached user"),
            _search_item(50008, "total-outsider", 904, title="feat: outsider never in discord"),
            _search_item(50009, "staff-berri", 999, title="fix: staff pr with coauthors", association="MEMBER"),
        ]

        def fake_gh(url: str, _token=None, **_kw):
            if "/orgs/" in url:
                return []
            if "/search/issues" in url:
                if "author%3A" in url:
                    return {"total_count": 3}
                return {"items": items}
            if url.endswith("/pulls/50009"):
                return {
                    "number": 50009,
                    "body": (
                        "Co-authored-by: Coauthor Member <205+coauthor-member@users.noreply.github.com>\n"
                        "Co-authored-by: Outsider Co <905+outsider-coauthor@users.noreply.github.com>\n"
                    ),
                    "merge_commit_sha": None,
                }
            if "/pulls/" in url and "/commits" not in url:
                return {"number": 50001, "body": "", "merge_commit_sha": None}
            if "/commits" in url:
                return []
            if "/users/" in url:
                return {"login": url.rsplit("/users/", 1)[1], "name": ""}
            return {}

        posted_weekly: list[tuple[str, dict]] = []
        with mock.patch("aria.engagement.weekly.github_get_json", side_effect=fake_gh), \
                mock.patch("aria.engagement.matcher.search_guild_messages", return_value={"messages": []}):
            result = post_weekly_if_due(
                cfg,
                self.store,
                self.friday,
                post=lambda ch, _tok, msg: posted_weekly.append((ch, msg)),
                guild=guild,
                messages_fetcher=lambda *_a, **_k: [],
            )

        self.assertIsNotNone(result)
        self.assertEqual(len(posted_weekly), 1)
        payload = posted_weekly[0][1]
        content = payload["content"]
        self.assertEqual(payload["flags"], SUPPRESS_EMBEDS_FLAG)

        # Every active Discord guild member is credited strictly by <@id> mention.
        expected_ids = {
            "100000000000000001",
            "100000000000000002",
            "100000000000000003",
            "100000000000000004",
            "100000000000000005",
        }
        for uid in expected_ids:
            self.assertIn(f"<@{uid}>", content)
        self.assertEqual(set(payload["allowed_mentions"]["users"]), expected_ids)
        self.assertEqual(payload["allowed_mentions"]["parse"], [])

        # Departed members & outsiders are omitted completely — no mentions, no names, no GitHub profile links.
        for non_member in (
            "gh-mapped-left",
            "gh-linked-left",
            "gh-cached-left",
            "total-outsider",
            "outsider-coauthor",
            "900000000000000001",
            "900000000000000002",
            "900000000000000003",
        ):
            self.assertNotIn(non_member, content)
        self.assertEqual(_GITHUB_PROFILE_LINK.findall(content), [])

        # Weekly repost path produces the exact same members-only output.
        reset_weekly_scheduler_state()
        marker = weekly_repost_marker_path(cfg, self.store, "2026-W49")
        marker.unlink(missing_ok=True)
        posted_repost: list[tuple[str, dict]] = []
        with mock.patch("aria.engagement.weekly.github_get_json", side_effect=fake_gh), \
                mock.patch("aria.engagement.matcher.search_guild_messages", return_value={"messages": []}):
            repost_res = run_weekly_repost_once(
                cfg,
                self.store,
                self.friday,
                post=lambda ch, _tok, msg: posted_repost.append((ch, msg)),
                guild=guild,
            )
        self.assertIsNotNone(repost_res)
        self.assertEqual(len(posted_repost), 1)
        repost_content = posted_repost[0][1]["content"]
        self.assertEqual(set(posted_repost[0][1]["allowed_mentions"]["users"]), expected_ids)
        self.assertEqual(_GITHUB_PROFILE_LINK.findall(repost_content), [])
        self.assertNotIn("total-outsider", repost_content)
        self.assertNotIn("gh-mapped-left", repost_content)

    def test_all_non_member_week_handled_gracefully_across_weekly_repost_preview_and_poller(self) -> None:
        guild = _make_guild([DiscordMemberInfo("111111111111111111", username="unrelated-member", display_name="Other")])
        cfg = self._config(weekly_repost_once="2026-W49")
        items = [
            _search_item(61001, "outsider-one", 801, association="FIRST_TIME_CONTRIBUTOR"),
            _search_item(61002, "outsider-two", 802, association="CONTRIBUTOR"),
        ]

        def fake_gh(url: str, _token=None, **_kw):
            if "/orgs/" in url:
                return []
            if "/search/issues" in url:
                return {"items": items}
            if "/pulls/" in url and "/commits" not in url:
                return {"number": 61001, "body": "", "merge_commit_sha": None}
            if "/commits" in url:
                return []
            if "/users/" in url:
                return {"login": url.rsplit("/users/", 1)[1], "name": ""}
            return {}

        with mock.patch("aria.engagement.weekly.github_get_json", side_effect=fake_gh), \
                mock.patch("aria.engagement.matcher.search_guild_messages", return_value={"messages": []}):
            report = build_weekly_report(cfg, self.store, self.friday, guild=guild)
        self.assertEqual(report.matched_count, 0)
        self.assertEqual(report.skipped_count, 2)
        self.assertEqual(report.total_contributors, 2)
        self.assertEqual(len(report.chunks), 1)
        self.assertIn("no discord-matched community pull requests merged since", report.chunks[0])
        self.assertNotIn(WEEKLY_HEADER, report.chunks[0])
        self.assertNotIn("outsider-one", report.chunks[0])
        self.assertNotIn("outsider-two", report.chunks[0])
        self.assertEqual(_GITHUB_PROFILE_LINK.findall(report.chunks[0]), [])

        # Scheduled weekly post skips cleanly without posting GitHub links.
        posted_sched: list[tuple[str, dict]] = []
        with mock.patch("aria.engagement.weekly.github_get_json", side_effect=fake_gh), \
                mock.patch("aria.engagement.matcher.search_guild_messages", return_value={"messages": []}):
            res_sched = post_weekly_if_due(
                cfg,
                self.store,
                self.friday,
                post=lambda ch, _tok, msg: posted_sched.append((ch, msg)),
                guild=guild,
                messages_fetcher=lambda *_a, **_k: [],
            )
        self.assertIsNone(res_sched)
        self.assertEqual(posted_sched, [])

        # Weekly repost skips cleanly without posting GitHub links or writing marker.
        reset_weekly_scheduler_state()
        posted_repost: list[tuple[str, dict]] = []
        with mock.patch("aria.engagement.weekly.github_get_json", side_effect=fake_gh), \
                mock.patch("aria.engagement.matcher.search_guild_messages", return_value={"messages": []}):
            res_repost = run_weekly_repost_once(
                cfg,
                self.store,
                self.friday,
                post=lambda ch, _tok, msg: posted_repost.append((ch, msg)),
                guild=guild,
            )
        self.assertIsNone(res_repost)
        self.assertEqual(posted_repost, [])
        self.assertFalse(weekly_repost_marker_path(cfg, self.store, "2026-W49").exists())

        # /merged-this-week preview responds gracefully with diagnostics and zero GitHub profile links.
        edits: list[tuple] = []
        with mock.patch("aria.engagement.weekly.github_get_json", side_effect=fake_gh), \
                mock.patch("aria.engagement.matcher.search_guild_messages", return_value={"messages": []}), \
                mock.patch("aria.core.interactions.edit_original_interaction", side_effect=lambda *a: edits.append(a)):
            _finish_merged_preview(cfg, self.store, "interaction-tok", "444555666777888999", guild=guild, now=self.friday)
        self.assertEqual(len(edits), 1)
        preview_content = edits[0][2]["content"]
        self.assertIn("no discord-matched community pull requests merged since", preview_content)
        self.assertNotIn("outsider-one", preview_content)
        self.assertEqual(_GITHUB_PROFILE_LINK.findall(preview_content), [])

        # Legacy poller path also omits non-members and emits zero messages when none are matched.
        poller_cfg = self._config(state_file=str(Path(self.temp.name) / "state.json"))
        state = load_state(poller_cfg)
        state["weekly"] = new_window(poller_cfg, self.friday)
        batches = poller.build_announcements(
            poller_cfg,
            state,
            [
                {"github_login": "outsider-one", "discord_id": None, "pr_numbers": ["61001"]},
                {"github_login": "departed-user", "discord_id": "999999999999999999", "pr_numbers": ["61002"]},
            ],
            present_member_ids=frozenset({"111111111111111111"}),
        )
        self.assertEqual(batches, [])

    def test_role_announcements_only_announce_present_members_and_default_disabled(self) -> None:
        # Verify ROLES_ANNOUNCE_ENABLED default remains False.
        default_cfg = get_config({
            "DISCORD_BOT_TOKEN": "tok",
            "OSS_CONTRIBUTIONS_CHANNEL_ID": "123",
            "ANNOUNCEMENTS_CHANNEL_ID": "456",
            "CONTRIBUTOR_ROLES_ENABLED": "true",
            "DISCORD_GUILD_ID": "333",
            "ROLE_CONTRIBUTOR_ID": "701",
            "ROLE_OSS_CHAMPION_ID": "702",
            "ROLE_AGENT_BUILDER_ID": "703",
            "ROLE_PROVIDER_WIZARD_ID": "704",
        })
        self.assertFalse(default_cfg.roles_announce_enabled)

        # When ROLES_ANNOUNCE_ENABLED=true, departed members are omitted from batched role announcements.
        cfg_on = self._config(
            contributor_roles_enabled=True,
            roles_announce_enabled=True,
            role_announcements_channel_id="555555555555555555",
        )
        now_iso = "2026-12-04T20:00:00+00:00"
        self.store.record_grant("100000000000000001", "contributor", "Contributor", now_iso)
        self.store.record_grant("900000000000000001", "contributor", "Contributor", now_iso)

        posted: list[tuple[str, dict]] = []
        chunks_posted = announce_pending_role_grants(
            cfg_on,
            self.store,
            now=self.friday,
            post=lambda ch, _tok, msg: posted.append((ch, msg)),
            present_member_ids=frozenset({"100000000000000001"}),
        )
        self.assertEqual(chunks_posted, 1)
        self.assertEqual(len(posted), 1)
        msg = posted[0][1]
        self.assertIn("<@100000000000000001>", msg["content"])
        self.assertNotIn("900000000000000001", msg["content"])
        self.assertEqual(msg["allowed_mentions"], {"parse": [], "users": ["100000000000000001"]})
        self.assertEqual(self.store.all_unannounced_grants(), [])

    def test_weekly_chunks_respects_100_mention_and_char_limits(self) -> None:
        groups = [
            {
                "login": f"member-{i:03d}",
                "discord_id": str(100000000000000000 + i),
                "first_time": False,
                "pulls": [{"number": i, "title": "fix", "url": ""}],
            }
            for i in range(1, 131)
        ] + [
            {
                "login": "non-member-ignored",
                "discord_id": None,
                "first_time": True,
                "pulls": [{"number": 9999, "title": "ignored", "url": "https://github.com/BerriAI/litellm/pull/9999"}],
            }
        ]
        # High char limit forces splitting strictly on Discord's 100-user allowed_mentions cap.
        chunks = weekly_chunks(groups, since=datetime(2026, 11, 27, tzinfo=timezone.utc), limit=50_000)
        self.assertEqual(len(chunks), 2)
        all_mentions: list[str] = []
        for chunk in chunks:
            uids = chunk_mention_user_ids(chunk)
            self.assertLessEqual(len(uids), 100)
            all_mentions.extend(uids)
            self.assertNotIn("non-member-ignored", chunk)
            self.assertEqual(_GITHUB_PROFILE_LINK.findall(chunk), [])
        self.assertEqual(len(set(all_mentions)), 130)

        # Default 1900-char limit splits cleanly under Discord's 2000-char cap.
        default_chunks = weekly_chunks(groups, since=datetime(2026, 11, 27, tzinfo=timezone.utc))
        for chunk in default_chunks:
            self.assertLessEqual(len(chunk.encode("utf-16-le")) // 2, 1900)
            self.assertLessEqual(len(chunk_mention_user_ids(chunk)), 100)

    def test_rest_member_list_is_cached_and_not_fetched_repeatedly(self) -> None:
        cfg = self._config(github_discord_map={"gh-mapped-in": "100000000000000001"})
        items = [_search_item(62001, "gh-mapped-in", 201)]
        rest_calls = {"n": 0}

        def fake_fetch_members(_guild_id: str, _token: str):
            rest_calls["n"] += 1
            return [{"user": {"id": "100000000000000001", "username": "mapped_member", "bot": False}}]

        def fake_gh(url: str, _token=None, **_kw):
            if "/orgs/" in url:
                return []
            if "/search/issues" in url:
                if "author%3A" in url:
                    return {"total_count": 3}
                return {"items": items}
            if "/pulls/" in url and "/commits" not in url:
                return {"number": 62001, "body": "", "merge_commit_sha": None}
            if "/commits" in url:
                return []
            return {}

        with mock.patch("aria.engagement.weekly.github_get_json", side_effect=fake_gh), \
                mock.patch("aria.engagement.matcher.fetch_guild_members", side_effect=fake_fetch_members):
            r1 = build_weekly_report(cfg, self.store, self.friday, guild=None)
            r2 = build_weekly_report(cfg, self.store, self.friday, guild=None)

        self.assertEqual(r1.matched_count, 1)
        self.assertEqual(r2.matched_count, 1)
        self.assertEqual(rest_calls["n"], 1)


if __name__ == "__main__":
    unittest.main()
