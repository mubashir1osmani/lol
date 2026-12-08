"""Offline tests for weekly report bounded memory, W49 windowing, and mid-build crash safety."""

from __future__ import annotations

import gc
import json
import random
import re
import tempfile
import tracemalloc
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from aria.core import api as core_api
from aria.core.config import Config
from aria.core.store import Store
from aria.engagement.coauthors import expand_rows_with_coauthors_with_status
from aria.engagement.matcher import (
    MAX_FUZZY_CANDIDATES_TO_SCORE,
    DiscordMemberInfo,
    GitHubAuthorProfile,
    _MemberIndex,
    score_author_against_members,
)
from aria.engagement.weekly import (
    WEEKLY_HEADER,
    build_weekly_report,
    post_weekly_if_due,
    reset_org_members_cache,
    reset_weekly_scheduler_state,
    run_weekly_repost_once,
    scheduled_week_moment,
    weekly_repost_marker_path,
    weekly_repost_window,
)


def _synthetic_members(count: int, seed: int = 42) -> list[DiscordMemberInfo]:
    rng = random.Random(seed)
    words = (
        "dev", "code", "ai", "ml", "cloud", "rust", "py", "llm", "data", "eng",
        "ops", "bot", "net", "app", "lab", "io", "hq", "pro", "max", "alex",
        "sam", "chris", "jordan", "taylor", "morgan", "casey", "riley", "quinn",
    )
    members: list[DiscordMemberInfo] = []
    for i in range(count):
        w1 = words[rng.randrange(len(words))]
        w2 = words[rng.randrange(len(words))]
        uname = f"{w1}_{w2}_{i}"
        gname = f"{w1.title()} {w2.title()} {i}"
        nick = f"{w1}-{i}" if i % 3 == 0 else ""
        members.append(
            DiscordMemberInfo(
                discord_id=str(100000000000000000 + i),
                username=uname,
                global_name=gname,
                nick=nick,
                display_name=nick or gname,
            )
        )
    return members


class WeeklyMemoryBoundsTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_org_members_cache()
        reset_weekly_scheduler_state()

    def test_coauthor_graphql_streams_batches_with_bounded_peak_memory(self) -> None:
        rows = [
            {
                "number": 20000 + i,
                "title": f"feat: update {i}",
                "url": f"https://github.com/BerriAI/litellm/pull/{20000 + i}",
                "login": f"staff-{i % 10}",
                "type": "User",
                "user_id": 1000 + (i % 10),
                "author_association": "MEMBER",
                "closed_at": "2026-12-03T12:00:00Z",
            }
            for i in range(900)
        ]
        big_body = "PR summary\n" + ("x" * 12000) + "\nCo-authored-by: Contrib <contrib0@example.com>\n"
        commit_nodes = [
            {
                "commit": {
                    "message": f"commit {j}\n" + ("y" * 500),
                    "authors": {
                        "nodes": [
                            {
                                "email": f"contrib{j}@example.com",
                                "user": {"login": f"contrib-{j}", "databaseId": 5000 + j},
                            }
                        ]
                    },
                }
            }
            for j in range(20)
        ]

        def fake_graphql(_token, query, _variables=None):
            pairs = re.findall(r"(p\d+):\s*pullRequest\(number:\s*(\d+)\)", query)
            raw = json.dumps({
                "data": {
                    "repository": {
                        alias: {
                            "body": big_body,
                            "mergeCommit": {"message": f"Merge #{n}\n" + ("z" * 400)},
                            "commits": {"totalCount": 20, "nodes": commit_nodes},
                        }
                        for alias, n in pairs
                    }
                }
            })
            return json.loads(raw)

        gc.collect()
        tracemalloc.start()
        try:
            expanded, rate_limited = expand_rows_with_coauthors_with_status(
                rows,
                "BerriAI/litellm",
                "ghp_test",
                getter=lambda _u, _t, **_k: {},
                graphql_caller=fake_graphql,
                maintainers=tuple(f"staff-{i}" for i in range(10)),
            )
            _curr, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        self.assertFalse(rate_limited)
        # 900 original PRs + 900 co-author rows (1 per PR).
        self.assertEqual(len(expanded), 1800)
        self.assertEqual(sum(1 for r in expanded if r.get("is_coauthor")), 900)
        # Previously ~30 MB peak when buffering all PR bodies + commits upfront; streaming keeps it well under 8 MB.
        self.assertLess(peak, 8 * 1024 * 1024, f"co-author peak {peak / 1e6:.2f} MB exceeded 8 MB bound")

    def test_member_index_and_fuzzy_scoring_avoid_quadratic_work_and_stay_bounded(self) -> None:
        members = _synthetic_members(7000, seed=7)
        # Plant an exact match, a long typo match, and a short 4-char typo match.
        members[10] = DiscordMemberInfo(
            discord_id="200000000000000010",
            username="exact-hero",
            global_name="Exact Hero",
            display_name="Exact Hero",
        )
        members[20] = DiscordMemberInfo(
            discord_id="200000000000000020",
            username="zephyrquark",
            global_name="Zephyr Quark",
            display_name="Zephyr Quark",
        )
        members[30] = DiscordMemberInfo(
            discord_id="200000000000000030",
            username="kile",
            global_name="Kile Rivera",
            display_name="Kile Rivera",
        )

        gc.collect()
        tracemalloc.start()
        try:
            index = _MemberIndex(members)
            idx_curr, idx_peak = tracemalloc.get_traced_memory()

            # Exact login lookup succeeds in O(1).
            strong_exact, _ = score_author_against_members(
                GitHubAuthorProfile(login="exact-hero", name="Exact Hero"),
                members,
                member_index=index,
            )
            self.assertIsNotNone(strong_exact)
            self.assertEqual(strong_exact[0].discord_id, "200000000000000010")

            # Long handle 1-char typo still appears in fuzzy candidates.
            _strong_long, cands_long = score_author_against_members(
                GitHubAuthorProfile(login="zephyrqvark", name="Zephyr Quark"),
                members,
                member_index=index,
            )
            self.assertTrue(any(c.member.discord_id == "200000000000000020" for c in cands_long))

            # Short 4-char handle 1-char middle typo still appears in fuzzy candidates.
            _strong_short, cands_short = score_author_against_members(
                GitHubAuthorProfile(login="kyle", name="Kyle Rivera"),
                members,
                member_index=index,
            )
            self.assertTrue(any(c.member.discord_id == "200000000000000030" for c in cands_short))

            # Unmatched authors must NEVER scan O(m) members in fuzzy fallback.
            from aria.engagement import matcher as matcher_mod

            orig_member_tokens = matcher_mod._member_tokens
            token_calls = 0

            def counting_tokens(member):
                nonlocal token_calls
                token_calls += 1
                return orig_member_tokens(member)

            unmatched_profiles = [
                GitHubAuthorProfile(
                    login=f"unmatched-dev-{k}",
                    name=f"Unmatched Dev {k}",
                    commit_names=(f"Unmatched Dev {k}",),
                    email_locals=(f"unmatched{k}",),
                )
                for k in range(20)
            ]
            with mock.patch.object(matcher_mod, "_member_tokens", side_effect=counting_tokens):
                for profile in unmatched_profiles:
                    score_author_against_members(profile, members, member_index=index)

            _sc_curr, sc_peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        # Previously _MemberIndex(7000) used ~16-22 MB and scored ~6500+ members per author.
        self.assertLess(idx_curr, 8 * 1024 * 1024, f"_MemberIndex(7000) used {idx_curr / 1e6:.2f} MB")
        self.assertLess(idx_peak, 9 * 1024 * 1024, f"_MemberIndex(7000) peaked at {idx_peak / 1e6:.2f} MB")
        self.assertLess(sc_peak, 10 * 1024 * 1024, f"scoring peaked at {sc_peak / 1e6:.2f} MB")
        # Each author scores at most MAX_FUZZY_CANDIDATES_TO_SCORE (+ small exact/initial hits), never 7000.
        max_allowed_calls = len(unmatched_profiles) * (MAX_FUZZY_CANDIDATES_TO_SCORE + 50)
        self.assertLess(
            token_calls,
            max_allowed_calls,
            f"fuzzy scoring inspected {token_calls} members across {len(unmatched_profiles)} authors (O(n*m) regression)",
        )

    def test_full_weekly_report_900_prs_7000_members_bounded_memory(self) -> None:
        members = _synthetic_members(7000, seed=99)
        for i in range(20):
            members[i] = DiscordMemberInfo(
                discord_id=str(200000000000000000 + i),
                username=f"community-dev-{i}",
                global_name=f"Community Dev {i}",
                display_name=f"Community Dev {i}",
            )

        search_items = []
        for i in range(680):
            if i < 140:
                login = f"community-dev-{i % 34}"
                assoc = "CONTRIBUTOR"
                uid = 50000 + (i % 34)
            else:
                login = f"staff-{i % 15}"
                assoc = "MEMBER"
                uid = 90000 + (i % 15)
            search_items.append({
                "number": 30000 + i,
                "title": f"feat(router): improve feature {i}",
                "html_url": f"https://github.com/BerriAI/litellm/pull/{30000 + i}",
                "user": {"login": login, "type": "User", "id": uid},
                "author_association": assoc,
                "closed_at": "2026-12-03T12:00:00Z",
                "pull_request": {"merged_at": "2026-12-03T12:00:00Z"},
                "body": "PR description " + ("B" * 4000),
            })

        def fake_get(url: str, _token=None, **_kw):
            if "/orgs/" in url:
                return []
            if "/search/issues" in url:
                if "author%3A" in url:
                    return {"total_count": 5}
                if "2026-12-03" in url:
                    match = re.search(r"&page=(\d+)", url)
                    page = int(match.group(1)) if match else 1
                    start = (page - 1) * 100
                    return json.loads(json.dumps({"total_count": len(search_items), "items": search_items[start: start + 100]}))
                return {"total_count": 0, "items": []}
            return {}

        def fake_gql(_token, query, variables=None):
            if "pullRequest(number:" in query:
                pairs = re.findall(r"(p\d+):\s*pullRequest\(number:\s*(\d+)\)", query)
                repo_nodes = {}
                for alias, n_str in pairs:
                    i = int(n_str) - 30000
                    co_line = (
                        f"\nCo-authored-by: CoDev <{70000 + (i % 20)}+coauthor-dev-{i % 20}@users.noreply.github.com>\n"
                        if (140 <= i < 360)
                        else ""
                    )
                    repo_nodes[alias] = {
                        "body": ("D" * 6000) + co_line,
                        "mergeCommit": {"message": f"Merge #{n_str}"},
                        "commits": {"totalCount": 1, "nodes": []},
                    }
                return json.loads(json.dumps({"data": {"repository": repo_nodes}}))
            if variables and any(k.startswith("l") for k in variables):
                data = {}
                for k, lg in variables.items():
                    if k.startswith("l") and k[1:].isdigit():
                        idx = k[1:]
                        data[f"u{idx}"] = {
                            "login": lg,
                            "name": lg.replace("-", " ").title(),
                            "bio": "",
                            "company": "",
                            "websiteUrl": "",
                            "twitterUsername": "",
                            "email": "",
                            "socialAccounts": {"nodes": []},
                            "profileRepo": None,
                        }
                return {"data": data}
            return {"data": {"repository": {}}}

        cfg = Config(
            "discord-token",
            "123456789012345678",
            "1175143623420035123",
            discord_guild_id="333444555666777888",
            github_token="ghp_test",
            maintainer_logins=tuple(f"staff-{i}" for i in range(15)),
        )
        store = Store(":memory:")
        self.addCleanup(store.close)

        gc.collect()
        tracemalloc.start()
        try:
            with mock.patch("aria.engagement.weekly.github_get_json", side_effect=fake_get), \
                    mock.patch("aria.engagement.matcher.search_guild_messages", return_value={"messages": []}):
                report = build_weekly_report(
                    cfg,
                    store,
                    datetime(2026, 12, 4, 15, 0, tzinfo=timezone.utc),
                    members=members,
                    graphql_caller=fake_gql,
                    deadline_seconds=None,
                )
            _curr, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        self.assertEqual(report.total_contributors, 54)
        self.assertEqual(report.matched_count, 20)
        self.assertEqual(report.skipped_count, 34)
        joined = "\n".join(report.chunks)
        self.assertIn("<@200000000000000000>", joined)
        self.assertNotIn("coauthor-dev-0", joined)
        self.assertNotIn("https://github.com/coauthor-dev-0", joined)
        self.assertLess(peak, 16 * 1024 * 1024, f"full weekly report peak {peak / 1e6:.2f} MB exceeded 16 MB bound")

    def test_conditional_cache_evicts_and_stays_bounded(self) -> None:
        core_api._conditional_cache.clear()
        self.addCleanup(core_api._conditional_cache.clear)

        # Oversized single item is not cached.
        huge = b"x" * (core_api._CONDITIONAL_CACHE_MAX_ITEM_BYTES + 1)
        with mock.patch("aria.core.api._http", return_value=(200, {"ETag": '"e0"'}, huge)):
            core_api.conditional_get("https://example.test/huge", {})
        self.assertEqual(len(core_api._conditional_cache), 0)

        # Entry count and total byte budgets are enforced via LRU eviction.
        payload = b"a" * (200 * 1024)  # 200 KiB each -> max 20 fit in 4 MiB
        counter = {"n": 0}

        def fake_http(_req):
            counter["n"] += 1
            return (200, {"ETag": f'"e{counter["n"]}"'}, payload)

        with mock.patch("aria.core.api._http", side_effect=fake_http):
            for i in range(80):
                core_api.conditional_get(f"https://example.test/{i}", {})

        self.assertLessEqual(len(core_api._conditional_cache), core_api._CONDITIONAL_CACHE_MAX_ENTRIES)
        total_bytes = sum(len(body) for _etag, body in core_api._conditional_cache.values())
        self.assertLessEqual(total_bytes, core_api._CONDITIONAL_CACHE_MAX_BYTES)
        self.assertIn("https://example.test/79", core_api._conditional_cache)
        self.assertNotIn("https://example.test/0", core_api._conditional_cache)


class WeeklyRepostWindowAndCrashSafetyTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_org_members_cache()
        reset_weekly_scheduler_state()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.data_dir = Path(self.temp.name) / ".data"
        self.db_path = str(self.data_dir / "contributor_roles.db")
        self.channel_id = "1175143623420035123"
        self.guild = SimpleNamespace(
            id=333444555666777888,
            members=[
                SimpleNamespace(
                    id=200000000000000001,
                    name="alice-dev",
                    global_name="Alice Dev",
                    display_name="Alice Dev",
                    nick=None,
                    bot=False,
                ),
            ],
            chunked=True,
            channels=[SimpleNamespace(id=int(self.channel_id), name="announcements", type=0)],
        )

    def _config(self, repost_once: str | None = "2026-W49") -> Config:
        return Config(
            "discord-token",
            "123456789012345678",
            self.channel_id,
            discord_guild_id="333444555666777888",
            discord_application_id="444555666777888999",
            roles_db_path=self.db_path,
            merged_weekly_enabled=True,
            merged_weekday=4,
            merged_time="10:00",
            merged_timezone="America/Toronto",
            weekly_repost_once=repost_once,
        )

    def test_scheduled_week_moment_and_repost_window_for_w49(self) -> None:
        self.assertEqual(
            scheduled_week_moment("2026-W49", 4, "10:00", "America/Toronto"),
            datetime(2026, 12, 4, 15, 0, tzinfo=timezone.utc),
        )
        cfg = self._config("2026-W49")
        store = Store(self.db_path)
        self.addCleanup(store.close)

        # Case 1: 2026-W48 missing, stale 2026-W47 (14 days earlier) present -> must NOT inflate to 14 days!
        store.mark_merged_week("BerriAI/litellm", "2026-W47", "2026-11-20T15:00:00+00:00", via="scheduler")
        store.mark_merged_week("BerriAI/litellm", "2026-W49", "2026-12-04T20:30:27+00:00", via="scheduler")
        since, until = weekly_repost_window(cfg, store, "2026-W49", datetime(2026, 12, 4, 22, 0, tzinfo=timezone.utc))
        self.assertEqual(since, datetime(2026, 11, 27, 15, 0, tzinfo=timezone.utc))
        self.assertEqual(until, datetime(2026, 12, 4, 15, 0, tzinfo=timezone.utc))

        # Case 2: 2026-W48 present -> uses W48 posted_at as since, caps until at W49 Friday 10:00 Toronto.
        store.mark_merged_week("BerriAI/litellm", "2026-W48", "2026-11-27T20:00:00+00:00", via="scheduler")
        since2, until2 = weekly_repost_window(cfg, store, "2026-W49", datetime(2026, 12, 4, 22, 0, tzinfo=timezone.utc))
        self.assertEqual(since2, datetime(2026, 11, 27, 20, 0, tzinfo=timezone.utc))
        self.assertEqual(until2, datetime(2026, 12, 4, 15, 0, tzinfo=timezone.utc))

        # Case 3: Post-rollover Monday (2026-W50) reposting 2026-W49 -> still caps until at Dec 4 15:00Z!
        since3, until3 = weekly_repost_window(cfg, store, "2026-W49", datetime(2026, 12, 7, 15, 0, tzinfo=timezone.utc))
        self.assertEqual(since3, datetime(2026, 11, 27, 20, 0, tzinfo=timezone.utc))
        self.assertEqual(until3, datetime(2026, 12, 4, 15, 0, tzinfo=timezone.utc))

    def test_repost_once_excludes_prs_merged_after_friday_10am_toronto_cutoff(self) -> None:
        store = Store(self.db_path)
        self.addCleanup(store.close)
        store.mark_merged_week("BerriAI/litellm", "2026-W48", "2026-11-27T15:00:00+00:00", via="scheduler")
        store.mark_merged_week("BerriAI/litellm", "2026-W49", "2026-12-04T20:30:27+00:00", via="scheduler")
        cfg = self._config("2026-W49")
        repost_time = datetime(2026, 12, 4, 22, 0, tzinfo=timezone.utc)

        items = [
            {
                "number": 80001,
                "title": "feat: merged before Friday 10am Toronto",
                "html_url": "https://github.com/BerriAI/litellm/pull/80001",
                "user": {"login": "alice-dev", "type": "User", "id": 101},
                "author_association": "CONTRIBUTOR",
                "closed_at": "2026-12-04T14:30:00Z",
                "pull_request": {"merged_at": "2026-12-04T14:30:00Z"},
            },
            {
                "number": 80002,
                "title": "feat: merged Friday afternoon after cutoff",
                "html_url": "https://github.com/BerriAI/litellm/pull/80002",
                "user": {"login": "late-contrib", "type": "User", "id": 102},
                "author_association": "CONTRIBUTOR",
                "closed_at": "2026-12-04T18:00:00Z",
                "pull_request": {"merged_at": "2026-12-04T18:00:00Z"},
            },
        ]

        def fake_gh(url: str, _token=None, **_kw):
            if "/orgs/" in url:
                return []
            if "/search/issues" in url:
                if "author%3A" in url:
                    return {"total_count": 3}
                return {"items": items}
            if "/pulls/" in url and "/commits" not in url:
                return {"number": 80001, "body": "", "merge_commit_sha": None}
            if "/commits" in url:
                return []
            if "/users/" in url:
                return {"login": url.rsplit("/users/", 1)[1], "name": ""}
            return {}

        posted: list[tuple[str, dict]] = []
        with mock.patch("aria.engagement.weekly.github_get_json", side_effect=fake_gh), \
                mock.patch("aria.engagement.matcher.search_guild_messages", return_value={"messages": []}):
            result = run_weekly_repost_once(
                cfg,
                store,
                repost_time,
                post=lambda ch, _tok, msg: posted.append((ch, msg)),
                guild=self.guild,
            )

        self.assertIsNotNone(result)
        self.assertEqual(len(posted), 1)
        content = posted[0][1]["content"]
        self.assertIn("<@200000000000000001>", content)
        self.assertNotIn("late-contrib", content)

    def test_mid_build_abrupt_kill_preserves_merged_week_and_allows_safe_retry(self) -> None:
        store = Store(self.db_path)
        self.addCleanup(store.close)
        partial_today = "2026-12-04T20:30:27+00:00"
        store.mark_merged_week("BerriAI/litellm", "2026-W48", "2026-11-27T15:00:00+00:00", via="scheduler")
        store.mark_merged_week("BerriAI/litellm", "2026-W49", partial_today, via="scheduler")
        cfg = self._config("2026-W49")
        marker = weekly_repost_marker_path(cfg, store, "2026-W49")
        repost_time = datetime(2026, 12, 4, 22, 0, tzinfo=timezone.utc)

        # Simulate SIGKILL / OOM kill mid-build (SystemExit bypasses `except Exception:`).
        with mock.patch("aria.engagement.weekly.build_weekly_report", side_effect=SystemExit(137)):
            with self.assertRaises(SystemExit):
                run_weekly_repost_once(cfg, store, repost_time, post=mock.Mock(), once_per_boot=True)

        # Prior 2026-W49 row is STILL untouched in SQLite (never pre-deleted), and marker is absent.
        self.assertFalse(marker.exists())
        row = store.merged_week_info("BerriAI/litellm", "2026-W49")
        self.assertIsNotNone(row)
        self.assertEqual(row["posted_at"], partial_today)
        self.assertEqual(row["via"], "scheduler")

        # Even if WEEKLY_REPOST_ONCE is disarmed after the OOM kill, normal Friday scheduler does NOT double-post.
        reset_weekly_scheduler_state()
        cfg_disarmed = self._config(None)
        with mock.patch("aria.engagement.weekly.build_weekly_report", side_effect=AssertionError("must not post")):
            self.assertIsNone(
                post_weekly_if_due(
                    cfg_disarmed,
                    store,
                    repost_time + timedelta(minutes=5),
                    post=mock.Mock(side_effect=AssertionError("must not post")),
                    messages_fetcher=lambda *_a, **_k: [],
                )
            )

        # And a restart with WEEKLY_REPOST_ONCE=2026-W49 still posts once, updates merged_weeks, and writes marker.
        reset_weekly_scheduler_state()
        posted: list[tuple[str, dict]] = []
        from aria.engagement.weekly import WeeklyReport

        report = WeeklyReport(
            chunks=[f"{WEEKLY_HEADER}\n\n<@200000000000000001> - fix bug"],
            matched_count=1,
            skipped_count=0,
            since=datetime(2026, 11, 27, 15, 0, tzinfo=timezone.utc),
            contributor_count=1,
        )
        with mock.patch("aria.engagement.weekly.build_weekly_report", return_value=report):
            res = run_weekly_repost_once(
                cfg,
                store,
                repost_time + timedelta(minutes=10),
                post=lambda ch, _tok, msg: posted.append((ch, msg)),
                once_per_boot=True,
            )

        self.assertIsNotNone(res)
        self.assertEqual(len(posted), 1)
        self.assertTrue(marker.is_file())
        updated = store.merged_week_info("BerriAI/litellm", "2026-W49")
        self.assertIsNotNone(updated)
        self.assertEqual(updated["via"], "repost_once")


if __name__ == "__main__":
    unittest.main()
