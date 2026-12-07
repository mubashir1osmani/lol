"""Tests for complete weekly contributor crediting and no internal build deadline."""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from urllib.request import Request

from aria.core import api
from aria.core.config import Config
from aria.core.store import Store
from aria.engagement.coauthors import (
    _build_coauthor_graphql_query,
    expand_rows_with_coauthors_with_status,
)
from aria.engagement.matcher import (
    DiscordMemberInfo,
    GitHubAuthorProfile,
    _compute_attempt_signature,
    score_author_against_members,
)
from aria.engagement.weekly import (
    SUPPRESS_EMBEDS_FLAG,
    WEEKLY_BUILD_DEADLINE_SECONDS,
    WEEKLY_HEADER,
    build_weekly_report,
    chunk_mention_user_ids,
    post_weekly_if_due,
    reset_org_members_cache,
    reset_weekly_scheduler_state,
    weekly_chunks,
)


def _search_item(
    number: int,
    login: str,
    user_id: int,
    *,
    title: str | None = None,
    association: str = "CONTRIBUTOR",
) -> dict:
    return {
        "number": number,
        "title": title or f"feat: change {number}",
        "html_url": f"https://github.com/BerriAI/litellm/pull/{number}",
        "user": {"login": login, "type": "User", "id": user_id},
        "author_association": association,
        "closed_at": "2026-12-03T18:00:00Z",
    }


class WeeklyCompletenessTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_org_members_cache()
        reset_weekly_scheduler_state()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = Store(str(Path(self.temp.name) / "roles.db"))
        self.addCleanup(self.store.close)
        self.config = Config(
            "discord-token",
            "123456789012345678",
            "1175143623420035123",
            discord_guild_id="333444555666777888",
            discord_application_id="444555666777888999",
            merged_weekly_enabled=True,
            merged_weekday=4,
            merged_time="10:00",
            merged_timezone="America/Toronto",
            match_model="anthropic/claude-sonnet-4-5",
            fast_model="anthropic/claude-haiku-4-5",
            discord_members_intent=True,
        )

    def test_weekly_build_never_stops_early_past_old_90s_deadline(self) -> None:
        self.assertIsNone(WEEKLY_BUILD_DEADLINE_SECONDS)

        fake_clock = [1000.0]

        def advancing_monotonic() -> float:
            # Advance 45s per check so total simulated elapsed time far exceeds the old 90s deadline.
            fake_clock[0] += 45.0
            return fake_clock[0]

        members = [
            DiscordMemberInfo(discord_id="100000000000000001", username="alice-dev", display_name="Alice Dev"),
            DiscordMemberInfo(discord_id="100000000000000002", username="jorge_dev", display_name="Jorge G"),
            DiscordMemberInfo(discord_id="100000000000000003", username="coauthor-pal", display_name="Coauthor Pal"),
        ]
        self.store.save_member_identity_note(
            "100000000000000002",
            inferred_github_login="jorge-gbs",
            evidence=["hey I'm Jorge, working on openai custom header PR"],
            confidence=0.70,
            updated_at="2026-12-03T00:00:00+00:00",
        )
        guild = SimpleNamespace(
            id=333444555666777888,
            members=[
                SimpleNamespace(
                    id=int(m.discord_id),
                    name=m.username,
                    global_name=m.display_name,
                    display_name=m.display_name,
                    nick=None,
                    bot=False,
                )
                for m in members
            ],
            chunked=True,
            channels=[SimpleNamespace(id=1175143623420035123, name="announcements", type=0)],
        )

        search_items = [
            _search_item(60001, "alice-dev", 101, title="fix(proxy): handle timeout", association="CONTRIBUTOR"),
            _search_item(60002, "jorge-gbs", 102, title="feat(openai): add custom header", association="CONTRIBUTOR"),
            _search_item(60003, "unmatched-dev", 103, title="docs: clarify fallback config", association="CONTRIBUTOR"),
            _search_item(60004, "mateo-berri", 104, title="fix(vllm): rerank token cost", association="MEMBER"),
        ]
        coauthor_prs_checked: set[int] = set()
        first_time_checked: set[str] = set()
        llm_logins_called: list[str] = []
        summarizer_called: list[int] = []

        def fake_gh(url: str, _token=None, **_kwargs):
            if "/orgs/BerriAI/public_members" in url:
                return []
            if "/search/issues" in url:
                if "author%3A" in url:
                    login = url.split("author%3A", 1)[1].split("&", 1)[0].split("+", 1)[0]
                    first_time_checked.add(login)
                    return {"total_count": 1 if login == "unmatched-dev" else 5}
                return {"items": search_items}
            if "/pulls/60004/commits" in url:
                return []
            if url.endswith("/pulls/60004"):
                coauthor_prs_checked.add(60004)
                return {
                    "number": 60004,
                    "body": (
                        "Co-authored-by: Coauthor Pal <201+coauthor-pal@users.noreply.github.com>\n"
                        "Co-authored-by: Solo Coauthor <202+solo-coauthor@users.noreply.github.com>\n"
                    ),
                    "merge_commit_sha": None,
                }
            if "/pulls/" in url and not url.endswith("/commits") and "/commits?" not in url:
                pr_num = int(url.rsplit("/pulls/", 1)[1].split("?", 1)[0])
                coauthor_prs_checked.add(pr_num)
                return {"number": pr_num, "body": "", "merge_commit_sha": None}
            if "/commits" in url:
                return []
            if "/users/jorge-gbs" in url:
                return {"login": "jorge-gbs", "name": "Jorge GBS", "bio": "litellm contributor"}
            if "/users/" in url:
                return {"login": url.rsplit("/users/", 1)[1], "name": ""}
            return {}

        def fake_llm(model: str, messages: list[dict]) -> str:
            payload = json.loads(messages[1]["content"])
            login = payload["github_author"]["login"]
            llm_logins_called.append(login)
            if login == "jorge-gbs":
                return json.dumps({
                    "discord_id": "100000000000000002",
                    "confidence": 0.92,
                    "reason": "handle and display name match",
                    "evidence": ["username jorge_gbs_discord matches jorge-gbs", "name Jorge GBS matches"],
                })
            return json.dumps({"discord_id": None, "confidence": 0.1, "reason": "none", "evidence": []})

        def fake_summarizer(_model: str, messages: list[dict]) -> str:
            payload = json.loads(messages[1]["content"])
            summarizer_called.extend(int(k) for k in payload.keys())
            return json.dumps({k: f"clean summary for pr {k}" for k in payload.keys()})

        fri = datetime(2026, 12, 4, 20, 30, tzinfo=timezone.utc)
        with mock.patch("aria.engagement.weekly.github_get_json", side_effect=fake_gh), \
                mock.patch("aria.engagement.matcher.search_guild_messages", return_value={"messages": []}), \
                mock.patch("aria.engagement.weekly.time.monotonic", side_effect=advancing_monotonic), \
                mock.patch("aria.engagement.coauthors.time.monotonic", side_effect=advancing_monotonic), \
                mock.patch("aria.engagement.matcher.time.monotonic", side_effect=advancing_monotonic):
            report = build_weekly_report(
                self.config,
                self.store,
                fri,
                guild=guild,
                llm_complete=fake_llm,
                title_summarizer=fake_summarizer,
            )

        self.assertGreater(fake_clock[0] - 1000.0, 300.0)
        self.assertEqual(coauthor_prs_checked, {60001, 60002, 60003, 60004})
        self.assertIn("jorge-gbs", llm_logins_called)
        self.assertEqual(first_time_checked, {"alice-dev", "jorge-gbs"})
        self.assertEqual(set(summarizer_called), {60001, 60002, 60004})
        self.assertEqual(report.matched_count, 3)
        self.assertEqual(report.skipped_count, 2)
        self.assertEqual(report.total_contributors, 5)
        self.assertFalse(report.rate_limited)

        body = "\n".join(report.chunks)
        self.assertIn("<@100000000000000001> - clean summary for pr 60001", body)
        self.assertIn("<@100000000000000002> - clean summary for pr 60002", body)
        self.assertIn("<@100000000000000003> - clean summary for pr 60004", body)
        self.assertNotIn("unmatched-dev", body)
        self.assertNotIn("solo-coauthor", body)
        self.assertNotIn("https://github.com/unmatched-dev", body)
        self.assertNotIn("https://github.com/solo-coauthor", body)
        self.assertNotIn("mateo-berri", body)

    def test_all_20_contributors_and_coauthors_credited_including_cached_negative_and_no_signal_match(self) -> None:
        fri = datetime(2026, 12, 4, 20, 30, tzinfo=timezone.utc)  # Fri 3:30 PM Toronto

        # 2 exact matches, 9 cached_negative, 6 LLM candidates (3 match, 3 no_match), 3 no_signal_match = 20 authors
        # + 2 community co-authors on staff PRs (1 matched, 1 unmatched) = 22 total community contributors.
        exact_logins = ["exact-one", "exact-two"]
        cached_neg_logins = [f"cached-neg-{i}" for i in range(9)]
        llm_win_logins = ["jorge-gbs", "battarra", "annacnev"]
        llm_loss_logins = ["surlymochan", "maharanay22", "shivamrawat1"]
        no_signal_logins = [f"nosig-{i}" for i in range(3)]
        all_20 = exact_logins + cached_neg_logins + llm_win_logins + llm_loss_logins + no_signal_logins

        members = [
            DiscordMemberInfo(discord_id="200000000000000001", username="exact-one", display_name="Exact One"),
            DiscordMemberInfo(discord_id="200000000000000002", username="exact-two", display_name="Exact Two"),
            DiscordMemberInfo(discord_id="200000000000000003", username="jorge_gbs_d", display_name="Jorge GBS"),
            DiscordMemberInfo(discord_id="200000000000000004", username="battarra_d", display_name="Battarra Dev"),
            DiscordMemberInfo(discord_id="200000000000000005", username="annacnev_d", display_name="Anna Cnev"),
            DiscordMemberInfo(discord_id="200000000000000006", username="surly_other", display_name="Surly Other"),
            DiscordMemberInfo(discord_id="200000000000000007", username="maharana_other", display_name="Maharana Other"),
            DiscordMemberInfo(discord_id="200000000000000008", username="shivam_other", display_name="Shivam Other"),
            DiscordMemberInfo(discord_id="200000000000000009", username="trungsherlock", display_name="TrungSherlock"),
        ]
        guild = SimpleNamespace(
            id=333444555666777888,
            members=[
                SimpleNamespace(
                    id=int(m.discord_id),
                    name=m.username,
                    global_name=m.display_name,
                    display_name=m.display_name,
                    nick=None,
                    bot=False,
                )
                for m in members
            ],
            chunked=True,
            channels=[SimpleNamespace(id=1175143623420035123, name="announcements", type=0)],
        )

        # Seed message-evidence notes so LLM-matched candidates can pass message evidence gate.
        self.store.save_member_identity_note(
            "200000000000000004",
            inferred_github_login="battarra",
            evidence=["hi I'm Battarra, opened a PR for litellm"],
            confidence=0.70,
            updated_at="2026-12-03T00:00:00+00:00",
        )
        # Seed 7-day negative cache for cached-neg-0..8 so matcher skips LLM for them.
        for idx, login in enumerate(cached_neg_logins):
            profile = GitHubAuthorProfile(login=login, user_id=300 + idx, name=f"Cached User {idx}")
            _strong, cands = score_author_against_members(profile, members)
            sig = _compute_attempt_signature(profile, cands, [], [])
            self.store.save_match_attempt(
                login,
                attempted_at="2026-12-02T12:00:00+00:00",
                signature=sig,
                outcome="no_match",
            )

        items = [
            _search_item(70000 + idx, login, 300 + idx)
            for idx, login in enumerate(all_20)
        ] + [
            _search_item(71001, "staff-berri", 999, title="fix: staff pr with coauthors", association="MEMBER"),
        ]

        llm_seen: list[str] = []

        def fake_gh(url: str, _token=None, **_kwargs):
            if "/orgs/BerriAI/public_members" in url:
                return []
            if "/search/issues" in url:
                if "author%3A" in url:
                    return {"total_count": 3}
                return {"items": items}
            if url.endswith("/pulls/71001"):
                return {
                    "number": 71001,
                    "body": (
                        "Co-authored-by: TrungSherlock <51025542+Trungsherlock@users.noreply.github.com>\n"
                        "Co-authored-by: Unmatched Co <51025543+unmatched-co@users.noreply.github.com>\n"
                    ),
                    "merge_commit_sha": None,
                }
            if "/pulls/" in url and "/commits" not in url:
                num = int(url.rsplit("/pulls/", 1)[1].split("?", 1)[0])
                return {"number": num, "body": "", "merge_commit_sha": None}
            if "/commits" in url:
                return []
            if "/users/" in url:
                login = url.rsplit("/users/", 1)[1]
                if login.startswith("cached-neg-"):
                    i = int(login.rsplit("-", 1)[1])
                    return {"login": login, "id": 300 + i, "name": f"Cached User {i}"}
                if login in llm_win_logins or login in llm_loss_logins:
                    return {"login": login, "name": login.replace("-", " ").title(), "bio": "dev"}
                return {"login": login, "name": ""}
            return {}

        win_map = {
            "jorge-gbs": "200000000000000003",
            "battarra": "200000000000000004",
            "annacnev": "200000000000000005",
        }

        def fake_llm(_model: str, messages: list[dict]) -> str:
            payload = json.loads(messages[1]["content"])
            login = payload["github_author"]["login"]
            llm_seen.append(login)
            if login in win_map:
                return json.dumps({
                    "discord_id": win_map[login],
                    "confidence": 0.91,
                    "reason": "strong handle and display name match",
                    "evidence": [f"handle matches {login}", "display name matches"],
                })
            return json.dumps({
                "discord_id": None,
                "confidence": 0.1,
                "reason": "no match",
                "evidence": [],
            })

        posted: list[tuple[str, dict]] = []
        with mock.patch("aria.engagement.weekly.github_get_json", side_effect=fake_gh), \
                mock.patch("aria.engagement.matcher.search_guild_messages", return_value={"messages": []}):
            report = build_weekly_report(
                self.config,
                self.store,
                fri,
                guild=guild,
                llm_complete=fake_llm,
            )

        # Cached negatives skipped LLM calls, while LLM candidates were evaluated.
        for login in cached_neg_logins:
            self.assertNotIn(login, llm_seen)
        self.assertEqual(dict(report.diagnostics.skip_reasons)["cached_negative"], 9)
        self.assertEqual(report.matched_count, 6)  # 2 exact + 3 llm wins + Trungsherlock
        self.assertEqual(report.skipped_count, 16)  # 9 cached_neg + 3 llm_loss + 3 nosig + unmatched-co
        self.assertEqual(report.total_contributors, 22)

        # Post via scheduler path and inspect allowed_mentions and persisted matches.
        with mock.patch("aria.engagement.weekly.build_weekly_report", return_value=report):
            result = post_weekly_if_due(
                self.config,
                self.store,
                fri,
                post=lambda ch, _tok, msg: posted.append((ch, msg)),
                guild=guild,
                messages_fetcher=lambda *_a, **_k: [],
            )
        self.assertIsNotNone(result)
        self.assertGreaterEqual(len(posted), 1)

        combined = "\n".join(msg["content"] for _ch, msg in posted)
        self.assertTrue(posted[0][1]["content"].startswith(f"{WEEKLY_HEADER}\n\n"))
        self.assertIn(
            "want to be on next week's list? grab a good first issue: <https://github.com/BerriAI/litellm/issues>",
            posted[-1][1]["content"],
        )

        # All 6 matched users are @mentioned.
        matched_ids = {
            "200000000000000001",
            "200000000000000002",
            "200000000000000003",
            "200000000000000004",
            "200000000000000005",
            "200000000000000009",
        }
        all_allowed_users: set[str] = set()
        for ch, msg in posted:
            self.assertEqual(ch, "1175143623420035123")
            self.assertEqual(msg["flags"], SUPPRESS_EMBEDS_FLAG)
            self.assertLessEqual(len(msg["content"].encode("utf-16-le")) // 2, 1900)
            self.assertEqual(msg["allowed_mentions"]["parse"], [])
            all_allowed_users.update(msg["allowed_mentions"]["users"])
        self.assertEqual(all_allowed_users, matched_ids)

        # All 16 unmatched contributors (including cached_negative, no_signal_match, llm no_match, co-author)
        # are omitted completely — never listed or given GitHub profile links.
        unmatched_expected = cached_neg_logins + llm_loss_logins + no_signal_logins + ["unmatched-co"]
        for login in unmatched_expected:
            self.assertNotIn(login, combined)
            self.assertNotIn(f"https://github.com/{login}", combined)
        self.assertNotIn("staff-berri", combined)

        # Only real Discord matches are saved to confirmed_matches (never invented!).
        confirmed = {row["github_login"].lower(): row["discord_id"] for row in self.store.all_confirmed_matches()}
        self.assertEqual(set(confirmed.values()), matched_ids)
        for login in unmatched_expected:
            self.assertNotIn(login.lower(), confirmed)

    def test_unmatched_only_week_skips_public_post_and_emits_no_github_profile_links(self) -> None:
        fri = datetime(2026, 12, 4, 20, 30, tzinfo=timezone.utc)
        healthy_guild = SimpleNamespace(
            id=333444555666777888,
            members=[
                SimpleNamespace(id=111111111111111111, name="other-member", global_name="Other", display_name="Other", nick=None, bot=False),
            ],
            chunked=True,
            channels=[SimpleNamespace(id=1175143623420035123, name="announcements", type=0)],
        )
        items = [
            _search_item(72001, "ext-alpha", 401, association="FIRST_TIME_CONTRIBUTOR"),
            _search_item(72002, "ext-beta", 402, association="CONTRIBUTOR"),
        ]

        def fake_gh(url: str, _token=None, **_kwargs):
            if "/orgs/" in url:
                return []
            if "/search/issues" in url:
                if "author%3A" in url:
                    return {"total_count": 4}
                return {"items": items}
            if "/pulls/" in url and "/commits" not in url:
                return {"number": 72001, "body": "", "merge_commit_sha": None}
            if "/commits" in url:
                return []
            if "/users/" in url:
                return {"login": url.rsplit("/users/", 1)[1], "name": ""}
            return {}

        # Case A: guild member list completely unavailable (0 members) -> scheduler defers without marking week.
        posted_unavailable: list[tuple[str, dict]] = []
        with mock.patch("aria.engagement.weekly.github_get_json", side_effect=fake_gh), \
                mock.patch("aria.engagement.matcher.fetch_guild_members", side_effect=RuntimeError("HTTP 403")), \
                mock.patch("aria.engagement.matcher.search_guild_members", return_value=[]):
            res_unavail = post_weekly_if_due(
                self.config,
                self.store,
                fri,
                post=lambda ch, _tok, msg: posted_unavailable.append((ch, msg)),
                guild=None,
                messages_fetcher=lambda *_a, **_k: [],
            )
        self.assertIsNone(res_unavail)
        self.assertEqual(posted_unavailable, [])
        self.assertFalse(self.store.merged_week_posted("BerriAI/litellm", "2026-W49"))

        # Case B: guild member list healthy, 0 Discord matches, 2 non-member community contributors ->
        # report has a clean sensible fallback with no GitHub links, and scheduler skips public posting!
        reset_weekly_scheduler_state()
        with mock.patch("aria.engagement.weekly.github_get_json", side_effect=fake_gh), \
                mock.patch("aria.engagement.matcher.search_guild_messages", return_value={"messages": []}):
            report = build_weekly_report(self.config, self.store, fri, guild=healthy_guild)
        self.assertEqual(report.matched_count, 0)
        self.assertEqual(report.skipped_count, 2)
        self.assertEqual(len(report.chunks), 1)
        self.assertIn("no discord-matched community pull requests merged since", report.chunks[0])
        self.assertNotIn("ext-alpha", report.chunks[0])
        self.assertNotIn("ext-beta", report.chunks[0])
        self.assertNotIn("https://github.com/ext-alpha", report.chunks[0])
        self.assertEqual(chunk_mention_user_ids(report.chunks[0]), [])

        posted_ok: list[tuple[str, dict]] = []
        with mock.patch("aria.engagement.weekly.github_get_json", side_effect=fake_gh), \
                mock.patch("aria.engagement.matcher.search_guild_messages", return_value={"messages": []}):
            res_ok = post_weekly_if_due(
                self.config,
                self.store,
                fri,
                post=lambda ch, _tok, msg: posted_ok.append((ch, msg)),
                guild=healthy_guild,
                messages_fetcher=lambda *_a, **_k: [],
            )
        self.assertIsNone(res_ok)
        self.assertEqual(posted_ok, [])
        self.assertFalse(self.store.merged_week_posted("BerriAI/litellm", "2026-W49"))

    def test_coauthor_graphql_batching_covers_all_prs_and_passes_allowlist(self) -> None:
        # 1) Query passes api._validate_request allowlist for a full 25-PR batch.
        sample_query = _build_coauthor_graphql_query(list(range(50000, 50025)))
        req = Request(
            "https://api.github.com/graphql",
            data=json.dumps({"query": sample_query, "variables": {"owner": "BerriAI", "name": "litellm"}}).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        api._validate_request(req)

        # 2) 60 merged PRs -> 3 GraphQL batches (25 + 25 + 10), covering every PR with 0 skipped.
        rows = [
            {
                "number": 80000 + i,
                "title": f"staff pr {i}",
                "url": f"https://github.com/BerriAI/litellm/pull/{80000 + i}",
                "login": "staff-berri",
                "type": "User",
                "user_id": 1,
                "author_association": "MEMBER",
                "closed_at": "2026-12-03T12:00:00Z",
            }
            for i in range(60)
        ]

        gql_batch_sizes: list[int] = []
        rest_calls: list[str] = []

        def fake_graphql(_token, query: str, _variables: dict) -> dict:
            # Parse PR numbers from aliases like p0: pullRequest(number: 80000)
            pairs = re.findall(r"(p\d+): pullRequest\(number: (\d+)\)", query)
            gql_batch_sizes.append(len(pairs))
            repo_nodes = {}
            for alias, num_str in pairs:
                num = int(num_str)
                if num == 80005:
                    # Co-author resolved directly from GraphQL mergeCommit.authors.nodes (private email!)
                    repo_nodes[alias] = {
                        "number": num,
                        "body": "",
                        "mergeCommit": {
                            "message": "fix (#80005)\n\nCo-authored-by: Private Dev <private@example.com>\n",
                            "authors": {
                                "nodes": [
                                    {"email": "private@example.com", "user": {"login": "private-dev", "databaseId": 9005}},
                                ]
                            },
                            "committer": None,
                        },
                        "commits": {"pageInfo": {"hasNextPage": False}, "nodes": []},
                    }
                elif num == 80059:
                    # Last PR in the last batch has >50 commits -> falls back to REST commits endpoint
                    repo_nodes[alias] = {
                        "number": num,
                        "body": "",
                        "mergeCommit": {"message": "big pr", "authors": {"nodes": []}, "committer": None},
                        "commits": {"pageInfo": {"hasNextPage": True}, "nodes": []},
                    }
                elif num in {80020, 80040}:
                    # Same external email on two PRs -> email_search_cache ensures /search/users called only once
                    repo_nodes[alias] = {
                        "number": num,
                        "body": "Co-authored-by: Shared Mail <shared@example.com>\n",
                        "mergeCommit": None,
                        "commits": {"pageInfo": {"hasNextPage": False}, "nodes": []},
                    }
                else:
                    repo_nodes[alias] = {
                        "number": num,
                        "body": "",
                        "mergeCommit": {"message": f"pr {num}", "authors": {"nodes": []}, "committer": None},
                        "commits": {"pageInfo": {"hasNextPage": False}, "nodes": []},
                    }
            return {"data": {"repository": repo_nodes}}

        def fake_rest(url: str, _token=None, **_kwargs):
            rest_calls.append(url)
            if "/pulls/80059/commits" in url:
                return [{
                    "commit": {
                        "message": "commit\n\nCo-authored-by: Late Pal <9059+late-pal@users.noreply.github.com>\n",
                        "author": {"email": "other@example.com"},
                    },
                    "author": None,
                }]
            if "/search/users" in url and "shared%40example.com" in url:
                return {"items": [{"login": "shared-dev", "id": 9020, "type": "User"}]}
            return {}

        expanded, rate_limited = expand_rows_with_coauthors_with_status(
            rows,
            "BerriAI/litellm",
            "ghp_test",
            getter=fake_rest,
            graphql_caller=fake_graphql,
            deadline=None,
            sleep_fn=lambda _: None,
        )
        self.assertFalse(rate_limited)
        self.assertEqual(gql_batch_sizes, [25, 25, 10])
        coauthor_rows = [(r["login"], r["number"]) for r in expanded if r.get("is_coauthor")]
        self.assertEqual(
            coauthor_rows,
            [
                ("private-dev", 80005),
                ("shared-dev", 80020),
                ("shared-dev", 80040),
                ("late-pal", 80059),
            ],
        )
        # /search/users called only ONCE despite shared@example.com appearing on 2 PRs.
        self.assertEqual(sum(1 for u in rest_calls if "/search/users" in u), 1)

    def test_rate_limit_retries_and_defers_public_post_without_dropping_people(self) -> None:
        # 1) Transient rate limit once during GraphQL co-author batch retries and succeeds.
        rows = [
            {
                "number": 81001,
                "title": "staff pr",
                "url": "https://github.com/BerriAI/litellm/pull/81001",
                "login": "staff-berri",
                "type": "User",
                "user_id": 1,
                "author_association": "MEMBER",
            }
        ]
        attempts = {"n": 0}
        sleeps: list[float] = []

        def flaky_graphql(_token, _query, _variables):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise api.TransientAPIError("api.github.com returned HTTP 403", retry_after=1.0)
            return {
                "data": {
                    "repository": {
                        "p0": {
                            "number": 81001,
                            "body": "Co-authored-by: Retry Win <9101+retry-win@users.noreply.github.com>\n",
                            "mergeCommit": None,
                            "commits": {"pageInfo": {"hasNextPage": False}, "nodes": []},
                        }
                    }
                }
            }

        expanded, rl = expand_rows_with_coauthors_with_status(
            rows,
            "BerriAI/litellm",
            "ghp_test",
            graphql_caller=flaky_graphql,
            sleep_fn=lambda s: sleeps.append(s),
        )
        self.assertFalse(rl)
        self.assertEqual(len(sleeps), 1)
        self.assertIn("retry-win", [r["login"] for r in expanded if r.get("is_coauthor")])

        # 2) Persistent rate limit during co-author enrichment signals rate_limited=True.
        def always_rl_graphql(_token, _query, _variables):
            raise api.TransientAPIError("api.github.com returned HTTP 403", retry_after=1800.0)

        _expanded2, rl2 = expand_rows_with_coauthors_with_status(
            rows,
            "BerriAI/litellm",
            "ghp_test",
            graphql_caller=always_rl_graphql,
            sleep_fn=lambda _: None,
        )
        self.assertTrue(rl2)

        # 3) post_weekly_if_due defers (does NOT post partial list or mark week) when report.rate_limited is True.
        fri = datetime(2026, 12, 4, 20, 30, tzinfo=timezone.utc)
        guild = SimpleNamespace(
            id=333444555666777888,
            members=[SimpleNamespace(id=111111111111111111, name="alice-dev", global_name="Alice", display_name="Alice", nick=None, bot=False)],
            chunked=True,
            channels=[SimpleNamespace(id=1175143623420035123, name="announcements", type=0)],
        )
        search_calls = {"n": 0}

        def partial_rl_github(url: str, _token=None, **_kwargs):
            if "/orgs/" in url:
                return []
            if "/search/issues" in url:
                search_calls["n"] += 1
                if search_calls["n"] == 1:
                    return {"items": [_search_item(82001, "alice-dev", 111)]}
                raise api.TransientAPIError("rate limited", retry_after=1800.0)
            return {}

        posted: list[tuple[str, dict]] = []
        with mock.patch("aria.engagement.weekly.github_get_json", side_effect=partial_rl_github):
            res = post_weekly_if_due(
                self.config,
                self.store,
                fri,
                post=lambda ch, _tok, msg: posted.append((ch, msg)),
                guild=guild,
                messages_fetcher=lambda *_a, **_k: [],
            )
        self.assertIsNone(res)
        self.assertEqual(posted, [])
        self.assertFalse(self.store.merged_week_posted("BerriAI/litellm", "2026-W49"))

    def test_untrusted_login_and_title_cannot_inject_mentions(self) -> None:
        groups = [
            {
                "login": "@everyone <@&999999999999999999> evil\n@here",
                "discord_id": None,
                "first_time": True,
                "pulls": [
                    {
                        "number": 999,
                        "title": "fix @everyone <@&888888888888888888> bug",
                        "url": "https://github.com/BerriAI/litellm/pull/999",
                    }
                ],
            },
            {
                "login": "safe-member",
                "discord_id": "123456789012345678",
                "first_time": False,
                "pulls": [
                    {
                        "number": 1000,
                        "title": "fix @everyone <@&888888888888888888> @here bug",
                        "url": "https://github.com/BerriAI/litellm/pull/1000",
                    }
                ],
            },
        ]
        chunks = weekly_chunks(groups, since=datetime(2026, 11, 27, tzinfo=timezone.utc))
        self.assertEqual(len(chunks), 1)
        body = chunks[0]
        self.assertIn("<@123456789012345678>", body)
        self.assertNotIn("evil", body)
        self.assertNotIn("@everyone", body)
        self.assertNotIn("@here", body)
        self.assertNotIn("<@&", body)
        self.assertEqual(chunk_mention_user_ids(body), ["123456789012345678"])


if __name__ == "__main__":
    unittest.main()
