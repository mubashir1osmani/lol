"""Offline unit tests for durable, resumable contributor roles backfill, AI exclusion,
co-author deduplication, role snapshot persistence, and /roles-export.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import re
import tempfile
import threading
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

from aria.core.config import Config
from aria.core.interactions import ROLES_BACKFILL_SLASH_COMMANDS, handle_interaction, _finish_roles_export
from aria.core.internal_api import dispatch_internal_request
from aria.core.schedule import UTC, iso
from aria.core.store import Store
from aria.engagement.coauthors import (
    is_automation_email,
    is_bot_or_automation_login,
    parse_co_authored_by,
)
from aria.engagement.matcher import DiscordMemberInfo
from aria.engagement.roles import MergedPull, earned_role_keys
from aria.engagement.roles_sync import (
    BACKFILL_GRAPHQL_SEARCH_SPLIT_THRESHOLD,
    export_contributor_roles_csv,
    format_backfill_result,
    format_roles_export_reply,
    has_pending_backfill,
    refresh_contributor_role_snapshots,
    run_roles_backfill,
    run_roles_backfill_background,
)


def _config(**overrides) -> Config:
    base = dict(
        discord_token="test-token",
        contributions_channel_id="222000000000000002",
        announcements_channel_id="222000000000000003",
        discord_application_id="123456789012345678",
        discord_public_key="0" * 64,
        discord_guild_id="999888777666555444",
        github_repository="BerriAI/litellm",
        github_token="ghp_test",
        contributor_roles_enabled=True,
        roles_announce_enabled=False,
        roles_backfill_on_boot=False,
        backfill_since="2026-10-01T00:00:00+00:00",
        maintainer_logins=("ishaan-jaff", "krrishdholakia"),
        role_ids={
            "contributor": "111000000000000001",
            "oss_champion": "111000000000000002",
            "agent_builder": "111000000000000003",
            "provider_wizard": "111000000000000004",
        },
        role_announcements_channel_id="222000000000000001",
    )
    base.update(overrides)
    return Config(**base)


def _pr_node(
    number: int,
    login: str,
    merged_at: str,
    *,
    uid: int | None = None,
    typename: str = "User",
    association: str = "CONTRIBUTOR",
    labels: list[str] | None = None,
    body: str = "",
    merge_message: str = "",
    merge_authors: list[dict] | None = None,
    commits: list[dict] | None = None,
) -> dict:
    author = {"__typename": typename, "login": login}
    if typename == "User":
        author["databaseId"] = uid if uid is not None else (10_000 + number)
    return {
        "number": number,
        "title": f"PR #{number}",
        "mergedAt": merged_at,
        "authorAssociation": association,
        "author": author,
        "labels": {"nodes": [{"name": lbl} for lbl in (labels or [])]},
        "body": body,
        "mergeCommit": {
            "message": merge_message,
            "authors": {"nodes": list(merge_authors or [])},
        },
        "commits": {"nodes": list(commits or [])},
    }


class DurableRolesBackfillTests(unittest.TestCase):
    def test_ai_and_automation_exclusion_preserves_human_handles(self) -> None:
        for excluded in (
            "claude",
            "Claude",
            "cursoragent",
            "CursorAgent",
            "copilot",
            "github-copilot",
            "copilot-swe-agent",
            "devin-ai-integration",
            "coderabbitai",
            "dependabot[bot]",
            "litellm-bot",
            "github-actions",
        ):
            self.assertTrue(is_bot_or_automation_login(excluded), f"expected excluded: {excluded}")

        for email in (
            "noreply@anthropic.com",
            "claude@anthropic.com",
            "cursoragent@cursor.com",
            "copilot@github.com",
            "123+dependabot[bot]@users.noreply.github.com",
        ):
            self.assertTrue(is_automation_email(email), f"expected automation email: {email}")

        # Real human contributors from BerriAI/litellm whose handles contain "ai" or "agent".
        for human in ("ryanh-ai", "oss-agent-shin", "agentic-dev", "claude-user", "alice"):
            self.assertFalse(is_bot_or_automation_login(human), f"human wrongly excluded: {human}")
        self.assertFalse(is_automation_email("12345+ryanh-ai@users.noreply.github.com"))
        self.assertFalse(is_automation_email("alice@example.com"))

    def test_graphql_backfill_resumes_mid_window_across_restart_and_never_refetches_staff(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "aria.db")
            now = datetime(2026, 10, 29, 0, 0, 0, tzinfo=UTC)
            cfg = _config(
                backfill_since="2026-10-01T00:00:00+00:00",
                roles_backfill_on_boot=False,
            )

            # Build 2 pages for the newest 7-day sub-window (Oct 22..29) and 1 page for earlier sub-windows.
            # Page 1: 4 staff/bot PRs + 1 community PR (alice).
            # Page 2: 2 more community PRs (alice, bob) + 1 staff PR with AI & human co-authors.
            page1_nodes = [
                _pr_node(901, "ishaan-jaff", "2026-10-28T12:00:00Z", association="OWNER"),
                _pr_node(902, "krrishdholakia", "2026-10-28T11:00:00Z", association="MEMBER"),
                _pr_node(903, "dependabot[bot]", "2026-10-28T10:00:00Z", typename="Bot", association="NONE"),
                _pr_node(904, "cursoragent", "2026-10-28T09:00:00Z", association="NONE"),
                _pr_node(905, "alice", "2026-10-28T08:00:00Z", uid=5001, labels=["agents"]),
            ]
            page2_nodes = [
                _pr_node(906, "alice", "2026-10-25T08:00:00Z", uid=5001),
                _pr_node(907, "alice", "2026-10-24T08:00:00Z", uid=5001),
                _pr_node(
                    908,
                    "ishaan-jaff",
                    "2026-10-23T08:00:00Z",
                    association="OWNER",
                    merge_message=(
                        "feat: combined fix\n\n"
                        "Co-authored-by: Claude <noreply@anthropic.com>\n"
                        "Co-authored-by: Cursor <cursoragent@cursor.com>\n"
                        "Co-authored-by: Ryan <5002+ryanh-ai@users.noreply.github.com>\n"
                    ),
                ),
            ]

            search_calls: list[tuple[str, str | None]] = []
            files_batches: list[list[int]] = []
            fail_on_second_page = {"armed": True}

            def fake_graphql(_token, query: str, variables: dict):
                if "BatchPrFiles" in query:
                    nums = [int(m) for m in re.findall(r"pullRequest\(number:\s*(\d+)\)", query)]
                    files_batches.append(nums)
                    repo_data = {}
                    for idx, num in enumerate(nums):
                        paths = ["litellm/llms/custom_provider/chat.py"] if num in (905, 906, 907) else ["litellm/main.py"]
                        repo_data[f"p{idx}"] = {
                            "files": {
                                "pageInfo": {"hasNextPage": False},
                                "nodes": [{"path": p} for p in paths],
                            }
                        }
                    return {"data": {"repository": repo_data}}

                q = variables["q"]
                cursor = variables.get("cursor")
                search_calls.append((q, cursor))
                if "2026-10-22T00:00:00Z..2026-10-29T00:00:00Z" in q:
                    if cursor is None:
                        return {
                            "data": {
                                "rateLimit": {"remaining": 4800, "resetAt": "2026-10-29T01:00:00Z", "cost": 1},
                                "search": {
                                    "issueCount": 8,
                                    "pageInfo": {"hasNextPage": True, "endCursor": "CUR_PAGE_1"},
                                    "nodes": page1_nodes,
                                },
                            }
                        }
                    if cursor == "CUR_PAGE_1":
                        if fail_on_second_page["armed"]:
                            # Simulate hitting GitHub rate limit mid-window after page 1 was saved!
                            fail_on_second_page["armed"] = False
                            return {
                                "data": {
                                    "rateLimit": {"remaining": 40, "resetAt": "2026-10-29T01:00:00Z", "cost": 1},
                                    "search": {
                                        "issueCount": 8,
                                        "pageInfo": {"hasNextPage": False, "endCursor": "CUR_PAGE_2"},
                                        "nodes": page2_nodes,
                                    },
                                }
                            }
                        return {
                            "data": {
                                "rateLimit": {"remaining": 4700, "resetAt": "2026-10-29T01:00:00Z", "cost": 1},
                                "search": {
                                    "issueCount": 8,
                                    "pageInfo": {"hasNextPage": False, "endCursor": "CUR_PAGE_2"},
                                    "nodes": page2_nodes,
                                },
                            }
                        }
                return {
                    "data": {
                        "rateLimit": {"remaining": 4700, "resetAt": "2026-10-29T01:00:00Z", "cost": 1},
                        "search": {
                            "issueCount": 0,
                            "pageInfo": {"hasNextPage": False, "endCursor": None},
                            "nodes": [],
                        },
                    }
                }

            members = [
                DiscordMemberInfo(
                    discord_id="700000000000000001",
                    username="alice",
                    global_name="Alice",
                    display_name="Alice",
                )
            ]

            # Run 1: stops mid-window due to low remaining GraphQL points after processing page 1 + page 2 of Oct 22..29.
            store1 = Store(db_path)
            with mock.patch("aria.engagement.rewards.add_member_role"):
                res1 = run_roles_backfill(
                    cfg,
                    store1,
                    now=now,
                    backfill_graphql_caller=fake_graphql,
                    org_members_fetcher=lambda _org, _t: [],
                    members=members,
                    github_getter=lambda url, _t, **_kw: {"login": url.rsplit("/", 1)[-1]},
                    sleep_fn=lambda _s: None,
                )
            self.assertIsNotNone(res1)
            assert res1 is not None
            self.assertFalse(res1.completed)
            self.assertTrue(res1.rate_limited)
            self.assertEqual(res1.windows_completed, 0)
            self.assertEqual(res1.prs_scanned, 8)
            self.assertEqual(res1.pulls_stored, 4)  # 905, 906, 907 (alice) + 908 (ryanh-ai coauthor)
            # Only community PRs stored; staff/bot/AI PRs (901-904) were discarded!
            self.assertEqual(store1.pull_count("BerriAI/litellm"), 4)
            # Pending backfill detected across restarts even with ROLES_BACKFILL_ON_BOOT=false.
            self.assertTrue(has_pending_backfill(cfg, store1))
            store1.close()

            # Simulate worker restart: open fresh Store on the same SQLite DB.
            store2 = Store(db_path)
            self.assertTrue(has_pending_backfill(cfg, store2))
            calls_before_run2 = len(search_calls)

            with mock.patch("aria.engagement.rewards.add_member_role"):
                res2 = run_roles_backfill(
                    cfg,
                    store2,
                    now=now + timedelta(minutes=5),
                    backfill_graphql_caller=fake_graphql,
                    org_members_fetcher=lambda _org, _t: [],
                    members=members,
                    github_getter=lambda url, _t, **_kw: {"login": url.rsplit("/", 1)[-1]},
                    sleep_fn=lambda _s: None,
                )
            self.assertIsNotNone(res2)
            assert res2 is not None
            self.assertTrue(res2.completed)
            self.assertEqual(res2.windows_completed, 1)
            self.assertEqual(res2.windows_remaining, 0)
            # Run 2 NEVER refetched the already-completed Oct 22..29 sub-window!
            run2_queries = [q for q, _c in search_calls[calls_before_run2:]]
            self.assertFalse(
                any("2026-10-22T00:00:00Z..2026-10-29T00:00:00Z" in q for q in run2_queries),
                f"Sub-window was refetched after restart: {run2_queries}",
            )
            # Completion clears pending backfill cursor.
            self.assertFalse(has_pending_backfill(cfg, store2))
            # Check persisted snapshots: alice earned Contributor + OSS Champion (3 in Oct) + Agent Builder + Provider Wizard;
            # ryanh-ai earned Contributor; claude and cursoragent are completely excluded!
            snaps = {
                row["github_login"].lower(): row
                for row in store2.list_contributor_role_snapshots("BerriAI/litellm")
            }
            self.assertEqual(set(snaps.keys()), {"alice", "ryanh-ai"})
            self.assertEqual(
                set(snaps["alice"]["roles"]),
                {"contributor", "oss_champion", "agent_builder", "provider_wizard"},
            )
            self.assertTrue(snaps["alice"]["in_discord"])
            self.assertEqual(snaps["alice"]["discord_id"], "700000000000000001")
            self.assertEqual(snaps["ryanh-ai"]["roles"], ["contributor"])
            self.assertEqual(snaps["ryanh-ai"]["coauthor_credits"], 1)
            self.assertEqual(snaps["ryanh-ai"]["authored_prs"], 0)
            self.assertFalse(snaps["ryanh-ai"]["in_discord"])
            self.assertEqual(res2.champions_total, 1)
            self.assertEqual(res2.champions_in_discord, 1)
            store2.close()

    def test_graphql_subwindow_auto_bisects_when_issue_count_hits_cap(self) -> None:
        store = Store(":memory:")
        now = datetime(2026, 10, 8, 0, 0, 0, tzinfo=UTC)
        cfg = _config(backfill_since="2026-10-01T00:00:00+00:00")
        seen_ranges: list[str] = []

        def fake_graphql(_token, query: str, variables: dict):
            if "BatchPrFiles" in query:
                return {"data": {"repository": {}}}
            q = variables["q"]
            seen_ranges.append(q)
            # Full 7-day sub-window reports >= 950 PRs -> must bisect!
            if "2026-10-01T00:00:00Z..2026-10-08T00:00:00Z" in q:
                return {
                    "data": {
                        "rateLimit": {"remaining": 4900, "resetAt": "2026-10-08T01:00:00Z", "cost": 1},
                        "search": {
                            "issueCount": BACKFILL_GRAPHQL_SEARCH_SPLIT_THRESHOLD + 50,
                            "pageInfo": {"hasNextPage": True, "endCursor": "IGNORED"},
                            "nodes": [],
                        },
                    }
                }
            # Each half succeeds cleanly with 1 PR.
            pr_num = 101 if "2026-10-04T12:00:00Z..2026-10-08T00:00:00Z" in q else 102
            merged = "2026-10-06T00:00:00Z" if pr_num == 101 else "2026-10-02T00:00:00Z"
            return {
                "data": {
                    "rateLimit": {"remaining": 4900, "resetAt": "2026-10-08T01:00:00Z", "cost": 1},
                    "search": {
                        "issueCount": 1,
                        "pageInfo": {"hasNextPage": False, "endCursor": None},
                        "nodes": [_pr_node(pr_num, "bisect-dev", merged, uid=6001)],
                    },
                }
            }

        res = run_roles_backfill(
            cfg,
            store,
            now=now,
            backfill_graphql_caller=fake_graphql,
            org_members_fetcher=lambda _o, _t: [],
            members=[],
            sleep_fn=lambda _s: None,
        )
        self.assertIsNotNone(res)
        assert res is not None
        self.assertTrue(res.completed)
        self.assertEqual(res.pulls_stored, 2)
        self.assertEqual(len(seen_ranges), 3)
        self.assertIn("2026-10-04T12:00:00Z..2026-10-08T00:00:00Z", seen_ranges[1])
        self.assertIn("2026-10-01T00:00:00Z..2026-10-04T12:00:00Z", seen_ranges[2])

    def test_rest_fallback_resumes_mid_window_without_refetching_excluded_prs(self) -> None:
        store = Store(":memory:")
        now = datetime(2026, 10, 15, 0, 0, 0, tzinfo=UTC)
        cfg = _config(backfill_since="2026-10-01T00:00:00+00:00")
        fetched_numbers: list[int] = []

        # PRs 500..497: 500 & 499 are staff (excluded), 498 raises TransientAPIError on first attempt, 497 is community.
        fail_once = {"armed": True}

        def fake_pull(_repo, number, _tok):
            fetched_numbers.append(number)
            if number in (500, 499):
                return {
                    "number": number,
                    "merged": True,
                    "merged_at": "2026-10-14T00:00:00Z",
                    "title": f"Staff {number}",
                    "author_association": "MEMBER",
                    "user": {"login": "ishaan-jaff", "id": 1, "type": "User"},
                    "labels": [],
                    "body": "",
                }
            if number == 498 and fail_once["armed"]:
                fail_once["armed"] = False
                from aria.core.api import TransientAPIError
                raise TransientAPIError("rate limited")
            return {
                "number": number,
                "merged": True,
                "merged_at": "2026-10-12T00:00:00Z",
                "title": f"Community {number}",
                "author_association": "CONTRIBUTOR",
                "user": {"login": "rest-dev", "id": 777, "type": "User"},
                "labels": [],
                "body": "",
            }

        res1 = run_roles_backfill(
            cfg,
            store,
            now=now,
            search_merged_fn=lambda _r, _s, _e, _t: [500, 499, 498, 497],
            pull_fetcher=fake_pull,
            files_fetcher=lambda _r, _n, _t: [],
            org_members_fetcher=lambda _o, _t: [],
            members=[],
            sleep_fn=lambda _s: None,
        )
        self.assertIsNotNone(res1)
        assert res1 is not None
        self.assertTrue(res1.rate_limited)
        self.assertFalse(res1.completed)
        self.assertEqual(fetched_numbers, [500, 499, 498])

        # Resume: 500 and 499 MUST NOT be refetched!
        res2 = run_roles_backfill(
            cfg,
            store,
            now=now,
            search_merged_fn=lambda _r, _s, _e, _t: [500, 499, 498, 497],
            pull_fetcher=fake_pull,
            files_fetcher=lambda _r, _n, _t: [],
            org_members_fetcher=lambda _o, _t: [],
            members=[],
            sleep_fn=lambda _s: None,
        )
        self.assertIsNotNone(res2)
        assert res2 is not None
        self.assertTrue(res2.completed)
        self.assertEqual(fetched_numbers, [500, 499, 498, 498, 497])
        self.assertEqual(store.pull_count("BerriAI/litellm"), 2)

    def test_coauthor_counting_never_double_counts_and_credits_coauthor_only_champions(self) -> None:
        store = Store(":memory:")
        now = datetime(2026, 11, 2, 0, 0, 0, tzinfo=UTC)
        cfg = _config(backfill_since="2026-10-01T00:00:00+00:00")

        # Scenarios matching real ground truth:
        # 1. `self-coauthor`: authors 2 PRs and ALSO puts themselves in Co-authored-by twice -> must count as 2 (NOT 4 or 6, NOT OSS Champion!).
        # 2. `dante01yoon`: 0 authored PRs, 3 co-authored PRs in Oct 2026 (including on staff PRs and with user_id=0 email) -> qualifies as OSS Champion (3 in one month)!
        # 3. `multi-a` and `multi-b`: BOTH co-authors on the same staff PR -> both get credited!
        # 4. `lifetime10`: 10 authored PRs spread across 10 different months -> OSS Champion (10+ lifetime).
        # 5. `claude` and `cursoragent` in Co-authored-by -> excluded!
        oct_nodes = [
            _pr_node(
                1001,
                "self-coauthor",
                "2026-10-10T00:00:00Z",
                uid=8001,
                merge_message=(
                    "feat: self\n\n"
                    "Co-authored-by: Self <8001+self-coauthor@users.noreply.github.com>\n"
                    "Co-authored-by: Self Alt <self@example.com>\n"
                    "Co-authored-by: Claude <noreply@anthropic.com>\n"
                ),
                merge_authors=[
                    {"email": "self@example.com", "user": {"login": "self-coauthor", "databaseId": 8001}},
                ],
            ),
            _pr_node(
                1002,
                "self-coauthor",
                "2026-10-11T00:00:00Z",
                uid=8001,
                body="Co-authored-by: Self <8001+self-coauthor@users.noreply.github.com>",
            ),
            # Staff PR with TWO community co-authors (dante01yoon with email-only resolution + multi-b) + AI agent.
            _pr_node(
                1003,
                "ishaan-jaff",
                "2026-10-12T00:00:00Z",
                association="OWNER",
                merge_message=(
                    "fix: joint\n\n"
                    "Co-authored-by: Dante <dante@example.com>\n"
                    "Co-authored-by: Dante Dup <dante2@example.com>\n"
                    "Co-authored-by: Multi B <8003+multi-b@users.noreply.github.com>\n"
                    "Co-authored-by: Cursor <cursoragent@cursor.com>\n"
                ),
                merge_authors=[
                    {"email": "dante@example.com", "user": {"login": "dante01yoon", "databaseId": None}},
                    {"email": "dante2@example.com", "user": {"login": "dante01yoon", "databaseId": None}},
                ],
            ),
            _pr_node(
                1004,
                "ishaan-jaff",
                "2026-10-13T00:00:00Z",
                association="OWNER",
                merge_message="fix: 2\n\nCo-authored-by: Dante <dante@example.com>\n",
                merge_authors=[
                    {"email": "dante@example.com", "user": {"login": "dante01yoon", "databaseId": None}},
                ],
            ),
            _pr_node(
                1005,
                "multi-b",
                "2026-10-14T00:00:00Z",
                uid=8003,
                merge_message="fix: 3\n\nCo-authored-by: Dante <dante@example.com>\n",
                merge_authors=[
                    {"email": "dante@example.com", "user": {"login": "dante01yoon", "databaseId": None}},
                ],
            ),
        ]

        def fake_graphql(_token, query: str, variables: dict):
            if "BatchPrFiles" in query:
                return {"data": {"repository": {}}}
            q = variables["q"]
            nodes = oct_nodes if "2026-10-08T00:00:00Z..2026-10-15T00:00:00Z" in q else []
            return {
                "data": {
                    "rateLimit": {"remaining": 4900, "resetAt": "2026-11-02T01:00:00Z", "cost": 1},
                    "search": {
                        "issueCount": len(nodes),
                        "pageInfo": {"hasNextPage": False, "endCursor": None},
                        "nodes": nodes,
                    },
                }
            }

        # Seed a 10-PR lifetime contributor directly across 10 months to verify threshold = 10.
        for month_idx in range(1, 11):
            store.upsert_pull(
                repository="BerriAI/litellm",
                number=2000 + month_idx,
                github_user_id=9001,
                github_login="lifetime10",
                merged_at=f"2025-{month_idx:02d}-15T00:00:00+00:00",
                title=f"Lifetime {month_idx}",
                labels=[],
                files=[],
            )
            # Also upsert a redundant co-author row for the SAME PR number to prove zero double-counting!
            store.upsert_pull_coauthor(
                repository="BerriAI/litellm",
                number=2000 + month_idx,
                github_login="lifetime10",
                github_user_id=9001,
                merged_at=f"2025-{month_idx:02d}-15T00:00:00+00:00",
            )

        members = [
            DiscordMemberInfo(
                discord_id="700000000000000010",
                username="dante01yoon",
                global_name="Dante",
                display_name="Dante",
            ),
        ]
        granted_calls: list[tuple[str, str]] = []

        with mock.patch(
            "aria.engagement.rewards.add_member_role",
            side_effect=lambda _gid, uid, rid, _tok: granted_calls.append((uid, rid)),
        ):
            res = run_roles_backfill(
                cfg,
                store,
                now=now,
                backfill_graphql_caller=fake_graphql,
                org_members_fetcher=lambda _o, _t: [],
                members=members,
                github_getter=lambda url, _t, **_kw: {"login": url.rsplit("/", 1)[-1]},
                sleep_fn=lambda _s: None,
            )

        self.assertIsNotNone(res)
        assert res is not None
        self.assertTrue(res.completed)

        snaps = {
            row["github_login"].lower(): row
            for row in store.list_contributor_role_snapshots("BerriAI/litellm")
        }
        self.assertNotIn("claude", snaps)
        self.assertNotIn("cursoragent", snaps)
        self.assertNotIn("ishaan-jaff", snaps)

        # self-coauthor: 2 authored, 0 coauthor_credits, NOT oss_champion!
        self.assertEqual(snaps["self-coauthor"]["authored_prs"], 2)
        self.assertEqual(snaps["self-coauthor"]["coauthor_credits"], 0)
        self.assertEqual(snaps["self-coauthor"]["total_prs"], 2)
        self.assertEqual(snaps["self-coauthor"]["roles"], ["contributor"])

        # dante01yoon: 0 authored, 3 coauthor_credits in Oct -> OSS Champion AND granted Discord roles even with user_id=0!
        self.assertEqual(snaps["dante01yoon"]["authored_prs"], 0)
        self.assertEqual(snaps["dante01yoon"]["coauthor_credits"], 3)
        self.assertEqual(snaps["dante01yoon"]["total_prs"], 3)
        self.assertEqual(snaps["dante01yoon"]["max_prs_in_month"], 3)
        self.assertEqual(set(snaps["dante01yoon"]["roles"]), {"contributor", "oss_champion"})
        self.assertTrue(snaps["dante01yoon"]["in_discord"])
        self.assertIn(("700000000000000010", cfg.role_ids["oss_champion"]), granted_calls)

        # multi-b: 1 authored (#1005) + 1 co-author (#1003) = 2 total!
        self.assertEqual(snaps["multi-b"]["authored_prs"], 1)
        self.assertEqual(snaps["multi-b"]["coauthor_credits"], 1)
        self.assertEqual(snaps["multi-b"]["total_prs"], 2)

        # lifetime10: 10 authored, 0 coauthor (deduped!), OSS Champion (not in Discord).
        self.assertEqual(snaps["lifetime10"]["authored_prs"], 10)
        self.assertEqual(snaps["lifetime10"]["coauthor_credits"], 0)
        self.assertEqual(snaps["lifetime10"]["total_prs"], 10)
        self.assertEqual(set(snaps["lifetime10"]["roles"]), {"contributor", "oss_champion"})
        self.assertFalse(snaps["lifetime10"]["in_discord"])

        # Summary: 2 OSS Champions total (dante01yoon + lifetime10), 1 in Discord.
        self.assertEqual(res.champions_total, 2)
        self.assertEqual(res.champions_in_discord, 1)

        # Pure role evaluator deduplicates duplicate PR numbers too.
        dup_pulls = [
            MergedPull(number=42, merged_at=now, labels=(), files=()),
            MergedPull(number=42, merged_at=now, labels=("agents",), files=()),
            MergedPull(number=42, merged_at=now, labels=(), files=("litellm/llms/foo/chat.py",)),
        ]
        self.assertEqual(
            set(earned_role_keys(dup_pulls)),
            {"contributor", "agent_builder"},
        )
        self.assertNotIn("oss_champion", earned_role_keys(dup_pulls))
        self.assertNotIn("provider_wizard", earned_role_keys(dup_pulls))

    def test_background_runner_completes_across_multiple_slices_and_respects_stop_event(self) -> None:
        store = Store(":memory:")
        now = datetime(2026, 11, 26, 0, 0, 0, tzinfo=UTC)
        cfg = _config(backfill_since="2026-10-01T00:00:00+00:00")  # 2 windows

        # Trigger rate_limit after first GraphQL search call so Slice 1 is incomplete, then Slice 2 completes!
        call_counter = {"n": 0}

        def fake_graphql(_token, query: str, variables: dict):
            if "BatchPrFiles" in query:
                return {"data": {"repository": {}}}
            call_counter["n"] += 1
            remaining = 50 if call_counter["n"] == 1 else 4900
            return {
                "data": {
                    "rateLimit": {"remaining": remaining, "resetAt": "2026-11-26T01:00:00Z", "cost": 1},
                    "search": {
                        "issueCount": 0,
                        "pageInfo": {"hasNextPage": False, "endCursor": None},
                        "nodes": [],
                    },
                }
            }

        res = run_roles_backfill_background(
            cfg,
            store,
            now=now,
            backfill_graphql_caller=fake_graphql,
            org_members_fetcher=lambda _o, _t: [],
            members=[],
            slice_pause_seconds=0.0,
            rate_limit_pause_seconds=0.0,
            sleep_fn=lambda _s: None,
        )
        self.assertIsNotNone(res)
        assert res is not None
        self.assertTrue(res.completed)
        self.assertEqual(res.windows_done_total, 2)
        self.assertEqual(res.windows_remaining, 0)

        # Verify stop_event halts before starting any slice.
        stop = threading.Event()
        stop.set()
        stopped = run_roles_backfill_background(
            cfg,
            store,
            stop_event=stop,
            now=now,
            backfill_graphql_caller=fake_graphql,
            org_members_fetcher=lambda _o, _t: [],
            members=[],
        )
        self.assertIsNone(stopped)

    def test_visibility_logging_export_slash_command_and_internal_api(self) -> None:
        store = Store(":memory:")
        now = datetime(2026, 12, 7, 12, 0, 0, tzinfo=UTC)
        cfg = _config()

        # Populate 2 OSS Champions (1 matched in Discord, 1 unmatched) + 1 regular Contributor.
        for idx in range(1, 4):
            store.upsert_pull(
                repository="BerriAI/litellm",
                number=3000 + idx,
                github_user_id=1101,
                github_login="champ-in-discord",
                merged_at=f"2026-11-{idx:02d}T00:00:00+00:00",
                title=f"Champ A {idx}",
                labels=["mcp"],
                files=[],
            )
            store.upsert_pull(
                repository="BerriAI/litellm",
                number=3100 + idx,
                github_user_id=1102,
                github_login="champ-not-in-discord",
                merged_at=f"2026-11-{idx:02d}T00:00:00+00:00",
                title=f"Champ B {idx}",
                labels=[],
                files=["litellm/llms/newprov/chat.py"],
            )
        store.upsert_pull(
            repository="BerriAI/litellm",
            number=3200,
            github_user_id=1103,
            github_login="single-pr-dev",
            merged_at="2026-11-10T00:00:00+00:00",
            title="One PR",
            labels=[],
            files=[],
        )
        store.save_confirmed_match(
            "champ-in-discord",
            "888000000000000001",
            method="exact_login",
            confidence=1.0,
            evidence="exact",
            matched_at=iso(now),
            github_user_id=1101,
        )

        with self.assertLogs(level=logging.INFO) as logs:
            summary = refresh_contributor_role_snapshots(
                cfg,
                store,
                org="BerriAI",
                org_members=frozenset(),
                now=now,
                present_member_ids=frozenset({"888000000000000001"}),
            )
        self.assertEqual(summary["total_eligible"], 3)
        self.assertEqual(summary["total_in_discord"], 1)
        self.assertTrue(
            any("champions=2 in_discord=1" in line for line in logs.output),
            f"Expected champions=2 in_discord=1 log line, got: {logs.output}",
        )

        # CSV export for oss_champion includes both in-Discord and unmatched champions.
        csv_text, _sum, rows = export_contributor_roles_csv(store, "BerriAI/litellm", role_key="oss_champion")
        self.assertEqual(len(rows), 2)
        parsed_csv = list(csv.DictReader(io.StringIO(csv_text)))
        by_login = {r["github_login"]: r for r in parsed_csv}
        self.assertEqual(set(by_login.keys()), {"champ-in-discord", "champ-not-in-discord"})
        self.assertEqual(by_login["champ-in-discord"]["in_discord"], "true")
        self.assertEqual(by_login["champ-in-discord"]["discord_id"], "888000000000000001")
        self.assertEqual(by_login["champ-not-in-discord"]["in_discord"], "false")
        self.assertEqual(by_login["champ-not-in-discord"]["discord_id"], "")

        # Slash command registration: roles-backfill remains index 0, roles-export is mod-only.
        self.assertEqual(ROLES_BACKFILL_SLASH_COMMANDS[0]["name"], "roles-backfill")
        export_cmd = next(c for c in ROLES_BACKFILL_SLASH_COMMANDS if c["name"] == "roles-export")
        self.assertFalse(export_cmd["dm_permission"])
        self.assertTrue(export_cmd.get("default_member_permissions"))

        # Non-moderator is rejected on /roles-export.
        non_mod = handle_interaction(
            cfg,
            store,
            {
                "type": 2,
                "application_id": cfg.discord_application_id,
                "guild_id": cfg.discord_guild_id,
                "data": {"name": "roles-export"},
                "member": {"permissions": "0", "user": {"id": "123"}},
                "token": "tok",
            },
        )
        self.assertIn("only mods", non_mod["data"]["content"].lower())

        # Moderator gets ephemeral CSV attachment via _finish_roles_export, with zero channel posts/DMs.
        captured_edits: list[tuple[dict, list | None]] = []
        with (
            mock.patch(
                "aria.core.interactions.edit_original_interaction",
                side_effect=lambda _app, _tok, body, files=None: captured_edits.append((body, files)),
            ),
            mock.patch("aria.core.api.post_message") as post_msg,
        ):
            _finish_roles_export(cfg, store, "tok", cfg.discord_application_id, role_key="oss_champion")
        self.assertEqual(post_msg.call_count, 0)
        self.assertEqual(len(captured_edits), 1)
        body, files = captured_edits[0]
        self.assertIn("champions=2 in_discord=1", body["content"])
        self.assertEqual(body["allowed_mentions"], {"parse": []})
        self.assertIsNotNone(files)
        assert files is not None
        self.assertEqual(len(files), 1)
        fname, fbytes, ctype = files[0]
        self.assertTrue(fname.startswith("oss-champions-"))
        self.assertTrue(fname.endswith(".csv"))
        self.assertIn("text/csv", ctype)
        self.assertIn("champ-not-in-discord", fbytes.decode("utf-8"))

        # Internal API endpoint GET /internal/roles/export requires auth and returns JSON + CSV.
        unauth_status, _unauth = dispatch_internal_request(
            store,
            "BerriAI/litellm",
            "secret-token",
            method="GET",
            target="/internal/roles/export?role=oss_champion",
            authorization=None,
        )
        self.assertEqual(unauth_status, 401)

        status, payload = dispatch_internal_request(
            store,
            "BerriAI/litellm",
            "secret-token",
            method="GET",
            target="/internal/roles/export?role=oss_champion",
            authorization="Bearer secret-token",
        )
        self.assertEqual(status, 200)
        self.assertEqual(payload["champions"], 2)
        self.assertEqual(payload["in_discord"], 1)
        self.assertEqual(payload["count"], 2)
        self.assertIn("champ-in-discord", payload["csv"])

        # Bad role parameter returns 400.
        bad_status, _bad_payload = dispatch_internal_request(
            store,
            "BerriAI/litellm",
            "secret-token",
            method="GET",
            target="/internal/roles/export?role=invalid_role",
            authorization="Bearer secret-token",
        )
        self.assertEqual(bad_status, 400)

        # Backfill summary formatting includes champions=N in_discord=M.
        reply, _, _ = format_roles_export_reply(cfg, store, role_key="all", now=now)
        self.assertIn("champions=2 in_discord=1", reply)
        self.assertIn("single-pr-dev", export_contributor_roles_csv(store, "BerriAI/litellm", role_key="all")[0])

        # Verify parse_co_authored_by + format_backfill_result smoke.
        self.assertEqual(
            parse_co_authored_by("Co-authored-by: Alice <1+alice@users.noreply.github.com>"),
            [("Alice", "1+alice@users.noreply.github.com")],
        )
        formatted = format_backfill_result(None)
        self.assertIn("already running", formatted.lower())

        # Verify JSON serialization of internal API response works cleanly.
        encoded = json.dumps(payload)
        self.assertIn('"champions": 2', encoded)

    def test_multipart_csv_upload_and_slash_backfill_background_continuation(self) -> None:
        from aria.core.api import _encode_multipart
        from aria.core.interactions import _finish_roles_backfill
        from aria.engagement.roles_sync import BackfillResult, _csv_safe_cell

        body, content_type = _encode_multipart(
            {"content": "hello", "flags": 64},
            [("oss-champions.csv", b"github_login,total_prs\nalice,12\n", "text/csv; charset=utf-8")],
        )
        self.assertIn("multipart/form-data; boundary=", content_type)
        self.assertIn(b'name="payload_json"', body)
        self.assertIn(b'name="files[0]"; filename="oss-champions.csv"', body)
        self.assertIn(b"alice,12", body)

        # CSV formula injection guard and secret redaction.
        self.assertEqual(_csv_safe_cell("=CMD()"), "'=CMD()")
        self.assertEqual(_csv_safe_cell("+1+1"), "'+1+1")
        self.assertNotIn("ghp_123456789012345678901234567890123456", _csv_safe_cell("ghp_123456789012345678901234567890123456"))

        # /roles-backfill replies with slice 1 summary and automatically continues in the background when incomplete.
        cfg = _config()
        store = Store(":memory:")
        partial = BackfillResult(
            windows_completed=5,
            windows_remaining=47,
            pulls_stored=120,
            authors_evaluated=50,
            authors_matched=10,
            contributors_granted=4,
            roles_granted=5,
            completed=False,
            summary_announced=False,
            timed_out=True,
            total_windows=52,
            windows_done_total=5,
            prs_scanned=1500,
            champions_total=12,
            champions_in_discord=4,
        )
        replies: list[dict] = []
        bg_calls: list[tuple] = []
        with (
            mock.patch("aria.engagement.roles_sync.run_roles_backfill", return_value=partial),
            mock.patch(
                "aria.engagement.roles_sync.run_roles_backfill_background",
                side_effect=lambda *args, **kwargs: bg_calls.append((args, kwargs)),
            ),
            mock.patch(
                "aria.core.interactions.edit_original_interaction",
                side_effect=lambda _app, _tok, payload: replies.append(payload),
            ),
        ):
            _finish_roles_backfill(cfg, store, "tok", cfg.discord_application_id)
        self.assertEqual(len(replies), 1)
        self.assertIn("champions=12 in_discord=4", replies[0]["content"])
        self.assertIn("Continuing automatically in the background", replies[0]["content"])
        self.assertEqual(len(bg_calls), 1)


if __name__ == "__main__":
    unittest.main()
