"""Offline stdlib-only unit tests for contributor identity inference, metrics, and read surfaces."""
from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch
from urllib.request import Request, urlopen

from aria.core.config import Config
from aria.core.interactions import handle_interaction
from aria.core.internal_api import start_internal_api_server, stop_internal_api_server
from aria.core.store import Store
from aria.engagement.contributors import (
    backfill_contributors_from_history,
    build_contributors_snapshot,
    derive_activity_tier,
    process_discord_message_for_identity,
    refresh_single_contributor_metrics,
)
from aria.engagement.identity_graph import (
    CachedGitHubEvidenceResolver,
    DiscordUserNode,
    ExtractedGitHubRef,
    GitHubEntityInfo,
    GitHubUserNode,
    MessageNode,
    extract_github_refs,
    infer_contributor_identity,
)

_NOW_ISO = "2026-12-15T12:00:00+00:00"


class _StubResolver:
    """Offline mock resolver implementing resolve_entity and resolve_user."""

    def __init__(
        self,
        *,
        entities: dict[str, GitHubEntityInfo] | None = None,
        users: dict[str, GitHubUserNode] | None = None,
    ) -> None:
        self.entities = {k.lower(): v for k, v in (entities or {}).items()}
        self.users = {k.lower(): v for k, v in (users or {}).items()}

    def resolve_entity(self, ref: ExtractedGitHubRef) -> GitHubEntityInfo | None:
        return self.entities.get(ref.canonical_key.lower())

    def resolve_user(self, login: str) -> GitHubUserNode | None:
        return self.users.get((login or "").strip().lower())


class ContributorSchemaAndMigrationTests(unittest.TestCase):
    def test_migration_seeds_from_legacy_tables_and_respects_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "aria.db"
            conn = sqlite3.connect(str(db_path))
            conn.executescript(
                """
                CREATE TABLE github_links (
                    discord_id TEXT PRIMARY KEY,
                    github_login TEXT NOT NULL,
                    github_user_id INTEGER NOT NULL UNIQUE,
                    linked_at TEXT NOT NULL
                );
                CREATE TABLE github_discord_matches (
                    github_login TEXT PRIMARY KEY,
                    github_user_id INTEGER,
                    discord_id TEXT NOT NULL,
                    method TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    matched_at TEXT NOT NULL,
                    evidence TEXT NOT NULL DEFAULT ''
                );
                CREATE TABLE member_identity_notes (
                    discord_id TEXT PRIMARY KEY,
                    inferred_github_login TEXT,
                    evidence_json TEXT NOT NULL DEFAULT '[]',
                    message_links_json TEXT NOT NULL DEFAULT '[]',
                    confidence REAL NOT NULL DEFAULT 0.0,
                    last_message_id TEXT NOT NULL DEFAULT '',
                    last_seen_message_id TEXT NOT NULL DEFAULT '',
                    messages_scanned INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                );
                INSERT INTO github_links VALUES ('100000000000000001', 'alice-oauth', 42, '2026-01-01T00:00:00+00:00');
                INSERT INTO github_discord_matches VALUES (
                    'bob-matched', 102, '100000000000000002', 'exact_login', 0.91,
                    '2026-02-01T00:00:00+00:00', 'pr_author_first_person'
                );
                INSERT INTO member_identity_notes VALUES (
                    '100000000000000003', 'charlie-cand', '[{"signal":"issue_author","score":0.55}]',
                    '[]', 0.55, '', '', 2, '2026-02-02T00:00:00+00:00'
                );
                INSERT INTO member_identity_notes VALUES (
                    '100000000000000004', 'dana-note', '[{"signal":"pr_author","score":0.82}]',
                    '[]', 0.82, '', '', 5, '2026-02-03T00:00:00+00:00'
                );
                """
            )
            conn.commit()
            conn.close()

            store = Store(str(db_path))
            self.addCleanup(store.close)

            alice = store.get_contributor_by_discord("100000000000000001")
            self.assertIsNotNone(alice)
            self.assertEqual(alice["contributor_key"], "gh:42")
            self.assertEqual(alice["github_login"], "alice-oauth")
            self.assertEqual(alice["mapping_source"], "verified_oauth")
            self.assertEqual(alice["confidence"], 1.0)

            bob = store.get_contributor_by_discord("100000000000000002")
            self.assertIsNotNone(bob)
            self.assertEqual(bob["github_login"], "bob-matched")
            self.assertEqual(bob["mapping_source"], "inferred")
            self.assertAlmostEqual(bob["confidence"], 0.91, places=2)

            cands = store.list_contributor_candidates(discord_user_id="100000000000000003")
            self.assertEqual(len(cands), 1)
            self.assertEqual(cands[0]["github_login"], "charlie-cand")
            self.assertEqual(cands[0]["status"], "pending")

            dana_cands = store.list_contributor_candidates(discord_user_id="100000000000000004")
            self.assertEqual(len(dana_cands), 1)
            self.assertEqual(dana_cands[0]["github_login"], "dana-note")
            self.assertEqual(dana_cands[0]["status"], "pending")

            # Attempt to downgrade verified_oauth with inferred -> blocked
            after = store.upsert_contributor_identity(
                discord_user_id="100000000000000001",
                github_login="spoofed-login",
                github_id=99999,
                mapping_source="inferred",
                confidence=0.95,
            )
            self.assertEqual(after["github_login"], "alice-oauth")
            self.assertEqual(after["mapping_source"], "verified_oauth")
            self.assertEqual(after["confidence"], 1.0)

            # Manual override beats inferred and cannot be downgraded by inferred
            store.upsert_contributor_identity(
                discord_user_id="100000000000000002",
                github_login="bob-manual",
                github_id=555,
                mapping_source="manual",
                confidence=1.0,
            )
            bob_after = store.upsert_contributor_identity(
                discord_user_id="100000000000000002",
                github_login="bob-inferred-later",
                mapping_source="inferred",
                confidence=0.99,
            )
            self.assertEqual(bob_after["github_login"], "bob-manual")
            self.assertEqual(bob_after["mapping_source"], "manual")

    def test_part2_github_only_row_and_later_discord_merge_preserves_metrics(self) -> None:
        store = Store(":memory:")
        self.addCleanup(store.close)

        gh_only = store.upsert_contributor_identity(
            discord_user_id=None,
            github_login="gh-only-dev",
            github_id=777001,
            mapping_source="github_only",
            confidence=1.0,
        )
        self.assertEqual(gh_only["contributor_key"], "gh:777001")
        self.assertIsNone(gh_only["discord_user_id"])
        self.assertEqual(gh_only["mapping_source"], "github_only")

        store.upsert_contributor_metrics(
            "gh:777001",
            "BerriAI/litellm",
            {"merged_prs": 9, "activity_tier": "core"},
        )

        # Later, Discord user links via OAuth -> merges cleanly into gh:777001 and preserves metrics
        store.link_account("200000000000000001", "gh-only-dev", 777001, _NOW_ISO)
        merged = store.get_contributor_by_github_id(777001)
        self.assertIsNotNone(merged)
        self.assertEqual(merged["discord_user_id"], "200000000000000001")
        self.assertEqual(merged["mapping_source"], "verified_oauth")
        metrics = store.get_contributor_metrics("gh:777001", "BerriAI/litellm")
        self.assertIsNotNone(metrics)
        self.assertEqual(metrics["merged_prs"], 9)


class IdentityGraphDfsTests(unittest.TestCase):
    def test_extracts_all_github_ref_types_from_content_and_embeds(self) -> None:
        msg = MessageNode(
            message_id="m1",
            channel_id="c1",
            content=(
                "my github is @alice-dev — opened https://github.com/BerriAI/litellm/pull/101 "
                "and https://github.com/BerriAI/litellm/issues/202 "
                "commit https://github.com/BerriAI/litellm/commit/abcdef123456 "
                "gist https://gist.github.com/alice-dev/deadbeef1234567890"
            ),
            embeds=(
                {"url": "https://github.com/alice-dev"},
                {"url": "https://github.com/alice-dev/litellm"},
            ),
        )
        refs = extract_github_refs(msg.content, embeds=msg.embeds)
        kinds = {r.kind for r in refs}
        self.assertIn("self_claim", kinds)
        self.assertIn("pr", kinds)
        self.assertIn("issue", kinds)
        self.assertIn("commit", kinds)
        self.assertIn("gist", kinds)
        self.assertIn("profile", kinds)
        self.assertIn("repo", kinds)

    def test_own_pr_first_person_is_accepted(self) -> None:
        resolver = _StubResolver(
            entities={
                "pr:berriai/litellm#101": GitHubEntityInfo(
                    kind="pr",
                    entity_key="pr:berriai/litellm#101",
                    author_login="alice-dev",
                    author_id=10001,
                    author_association="CONTRIBUTOR",
                    comments_count=2,
                )
            },
            users={
                "alice-dev": GitHubUserNode(
                    login="alice-dev",
                    github_id=10001,
                    name="Alice Dev",
                    bio="Building with LiteLLM",
                    repos=({"name": "litellm", "fork": True, "parent": {"full_name": "BerriAI/litellm"}},),
                )
            },
        )
        user = DiscordUserNode(discord_user_id="300000000000000001", username="alicedev", display_name="Alice Dev")
        msgs = [
            MessageNode(
                message_id="m1",
                channel_id="c1",
                content="I just opened my PR https://github.com/BerriAI/litellm/pull/101 for review!",
            )
        ]
        res = infer_contributor_identity(user, msgs, resolver=resolver, accept_threshold=0.70)
        self.assertEqual(res.accepted_login, "alice-dev")
        self.assertEqual(res.accepted_github_id, 10001)
        self.assertGreaterEqual(res.accepted_score, 0.70)
        self.assertTrue(any(ev.get("depth") == 4 for ev in res.accepted_evidence))

    def test_someone_elses_pr_and_third_party_question_is_rejected(self) -> None:
        resolver = _StubResolver(
            entities={
                "pr:berriai/litellm#456": GitHubEntityInfo(
                    kind="pr",
                    entity_key="pr:berriai/litellm#456",
                    author_login="unrelated-author",
                    author_id=20002,
                    author_association="CONTRIBUTOR",
                    comments_count=15,
                    participants_count=8,
                )
            },
            users={
                "unrelated-author": GitHubUserNode(
                    login="unrelated-author",
                    github_id=20002,
                    name="Someone Completely Different",
                )
            },
        )
        user = DiscordUserNode(discord_user_id="300000000000000002", username="curious_user", display_name="Curious")
        msgs = [
            MessageNode(
                message_id="m2",
                channel_id="c1",
                content="Anyone know when https://github.com/BerriAI/litellm/pull/456 will be merged?",
                is_reply=True,
            )
        ]
        res = infer_contributor_identity(user, msgs, resolver=resolver, accept_threshold=0.70)
        self.assertIsNone(res.accepted_login)
        if res.candidates:
            self.assertLess(res.candidates[0].score, 0.50)

    def test_maintainer_and_bot_accounts_are_rejected(self) -> None:
        resolver = _StubResolver(
            entities={
                "pr:berriai/litellm#500": GitHubEntityInfo(
                    kind="pr",
                    entity_key="pr:berriai/litellm#500",
                    author_login="krrishdholakia",
                    author_id=9001,
                    author_association="OWNER",
                    comments_count=3,
                ),
                "pr:berriai/litellm#501": GitHubEntityInfo(
                    kind="pr",
                    entity_key="pr:berriai/litellm#501",
                    author_login="dependabot[bot]",
                    author_id=49699333,
                    author_type="Bot",
                ),
            },
            users={
                "krrishdholakia": GitHubUserNode(login="krrishdholakia", github_id=9001, author_association="OWNER"),
                "dependabot[bot]": GitHubUserNode(login="dependabot[bot]", github_id=49699333, user_type="Bot"),
            },
        )
        user = DiscordUserNode(discord_user_id="300000000000000003", username="random_member", display_name="Random")
        msgs = [
            MessageNode(
                message_id="m3",
                channel_id="c1",
                content="I submitted https://github.com/BerriAI/litellm/pull/500 and https://github.com/BerriAI/litellm/pull/501",
            )
        ]
        res = infer_contributor_identity(
            user,
            msgs,
            resolver=resolver,
            maintainer_logins={"krrishdholakia"},
            accept_threshold=0.70,
        )
        self.assertIsNone(res.accepted_login)
        logins = {c.github_login.lower() for c in res.candidates}
        self.assertNotIn("dependabot[bot]", logins)
        for cand in res.candidates:
            if cand.github_login.lower() == "krrishdholakia":
                self.assertTrue(cand.is_maintainer)

    def test_ambiguity_tie_stores_candidates_without_auto_accept(self) -> None:
        resolver = _StubResolver(
            entities={
                "pr:berriai/litellm#601": GitHubEntityInfo(
                    kind="pr", entity_key="pr:berriai/litellm#601", author_login="dev-alpha", author_id=601
                ),
                "pr:berriai/litellm#602": GitHubEntityInfo(
                    kind="pr", entity_key="pr:berriai/litellm#602", author_login="dev-beta", author_id=602
                ),
            },
            users={
                "dev-alpha": GitHubUserNode(login="dev-alpha", github_id=601),
                "dev-beta": GitHubUserNode(login="dev-beta", github_id=602),
            },
        )
        user = DiscordUserNode(discord_user_id="300000000000000004", username="ambiguous_poster", display_name="Ambiguous")
        msgs = [
            MessageNode(message_id="m1", channel_id="c1", content="I opened https://github.com/BerriAI/litellm/pull/601"),
            MessageNode(message_id="m2", channel_id="c1", content="I opened https://github.com/BerriAI/litellm/pull/602"),
        ]
        res = infer_contributor_identity(user, msgs, resolver=resolver, accept_threshold=0.60)
        self.assertIsNone(res.accepted_login)
        self.assertEqual(len(res.candidates), 2)

    def test_cycle_handling_and_back_edges_score_cleanly(self) -> None:
        resolver = _StubResolver(
            entities={
                "pr:berriai/litellm#701": GitHubEntityInfo(
                    kind="pr",
                    entity_key="pr:berriai/litellm#701",
                    author_login="cycle-dev",
                    author_id=701,
                    linked_urls=("https://github.com/BerriAI/litellm/pull/701",),
                ),
                "pr:berriai/litellm#702": GitHubEntityInfo(
                    kind="pr",
                    entity_key="pr:berriai/litellm#702",
                    author_login="cycle-dev",
                    author_id=701,
                ),
            },
            users={
                "cycle-dev": GitHubUserNode(
                    login="cycle-dev",
                    github_id=701,
                    name="Cycle Dev",
                    bio="Discord: cycle_user (300000000000000005)",
                    twitter_username="cycle_user",
                    blog="https://cycle_user.dev",
                    repos=({"name": "litellm", "fork": True, "parent": "berriai/litellm"},),
                    linked_urls=("https://github.com/BerriAI/litellm/pull/701",),
                )
            },
        )
        user = DiscordUserNode(discord_user_id="300000000000000005", username="cycle_user", display_name="Cycle Dev")
        msgs = [
            MessageNode(
                message_id="m1",
                channel_id="c1",
                content="Check my PR https://github.com/BerriAI/litellm/pull/701 and https://github.com/BerriAI/litellm/pull/702",
            )
        ]
        res = infer_contributor_identity(user, msgs, resolver=resolver, accept_threshold=0.70)
        self.assertEqual(res.accepted_login, "cycle-dev")
        self.assertGreaterEqual(res.cycles_pruned, 1)
        signals = {ev["signal"] for ev in res.accepted_evidence}
        self.assertTrue(any("back_edge" in s for s in signals))

    def test_multi_author_poster_penalty_reduces_false_positives(self) -> None:
        resolver = _StubResolver(
            entities={
                "pr:berriai/litellm#801": GitHubEntityInfo(
                    kind="pr", entity_key="pr:berriai/litellm#801", author_login="author-one", author_id=801
                ),
                "pr:berriai/litellm#802": GitHubEntityInfo(
                    kind="pr", entity_key="pr:berriai/litellm#802", author_login="author-two", author_id=802
                ),
                "pr:berriai/litellm#803": GitHubEntityInfo(
                    kind="pr", entity_key="pr:berriai/litellm#803", author_login="author-three", author_id=803
                ),
            },
            users={
                "author-one": GitHubUserNode(login="author-one", github_id=801),
                "author-two": GitHubUserNode(login="author-two", github_id=802),
                "author-three": GitHubUserNode(login="author-three", github_id=803),
            },
        )
        user = DiscordUserNode(discord_user_id="300000000000000006", username="triage_helper", display_name="Helper")
        msgs = [
            MessageNode(message_id="m1", channel_id="c1", content="See https://github.com/BerriAI/litellm/pull/801"),
            MessageNode(message_id="m2", channel_id="c1", content="See https://github.com/BerriAI/litellm/pull/802"),
            MessageNode(message_id="m3", channel_id="c1", content="See https://github.com/BerriAI/litellm/pull/803"),
        ]
        res = infer_contributor_identity(user, msgs, resolver=resolver, accept_threshold=0.70)
        self.assertIsNone(res.accepted_login)
        for cand in res.candidates:
            self.assertLess(cand.score, 0.55)

    def test_cached_resolver_uses_sqlite_cache_without_network(self) -> None:
        store = Store(":memory:")
        self.addCleanup(store.close)
        store.save_github_entity_cache(
            "user:cached-dev",
            {"login": "cached-dev", "github_id": 1234, "user_type": "User", "name": "Cached Dev"},
            _NOW_ISO,
        )
        store.upsert_pull(
            repository="BerriAI/litellm",
            number=900,
            github_user_id=1234,
            github_login="cached-dev",
            merged_at="2026-12-01T00:00:00Z",
            title="Add test",
            labels=[],
            files=[],
        )
        resolver = CachedGitHubEvidenceResolver(
            store=store,
            allow_network=False,
            now_fn=lambda: datetime(2026, 12, 15, 12, 0, tzinfo=timezone.utc),
        )
        pr_ref = ExtractedGitHubRef(
            kind="pr",
            canonical_key="pr:berriai/litellm#900",
            url="https://github.com/BerriAI/litellm/pull/900",
            owner="BerriAI",
            repo="litellm",
            number=900,
        )
        with patch("aria.engagement.identity_graph.fetch_pull_request") as mock_pr, patch(
            "aria.engagement.identity_graph.fetch_user_profile"
        ) as mock_user:
            pr = resolver.resolve_entity(pr_ref)
            user = resolver.resolve_user("cached-dev")
            mock_pr.assert_not_called()
            mock_user.assert_not_called()
        self.assertIsNotNone(pr)
        self.assertEqual(pr.author_login, "cached-dev")
        self.assertIsNotNone(user)
        self.assertEqual(user.github_id, 1234)


class MetricsAndLifecycleTests(unittest.TestCase):
    def test_derive_activity_tier_buckets(self) -> None:
        now = datetime(2026, 12, 15, tzinfo=timezone.utc)
        self.assertEqual(
            derive_activity_tier(
                merged_prs=5,
                contributions_30d=2,
                contributions_90d=6,
                discord_active_days_30d=4,
                first_contribution_at="2026-01-10T00:00:00Z",
                now=now,
            ),
            "core",
        )
        self.assertEqual(
            derive_activity_tier(
                merged_prs=1,
                contributions_30d=1,
                contributions_90d=1,
                discord_active_days_30d=0,
                first_contribution_at="2026-12-01T00:00:00Z",
                now=now,
            ),
            "new",
        )
        self.assertEqual(
            derive_activity_tier(
                merged_prs=2,
                contributions_30d=1,
                contributions_90d=2,
                discord_active_days_30d=3,
                first_contribution_at="2026-06-01T00:00:00Z",
                now=now,
            ),
            "active",
        )
        self.assertEqual(
            derive_activity_tier(
                merged_prs=2,
                contributions_30d=0,
                contributions_90d=0,
                discord_active_days_30d=0,
                first_contribution_at="2025-01-01T00:00:00Z",
                now=now,
            ),
            "dormant",
        )

    def test_metrics_refresh_unions_discord_activity_and_graphql(self) -> None:
        store = Store(":memory:")
        self.addCleanup(store.close)
        cfg = Config("discord-tok", "111", "222", discord_guild_id="999000000000000001", github_token="ghp_test")
        row = store.upsert_contributor_identity(
            discord_user_id="400000000000000001",
            discord_username="metric_dev",
            discord_display_name="Metric Dev",
            github_login="metric-dev",
            github_id=40010,
            mapping_source="verified_oauth",
            confidence=1.0,
        )
        now = datetime(2026, 12, 15, 12, 0, tzinfo=timezone.utc)
        day_recent = (now - timedelta(days=5)).strftime("%Y-%m-%d")
        day_older = (now - timedelta(days=45)).strftime("%Y-%m-%d")
        for _ in range(4):
            store.record_contributor_discord_activity("999000000000000001", "400000000000000001", day=day_recent)
        from aria.core.insights import hash_member_id

        store.record_insights_message(
            "999000000000000001",
            day_older,
            "555000000000000001",
            "general",
            hash_member_id("999000000000000001", "400000000000000001"),
            updated_at=now.isoformat(),
        )
        store.upsert_pull(
            repository="BerriAI/litellm",
            number=101,
            github_user_id=40010,
            github_login="metric-dev",
            merged_at="2026-12-10T00:00:00Z",
            title="Test PR",
            labels=[],
            files=[],
        )
        store.save_review_thread(
            repository="BerriAI/litellm",
            number=101,
            channel_id="555000000000000001",
            message_id="555000000000000088",
            thread_id="555000000000000099",
            created_at=now.isoformat(),
        )
        store.record_grant("400000000000000001", "merged_prs:1", "Contributor", now.isoformat())

        fake_graphql_response = {
            "data": {
                "user": {"databaseId": 40010, "login": "metric-dev"},
                "merged": {"issueCount": 6},
                "open": {"issueCount": 1},
                "closedUnmerged": {"issueCount": 2},
                "issuesOpened": {"issueCount": 3},
                "reviewed": {"issueCount": 2},
                "commented": {"issueCount": 2},
                "recent30": {"issueCount": 3},
                "recent90": {"issueCount": 5},
                "firstContrib": {"nodes": [{"createdAt": "2026-01-10T00:00:00Z", "mergedAt": "2026-01-12T00:00:00Z"}]},
                "lastContrib": {"nodes": [{"createdAt": "2026-12-09T00:00:00Z", "mergedAt": "2026-12-10T00:00:00Z", "updatedAt": "2026-12-10T00:00:00Z"}]},
            }
        }
        with patch("aria.engagement.contributors.github_rate_limit_status", return_value=(5000, None)), patch(
            "aria.engagement.contributors.github_graphql", return_value=fake_graphql_response
        ):
            metrics = refresh_single_contributor_metrics(
                cfg,
                store,
                row,
                allow_github=True,
                now=now,
            )

        self.assertEqual(metrics["merged_prs"], 6)
        self.assertEqual(metrics["open_prs"], 1)
        self.assertEqual(metrics["closed_unmerged_prs"], 2)
        self.assertEqual(metrics["issues_opened"], 3)
        self.assertEqual(metrics["reviews_comments"], 4)
        self.assertEqual(metrics["contributions_30d"], 3)
        self.assertEqual(metrics["contributions_90d"], 5)
        self.assertEqual(metrics["discord_messages_30d"], 4)
        self.assertEqual(metrics["discord_active_days_30d"], 1)
        self.assertEqual(metrics["discord_active_days_90d"], 2)
        self.assertEqual(metrics["aria_reviewed_prs"], 1)
        self.assertAlmostEqual(metrics["merge_rate"], 6 / 8, places=3)
        self.assertEqual(metrics["activity_tier"], "core")
        self.assertTrue(len(metrics["earned_roles"]) >= 1)

    def test_incremental_on_message_and_backfill_persist_identity(self) -> None:
        store = Store(":memory:")
        self.addCleanup(store.close)
        cfg = Config("discord-tok", "111", "222", discord_guild_id="999000000000000001")
        now_iso = datetime.now(timezone.utc).isoformat()
        store.save_github_entity_cache(
            "entity:pr:berriai/litellm#333",
            {
                "kind": "pr",
                "entity_key": "pr:berriai/litellm#333",
                "author_login": "inc-dev",
                "author_id": 33301,
                "author_association": "CONTRIBUTOR",
                "comments_count": 1,
            },
            now_iso,
        )
        store.save_github_entity_cache(
            "user:inc-dev",
            {
                "login": "inc-dev",
                "github_id": 33301,
                "user_type": "User",
                "name": "Inc Dev",
                "bio": "discord: inc_dev",
                "repos": [{"name": "litellm", "fork": True, "parent": {"full_name": "BerriAI/litellm"}}],
            },
            now_iso,
        )

        ran = process_discord_message_for_identity(
            cfg,
            store,
            guild_id="999000000000000001",
            discord_user_id="500000000000000001",
            username="inc_dev",
            display_name="Inc Dev",
            message_id="9901",
            channel_id="555000000000000001",
            content="I opened my PR https://github.com/BerriAI/litellm/pull/333 please take a look",
            embeds=[],
            is_reply=False,
            created_at=datetime.now(timezone.utc),
            background=False,
            allow_network=False,
        )
        self.assertTrue(ran)
        found = store.get_contributor_by_discord("500000000000000001")
        self.assertIsNotNone(found)
        self.assertEqual(found["github_login"], "inc-dev")
        self.assertEqual(found["mapping_source"], "inferred")

        # Backfill from pr_link_posters history
        store.record_pr_link_poster(
            "BerriAI/litellm",
            444,
            "500000000000000002",
            "888000000000000444",
            now_iso,
            message_text="I opened my PR https://github.com/BerriAI/litellm/pull/444",
        )
        store.save_github_entity_cache(
            "entity:pr:berriai/litellm#444",
            {
                "kind": "pr",
                "entity_key": "pr:berriai/litellm#444",
                "author_login": "hist-dev",
                "author_id": 44401,
                "author_association": "CONTRIBUTOR",
                "comments_count": 0,
            },
            now_iso,
        )
        store.save_github_entity_cache(
            "user:hist-dev",
            {
                "login": "hist-dev",
                "github_id": 44401,
                "user_type": "User",
                "name": "Hist Dev",
                "bio": "discord: 500000000000000002",
            },
            now_iso,
        )
        summary = backfill_contributors_from_history(cfg, store, allow_network=False)
        self.assertGreaterEqual(summary["users_scanned"], 1)
        hist = store.get_contributor_by_discord("500000000000000002")
        self.assertIsNotNone(hist)
        self.assertEqual(hist["github_login"], "hist-dev")


class ContributorCommandAndInternalApiTests(unittest.TestCase):
    def test_contributor_slash_command_is_maintainer_only_ephemeral_and_sanitized(self) -> None:
        store = Store(":memory:")
        self.addCleanup(store.close)
        cfg = Config(
            "discord-tok",
            "111",
            "222",
            discord_guild_id="999000000000000001",
            review_maintainer_role_id="777000000000000001",
        )
        store.upsert_contributor_identity(
            discord_user_id="600000000000000001",
            discord_username="evil @everyone ghp_123456789012345678901234567890123456",
            discord_display_name="Alice @here",
            github_login="alice-safe",
            github_id=60010,
            mapping_source="verified_oauth",
            confidence=1.0,
        )
        store.upsert_contributor_candidate(
            discord_user_id="600000000000000002",
            github_login="maybe-dev",
            score=0.52,
            discord_username="Bob @everyone",
            evidence=[{"signal": "pr_author", "score": 0.52}],
        )

        # Non-maintainer is rejected ephemerally
        non_mod_payload = {
            "type": 2,
            "guild_id": "999000000000000001",
            "data": {"name": "contributor", "options": [{"name": "action", "value": "lookup"}, {"name": "query", "value": "alice-safe"}]},
            "member": {"user": {"id": "999900000000000001"}, "roles": [], "permissions": "0"},
        }
        resp = handle_interaction(cfg, store, non_mod_payload)
        self.assertEqual(resp["data"]["flags"], 64)
        self.assertIn("only mods", resp["data"]["content"].lower())

        # Maintainer (with Manage Messages permission) lookup returns ephemeral sanitized profile
        mod_lookup = {
            "type": 2,
            "guild_id": "999000000000000001",
            "data": {
                "name": "contributor",
                "options": [
                    {"name": "action", "value": "lookup"},
                    {"name": "query", "value": "alice-safe"},
                ],
            },
            "member": {"user": {"id": "100000000000000009"}, "roles": ["777000000000000001"], "permissions": str(0x2000)},
        }
        resp = handle_interaction(cfg, store, mod_lookup)
        self.assertEqual(resp["data"]["flags"], 64)
        body = resp["data"]["content"]
        self.assertIn("alice-safe", body)
        self.assertNotIn("@everyone", body)
        self.assertNotIn("@here", body)
        self.assertNotIn("ghp_1234567890", body)

        # Maintainer low-confidence candidates listing
        mod_cands = {
            "type": 2,
            "guild_id": "999000000000000001",
            "data": {"name": "contributor", "options": [{"name": "action", "value": "candidates"}]},
            "member": {"user": {"id": "100000000000000009"}, "roles": ["777000000000000001"], "permissions": str(0x2000)},
        }
        resp = handle_interaction(cfg, store, mod_cands)
        self.assertEqual(resp["data"]["flags"], 64)
        self.assertIn("maybe-dev", resp["data"]["content"])
        self.assertNotIn("@everyone", resp["data"]["content"])

    def test_internal_api_contributors_and_lookup_endpoints(self) -> None:
        store = Store(":memory:")
        self.addCleanup(store.close)
        token = "internal-contrib-secret-xyz"
        cfg = Config(
            "discord-tok",
            "111",
            "222",
            discord_guild_id="999000000000000001",
            internal_api_token=token,
            internal_api_port=0,
        )
        store.upsert_contributor_identity(
            discord_user_id="700000000000000001",
            discord_username="alice",
            discord_display_name="Alice",
            github_login="alice-gh",
            github_id=70010,
            mapping_source="verified_oauth",
            confidence=1.0,
        )
        store.upsert_contributor_metrics(
            "gh:70010",
            "BerriAI/litellm",
            {"merged_prs": 7, "contributions_30d": 2, "activity_tier": "core"},
        )
        store.upsert_contributor_candidate(
            discord_user_id="700000000000000002",
            github_login="bob-cand",
            score=0.54,
            discord_username="bob",
        )

        srv = start_internal_api_server(cfg, store=store, host="127.0.0.1", port=0, prefer_aiohttp=False)
        self.addCleanup(stop_internal_api_server, srv)

        headers = {"Authorization": f"Bearer {token}"}
        req = Request(f"http://127.0.0.1:{srv.port}/internal/contributors", headers=headers)
        with urlopen(req, timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            payload = json.loads(resp.read().decode("utf-8"))
        self.assertTrue(payload["available"])
        self.assertEqual(payload["summary"]["total"], 1)
        self.assertEqual(payload["summary"]["low_confidence_candidates"], 1)
        self.assertEqual(payload["contributors"][0]["github_login"], "alice-gh")
        self.assertEqual(payload["contributors"][0]["metrics"]["merged_prs"], 7)

        lookup_req = Request(f"http://127.0.0.1:{srv.port}/internal/contributors/lookup?q=alice-gh", headers=headers)
        with urlopen(lookup_req, timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            found = json.loads(resp.read().decode("utf-8"))
        self.assertEqual(found["contributor"]["github_login"], "alice-gh")
        self.assertEqual(found["contributor"]["metrics"]["merged_prs"], 7)

        snap = build_contributors_snapshot(store, repository="BerriAI/litellm", tier="core", sort_by="merged_prs")
        self.assertEqual(len(snap["contributors"]), 1)
        self.assertEqual(snap["contributors"][0]["github_url"], "https://github.com/alice-gh")


if __name__ == "__main__":
    unittest.main()
