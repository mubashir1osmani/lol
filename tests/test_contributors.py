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
    infer_and_persist_for_discord_user,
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
                CREATE TABLE IF NOT EXISTS role_grants (
                    discord_id TEXT NOT NULL,
                    role_key TEXT NOT NULL,
                    role_name TEXT NOT NULL,
                    granted_at TEXT NOT NULL,
                    announced_at TEXT,
                    PRIMARY KEY (discord_id, role_key)
                );
                INSERT INTO role_grants VALUES ('100000000000000003', 'contributor', 'Contributor', '2026-02-01T00:00:00+00:00', NULL);
                INSERT INTO role_grants VALUES ('100000000000000004', 'contributor', 'Contributor', '2026-02-01T00:00:00+00:00', NULL);
                INSERT INTO github_links VALUES ('100000000000000001', 'alice-oauth', 42, '2026-01-01T00:00:00+00:00');
                INSERT INTO github_discord_matches VALUES (
                    'bob-matched', 102, '100000000000000002', 'exact_login', 0.91,
                    '2026-02-01T00:00:00+00:00', 'pr_author_first_person'
                );
                INSERT INTO member_identity_notes VALUES (
                    '100000000000000003', 'charlie-cand', '[{"signal":"issue_url_author","score":0.55}]',
                    '["https://discord.com/channels/999/888/777"]', 0.55, '', '', 2, '2026-02-02T00:00:00+00:00'
                );
                INSERT INTO member_identity_notes VALUES (
                    '100000000000000004', 'dana-note', '[{"signal":"pr_url_author","score":0.82}]',
                    '["https://discord.com/channels/999/888/778"]', 0.82, '', '', 5, '2026-02-03T00:00:00+00:00'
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
            evidence=[{
                "signal": "pr_url_author",
                "score": 0.54,
                "depth": 2,
                "url": "https://github.com/BerriAI/litellm/pull/100",
                "message_url": "https://discord.com/channels/100/200/300",
            }],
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


class ContributorCandidateIdAndEvidenceRegressionTests(unittest.TestCase):
    """Regression tests for the production candidate ID & topic-note bug."""

    OWNER_DISCORD_ID = "557567844511121410"
    BOGUS_NON_USER_ID = "1516152630953639936"
    OWNER_GITHUB_LOGIN = "mubashir1osmani"
    EXACT_TOPIC_NOTE = (
        "code_topic:proxy,server: <@557567844511121410> We are using a proxy server"
    )

    def test_mentions_and_code_topic_never_produce_identity_or_attribute_mentioned_user(self) -> None:
        from aria.engagement.identity_graph import (
            DiscordUserNode,
            MessageNode,
            infer_contributor_identity,
            strip_discord_mentions,
        )
        from aria.engagement.matcher import _flatten_search_messages, analyze_member_messages

        # 1. Mentions are stripped before any matching.
        self.assertEqual(
            strip_discord_mentions("<@557567844511121410> We are using a proxy server"),
            "We are using a proxy server",
        )
        self.assertEqual(strip_discord_mentions("<@!557567844511121410>"), "")

        # 2. Legacy matcher never infers identity from code_topic overlap or @mentions.
        analysis = analyze_member_messages(
            "888000111222333444",
            [
                {
                    "id": self.BOGUS_NON_USER_ID,
                    "channel_id": "1175143623420035123",
                    "author": {"id": "888000111222333444"},
                    "content": f"<@{self.OWNER_DISCORD_ID}> We are using a proxy server",
                }
            ],
            "BerriAI/litellm",
            guild_id="999000111222333444",
            pr_number_to_author={101: self.OWNER_GITHUB_LOGIN},
            author_pr_files={self.OWNER_GITHUB_LOGIN: {"litellm/proxy/proxy_server.py"}},
            author_pr_titles={self.OWNER_GITHUB_LOGIN: ["Fix proxy server routing"]},
        )
        self.assertIsNone(analysis["inferred_github_login"])
        self.assertEqual(analysis["confidence"], 0.0)
        self.assertFalse(any("code_topic:" in n for n in analysis["evidence"]))

        # 3. _flatten_search_messages drops messages missing a matching author.id.
        flattened = _flatten_search_messages(
            {
                "messages": [
                    [{"id": self.BOGUS_NON_USER_ID, "content": "missing author"}],
                    [{"id": "1516152630953639937", "author": {"id": "999999999999999999"}, "content": "wrong author"}],
                    [{"id": "1516152630953639938", "author": {"id": self.OWNER_DISCORD_ID}, "content": "real author"}],
                ]
            },
            self.OWNER_DISCORD_ID,
        )
        self.assertEqual([m["id"] for m in flattened], ["1516152630953639938"])

        # 4. DFS inference produces zero candidates for a mention-only / topic message.
        result = infer_contributor_identity(
            DiscordUserNode(discord_user_id="888000111222333444", username="otheruser"),
            [
                MessageNode(
                    message_id=self.BOGUS_NON_USER_ID,
                    content=f"<@{self.OWNER_DISCORD_ID}> We are using a proxy server",
                    channel_id="1175143623420035123",
                    message_url=(
                        f"https://discord.com/channels/999000111222333444/"
                        f"1175143623420035123/{self.BOGUS_NON_USER_ID}"
                    ),
                )
            ],
            resolver=_StubResolver(),
        )
        self.assertIsNone(result.accepted_login)
        self.assertEqual(result.candidates, ())

        # Mentioning someone's Discord ID before their GitHub URL must not count as a self-claim
        # or match their handle via the stripped mention token.
        mention_url_res = infer_contributor_identity(
            DiscordUserNode(discord_user_id="888000111222333444", username="helper"),
            [
                MessageNode(
                    message_id="1516152630953639940",
                    content=f"<@{self.OWNER_DISCORD_ID}> https://github.com/{self.OWNER_GITHUB_LOGIN}",
                    channel_id="1175143623420035123",
                )
            ],
            resolver=_StubResolver(
                users={
                    self.OWNER_GITHUB_LOGIN: GitHubUserNode(
                        login=self.OWNER_GITHUB_LOGIN,
                        github_id=99001,
                        name="Mubashir",
                        bio="",
                    )
                }
            ),
        )
        self.assertIsNone(mention_url_res.accepted_login)

    def test_v1_migration_rejects_non_author_id_and_code_topic_note(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "v1_bug.db"
            conn = sqlite3.connect(str(db_path))
            conn.executescript(
                f"""
                CREATE TABLE member_identity_notes (
                    discord_id TEXT PRIMARY KEY,
                    inferred_github_login TEXT NOT NULL DEFAULT '',
                    evidence_json TEXT NOT NULL DEFAULT '[]',
                    message_links_json TEXT NOT NULL DEFAULT '[]',
                    confidence REAL NOT NULL DEFAULT 0.0,
                    last_message_id TEXT NOT NULL DEFAULT '',
                    last_seen_message_id TEXT NOT NULL DEFAULT '',
                    messages_scanned INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                );
                INSERT INTO member_identity_notes VALUES (
                    '{self.BOGUS_NON_USER_ID}', '{self.OWNER_GITHUB_LOGIN}',
                    '{json.dumps([self.EXACT_TOPIC_NOTE])}',
                    '["https://discord.com/channels/999000111222333444/1175143623420035123/{self.BOGUS_NON_USER_ID}"]',
                    0.55, '{self.BOGUS_NON_USER_ID}', '{self.BOGUS_NON_USER_ID}', 1,
                    '2026-03-01T00:00:00+00:00'
                );
                """
            )
            conn.commit()
            conn.close()

            store = Store(str(db_path))
            self.addCleanup(store.close)
            self.assertEqual(store.list_contributor_candidates(), [])
            self.assertIsNone(store.get_contributor_by_discord(self.BOGUS_NON_USER_ID))

    def test_non_user_id_and_zero_weight_guards_in_store_incremental_and_backfill(self) -> None:
        store = Store(":memory:")
        self.addCleanup(store.close)
        cfg = Config("discord-tok", "111", "222", discord_guild_id="999000111222333444")

        # Record a real review thread whose message_id is BOGUS_NON_USER_ID so the DB knows it's a message ID.
        store._conn.execute(
            "INSERT INTO review_threads (repository, number, channel_id, message_id, thread_id, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                "BerriAI/litellm",
                42,
                "1175143623420035123",
                self.BOGUS_NON_USER_ID,
                "1516152630953639999",
                "2026-03-01T00:00:00+00:00",
            ),
        )
        store._conn.commit()
        self.assertTrue(store.is_non_user_discord_id(self.BOGUS_NON_USER_ID))

        # Store rejects non-user snowflake IDs and zero-weight evidence in candidates.
        self.assertFalse(
            store.upsert_contributor_candidate(
                discord_user_id=self.BOGUS_NON_USER_ID,
                github_login=self.OWNER_GITHUB_LOGIN,
                score=0.55,
                evidence=[{"signal": "pr_url_author", "score": 0.55, "depth": 2}],
            )
        )
        self.assertFalse(
            store.upsert_contributor_candidate(
                discord_user_id=self.OWNER_DISCORD_ID,
                github_login=self.OWNER_GITHUB_LOGIN,
                score=0.55,
                evidence=[{"signal": "member_identity_note", "score": 0.0, "detail": self.EXACT_TOPIC_NOTE}],
            )
        )
        self.assertEqual(store.list_contributor_candidates(), [])

        # Incremental path rejects message_id/channel_id/guild_id masquerading as discord_user_id.
        ran = process_discord_message_for_identity(
            cfg,
            store,
            guild_id="999000111222333444",
            channel_id="1175143623420035123",
            message_id=self.BOGUS_NON_USER_ID,
            discord_user_id=self.BOGUS_NON_USER_ID,
            username="",
            display_name="",
            content=f"my profile is https://github.com/{self.OWNER_GITHUB_LOGIN}",
            allow_network=False,
        )
        self.assertFalse(ran)
        self.assertIsNone(store.get_contributor_by_discord(self.BOGUS_NON_USER_ID))

        # Unknown ID with no profile name and not in known authors does not create a bare discord:<id> row.
        res = infer_and_persist_for_discord_user(
            cfg,
            store,
            DiscordUserNode(discord_user_id="1516152630953639900"),
            [
                MessageNode(
                    message_id="1516152630953639901",
                    content=f"my profile is https://github.com/{self.OWNER_GITHUB_LOGIN}",
                )
            ],
            resolver=_StubResolver(),
            allow_network=False,
        )
        self.assertIsNone(res)
        self.assertIsNone(store.get_contributor_by_discord("1516152630953639900"))

        # Backfill skips pr_link_posters rows whose discord_id is a message/channel ID.
        store._conn.execute(
            "INSERT INTO pr_link_posters (repo, pr_number, discord_id, message_id, message_text, ts) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                "BerriAI/litellm",
                42,
                self.BOGUS_NON_USER_ID,
                self.BOGUS_NON_USER_ID,
                "my PR https://github.com/BerriAI/litellm/pull/42",
                "2026-03-01T00:00:00+00:00",
            ),
        )
        store._conn.commit()
        summary = backfill_contributors_from_history(
            cfg,
            store,
            resolver=_StubResolver(),
            allow_network=False,
        )
        self.assertEqual(summary["users_scanned"], 0)
        self.assertIsNone(store.get_contributor_by_discord(self.BOGUS_NON_USER_ID))

    def test_repair_migration_v2_cleans_bad_rows_and_preserves_verified_and_manual(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "prod_repair.db"
            # Bootstrap schema first, then simulate pre-fix production rows and clear v2 migration marker.
            seed_store = Store(str(db_path))
            seed_store.close()

            conn = sqlite3.connect(str(db_path))
            conn.execute("DELETE FROM schema_migrations WHERE name = 'contributors_identity_repair_v2'")
            # Known authors: owner (verified_oauth), manual dev, and valid candidate author.
            conn.execute(
                "INSERT INTO github_links VALUES (?, ?, ?, ?)",
                (self.OWNER_DISCORD_ID, self.OWNER_GITHUB_LOGIN, 1001, "2026-01-01T00:00:00+00:00"),
            )
            conn.execute(
                "INSERT INTO contributors "
                "(contributor_key, discord_user_id, discord_username, discord_display_name, "
                "github_login, github_id, mapping_source, confidence, "
                "evidence_json, first_seen, last_seen, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    "gh:1001",
                    self.OWNER_DISCORD_ID,
                    "mubashir",
                    "Mubashir",
                    self.OWNER_GITHUB_LOGIN,
                    1001,
                    "verified_oauth",
                    1.0,
                    json.dumps([{"signal": "verified_oauth", "github_login": self.OWNER_GITHUB_LOGIN}]),
                    "2026-01-01T00:00:00+00:00",
                    "2026-03-01T00:00:00+00:00",
                    "2026-03-01T00:00:00+00:00",
                ),
            )
            conn.execute(
                "INSERT INTO contributors "
                "(contributor_key, discord_user_id, discord_username, discord_display_name, "
                "github_login, github_id, mapping_source, confidence, "
                "evidence_json, first_seen, last_seen, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    "discord:557567844511121411",
                    "557567844511121411",
                    "manualdev",
                    "Manual Dev",
                    "manual-dev",
                    None,
                    "manual",
                    1.0,
                    json.dumps([{"signal": "manual_config_map", "source": "GITHUB_DISCORD_MAP"}]),
                    "2026-01-01T00:00:00+00:00",
                    "2026-03-01T00:00:00+00:00",
                    "2026-03-01T00:00:00+00:00",
                ),
            )
            # Production bug row: non-author ID 1516152630953639936 mapped to @mubashir1osmani with 0% code_topic note.
            conn.execute(
                "INSERT INTO contributor_candidates "
                "(discord_user_id, github_login, github_login_lower, github_id, score, status, "
                "evidence_json, discord_username, discord_display_name, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    self.BOGUS_NON_USER_ID,
                    self.OWNER_GITHUB_LOGIN,
                    self.OWNER_GITHUB_LOGIN.lower(),
                    None,
                    0.55,
                    "pending",
                    json.dumps([{"signal": "member_identity_note", "detail": self.EXACT_TOPIC_NOTE}]),
                    "",
                    "",
                    "2026-03-01T00:00:00+00:00",
                ),
            )
            conn.execute(
                "INSERT INTO contributors "
                "(contributor_key, discord_user_id, discord_username, discord_display_name, "
                "github_login, github_id, mapping_source, confidence, "
                "evidence_json, first_seen, last_seen, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    f"discord:{self.BOGUS_NON_USER_ID}",
                    self.BOGUS_NON_USER_ID,
                    "",
                    "",
                    None,
                    None,
                    "unmapped",
                    0.0,
                    "[]",
                    "2026-03-01T00:00:00+00:00",
                    "2026-03-01T00:00:00+00:00",
                    "2026-03-01T00:00:00+00:00",
                ),
            )
            # Zero-weight candidate for a real author -> must also be deleted.
            conn.execute(
                "INSERT INTO contributor_candidates "
                "(discord_user_id, github_login, github_login_lower, github_id, score, status, "
                "evidence_json, discord_username, discord_display_name, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    self.OWNER_DISCORD_ID,
                    "zero-weight-gh",
                    "zero-weight-gh",
                    None,
                    0.4,
                    "pending",
                    json.dumps([{"signal": "member_identity_note", "score": 0.0, "detail": self.EXACT_TOPIC_NOTE}]),
                    "mubashir",
                    "Mubashir",
                    "2026-03-01T00:00:00+00:00",
                ),
            )
            # Valid candidate for a known author with mixed positive + zero-weight code_topic evidence.
            conn.execute(
                "INSERT INTO role_grants VALUES (?, ?, ?, ?, NULL)",
                ("557567844511121412", "contributor", "Contributor", "2026-02-01T00:00:00+00:00"),
            )
            conn.execute(
                "INSERT INTO contributor_candidates "
                "(discord_user_id, github_login, github_login_lower, github_id, score, status, "
                "evidence_json, discord_username, discord_display_name, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    "557567844511121412",
                    "real-cand",
                    "real-cand",
                    2002,
                    0.55,
                    "pending",
                    json.dumps([
                        {"signal": "member_identity_note", "score": 0.0, "detail": self.EXACT_TOPIC_NOTE},
                        {
                            "signal": "pr_url_author",
                            "score": 0.55,
                            "depth": 2,
                            "url": "https://github.com/BerriAI/litellm/pull/2002",
                            "message_url": "https://discord.com/channels/999/888/777",
                        },
                    ]),
                    "realuser",
                    "Real User",
                    "2026-03-01T00:00:00+00:00",
                ),
            )
            conn.commit()
            conn.close()

            # Opening Store runs contributors_identity_repair_v2 automatically on deploy.
            repaired = Store(str(db_path))
            self.addCleanup(repaired.close)

            # Migration recorded in schema_migrations.
            mig = repaired._conn.execute(
                "SELECT name FROM schema_migrations WHERE name = 'contributors_identity_repair_v2'"
            ).fetchone()
            self.assertIsNotNone(mig)

            # Bad rows deleted.
            self.assertIsNone(repaired.get_contributor_by_discord(self.BOGUS_NON_USER_ID))
            self.assertEqual(repaired.list_contributor_candidates(discord_user_id=self.BOGUS_NON_USER_ID), [])
            self.assertEqual(repaired.list_contributor_candidates(discord_user_id=self.OWNER_DISCORD_ID), [])

            # verified_oauth and manual preserved intact.
            owner = repaired.get_contributor_by_discord(self.OWNER_DISCORD_ID)
            self.assertIsNotNone(owner)
            self.assertEqual(owner["mapping_source"], "verified_oauth")
            self.assertEqual(owner["github_login"], self.OWNER_GITHUB_LOGIN)

            manual = repaired.get_contributor_by_discord("557567844511121411")
            self.assertIsNotNone(manual)
            self.assertEqual(manual["mapping_source"], "manual")
            self.assertEqual(manual["github_login"], "manual-dev")

            # Valid positive-weight candidate preserved, with zero-weight/code_topic item stripped.
            valid_cands = repaired.list_contributor_candidates(discord_user_id="557567844511121412")
            self.assertEqual(len(valid_cands), 1)
            self.assertEqual(valid_cands[0]["github_login"], "real-cand")
            self.assertEqual(len(valid_cands[0]["evidence"]), 1)
            self.assertEqual(valid_cands[0]["evidence"][0]["signal"], "pr_url_author")

    def test_readable_evidence_descriptions_and_source_message_links(self) -> None:
        store = Store(":memory:")
        self.addCleanup(store.close)
        cfg = Config("discord-tok", "111", "222", discord_guild_id="999000111222333444")
        resolver = _StubResolver(
            entities={
                f"profile:{self.OWNER_GITHUB_LOGIN}": GitHubEntityInfo(
                    kind="profile",
                    entity_key=f"profile:{self.OWNER_GITHUB_LOGIN}",
                    author_login=self.OWNER_GITHUB_LOGIN,
                    author_id=1001,
                )
            },
            users={
                self.OWNER_GITHUB_LOGIN: GitHubUserNode(
                    login=self.OWNER_GITHUB_LOGIN,
                    github_id=1001,
                    name="Mubashir",
                    bio="",
                )
            },
        )
        ran = process_discord_message_for_identity(
            cfg,
            store,
            guild_id="999000111222333444",
            channel_id="1175143623420035123",
            message_id="1516152630953639955",
            discord_user_id=self.OWNER_DISCORD_ID,
            username="mubashir1osmani",
            display_name="Mubashir",
            content=f"Here is my GitHub profile: https://github.com/{self.OWNER_GITHUB_LOGIN}",
            resolver=resolver,
            allow_network=False,
            background=False,
        )
        self.assertTrue(ran)
        snap = build_contributors_snapshot(store, repository="BerriAI/litellm")
        self.assertEqual(len(snap["contributors"]), 1)
        ev = snap["contributors"][0]["evidence"]
        self.assertTrue(len(ev) >= 1)
        self.assertTrue(all(abs(item["score"]) > 0 for item in ev))
        profile_ev = next(
            item for item in ev if item["signal"] in {"profile_url_first_person", "self_claim_profile_url"}
        )
        self.assertIn("GitHub profile URL", profile_ev["description"])
        self.assertEqual(
            profile_ev["message_url"],
            "https://discord.com/channels/999000111222333444/1175143623420035123/1516152630953639955",
        )


class ContributorNamesLegacyEvidenceAndMetricsRegressionTests(unittest.TestCase):
    """Regression tests for missing Discord names, unexplained confidence, and 30d metrics/tiers."""

    def test_discord_readonly_allowlist_and_profile_resolution_with_left_server_fallback(self) -> None:
        from aria.core.api import TransientAPIError, _discord_request_allowed
        from aria.engagement.contributors import (
            refresh_contributor_metrics,
            resolve_discord_user_profile,
            resolve_missing_discord_names,
        )

        # Read-only allowlist allows member & user GETs, still blocks DMs and member edits.
        self.assertTrue(_discord_request_allowed("GET", "/api/v10/guilds/1123360753068540065/members/1038142549266808882"))
        self.assertTrue(_discord_request_allowed("GET", "/api/v10/users/1038142549266808882"))
        self.assertFalse(_discord_request_allowed("POST", "/api/v10/users/@me/channels"))
        self.assertFalse(_discord_request_allowed("PATCH", "/api/v10/guilds/1123360753068540065/members/1038142549266808882"))
        self.assertFalse(_discord_request_allowed("DELETE", "/api/v10/guilds/1123360753068540065/members/1038142549266808882"))

        cfg = Config("discord-tok", "111", "222", discord_guild_id="1123360753068540065")
        store = Store(":memory:")
        self.addCleanup(store.close)

        # Seed rows with missing Discord names (e.g. migrated from github_links / github_discord_matches).
        store.upsert_contributor_identity(
            discord_user_id="1038142549266808882",
            github_login="cache-user",
            github_id=91001,
            mapping_source="verified_oauth",
            confidence=1.0,
        )
        store.upsert_contributor_identity(
            discord_user_id="1038142549266808883",
            github_login="rest-member",
            github_id=91002,
            mapping_source="verified_oauth",
            confidence=1.0,
        )
        store.upsert_contributor_identity(
            discord_user_id="1038142549266808884",
            github_login="former-member",
            github_id=91003,
            mapping_source="verified_oauth",
            confidence=1.0,
        )
        store.upsert_contributor_identity(
            discord_user_id="1038142549266808885",
            github_login="ghost-user",
            github_id=91004,
            mapping_source="verified_oauth",
            confidence=1.0,
        )

        class _FakeMember:
            def __init__(self, name: str, nick: str = "", global_name: str = "") -> None:
                self.name = name
                self.nick = nick
                self.global_name = global_name
                self.display_name = nick or global_name or name

        class _FakeGuild:
            def get_member(self, uid: int):
                if uid == 1038142549266808882:
                    return _FakeMember("cached_dev", nick="Cached Dev")
                return None

        def fake_member_getter(_gid: str, uid: str, _tok: str):
            if uid == "1038142549266808883":
                return ({"nick": "Guild Nick", "user": {"username": "rest_dev", "global_name": "Rest Global"}}, False)
            if uid in {"1038142549266808884", "1038142549266808885"}:
                return (None, True)  # 404: left server
            return (None, False)

        def fake_user_getter(uid: str, _tok: str):
            if uid == "1038142549266808884":
                return {"id": uid, "username": "left_dev", "global_name": "Left Dev"}
            return None  # lookup failed even on /users/{id}

        # Direct gateway cache hit uses zero REST calls.
        prof, used_rest = resolve_discord_user_profile(
            cfg,
            "1038142549266808882",
            guild=_FakeGuild(),
            member_getter=fake_member_getter,
            user_getter=fake_user_getter,
        )
        self.assertIsNotNone(prof)
        self.assertFalse(used_rest)
        self.assertEqual(prof["username"], "cached_dev")
        self.assertEqual(prof["display_name"], "Cached Dev")
        self.assertFalse(prof["left_server"])

        # Run refresh_contributor_metrics (same pass used on startup, periodic tick, and /contributor refresh).
        result = refresh_contributor_metrics(
            cfg,
            store,
            allow_github=False,
            guild=_FakeGuild(),
            pace_seconds=0.0,
            member_getter=fake_member_getter,
            user_getter=fake_user_getter,
        )
        self.assertEqual(result["names_resolved"], 3)
        self.assertEqual(result["names_left_server"], 1)
        self.assertEqual(result["names_failed"], 1)

        c1 = store.get_contributor_by_discord("1038142549266808882")
        self.assertEqual(c1["discord_username"], "cached_dev")
        self.assertEqual(c1["discord_display_name"], "Cached Dev")
        self.assertFalse(c1["discord_left_server"])

        c2 = store.get_contributor_by_discord("1038142549266808883")
        self.assertEqual(c2["discord_username"], "rest_dev")
        self.assertEqual(c2["discord_display_name"], "Guild Nick")
        self.assertFalse(c2["discord_left_server"])

        c3 = store.get_contributor_by_discord("1038142549266808884")
        self.assertEqual(c3["discord_username"], "left_dev")
        self.assertEqual(c3["discord_display_name"], "Left Dev")
        self.assertTrue(c3["discord_left_server"])

        # Unresolvable user stays empty so UI falls back to raw ID only when even /users/{id} fails.
        c4 = store.get_contributor_by_discord("1038142549266808885")
        self.assertEqual(c4["discord_username"], "")
        self.assertEqual(c4["discord_display_name"], "")

        # Snapshot surfaces discord_left_server for the dashboard.
        snap = build_contributors_snapshot(store, repository="BerriAI/litellm")
        by_did = {c["discord_user_id"]: c for c in snap["contributors"]}
        self.assertTrue(by_did["1038142549266808884"]["discord_left_server"])
        self.assertFalse(by_did["1038142549266808882"]["discord_left_server"])

        # Rate limit stops the pass cleanly without throwing.
        def rate_limited_getter(_gid: str, _uid: str, _tok: str):
            raise TransientAPIError("discord.com returned HTTP 429", retry_after=1.0)

        rl_stats = resolve_missing_discord_names(
            cfg,
            store,
            pace_seconds=0.0,
            member_getter=rate_limited_getter,
            user_getter=fake_user_getter,
        )
        self.assertEqual(rl_stats["rate_limited"], 1)

    def test_repair_v3_handles_unexplained_inferred_confidence_and_legacy_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "prod_v3_evidence.db"
            seed_store = Store(str(db_path))
            seed_store.close()

            conn = sqlite3.connect(str(db_path))
            conn.execute("DELETE FROM schema_migrations WHERE name = 'contributors_repair_v3'")

            # 1. Exact production case: @andresrguzman 'inferred 96%' with 0 evidence rows (empty legacy evidence & llm method),
            #    dormant, last contribution 2024-07-08.
            conn.execute(
                "INSERT INTO github_discord_matches VALUES (?, ?, ?, ?, ?, ?, ?)",
                ("andresrguzman", 55001, "1038142549266808890", "llm", 0.96, "2024-07-08T00:00:00+00:00", ""),
            )
            conn.execute(
                "INSERT INTO merged_pull_requests "
                "(repository, number, github_user_id, github_login, merged_at, title, labels_json, files_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                ("BerriAI/litellm", 4401, 55001, "andresrguzman", "2024-07-08T00:00:00+00:00", "Fix something", "[]", "[]"),
            )
            conn.execute(
                "INSERT INTO contributors "
                "(contributor_key, discord_user_id, discord_username, discord_display_name, "
                "github_login, github_id, mapping_source, confidence, evidence_json, first_seen, last_seen, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    "gh:55001",
                    "1038142549266808890",
                    "",
                    "",
                    "andresrguzman",
                    55001,
                    "inferred",
                    0.96,
                    json.dumps([{"signal": "llm", "detail": "", "migrated_from": "github_discord_matches"}]),
                    "2024-07-08T00:00:00+00:00",
                    "2024-07-08T00:00:00+00:00",
                    "2026-03-01T00:00:00+00:00",
                ),
            )
            conn.execute(
                "INSERT INTO contributor_metrics "
                "(contributor_key, repository, merged_prs, first_contribution_at, last_contribution_at, "
                "contributions_30d, contributions_90d, activity_tier, refreshed_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    "gh:55001",
                    "berriai/litellm",
                    1,
                    "2024-07-08T00:00:00+00:00",
                    "2024-07-08T00:00:00+00:00",
                    0,
                    0,
                    "dormant",
                    "2026-03-01T00:00:00+00:00",
                ),
            )

            # 2. Legacy match WITH concrete deterministic evidence -> carried over in plain words with positive score.
            conn.execute(
                "INSERT INTO github_discord_matches VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    "legacy-verified-handle",
                    55002,
                    "1038142549266808891",
                    "exact_login",
                    0.92,
                    "2025-10-01T00:00:00+00:00",
                    "Discord username matched GitHub login",
                ),
            )
            conn.execute(
                "INSERT INTO contributors "
                "(contributor_key, discord_user_id, discord_username, discord_display_name, "
                "github_login, github_id, mapping_source, confidence, evidence_json, first_seen, last_seen, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    "gh:55002",
                    "1038142549266808891",
                    "legacy-verified-handle",
                    "Legacy Dev",
                    "legacy-verified-handle",
                    55002,
                    "inferred",
                    0.92,
                    json.dumps([{"signal": "exact_login", "detail": "Discord username matched GitHub login", "migrated_from": "github_discord_matches"}]),
                    "2025-10-01T00:00:00+00:00",
                    "2025-10-01T00:00:00+00:00",
                    "2026-03-01T00:00:00+00:00",
                ),
            )

            # 3. Verified OAuth and Manual rows must remain unconditionally intact.
            conn.execute(
                "INSERT INTO contributors "
                "(contributor_key, discord_user_id, discord_username, discord_display_name, "
                "github_login, github_id, mapping_source, confidence, evidence_json, first_seen, last_seen, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    "gh:55003",
                    "1038142549266808892",
                    "oauth_dev",
                    "OAuth Dev",
                    "oauth-dev",
                    55003,
                    "verified_oauth",
                    1.0,
                    json.dumps([{"signal": "verified_oauth"}]),
                    "2026-01-01T00:00:00+00:00",
                    "2026-03-01T00:00:00+00:00",
                    "2026-03-01T00:00:00+00:00",
                ),
            )
            conn.execute(
                "INSERT INTO contributors "
                "(contributor_key, discord_user_id, discord_username, discord_display_name, "
                "github_login, github_id, mapping_source, confidence, evidence_json, first_seen, last_seen, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    "discord:1038142549266808893",
                    "1038142549266808893",
                    "manual_dev",
                    "Manual Dev",
                    "manual-dev",
                    None,
                    "manual",
                    1.0,
                    json.dumps([{"signal": "manual_config_map"}]),
                    "2026-01-01T00:00:00+00:00",
                    "2026-03-01T00:00:00+00:00",
                    "2026-03-01T00:00:00+00:00",
                ),
            )
            conn.commit()
            conn.close()

            repaired = Store(str(db_path))
            self.addCleanup(repaired.close)

            # @andresrguzman is no longer shown as 'inferred 96%' with 0 evidence; converted cleanly to github_only.
            andres = repaired.get_contributor("gh:55001")
            self.assertIsNotNone(andres)
            self.assertEqual(andres["mapping_source"], "github_only")
            self.assertIsNone(andres["discord_user_id"])

            # Legacy match WITH concrete evidence retains positive-weight plain-English evidence.
            legacy = repaired.get_contributor("gh:55002")
            self.assertIsNotNone(legacy)
            self.assertEqual(legacy["mapping_source"], "inferred")
            self.assertEqual(len(legacy["evidence"]), 1)
            self.assertGreater(legacy["evidence"][0]["score"], 0.0)
            self.assertIn("Legacy match", legacy["evidence"][0]["description"])

            # verified_oauth and manual preserved intact.
            self.assertEqual(repaired.get_contributor("gh:55003")["mapping_source"], "verified_oauth")
            self.assertEqual(repaired.get_contributor("discord:1038142549266808893")["mapping_source"], "manual")

            # New writes also enforce "no positive evidence means no inferred mapping".
            no_ev = repaired.upsert_contributor_identity(
                discord_user_id="1038142549266808899",
                discord_username="noev",
                github_login="should-not-infer",
                mapping_source="inferred",
                confidence=0.95,
                evidence=[],
            )
            self.assertEqual(no_ev["mapping_source"], "unmapped")
            self.assertIsNone(no_ev["github_login"])
            self.assertEqual(no_ev["confidence"], 0.0)

    def test_fancybear_30d_metrics_insights_parity_and_repair_v3_reconciliation(self) -> None:
        from aria.core.insights import hash_member_id

        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "prod_v3_metrics.db"
            seed_store = Store(str(db_path))
            seed_store.close()

            now = datetime.now(timezone.utc)
            recent_iso = (now - timedelta(days=5)).isoformat()
            older_iso = (now - timedelta(days=60)).isoformat()
            stale_iso = (now - timedelta(days=120)).isoformat()
            guild_id = "1123360753068540065"
            did = "1038142549266808895"
            mhash = hash_member_id(guild_id, did)

            conn = sqlite3.connect(str(db_path))
            conn.execute("DELETE FROM schema_migrations WHERE name = 'contributors_repair_v3'")
            # Simulate @fancybear-dev: merged PR 60 days ago + 3 active Discord days in insights_active_members
            # + recent merged PR 5 days ago, but stale contributor_metrics row had '0 GH · 0 msg' while tiered 'active'.
            conn.execute(
                "INSERT INTO contributors "
                "(contributor_key, discord_user_id, discord_username, discord_display_name, "
                "github_login, github_id, mapping_source, confidence, evidence_json, first_seen, last_seen, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    "gh:66001",
                    did,
                    "fancybear",
                    "Fancy Bear",
                    "fancybear-dev",
                    66001,
                    "verified_oauth",
                    1.0,
                    json.dumps([{"signal": "verified_oauth", "score": 1.0}]),
                    older_iso,
                    recent_iso,
                    recent_iso,
                ),
            )
            conn.execute(
                "INSERT INTO merged_pull_requests "
                "(repository, number, github_user_id, github_login, merged_at, title, labels_json, files_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                ("BerriAI/litellm", 9901, 66001, "fancybear-dev", recent_iso, "Add proxy feature", "[]", "[]"),
            )
            for offset in (2, 7, 14):
                day_str = (now.date() - timedelta(days=offset)).isoformat()
                conn.execute(
                    "INSERT INTO insights_active_members (guild_id, day, member_hash) VALUES (?, ?, ?)",
                    (guild_id, day_str, mhash),
                )
            conn.execute(
                "INSERT INTO contributor_metrics "
                "(contributor_key, repository, merged_prs, first_contribution_at, last_contribution_at, "
                "contributions_30d, contributions_90d, discord_messages_30d, discord_active_days_30d, "
                "activity_tier, refreshed_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    "gh:66001",
                    "berriai/litellm",
                    1,
                    older_iso,
                    recent_iso,
                    0,  # stale 0 GH
                    0,
                    0,  # stale 0 msg
                    0,
                    "active",
                    recent_iso,
                ),
            )
            # Also seed a stale row claiming 'active' despite zero 30d/90d GH or Discord activity -> must become 'dormant'.
            conn.execute(
                "INSERT INTO contributors "
                "(contributor_key, discord_user_id, discord_username, discord_display_name, "
                "github_login, github_id, mapping_source, confidence, evidence_json, first_seen, last_seen, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    "gh:66002",
                    None,
                    "",
                    "",
                    "stale-active-dev",
                    66002,
                    "github_only",
                    0.0,
                    "[]",
                    stale_iso,
                    stale_iso,
                    stale_iso,
                ),
            )
            conn.execute(
                "INSERT INTO merged_pull_requests "
                "(repository, number, github_user_id, github_login, merged_at, title, labels_json, files_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                ("BerriAI/litellm", 9902, 66002, "stale-active-dev", stale_iso, "Old PR", "[]", "[]"),
            )
            conn.execute(
                "INSERT INTO contributor_metrics "
                "(contributor_key, repository, merged_prs, first_contribution_at, last_contribution_at, "
                "contributions_30d, contributions_90d, discord_messages_30d, discord_active_days_30d, "
                "activity_tier, refreshed_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    "gh:66002",
                    "berriai/litellm",
                    1,
                    stale_iso,
                    stale_iso,
                    0,
                    0,
                    0,
                    0,
                    "active",
                    stale_iso,
                ),
            )
            conn.commit()
            conn.close()

            # Opening Store runs contributors_repair_v3 automatically on deploy.
            repaired = Store(str(db_path))
            self.addCleanup(repaired.close)

            m = repaired.get_contributor_metrics("gh:66001", "BerriAI/litellm")
            self.assertIsNotNone(m)
            self.assertEqual(m["merged_prs"], 1)
            self.assertEqual(m["contributions_30d"], 1)
            self.assertEqual(m["contributions_90d"], 1)
            self.assertEqual(m["discord_active_days_30d"], 3)
            self.assertEqual(m["discord_messages_30d"], 3)
            self.assertEqual(m["activity_tier"], "active")

            stale_m = repaired.get_contributor_metrics("gh:66002", "BerriAI/litellm")
            self.assertIsNotNone(stale_m)
            self.assertEqual(stale_m["contributions_30d"], 0)
            self.assertEqual(stale_m["discord_messages_30d"], 0)
            self.assertEqual(stale_m["activity_tier"], "dormant")

            # Also verify live refresh_single_contributor_metrics computes the same non-zero counts.
            cfg = Config("discord-tok", "111", "222", discord_guild_id=guild_id)
            row = repaired.get_contributor("gh:66001")
            live_m = refresh_single_contributor_metrics(
                cfg,
                repaired,
                row,
                allow_github=False,
                now=now,
            )
            self.assertEqual(live_m["merged_prs"], 1)
            self.assertEqual(live_m["contributions_30d"], 1)
            self.assertEqual(live_m["discord_messages_30d"], 3)
            self.assertEqual(live_m["discord_active_days_30d"], 3)
            self.assertEqual(live_m["activity_tier"], "active")


class ContributorPart2GitHubCrawlTests(unittest.TestCase):
    """Part 2 tests: resumable backfill, incremental sync, co-authors, merging, bot exclusion, PR API."""

    def test_backfill_resumes_from_cursor_and_skips_once_completed(self) -> None:
        from aria.core.api import TransientAPIError
        from aria.engagement.github_crawl import backfill_crawl_key, run_github_history_backfill

        cfg = Config("discord-tok", "111", "222", github_token="ghp_test")
        store = Store(":memory:")
        self.addCleanup(store.close)
        now = datetime(2026, 3, 15, 12, 0, tzinfo=timezone.utc)

        seen_calls: list[tuple[str, str | None]] = []

        def fake_graphql(query: str, variables: dict, _token: str | None) -> dict:
            is_pr = "pullRequests(" in query
            after = variables.get("after")
            seen_calls.append(("prs" if is_pr else "issues", after))
            if is_pr and after is None:
                return {
                    "rateLimit": {"remaining": 4900, "resetAt": "2026-03-15T13:00:00Z", "cost": 1},
                    "repository": {
                        "pullRequests": {
                            "pageInfo": {"hasNextPage": True, "endCursor": "CUR_PR_1"},
                            "nodes": [
                                {
                                    "number": 101,
                                    "title": "First community PR",
                                    "state": "MERGED",
                                    "url": "https://github.com/BerriAI/litellm/pull/101",
                                    "createdAt": "2026-03-01T10:00:00Z",
                                    "updatedAt": "2026-03-01T12:00:00Z",
                                    "mergedAt": "2026-03-01T12:00:00Z",
                                    "authorAssociation": "FIRST_TIME_CONTRIBUTOR",
                                    "author": {"__typename": "User", "login": "outside-alice", "databaseId": 71001},
                                    "commits": {"nodes": []},
                                    "reviews": {"nodes": []},
                                    "comments": {"nodes": []},
                                }
                            ],
                        }
                    },
                }
            if is_pr and after == "CUR_PR_1":
                if len(seen_calls) == 2:
                    raise TransientAPIError("GitHub secondary rate limit", retry_after=15.0)
                return {
                    "rateLimit": {"remaining": 4899, "resetAt": "2026-03-15T13:00:00Z", "cost": 1},
                    "repository": {
                        "pullRequests": {
                            "pageInfo": {"hasNextPage": False, "endCursor": "CUR_PR_2"},
                            "nodes": [
                                {
                                    "number": 102,
                                    "title": "Second PR",
                                    "state": "OPEN",
                                    "url": "https://github.com/BerriAI/litellm/pull/102",
                                    "createdAt": "2026-03-10T10:00:00Z",
                                    "updatedAt": "2026-03-10T10:00:00Z",
                                    "mergedAt": None,
                                    "authorAssociation": "CONTRIBUTOR",
                                    "author": {"__typename": "User", "login": "outside-alice", "databaseId": 71001},
                                    "commits": {"nodes": []},
                                    "reviews": {"nodes": []},
                                    "comments": {"nodes": []},
                                }
                            ],
                        }
                    },
                }
            return {
                "rateLimit": {"remaining": 4898, "resetAt": "2026-03-15T13:00:00Z", "cost": 1},
                "repository": {
                    "issues": {
                        "pageInfo": {"hasNextPage": False, "endCursor": "CUR_ISS_1"},
                        "nodes": [
                            {
                                "number": 500,
                                "createdAt": "2026-03-11T09:00:00Z",
                                "updatedAt": "2026-03-11T09:00:00Z",
                                "authorAssociation": "NONE",
                                "author": {"__typename": "User", "login": "issue-opener", "databaseId": 71002},
                            }
                        ],
                    }
                },
            }

        # Pass 1: fetches page 1, hits rate limit on page 2, persists cursor CUR_PR_1.
        r1 = run_github_history_backfill(
            cfg, store, now=now, pace_seconds=0.0, graphql_caller=fake_graphql, allow_rest_lookup=False
        )
        self.assertEqual(r1["status"], "paused_rate_limit")
        self.assertEqual(r1["retry_after"], 15.0)
        st = store.get_crawl_state(backfill_crawl_key(cfg.github_repository))
        self.assertIsNotNone(st)
        self.assertEqual(json.loads(st["cursor"])["pr_cursor"], "CUR_PR_1")

        # Pass 2: resumes directly from CUR_PR_1 without re-fetching page 1, finishes PRs + issues.
        r2 = run_github_history_backfill(
            cfg, store, now=now, pace_seconds=0.0, graphql_caller=fake_graphql, allow_rest_lookup=False
        )
        self.assertEqual(r2["status"], "completed")
        self.assertEqual(seen_calls, [("prs", None), ("prs", "CUR_PR_1"), ("prs", "CUR_PR_1"), ("issues", None)])

        alice = store.get_contributor("gh:71001")
        self.assertIsNotNone(alice)
        self.assertEqual(alice["mapping_source"], "github_only")
        self.assertIsNone(alice["discord_user_id"])
        alice_m = store.get_contributor_metrics("gh:71001", cfg.github_repository)
        self.assertEqual(alice_m["merged_prs"], 1)
        self.assertEqual(alice_m["open_prs"], 1)
        self.assertIsNotNone(store.get_github_entity_cache("crawl_pr:berriai/litellm:101"))

        opener_m = store.get_contributor_metrics("gh:71002", cfg.github_repository)
        self.assertEqual(opener_m["issues_opened"], 1)

        # Pass 3: already completed -> skips immediately with 0 GraphQL calls.
        calls_before = len(seen_calls)
        r3 = run_github_history_backfill(
            cfg, store, now=now, pace_seconds=0.0, graphql_caller=fake_graphql, allow_rest_lookup=False
        )
        self.assertTrue(r3["skipped"])
        self.assertEqual(len(seen_calls), calls_before)

    def test_incremental_sync_fetches_updated_since_cursor_idempotently(self) -> None:
        from aria.engagement.github_crawl import incremental_crawl_key, run_github_incremental_sync

        cfg = Config("discord-tok", "111", "222", github_token="ghp_test")
        store = Store(":memory:")
        self.addCleanup(store.close)
        store.save_crawl_state(
            incremental_crawl_key(cfg.github_repository),
            cfg.github_repository,
            phase="idle",
            cursor="",
            status="completed",
            items_processed=0,
            last_synced_at="2026-03-10T00:00:00+00:00",
        )
        now = datetime(2026, 3, 12, 0, 0, tzinfo=timezone.utc)
        call_count = 0

        def fake_graphql(query: str, _variables: dict, _token: str | None) -> dict:
            nonlocal call_count
            call_count += 1
            if "pullRequests(" in query:
                return {
                    "rateLimit": {"remaining": 4950, "resetAt": "2026-03-12T01:00:00Z", "cost": 1},
                    "repository": {
                        "pullRequests": {
                            "pageInfo": {"hasNextPage": True, "endCursor": "SHOULD_NOT_FETCH"},
                            "nodes": [
                                {
                                    "number": 201,
                                    "title": "New PR since cursor",
                                    "state": "MERGED",
                                    "url": "https://github.com/BerriAI/litellm/pull/201",
                                    "createdAt": "2026-03-11T08:00:00Z",
                                    "updatedAt": "2026-03-11T09:00:00Z",
                                    "mergedAt": "2026-03-11T09:00:00Z",
                                    "authorAssociation": "NONE",
                                    "author": {"__typename": "User", "login": "inc-dev", "databaseId": 72001},
                                    "commits": {"nodes": []},
                                    "reviews": {
                                        "nodes": [
                                            {
                                                "databaseId": 9001,
                                                "submittedAt": "2026-03-11T08:30:00Z",
                                                "authorAssociation": "CONTRIBUTOR",
                                                "author": {"__typename": "User", "login": "reviewer-one", "databaseId": 72002},
                                            }
                                        ]
                                    },
                                    "comments": {"nodes": []},
                                },
                                {
                                    "number": 199,
                                    "title": "Old PR before cursor",
                                    "state": "MERGED",
                                    "url": "https://github.com/BerriAI/litellm/pull/199",
                                    "createdAt": "2026-03-01T00:00:00Z",
                                    "updatedAt": "2026-03-02T00:00:00Z",
                                    "mergedAt": "2026-03-02T00:00:00Z",
                                    "authorAssociation": "NONE",
                                    "author": {"__typename": "User", "login": "old-dev", "databaseId": 72099},
                                    "commits": {"nodes": []},
                                    "reviews": {"nodes": []},
                                    "comments": {"nodes": []},
                                },
                            ],
                        }
                    },
                }
            return {
                "rateLimit": {"remaining": 4949, "resetAt": "2026-03-12T01:00:00Z", "cost": 1},
                "repository": {
                    "issues": {
                        "pageInfo": {"hasNextPage": False, "endCursor": None},
                        "nodes": [
                            {
                                "number": 601,
                                "createdAt": "2026-03-11T10:00:00Z",
                                "updatedAt": "2026-03-11T10:00:00Z",
                                "authorAssociation": "NONE",
                                "author": {"__typename": "User", "login": "inc-dev", "databaseId": 72001},
                            }
                        ],
                    }
                },
            }

        res1 = run_github_incremental_sync(
            cfg, store, now=now, pace_seconds=0.0, graphql_caller=fake_graphql, allow_rest_lookup=False
        )
        self.assertEqual(res1["status"], "completed")
        self.assertEqual(call_count, 2)  # stopped early at old PR #199; never fetched page 2
        self.assertIsNotNone(store.get_contributor("gh:72001"))
        self.assertIsNone(store.get_contributor("gh:72099"))
        m1 = store.get_contributor_metrics("gh:72001", cfg.github_repository)
        self.assertEqual(m1["merged_prs"], 1)
        self.assertEqual(m1["issues_opened"], 1)
        rev_m = store.get_contributor_metrics("gh:72002", cfg.github_repository)
        self.assertEqual(rev_m["reviews_comments"], 1)

        # Re-running with the same events is completely idempotent (no double-counting).
        store.save_crawl_state(
            incremental_crawl_key(cfg.github_repository),
            cfg.github_repository,
            phase="idle",
            cursor="",
            status="completed",
            items_processed=0,
            last_synced_at="2026-03-10T00:00:00+00:00",
        )
        run_github_incremental_sync(
            cfg, store, now=now, pace_seconds=0.0, graphql_caller=fake_graphql, allow_rest_lookup=False
        )
        m2 = store.get_contributor_metrics("gh:72001", cfg.github_repository)
        self.assertEqual(m2["merged_prs"], 1)
        self.assertEqual(m2["issues_opened"], 1)

    def test_coauthor_parsing_relands_bot_exclusion_and_staff_flagging(self) -> None:
        from aria.engagement.github_crawl import (
            ingest_pull_request_node,
            recompute_contributor_metrics_from_local,
        )

        cfg = Config(
            "discord-tok",
            "111",
            "222",
            github_token="ghp_test",
            maintainer_logins=("ishaan-jaff",),
        )
        store = Store(":memory:")
        self.addCleanup(store.close)
        now = datetime(2026, 3, 15, 12, 0, tzinfo=timezone.utc)
        rest_calls: list[str] = []

        def fake_rest(url: str, _token: str | None) -> dict:
            rest_calls.append(url)
            if "carol%40example.com" in url:
                return {"items": [{"login": "carol-dev", "id": 73003, "type": "User"}]}
            return {"items": []}

        pr_1 = {
            "number": 301,
            "title": "Add provider feature",
            "state": "MERGED",
            "url": "https://github.com/BerriAI/litellm/pull/301",
            "createdAt": "2026-03-01T10:00:00Z",
            "updatedAt": "2026-03-02T10:00:00Z",
            "mergedAt": "2026-03-02T10:00:00Z",
            "authorAssociation": "NONE",
            "author": {"__typename": "User", "login": "alice-oss", "databaseId": 73001},
            "commits": {
                "nodes": [
                    {
                        "commit": {
                            "oid": "a" * 40,
                            "message": (
                                "feat: add provider\n\n"
                                "Co-authored-by: Bob Coauthor <73002+bob-coauthor@users.noreply.github.com>\n"
                                "Co-authored-by: Carol <carol@example.com>\n"
                                "Co-authored-by: dependabot[bot] <49699333+dependabot[bot]@users.noreply.github.com>\n"
                                "Co-authored-by: Claude <noreply@anthropic.com>\n"
                            ),
                            "author": {"email": "alice@example.com", "name": "Alice", "user": {"login": "alice-oss", "databaseId": 73001}},
                        }
                    }
                ]
            },
            "reviews": {
                "nodes": [
                    {
                        "databaseId": 8801,
                        "submittedAt": "2026-03-02T09:00:00Z",
                        "authorAssociation": "OWNER",
                        "author": {"__typename": "User", "login": "krrishdholakia", "databaseId": 73010},
                    },
                    {
                        "databaseId": 8802,
                        "submittedAt": "2026-03-02T09:10:00Z",
                        "authorAssociation": "NONE",
                        "author": {"__typename": "Bot", "login": "greptile-apps[bot]", "databaseId": 73099},
                    },
                ]
            },
            "comments": {
                "nodes": [
                    {
                        "databaseId": 8901,
                        "createdAt": "2026-03-02T09:20:00Z",
                        "authorAssociation": "CONTRIBUTOR",
                        "author": {"__typename": "User", "login": "ishaan-jaff", "databaseId": 73011},
                    }
                ]
            },
        }
        # Re-land PR (#302) with same author & cached Carol co-author -> counts as a second merged PR, 0 extra REST calls.
        pr_reland = {
            **pr_1,
            "number": 302,
            "title": "Reland: Add provider feature",
            "url": "https://github.com/BerriAI/litellm/pull/302",
            "mergedAt": "2026-03-05T10:00:00Z",
        }
        # Bot-authored PR -> excluded entirely.
        pr_bot = {
            "number": 303,
            "title": "Bump deps",
            "state": "MERGED",
            "url": "https://github.com/BerriAI/litellm/pull/303",
            "createdAt": "2026-03-05T11:00:00Z",
            "updatedAt": "2026-03-05T11:00:00Z",
            "mergedAt": "2026-03-05T11:00:00Z",
            "authorAssociation": "NONE",
            "author": {"__typename": "Bot", "login": "dependabot[bot]", "databaseId": 49699333},
            "commits": {"nodes": []},
            "reviews": {"nodes": []},
            "comments": {"nodes": []},
        }

        maintainers = frozenset({"ishaan-jaff"})
        touched: set[str] = set()
        for node in (pr_1, pr_reland, pr_bot):
            touched.update(
                ingest_pull_request_node(cfg, store, node, maintainers=maintainers, now=now, rest_getter=fake_rest)
            )
        for key in touched:
            recompute_contributor_metrics_from_local(cfg, store, key, now=now)

        # Bots excluded completely.
        self.assertIsNone(store.get_contributor_by_github_login("dependabot[bot]"))
        self.assertIsNone(store.get_contributor_by_github_login("greptile-apps[bot]"))
        self.assertIsNone(store.get_contributor_by_github_login("claude"))

        # Carol's email was resolved once via REST and cached in github_entity_cache for PR #302.
        self.assertEqual(len(rest_calls), 1)

        # Alice has 2 authored merged PRs (including re-land), not staff.
        alice = store.get_contributor("gh:73001")
        self.assertFalse(alice["is_maintainer_or_staff"])
        alice_m = store.get_contributor_metrics("gh:73001", cfg.github_repository)
        self.assertEqual(alice_m["merged_prs"], 2)

        # Bob and Carol have coauthor entries in contributor_prs.
        bob_prs, bob_total = store.list_contributor_prs(cfg.github_repository, "gh:73002")
        self.assertEqual(bob_total, 2)
        self.assertTrue(all(p["role"] == "coauthor" for p in bob_prs))
        bob_m = store.get_contributor_metrics("gh:73002", cfg.github_repository)
        self.assertEqual(bob_m["coauthored_prs"], 2)
        self.assertEqual(bob_m["merged_prs"], 2)

        carol_prs, carol_total = store.list_contributor_prs(cfg.github_repository, "gh:73003")
        self.assertEqual(carol_total, 2)
        self.assertEqual(carol_prs[0]["role"], "coauthor")

        # OWNER reviewer and configured maintainer commenter are flagged as staff/maintainer.
        self.assertTrue(store.get_contributor("gh:73010")["is_maintainer_or_staff"])
        self.assertTrue(store.get_contributor("gh:73011")["is_maintainer_or_staff"])

    def test_github_only_merge_with_discord_preserves_metrics_and_prs_and_respects_precedence(self) -> None:
        store = Store(":memory:")
        self.addCleanup(store.close)
        repo = "BerriAI/litellm"

        # 1. Part 2 crawler inserts github_only contributor + PRs + metrics.
        gh_row = store.upsert_contributor_identity(
            discord_user_id=None,
            github_login="merge-dev",
            github_id=74001,
            mapping_source="github_only",
            confidence=1.0,
        )
        self.assertEqual(gh_row["contributor_key"], "gh:74001")
        store.upsert_contributor_pr(
            repository=repo,
            pr_number=401,
            contributor_key="gh:74001",
            role="author",
            title="Initial PR",
            state="merged",
            created_at="2026-02-01T00:00:00+00:00",
            merged_at="2026-02-02T00:00:00+00:00",
            url="https://github.com/BerriAI/litellm/pull/401",
        )
        store.upsert_contributor_metrics("gh:74001", repo, {"merged_prs": 1, "activity_tier": "active"})

        # Also simulate pre-existing unmapped Discord row for the same person.
        dc_only = store.upsert_contributor_identity(
            discord_user_id="1038142549266808911",
            discord_username="mergedev_dc",
            discord_display_name="Merge Dev",
            mapping_source="unmapped",
            confidence=0.0,
        )
        self.assertEqual(dc_only["contributor_key"], "discord:1038142549266808911")

        # 2. User completes OAuth link -> merges into ONE row gh:74001 keeping metrics + PRs.
        err = store.link_account("1038142549266808911", "merge-dev", 74001, "2026-03-01T00:00:00+00:00")
        self.assertIsNone(err)
        self.assertIsNone(store.get_contributor("discord:1038142549266808911"))
        merged = store.get_contributor("gh:74001")
        self.assertEqual(merged["mapping_source"], "verified_oauth")
        self.assertEqual(merged["discord_user_id"], "1038142549266808911")
        self.assertEqual(merged["discord_username"], "mergedev_dc")
        self.assertEqual(store.get_contributor_metrics("gh:74001", repo)["merged_prs"], 1)
        prs, total = store.list_contributor_prs(repo, "gh:74001")
        self.assertEqual(total, 1)
        self.assertEqual(prs[0]["pr_number"], 401)

        # 3. Subsequent GitHub crawl upsert with github_only MUST NOT downgrade verified_oauth!
        after_crawl = store.upsert_contributor_identity(
            discord_user_id=None,
            github_login="merge-dev",
            github_id=74001,
            mapping_source="github_only",
            confidence=1.0,
        )
        self.assertEqual(after_crawl["mapping_source"], "verified_oauth")
        self.assertEqual(after_crawl["discord_user_id"], "1038142549266808911")

    def test_pr_list_internal_api_pagination_link_filter_and_lookup_output(self) -> None:
        from aria.core.internal_api import dispatch_internal_request
        from aria.engagement.contributors import format_contributor_lookup

        store = Store(":memory:")
        self.addCleanup(store.close)
        repo = "BerriAI/litellm"
        tok = "test-internal-tok"

        # Seed one Discord-mapped contributor and one GitHub-only contributor.
        store.upsert_contributor_identity(
            discord_user_id="1038142549266808920",
            discord_username="mapped_user",
            discord_display_name="Mapped User",
            github_login="mapped-gh",
            github_id=75001,
            mapping_source="verified_oauth",
            confidence=1.0,
            evidence=[{"signal": "verified_oauth", "score": 1.0}],
        )
        store.upsert_contributor_identity(
            discord_user_id=None,
            github_login="outside-gh",
            github_id=75002,
            mapping_source="github_only",
            confidence=1.0,
            is_maintainer_or_staff=True,
        )
        for i in range(1, 11):
            store.upsert_contributor_pr(
                repository=repo,
                pr_number=500 + i,
                contributor_key="gh:75002",
                role="coauthor" if i % 2 == 0 else "author",
                title=f"PR title {i} @everyone",
                state="merged" if i <= 8 else "open",
                created_at=f"2026-03-{i:02d}T00:00:00+00:00",
                merged_at=f"2026-03-{i:02d}T12:00:00+00:00" if i <= 8 else "",
                url=f"https://github.com/BerriAI/litellm/pull/{500 + i}",
            )

        # Link filter on /internal/contributors: discord_mapped vs github_only vs all.
        s_dc, body_dc = dispatch_internal_request(
            store, repo, tok, method="GET", target="/internal/contributors?link=discord_mapped", authorization=f"Bearer {tok}",
        )
        self.assertEqual(s_dc, 200)
        self.assertEqual([c["github_login"] for c in body_dc["contributors"]], ["mapped-gh"])

        s_gh, body_gh = dispatch_internal_request(
            store, repo, tok, method="GET", target="/internal/contributors?link=github_only", authorization=f"Bearer {tok}",
        )
        self.assertEqual(s_gh, 200)
        self.assertEqual([c["github_login"] for c in body_gh["contributors"]], ["outside-gh"])
        self.assertTrue(body_gh["contributors"][0]["is_maintainer_or_staff"])

        # Paginated /internal/contributors/prs endpoint (newest first).
        s_p1, page1 = dispatch_internal_request(
            store, repo, tok, method="GET", target="/internal/contributors/prs?key=gh:75002&limit=3&offset=0", authorization=f"Bearer {tok}",
        )
        self.assertEqual(s_p1, 200)
        self.assertEqual(page1["total"], 10)
        self.assertTrue(page1["has_more"])
        self.assertEqual([p["pr_number"] for p in page1["prs"]], [510, 509, 508])
        self.assertNotIn("@everyone", page1["prs"][0]["title"])

        s_p2, page2 = dispatch_internal_request(
            store, repo, tok, method="GET", target="/internal/contributors/prs?key=gh:75002&limit=10&offset=8", authorization=f"Bearer {tok}",
        )
        self.assertEqual(s_p2, 200)
        self.assertFalse(page2["has_more"])
        self.assertEqual([p["pr_number"] for p in page2["prs"]], [502, 501])

        # /contributor lookup includes capped PR list (8 shown + '...and 2 more') and staff tag.
        lookup_text = format_contributor_lookup(store, repo, "outside-gh")
        self.assertIn("[staff/maintainer]", lookup_text)
        self.assertIn("**Pull Requests (10):**", lookup_text)
        self.assertIn("#510", lookup_text)
        self.assertIn("...and 2 more", lookup_text)
        self.assertNotIn("@everyone", lookup_text)

    def test_contributor_github_sync_seconds_config_default_and_override(self) -> None:
        from aria.core.config import get_config

        base_env = {
            "DISCORD_BOT_TOKEN": "discord-tok",
            "OSS_CONTRIBUTIONS_CHANNEL_ID": "111",
            "ANNOUNCEMENTS_CHANNEL_ID": "222",
        }
        cfg_default = get_config(base_env)
        self.assertEqual(cfg_default.contributor_github_sync_seconds, 86400)

        cfg_custom = get_config({**base_env, "CONTRIBUTOR_GITHUB_SYNC_SECONDS": "43200"})
        self.assertEqual(cfg_custom.contributor_github_sync_seconds, 43200)

    def test_contributors_role_filtering_by_role_counts_and_pagination(self) -> None:
        from aria.core.internal_api import dispatch_internal_request

        store = Store(":memory:")
        self.addCleanup(store.close)
        repo = "BerriAI/litellm"
        tok = "role-pagination-secret"

        # Seed 7 contributors across all 4 roles using metrics, role_grants, and role snapshots.
        seed_rows = [
            ("1038142549266809001", "alice", "Alice Champ", "alice-champ", 90001, "verified_oauth", 18, "core", ["contributor", "oss_champion"]),
            ("1038142549266809002", "bob", "Bob Agent", "bob-agent", 90002, "verified_oauth", 14, "core", ["contributor", "oss_champion", "agent_builder"]),
            ("1038142549266809003", "carol", "Carol Wiz", "carol-wiz", 90003, "manual", 11, "core", ["contributor", "provider_wizard"]),
            (None, "", "", "dave-champ", 90004, "github_only", 10, "core", []),
            ("1038142549266809005", "eve", "Eve Grant", "eve-grant", 90005, "verified_oauth", 5, "active", []),
            (None, "", "", "frank-contrib", 90006, "github_only", 2, "active", ["contributor"]),
            ("1038142549266809007", "grace", "Grace New", "grace-new", 90007, "verified_oauth", 0, "new", []),
        ]
        for did, uname, dname, login, gh_id, src, merged, tier, roles in seed_rows:
            store.upsert_contributor_identity(
                discord_user_id=did,
                discord_username=uname,
                discord_display_name=dname,
                github_login=login,
                github_id=gh_id,
                mapping_source=src,
                confidence=1.0,
                evidence=[{"signal": src, "score": 1.0}] if src != "github_only" else [],
            )
            store.upsert_contributor_metrics(
                f"gh:{gh_id}",
                repo,
                {
                    "merged_prs": merged,
                    "contributions_30d": 1 if merged > 0 else 0,
                    "activity_tier": tier,
                    "earned_roles": roles,
                },
            )

        # Grant oss_champion via role_grants for Eve and via contributor_role_snapshots for Dave.
        store.record_grant("1038142549266809005", "contributor", "Contributor", "2026-03-01T00:00:00+00:00")
        store.record_grant("1038142549266809005", "oss_champion", "OSS Champion", "2026-03-05T00:00:00+00:00")
        store.save_contributor_role_snapshots(
            repo,
            [{
                "github_login": "dave-champ",
                "github_user_id": 90004,
                "roles": ["contributor", "oss_champion", "provider_wizard"],
                "total_prs": 10,
                "authored_prs": 10,
                "coauthored_prs": 0,
            }],
            "2026-03-10T00:00:00+00:00",
        )

        # Full snapshot verifies summary.by_role counts and default pagination fields.
        full = build_contributors_snapshot(store, repository=repo)
        self.assertEqual(full["total"], 7)
        self.assertEqual(full["page"], 1)
        self.assertEqual(full["page_size"], 500)
        self.assertEqual(full["total_pages"], 1)
        self.assertFalse(full["has_more"])
        self.assertEqual(
            full["summary"]["by_role"],
            {
                "contributor": 6,
                "oss_champion": 4,
                "agent_builder": 1,
                "provider_wizard": 2,
            },
        )

        # Filter by each individual role.
        champs = build_contributors_snapshot(store, repository=repo, role="oss_champion")
        self.assertEqual(champs["total"], 4)
        self.assertEqual(
            [c["github_login"] for c in champs["contributors"]],
            ["alice-champ", "bob-agent", "dave-champ", "eve-grant"],
        )
        agents = build_contributors_snapshot(store, repository=repo, role="agent_builder")
        self.assertEqual([c["github_login"] for c in agents["contributors"]], ["bob-agent"])
        wizards = build_contributors_snapshot(store, repository=repo, role="provider_wizard")
        self.assertEqual([c["github_login"] for c in wizards["contributors"]], ["carol-wiz", "dave-champ"])
        contribs = build_contributors_snapshot(store, repository=repo, role="contributor")
        self.assertEqual(contribs["total"], 6)
        all_roles = build_contributors_snapshot(store, repository=repo, role="all")
        self.assertEqual(all_roles["total"], 7)

        # Multi-role filter + search query + link filter combine cleanly.
        multi = build_contributors_snapshot(store, repository=repo, role="agent_builder,provider_wizard")
        self.assertEqual(
            [c["github_login"] for c in multi["contributors"]],
            ["bob-agent", "carol-wiz", "dave-champ"],
        )
        combined = build_contributors_snapshot(
            store, repository=repo, role="oss_champion", query="bob", link="discord_mapped"
        )
        self.assertEqual(combined["total"], 1)
        self.assertEqual([c["github_login"] for c in combined["contributors"]], ["bob-agent"])

        # Pagination: page + page_size across pages and out-of-range page.
        p1 = build_contributors_snapshot(store, repository=repo, page=1, page_size=3)
        p2 = build_contributors_snapshot(store, repository=repo, page=2, page_size=3)
        p3 = build_contributors_snapshot(store, repository=repo, page=3, page_size=3)
        p_oob = build_contributors_snapshot(store, repository=repo, page=4, page_size=3)
        self.assertEqual((p1["total"], p1["page"], p1["page_size"], p1["total_pages"], p1["has_more"]), (7, 1, 3, 3, True))
        self.assertEqual((p2["total"], p2["page"], p2["page_size"], p2["total_pages"], p2["has_more"]), (7, 2, 3, 3, True))
        self.assertEqual((p3["total"], p3["page"], p3["page_size"], p3["total_pages"], p3["has_more"]), (7, 3, 3, 3, False))
        self.assertEqual((p_oob["total"], p_oob["page"], p_oob["page_size"], p_oob["total_pages"], p_oob["has_more"]), (7, 4, 3, 3, False))
        self.assertEqual(p_oob["contributors"], [])
        all_paginated_logins = [
            c["github_login"]
            for pg in (p1, p2, p3)
            for c in pg["contributors"]
        ]
        self.assertEqual(
            all_paginated_logins,
            ["alice-champ", "bob-agent", "carol-wiz", "dave-champ", "eve-grant", "frank-contrib", "grace-new"],
        )

        # Pagination filtered by role keeps accurate total and total_pages.
        c_p1 = build_contributors_snapshot(store, repository=repo, role="oss_champion", page=1, page_size=2)
        c_p2 = build_contributors_snapshot(store, repository=repo, role="oss_champion", page=2, page_size=2)
        self.assertEqual((c_p1["total"], c_p1["total_pages"], c_p1["has_more"]), (4, 2, True))
        self.assertEqual([c["github_login"] for c in c_p1["contributors"]], ["alice-champ", "bob-agent"])
        self.assertEqual((c_p2["total"], c_p2["total_pages"], c_p2["has_more"]), (4, 2, False))
        self.assertEqual([c["github_login"] for c in c_p2["contributors"]], ["dave-champ", "eve-grant"])

        # Backward-compatible limit + offset slicing.
        off_snap = build_contributors_snapshot(store, repository=repo, limit=3, offset=2)
        self.assertEqual(off_snap["total"], 7)
        self.assertEqual([c["github_login"] for c in off_snap["contributors"]], ["carol-wiz", "dave-champ", "eve-grant"])
        self.assertTrue(off_snap["has_more"])

        # Empty match returns total=0, total_pages=0, has_more=False.
        empty = build_contributors_snapshot(store, repository=repo, role="agent_builder", query="nobody")
        self.assertEqual((empty["total"], empty["total_pages"], empty["has_more"]), (0, 0, False))
        self.assertEqual(empty["contributors"], [])

        # Internal API dispatch supports role + page/page_size and rejects invalid params with 400.
        status_ok, body_ok = dispatch_internal_request(
            store,
            repo,
            tok,
            method="GET",
            target="/internal/contributors?role=oss_champion&page=2&page_size=2",
            authorization=f"Bearer {tok}",
        )
        self.assertEqual(status_ok, 200)
        self.assertEqual(body_ok["total"], 4)
        self.assertEqual(body_ok["total_pages"], 2)
        self.assertFalse(body_ok["has_more"])
        self.assertEqual([c["github_login"] for c in body_ok["contributors"]], ["dave-champ", "eve-grant"])

        status_bad_role, _ = dispatch_internal_request(
            store,
            repo,
            tok,
            method="GET",
            target="/internal/contributors?role=not_a_role",
            authorization=f"Bearer {tok}",
        )
        self.assertEqual(status_bad_role, 400)

        status_bad_page, _ = dispatch_internal_request(
            store,
            repo,
            tok,
            method="GET",
            target="/internal/contributors?page=0",
            authorization=f"Bearer {tok}",
        )
        self.assertEqual(status_bad_page, 400)


class StaffAndWeakEvidenceInferenceRegressionTests(unittest.TestCase):
    """Regression suite for the Anubhav -> kenneth-berri false inference bug and purge migration."""

    def test_anubhav_to_kenneth_berri_regression_is_rejected(self) -> None:
        """2 messages (loose first-person wording + review-thread PR link), COLLABORATOR, litellm fork, zero name overlap."""
        resolver = _StubResolver(
            entities={
                "pr:berriai/litellm#22901": GitHubEntityInfo(
                    kind="pr",
                    entity_key="pr:berriai/litellm#22901",
                    author_login="kenneth-berri",
                    author_id=4123456,
                    author_association="COLLABORATOR",
                ),
                "pr:berriai/litellm#22902": GitHubEntityInfo(
                    kind="pr",
                    entity_key="pr:berriai/litellm#22902",
                    author_login="kenneth-berri",
                    author_id=4123456,
                    author_association="COLLABORATOR",
                ),
            },
            users={
                "kenneth-berri": GitHubUserNode(
                    login="kenneth-berri",
                    github_id=4123456,
                    name="Kenneth",
                    bio="Litellm core",
                    repos=({"name": "litellm", "fork": True},),
                    author_association="COLLABORATOR",
                ),
            },
        )
        user = DiscordUserNode(
            discord_user_id="910000000000000001",
            username="anewbhav",
            display_name="Anubhav Jain",
        )
        messages = [
            MessageNode(
                message_id="1001",
                content=(
                    "Hey team I submitted a fix and was wondering if this covers it: "
                    "https://github.com/BerriAI/litellm/pull/22901"
                ),
            ),
            MessageNode(
                message_id="1002",
                content="Can someone review my change? https://github.com/BerriAI/litellm/pull/22902",
                synthetic_pr_link=True,
            ),
        ]
        result = infer_contributor_identity(
            user,
            messages,
            resolver=resolver,
            tracked_repository="BerriAI/litellm",
        )
        self.assertIsNone(result.accepted_login)
        self.assertEqual(len(result.candidates), 1)
        cand = result.candidates[0]
        self.assertEqual(cand.github_login, "kenneth-berri")
        self.assertTrue(cand.is_maintainer)
        self.assertLessEqual(cand.score, 0.30)
        self.assertTrue(
            any("maintainer_or_staff" in (e.get("modifiers") or ()) for e in cand.evidence)
        )

    def test_berri_suffix_logins_without_association_are_blocked(self) -> None:
        from aria.engagement.coauthors import expand_rows_with_coauthors_with_status
        from aria.engagement.github_crawl import _is_staff_or_maintainer
        from aria.engagement.identity_graph import is_staff_login
        from aria.engagement.weekly import _org_staff_login

        for login in ("kenneth-berri", "alice-berriai", "bob_berri", "BerriAI"):
            self.assertTrue(is_staff_login(login), f"Expected {login} to be treated as staff")
            self.assertTrue(_is_staff_or_maintainer(login, "", frozenset()))
            self.assertTrue(_org_staff_login(login, "BerriAI"))

        # coauthors helper excludes _berri / -berri logins via shared is_staff_login for BerriAI.
        pr_row = {
            "number": 801,
            "title": "feat: test",
            "html_url": "https://github.com/BerriAI/litellm/pull/801",
            "author_association": "CONTRIBUTOR",
            "user": {"login": "outside-dev", "id": 111},
        }
        def fake_graphql(_token, _query, _variables):
            return {
                "data": {
                    "repository": {
                        "p0": {
                            "number": 801,
                            "commits": {
                                "nodes": [
                                    {
                                        "commit": {
                                            "message": (
                                                "feat\n\n"
                                                "Co-authored-by: Bob <222+bob_berri@users.noreply.github.com>\n"
                                                "Co-authored-by: Out <333+outside-coauthor@users.noreply.github.com>"
                                            ),
                                            "authors": {
                                                "nodes": [
                                                    {
                                                        "email": "222+bob_berri@users.noreply.github.com",
                                                        "user": {"login": "bob_berri", "databaseId": 222},
                                                    },
                                                    {
                                                        "email": "333+outside-coauthor@users.noreply.github.com",
                                                        "user": {"login": "outside-coauthor", "databaseId": 333},
                                                    },
                                                ]
                                            },
                                        }
                                    }
                                ]
                            }
                        }
                    }
                }
            }
        expanded, _rl = expand_rows_with_coauthors_with_status(
            [pr_row],
            "BerriAI/litellm",
            "tok",
            graphql_caller=fake_graphql,
            org="BerriAI",
        )
        coauthor_logins = [r.get("login") for r in expanded if r.get("is_coauthor")]
        self.assertNotIn("bob_berri", coauthor_logins)
        self.assertIn("outside-coauthor", coauthor_logins)
        self.assertTrue(_is_staff_or_maintainer("private-staff", "COLLABORATOR", frozenset()))

        # Even with zero author_association, -berri login cannot auto-accept without self-claim + verified back-edge.
        resolver = _StubResolver(
            entities={
                "pr:berriai/litellm#301": GitHubEntityInfo(
                    kind="pr",
                    entity_key="pr:berriai/litellm#301",
                    author_login="someone-berri",
                    author_id=881001,
                    author_association="",
                ),
            },
            users={
                "someone-berri": GitHubUserNode(
                    login="someone-berri",
                    github_id=881001,
                    name="Someone Berri",
                ),
            },
        )
        user = DiscordUserNode(
            discord_user_id="910000000000000002",
            username="random_dev",
            display_name="Random Dev",
        )
        messages = [
            MessageNode(
                message_id="2001",
                content="here is my PR https://github.com/BerriAI/litellm/pull/301",
            ),
        ]
        result = infer_contributor_identity(
            user,
            messages,
            resolver=resolver,
            tracked_repository="BerriAI/litellm",
        )
        self.assertIsNone(result.accepted_login)
        self.assertEqual(len(result.candidates), 1)
        self.assertTrue(result.candidates[0].is_maintainer)
        self.assertLessEqual(result.candidates[0].score, 0.30)
        self.assertTrue(
            any("maintainer_or_staff" in (e.get("modifiers") or ()) for e in result.candidates[0].evidence)
        )

    def test_staff_candidate_with_self_claim_and_verified_back_edge_still_accepted(self) -> None:
        resolver = _StubResolver(
            entities={
                "profile:kenneth-berri": GitHubEntityInfo(
                    kind="profile",
                    entity_key="profile:kenneth-berri",
                    author_login="kenneth-berri",
                    author_id=4123456,
                    author_association="COLLABORATOR",
                ),
            },
            users={
                "kenneth-berri": GitHubUserNode(
                    login="kenneth-berri",
                    github_id=4123456,
                    name="Kenneth",
                    bio="discord: 910000000000000003",
                    author_association="COLLABORATOR",
                ),
            },
        )
        user = DiscordUserNode(
            discord_user_id="910000000000000003",
            username="kenneth_dc",
            display_name="Kenneth",
        )
        messages = [
            MessageNode(
                message_id="2101",
                content="my github is https://github.com/kenneth-berri",
            ),
        ]
        result = infer_contributor_identity(
            user,
            messages,
            resolver=resolver,
            tracked_repository="BerriAI/litellm",
        )
        self.assertEqual(result.accepted_login, "kenneth-berri")

    def test_legitimate_outside_contributor_with_matching_handle_still_accepted(self) -> None:
        resolver = _StubResolver(
            entities={
                "pr:berriai/litellm#44501": GitHubEntityInfo(
                    kind="pr",
                    entity_key="pr:berriai/litellm#44501",
                    author_login="priya-sharma",
                    author_id=990044,
                    author_association="CONTRIBUTOR",
                ),
            },
            users={
                "priya-sharma": GitHubUserNode(
                    login="priya-sharma",
                    github_id=990044,
                    name="Priya Sharma",
                    author_association="CONTRIBUTOR",
                ),
            },
        )
        user = DiscordUserNode(
            discord_user_id="910000000000000004",
            username="priyasharma",
            display_name="Priya Sharma",
        )
        messages = [
            MessageNode(
                message_id="3001",
                content="here's my PR https://github.com/BerriAI/litellm/pull/44501",
            ),
        ]
        result = infer_contributor_identity(
            user,
            messages,
            resolver=resolver,
            tracked_repository="BerriAI/litellm",
        )
        self.assertEqual(result.accepted_login, "priya-sharma")
        self.assertGreaterEqual(result.accepted_score, 0.70)

    def test_proximity_synthetic_and_weak_evidence_gates(self) -> None:
        # 1. Multi-link message: first-person wording far (>60 chars) from second URL must not trigger first_person_pr on second URL.
        resolver = _StubResolver(
            entities={
                "pr:berriai/litellm#501": GitHubEntityInfo(
                    kind="pr",
                    entity_key="pr:berriai/litellm#501",
                    author_login="author-one",
                    author_id=50101,
                    author_association="CONTRIBUTOR",
                ),
                "pr:berriai/litellm#502": GitHubEntityInfo(
                    kind="pr",
                    entity_key="pr:berriai/litellm#502",
                    author_login="author-two",
                    author_id=50102,
                    author_association="CONTRIBUTOR",
                ),
            },
            users={
                "author-one": GitHubUserNode(login="author-one", github_id=50101, name="Author One"),
                "author-two": GitHubUserNode(login="author-two", github_id=50102, name="Author Two"),
            },
        )
        user = DiscordUserNode(
            discord_user_id="910000000000000005",
            username="unrelated_user",
            display_name="Unrelated User",
        )
        msg = MessageNode(
            message_id="4001",
            content=(
                "I opened https://github.com/BerriAI/litellm/pull/501 and also wanted to note a bunch of unrelated "
                "context here about another change that someone else put up recently "
                "https://github.com/BerriAI/litellm/pull/502"
            ),
        )
        res = infer_contributor_identity(user, [msg], resolver=resolver, tracked_repository="BerriAI/litellm")
        by_login = {c.github_login: c for c in res.candidates}
        self.assertTrue(any(e.get("signal") == "pr_authored_first_person" for e in by_login["author-one"].evidence))
        self.assertFalse(any(e.get("signal") == "pr_authored_first_person" for e in by_login["author-two"].evidence))

        # 2. Zero identity back-edge + 2 PR links (even with litellm_fork) must be capped at 0.60 and NOT accepted.
        resolver_weak = _StubResolver(
            entities={
                "pr:berriai/litellm#601": GitHubEntityInfo(
                    kind="pr", entity_key="pr:berriai/litellm#601", author_login="unrelated-gh", author_id=60101, author_association="CONTRIBUTOR",
                ),
                "pr:berriai/litellm#602": GitHubEntityInfo(
                    kind="pr", entity_key="pr:berriai/litellm#602", author_login="unrelated-gh", author_id=60101, author_association="CONTRIBUTOR",
                ),
            },
            users={
                "unrelated-gh": GitHubUserNode(
                    login="unrelated-gh",
                    github_id=60101,
                    name="Totally Different",
                    repos=({"name": "litellm", "fork": True},),
                )
            },
        )
        res_weak = infer_contributor_identity(
            user,
            [
                MessageNode(message_id="4101", content="my PR https://github.com/BerriAI/litellm/pull/601"),
                MessageNode(message_id="4102", content="also my PR https://github.com/BerriAI/litellm/pull/602"),
            ],
            resolver=resolver_weak,
            tracked_repository="BerriAI/litellm",
        )
        self.assertIsNone(res_weak.accepted_login)
        self.assertEqual(len(res_weak.candidates), 1)
        self.assertLessEqual(res_weak.candidates[0].score, 0.60)
        self.assertTrue(
            any("weak_evidence_gate" in (e.get("modifiers") or ()) for e in res_weak.candidates[0].evidence)
        )

        # 3. Candidate with >= 50 PRs in contributor_prs and zero identity back-edge is refused auto-accept even across 3 PRs.
        store = Store(":memory:")
        self.addCleanup(store.close)
        store.upsert_contributor_identity(
            discord_user_id=None,
            github_login="prolific-dev",
            github_id=70101,
            mapping_source="github_only",
            confidence=1.0,
        )
        for idx in range(1, 51):
            store.upsert_contributor_pr(
                repository="BerriAI/litellm",
                pr_number=7000 + idx,
                contributor_key="gh:70101",
                role="author",
                title=f"PR {idx}",
                state="merged",
                created_at="2026-03-01T00:00:00+00:00",
                merged_at="2026-03-01T01:00:00+00:00",
                url=f"https://github.com/BerriAI/litellm/pull/{7000 + idx}",
            )
        resolver_50 = _StubResolver(
            entities={
                f"pr:berriai/litellm#{7000 + n}": GitHubEntityInfo(
                    kind="pr",
                    entity_key=f"pr:berriai/litellm#{7000 + n}",
                    author_login="prolific-dev",
                    author_id=70101,
                    author_association="CONTRIBUTOR",
                )
                for n in (1, 2, 3)
            },
            users={"prolific-dev": GitHubUserNode(login="prolific-dev", github_id=70101, name="Prolific Dev")},
        )
        res_50 = infer_contributor_identity(
            user,
            [
                MessageNode(message_id=f"420{n}", content=f"my PR https://github.com/BerriAI/litellm/pull/{7000 + n}")
                for n in (1, 2, 3)
            ],
            resolver=resolver_50,
            tracked_repository="BerriAI/litellm",
            store=store,
        )
        self.assertIsNone(res_50.accepted_login)
        self.assertLessEqual(res_50.candidates[0].score, 0.60)
        self.assertTrue(
            any("weak_evidence_gate" in (e.get("modifiers") or ()) for e in res_50.candidates[0].evidence)
        )

        # 4. Synthetic review-thread PR link scores at most 0.32 and never counts as pr_authored_first_person.
        resolver_synth = _StubResolver(
            entities={
                "pr:berriai/litellm#601": GitHubEntityInfo(
                    kind="pr", entity_key="pr:berriai/litellm#601", author_login="unrelated-gh", author_id=60101, author_association="CONTRIBUTOR",
                ),
            },
            users={"unrelated-gh": GitHubUserNode(login="unrelated-gh", github_id=60101, name="Totally Different")},
        )
        res_synth = infer_contributor_identity(
            user,
            [
                MessageNode(
                    message_id="4301",
                    content="I submitted my PR https://github.com/BerriAI/litellm/pull/601",
                    synthetic_pr_link=True,
                ),
            ],
            resolver=resolver_synth,
            tracked_repository="BerriAI/litellm",
        )
        self.assertIsNone(res_synth.accepted_login)
        self.assertLessEqual(res_synth.candidates[0].score, 0.32)
        self.assertFalse(
            any(e.get("signal") == "pr_authored_first_person" for e in res_synth.candidates[0].evidence)
        )
        self.assertTrue(
            any(
                e.get("signal") == "pr_paste_neutral" and float(e.get("score") or 0.0) <= 0.32
                for e in res_synth.candidates[0].evidence
            )
        )

    def test_v4_migration_and_purge_reset_bad_inferred_and_preserve_manual_and_oauth(self) -> None:
        from aria.engagement.contributors import purge_invalid_inferred_mappings

        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "purge_test.db")
            store = Store(db_path)
            repo = "BerriAI/litellm"
            now_iso = "2026-12-10T00:00:00+00:00"

            # 1. Bad inferred mapping: Anubhav -> kenneth-berri (with preserved GitHub metrics on gh:4123456).
            anubhav_did = "920000000000000001"
            store.upsert_contributor_identity(
                discord_user_id=None,
                github_login="kenneth-berri",
                github_id=4123456,
                mapping_source="github_only",
                confidence=1.0,
                is_maintainer_or_staff=True,
                updated_at=now_iso,
            )
            store.upsert_contributor_metrics(
                "gh:4123456",
                repo,
                {"merged_prs": 115, "open_prs": 5, "refreshed_at": now_iso},
            )
            store.upsert_contributor_identity(
                discord_user_id=anubhav_did,
                discord_username="anewbhav",
                discord_display_name="Anubhav Jain",
                github_login="kenneth-berri",
                github_id=4123456,
                mapping_source="inferred",
                confidence=0.94,
                evidence=[
                    {"signal": "pr_authored_first_person", "score": 0.72, "entity_key": "pr:berriai/litellm#22901"},
                    {"signal": "back_edge:litellm_fork", "score": 0.10, "detail": "has litellm fork"},
                ],
                seen_at=now_iso,
                updated_at=now_iso,
            )
            store.upsert_contributor_candidate(
                discord_user_id=anubhav_did,
                github_login="kenneth-berri",
                github_id=4123456,
                score=0.94,
                status="accepted",
                evidence=[{"signal": "first_person_pr", "score": 0.65}],
                updated_at=now_iso,
            )
            store.save_confirmed_match(
                "kenneth-berri",
                anubhav_did,
                method="dfs",
                confidence=0.94,
                matched_at=now_iso,
                github_user_id=4123456,
            )

            # 2. Bad weak zero-overlap inferred mapping to a non-staff login.
            weak_did = "920000000000000002"
            store.upsert_contributor_identity(
                discord_user_id=weak_did,
                discord_username="weak_user",
                discord_display_name="Weak User",
                github_login="someone-else",
                github_id=550002,
                mapping_source="inferred",
                confidence=0.80,
                evidence=[
                    {"signal": "pr_authored_first_person", "score": 0.72, "entity_key": "pr:berriai/litellm#999"},
                    {"signal": "back_edge:litellm_fork", "score": 0.10, "detail": "has litellm fork"},
                ],
                seen_at=now_iso,
                updated_at=now_iso,
            )
            store.save_confirmed_match(
                "someone-else",
                weak_did,
                method="dfs",
                confidence=0.80,
                matched_at=now_iso,
                github_user_id=550002,
            )

            # 3. Manual staff mapping MUST NOT be touched.
            manual_did = "920000000000000003"
            store.upsert_contributor_identity(
                discord_user_id=manual_did,
                discord_username="ishaan",
                discord_display_name="Ishaan",
                github_login="ishaan-berri",
                github_id=550003,
                mapping_source="manual",
                confidence=1.0,
                evidence=[{"signal": "manual", "score": 1.0}],
                seen_at=now_iso,
                updated_at=now_iso,
            )

            # 4. Verified OAuth staff mapping MUST NOT be touched.
            oauth_did = "920000000000000004"
            store.upsert_contributor_identity(
                discord_user_id=oauth_did,
                discord_username="krrish",
                discord_display_name="Krrish",
                github_login="krrish-berri",
                github_id=550004,
                mapping_source="verified_oauth",
                confidence=1.0,
                evidence=[{"signal": "verified_oauth", "score": 1.0}],
                seen_at=now_iso,
                updated_at=now_iso,
            )

            # 5. Valid inferred outside contributor with handle back-edge MUST NOT be touched.
            good_did = "920000000000000005"
            store.upsert_contributor_identity(
                discord_user_id=good_did,
                discord_username="priyasharma",
                discord_display_name="Priya Sharma",
                github_login="priya-sharma",
                github_id=550005,
                mapping_source="inferred",
                confidence=0.88,
                evidence=[
                    {"signal": "pr_authored_first_person", "score": 0.72, "entity_key": "pr:berriai/litellm#44501"},
                    {"signal": "back_edge:exact_handle", "score": 0.25, "detail": "exact handle"},
                ],
                seen_at=now_iso,
                updated_at=now_iso,
            )

            # Simulate an older DB that hasn't run contributors_repair_v4_staff_weak yet, then reopen Store.
            with store._lock:
                store._conn.execute(
                    "DELETE FROM schema_migrations WHERE name = 'contributors_repair_v4_staff_weak'"
                )
                store._conn.commit()
            store.close()

            reopened = Store(db_path)
            self.addCleanup(reopened.close)

            # Migration v4 purged both bad inferred rows!
            anubhav = reopened.get_contributor_by_discord(anubhav_did)
            self.assertIsNotNone(anubhav)
            self.assertEqual(anubhav["contributor_key"], f"discord:{anubhav_did}")
            self.assertEqual(anubhav["mapping_source"], "unmapped")
            self.assertIsNone(anubhav["github_login"])
            self.assertIsNone(anubhav["github_id"])
            self.assertEqual(anubhav["confidence"], 0.0)
            self.assertEqual(anubhav["evidence"], [])

            # GitHub-only row gh:4123456 and its metrics are preserved intact!
            gh_kenneth = reopened.get_contributor("gh:4123456")
            self.assertIsNotNone(gh_kenneth)
            self.assertEqual(gh_kenneth["github_login"], "kenneth-berri")
            self.assertIsNone(gh_kenneth["discord_user_id"])
            self.assertEqual(gh_kenneth["mapping_source"], "github_only")
            metrics = reopened.get_contributor_metrics("gh:4123456", repo)
            self.assertIsNotNone(metrics)
            self.assertEqual(metrics["merged_prs"], 115)

            # Candidate marked rejected and github_discord_matches cleared!
            cands = reopened.list_contributor_candidates(discord_user_id=anubhav_did)
            self.assertTrue(
                any(c["github_login"] == "kenneth-berri" and c["status"] == "rejected" for c in cands)
            )
            self.assertIsNone(reopened.get_confirmed_match("kenneth-berri"))

            # Weak zero-overlap inferred row also reset to unmapped and match cleared!
            weak_row = reopened.get_contributor_by_discord(weak_did)
            self.assertIsNotNone(weak_row)
            self.assertEqual(weak_row["mapping_source"], "unmapped")
            self.assertIsNone(weak_row["github_login"])
            self.assertIsNone(reopened.get_confirmed_match("someone-else"))

            # Manual, verified_oauth, and valid inferred rows are untouched!
            self.assertEqual(reopened.get_contributor_by_discord(manual_did)["mapping_source"], "manual")
            self.assertEqual(reopened.get_contributor_by_discord(manual_did)["github_login"], "ishaan-berri")
            self.assertEqual(reopened.get_contributor_by_discord(oauth_did)["mapping_source"], "verified_oauth")
            self.assertEqual(reopened.get_contributor_by_discord(oauth_did)["github_login"], "krrish-berri")
            self.assertEqual(reopened.get_contributor_by_discord(good_did)["mapping_source"], "inferred")
            self.assertEqual(reopened.get_contributor_by_discord(good_did)["github_login"], "priya-sharma")

            # Also verify runtime purge_invalid_inferred_mappings catches newly discovered org_members!
            org_staff_did = "920000000000000006"
            reopened.upsert_contributor_identity(
                discord_user_id=org_staff_did,
                discord_username="stealth_staff",
                discord_display_name="Stealth Staff",
                github_login="stealth-org-member",
                github_id=550006,
                mapping_source="inferred",
                confidence=0.88,
                evidence=[
                    {"signal": "pr_authored_first_person", "score": 0.72, "entity_key": "pr:berriai/litellm#888"},
                    {"signal": "back_edge:exact_handle", "score": 0.25},
                ],
                seen_at=now_iso,
                updated_at=now_iso,
            )
            reopened.save_confirmed_match(
                "stealth-org-member",
                org_staff_did,
                method="dfs",
                confidence=0.88,
                matched_at=now_iso,
                github_user_id=550006,
            )
            purged = purge_invalid_inferred_mappings(
                reopened,
                None,
                frozenset({"stealth-org-member"}),
            )
            self.assertEqual(purged, 1)
            self.assertEqual(reopened.get_contributor_by_discord(org_staff_did)["mapping_source"], "unmapped")
            self.assertIsNone(reopened.get_confirmed_match("stealth-org-member"))

    def test_review_thread_backfill_and_local_matcher_scan_block_staff(self) -> None:
        from aria.engagement.links_backfill import backfill_pr_link_posters_from_review_threads
        from aria.engagement.matcher import scan_member_message_evidence

        store = Store(":memory:")
        self.addCleanup(store.close)
        repo = "BerriAI/litellm"
        did = "930000000000000001"
        ch_id = "111000000000000001"
        msg_id = "555000000000000001"
        thr_id = "555000000000000002"
        now_iso = "2026-12-10T00:00:00+00:00"
        cfg = Config(
            "discord-tok",
            ch_id,
            "222000000000000001",
            github_repository=repo,
            discord_guild_id="333444555666777888",
        )

        # Seed a review thread for PR #7777 and backfill into pr_link_posters.
        store.save_review_thread(
            repository=repo,
            number=7777,
            channel_id=ch_id,
            message_id=msg_id,
            thread_id=thr_id,
            created_at=now_iso,
        )
        def fake_fetch_msg(_cid: str, _mid: str, _tok: str) -> dict:
            return {
                "id": msg_id,
                "channel_id": ch_id,
                "author": {"id": did, "bot": False},
                "content": f"please review my PR https://github.com/{repo}/pull/7777",
                "timestamp": now_iso,
            }

        scanned, recorded, _rl = backfill_pr_link_posters_from_review_threads(
            cfg,
            store,
            message_fetcher=fake_fetch_msg,
        )
        self.assertEqual((scanned, recorded), (1, 1))
        rows = store.pr_link_posters_for_discord(repo, did)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["source"], "review_thread")
        self.assertTrue(rows[0]["from_review_thread"])

        # Seed local staff contributor for PR #7777 and run scan_member_message_evidence with org_members/maintainer_logins.
        store.upsert_contributor_identity(
            discord_user_id=None,
            github_login="private-staff-gh",
            github_id=777701,
            mapping_source="github_only",
            confidence=1.0,
            is_maintainer_or_staff=True,
            updated_at=now_iso,
        )
        store.upsert_contributor_identity(
            discord_user_id=did,
            discord_username="outside_dc",
            discord_display_name="Outside DC",
            mapping_source="unmapped",
            updated_at=now_iso,
        )

        def fake_search(_gid: str, _uid: str, _offset: int) -> dict:
            return {
                "total_results": 1,
                "messages": [
                    [
                        {
                            "id": msg_id,
                            "channel_id": ch_id,
                            "author": {"id": did},
                            "content": f"please review my PR https://github.com/{repo}/pull/7777",
                        }
                    ]
                ],
            }

        scan_member_message_evidence(
            did,
            "333444555666777888",
            "discord-tok",
            repo,
            store=store,
            pr_number_to_author={7777: "private-staff-gh"},
            pr_link_messages_for_member=rows,
            maintainer_logins=("private-staff-gh",),
            org_members=frozenset({"private-staff-gh"}),
            message_searcher=fake_search,
        )
        contrib = store.get_contributor_by_discord(did)
        self.assertIsNotNone(contrib)
        self.assertEqual(contrib["mapping_source"], "unmapped")
        self.assertIsNone(contrib["github_login"])


if __name__ == "__main__":
    unittest.main()
