"""Focused unit tests for automatic contributor mapping refresh and no-match cache invalidation."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from aria.core.config import Config
from aria.core.schedule import iso
from aria.core.store import Store
from aria.engagement import github_crawl, weekly
from aria.engagement.links_backfill import LinksBackfillResult
from aria.engagement.matcher import (
    DiscordMemberInfo,
    match_community_contributors_with_diagnostics,
)


def _make_config(
    *,
    github_token: str | None = "ghp_test_token",
    discord_guild_id: str | None = "333444555666777888",
) -> Config:
    return Config(
        "discord-token",
        "123456789012345678",
        "1175143623420035123",
        github_token=github_token,
        github_repository="BerriAI/litellm",
        discord_guild_id=discord_guild_id,
        discord_application_id="444555666777888999",
        merged_weekly_enabled=True,
        merged_weekday=4,
        merged_time="10:00",
        merged_timezone="America/Toronto",
        contributor_github_sync_seconds=86400,
    )


class GitHubCrawlMappingRefreshTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = Store(str(Path(self.temp.name) / "roles.db"))
        self.addCleanup(self.store.close)
        self.cfg = _make_config()
        patcher = mock.patch(
            "aria.engagement.weekly.fetch_org_public_members",
            return_value=frozenset(),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_boot_runs_once_persists_crawl_state_and_skips_on_restart(self) -> None:
        events: list[str] = []
        stop_event = threading.Event()

        def fake_links(cfg, store, **_kw):
            events.append("links_backfill")
            return LinksBackfillResult(
                review_threads_scanned=2,
                review_threads_recorded=1,
                search_pages=3,
                messages_scanned=40,
                links_recorded=5,
                total_results=40,
            )

        def fake_history(cfg, store, **_kw):
            events.append("history_backfill")
            return {
                "manual_synced": 1,
                "users_scanned": 12,
                "inferred_accepted": 4,
                "candidates_recorded": 6,
            }

        def fake_gh_backfill(cfg, store, **_kw):
            events.append("gh_backfill")
            stop_event.set()
            return {"status": "in_progress", "paused_reason": "stopped"}

        with (
            mock.patch("aria.engagement.links_backfill.run_links_backfill", side_effect=fake_links) as m_links,
            mock.patch("aria.engagement.contributors.backfill_contributors_from_history", side_effect=fake_history) as m_hist,
            mock.patch("aria.engagement.github_crawl.run_github_history_backfill", side_effect=fake_gh_backfill),
            self.assertLogs("aria.engagement.github_crawl", level="INFO") as logs,
        ):
            github_crawl.run_github_crawl_background_loop(self.cfg, self.store, stop_event)

        self.assertEqual(events, ["links_backfill", "history_backfill", "gh_backfill"])
        self.assertEqual(m_links.call_count, 1)
        self.assertEqual(m_hist.call_count, 1)

        state = self.store.get_crawl_state(github_crawl.contributor_mapping_crawl_key("BerriAI/litellm"))
        self.assertIsNotNone(state)
        self.assertEqual(state["status"], "completed")
        self.assertTrue(state["last_synced_at"])
        self.assertEqual(state["items_processed"], 10)  # 5 links + (1 manual + 4 inferred)
        joined_logs = "\n".join(logs.output)
        self.assertIn("messages_scanned=40", joined_logs)
        self.assertIn("links_recorded=5", joined_logs)
        self.assertIn("contributors_updated=5", joined_logs)

        # Simulated deploy/restart on the same SQLite DB: boot refresh must NOT re-run.
        events.clear()
        stop_event2 = threading.Event()

        def fake_gh_backfill_restart(cfg, store, **_kw):
            events.append("gh_backfill_restart")
            stop_event2.set()
            return {"status": "in_progress", "paused_reason": "stopped"}

        with (
            mock.patch("aria.engagement.links_backfill.run_links_backfill", side_effect=fake_links) as m_links2,
            mock.patch("aria.engagement.contributors.backfill_contributors_from_history", side_effect=fake_history) as m_hist2,
            mock.patch("aria.engagement.github_crawl.run_github_history_backfill", side_effect=fake_gh_backfill_restart),
        ):
            github_crawl.run_github_crawl_background_loop(self.cfg, self.store, stop_event2)

        self.assertEqual(events, ["gh_backfill_restart"])
        self.assertEqual(m_links2.call_count, 0)
        self.assertEqual(m_hist2.call_count, 0)

    def test_daily_incremental_schedule_runs_when_due_and_skips_when_fresh(self) -> None:
        now = datetime.now(timezone.utc)
        repo = self.cfg.github_repository
        # Mark full-history backfill completed and incremental sync due (25h ago).
        self.store.save_crawl_state(
            github_crawl.backfill_crawl_key(repo),
            repo,
            phase="done",
            status="completed",
            last_synced_at=iso(now - timedelta(days=5)),
        )
        self.store.save_crawl_state(
            github_crawl.incremental_crawl_key(repo),
            repo,
            phase="idle",
            status="completed",
            last_synced_at=iso(now - timedelta(hours=25)),
        )
        # Seed mapping refresh as 25 hours old -> due on daily schedule, skipped at boot.
        old_map_ts = iso(now - timedelta(hours=25))
        self.store.save_crawl_state(
            github_crawl.contributor_mapping_crawl_key(repo),
            repo,
            phase="mapping_refresh",
            status="completed",
            last_synced_at=old_map_ts,
        )

        events: list[str] = []
        stop_event = threading.Event()

        def fake_inc(cfg, store, **_kw):
            events.append("incremental_sync")
            store.save_crawl_state(
                github_crawl.incremental_crawl_key(repo),
                repo,
                phase="idle",
                status="completed",
                last_synced_at=iso(datetime.now(timezone.utc)),
            )
            return {"status": "completed"}

        def fake_links(cfg, store, **_kw):
            events.append("links_backfill")
            return LinksBackfillResult(0, 0, 1, 10, 2, 10)

        def fake_hist(cfg, store, **_kw):
            events.append("history_backfill")
            stop_event.set()
            return {"manual_synced": 0, "users_scanned": 3, "inferred_accepted": 2, "candidates_recorded": 2}

        with (
            mock.patch("aria.engagement.github_crawl.run_github_incremental_sync", side_effect=fake_inc),
            mock.patch("aria.engagement.links_backfill.run_links_backfill", side_effect=fake_links),
            mock.patch("aria.engagement.contributors.backfill_contributors_from_history", side_effect=fake_hist),
        ):
            github_crawl.run_github_crawl_background_loop(self.cfg, self.store, stop_event)

        self.assertEqual(events, ["incremental_sync", "links_backfill", "history_backfill"])
        updated_state = self.store.get_crawl_state(github_crawl.contributor_mapping_crawl_key(repo))
        self.assertIsNotNone(updated_state)
        self.assertGreater(updated_state["last_synced_at"], old_map_ts)

        # Now mapping refresh is fresh (< 24h), while incremental sync is due again -> mapping refresh skipped.
        self.store.save_crawl_state(
            github_crawl.incremental_crawl_key(repo),
            repo,
            phase="idle",
            status="completed",
            last_synced_at=iso(now - timedelta(hours=25)),
        )
        events.clear()
        stop_event2 = threading.Event()

        def fake_inc_only(cfg, store, **_kw):
            events.append("incremental_sync_2")
            stop_event2.set()
            return {"status": "completed"}

        with (
            mock.patch("aria.engagement.github_crawl.run_github_incremental_sync", side_effect=fake_inc_only),
            mock.patch("aria.engagement.links_backfill.run_links_backfill", side_effect=fake_links) as m_links2,
            mock.patch("aria.engagement.contributors.backfill_contributors_from_history", side_effect=fake_hist) as m_hist2,
        ):
            github_crawl.run_github_crawl_background_loop(self.cfg, self.store, stop_event2)

        self.assertEqual(events, ["incremental_sync_2"])
        self.assertEqual(m_links2.call_count, 0)
        self.assertEqual(m_hist2.call_count, 0)

    def test_refresh_errors_handled_gracefully_and_crawl_loop_keeps_running(self) -> None:
        events: list[str] = []
        stop_event = threading.Event()

        def failing_links(cfg, store, **_kw):
            events.append("links_failed")
            raise RuntimeError("discord search 503")

        def ok_history(cfg, store, **_kw):
            events.append("history_ok")
            return {"manual_synced": 0, "users_scanned": 5, "inferred_accepted": 1, "candidates_recorded": 1}

        def fake_gh_backfill(cfg, store, **_kw):
            events.append("gh_backfill_ran")
            stop_event.set()
            return {"status": "in_progress", "paused_reason": "stopped"}

        with (
            mock.patch("aria.engagement.links_backfill.run_links_backfill", side_effect=failing_links),
            mock.patch("aria.engagement.contributors.backfill_contributors_from_history", side_effect=ok_history),
            mock.patch("aria.engagement.github_crawl.run_github_history_backfill", side_effect=fake_gh_backfill),
            self.assertLogs("aria.engagement.github_crawl", level="WARNING"),
        ):
            github_crawl.run_github_crawl_background_loop(self.cfg, self.store, stop_event)

        self.assertEqual(events, ["links_failed", "history_ok", "gh_backfill_ran"])

        # When history backfill itself fails, crawl_state does not falsely record completion,
        # and the crawl loop still keeps running.
        store2 = Store(":memory:")
        self.addCleanup(store2.close)
        events2: list[str] = []
        stop_event2 = threading.Event()

        def failing_history(cfg, store, **_kw):
            events2.append("history_failed")
            raise RuntimeError("history exploded")

        def fake_gh_backfill2(cfg, store, **_kw):
            events2.append("gh_backfill_ran_2")
            stop_event2.set()
            return {"status": "in_progress", "paused_reason": "stopped"}

        with (
            mock.patch("aria.engagement.links_backfill.run_links_backfill", return_value=LinksBackfillResult(0, 0, 1, 2, 0, 2)),
            mock.patch("aria.engagement.contributors.backfill_contributors_from_history", side_effect=failing_history),
            mock.patch("aria.engagement.github_crawl.run_github_history_backfill", side_effect=fake_gh_backfill2),
            self.assertLogs("aria.engagement.github_crawl", level="WARNING"),
        ):
            github_crawl.run_github_crawl_background_loop(self.cfg, store2, stop_event2)

        self.assertEqual(events2, ["history_failed", "gh_backfill_ran_2"])
        st2 = store2.get_crawl_state(github_crawl.contributor_mapping_crawl_key(self.cfg.github_repository))
        self.assertIsNotNone(st2)
        self.assertEqual(st2["status"], "error")
        self.assertEqual(st2["last_synced_at"], "")

    def test_refresh_respects_hard_timeout_and_cancels_second_step(self) -> None:
        release = threading.Event()
        self.addCleanup(release.set)
        history_called = threading.Event()

        def slow_links(cfg, store, **_kw):
            release.wait(timeout=5.0)
            return LinksBackfillResult(0, 0, 0, 0, 0, 0)

        def should_not_run(cfg, store, **_kw):
            history_called.set()
            return {"manual_synced": 0, "users_scanned": 0, "inferred_accepted": 0, "candidates_recorded": 0}

        with (
            mock.patch("aria.engagement.links_backfill.run_links_backfill", side_effect=slow_links),
            mock.patch("aria.engagement.contributors.backfill_contributors_from_history", side_effect=should_not_run),
            self.assertLogs("aria.engagement.github_crawl", level="WARNING") as logs,
        ):
            res = github_crawl.run_contributor_mapping_refresh(
                self.cfg,
                self.store,
                deadline_seconds=0.1,
                persist_crawl_state=True,
                reason="test_timeout",
            )

        self.assertEqual(res["status"], "timed_out")
        self.assertTrue(res["timed_out"])
        self.assertIn("timed out", "\n".join(logs.output).lower())
        release.set()
        self.assertFalse(history_called.wait(timeout=0.1))

    def test_refresh_purges_invalid_inferred_staff_and_forwards_org_members(self) -> None:
        anubhav_id = "900000000000000099"
        self.store.upsert_contributor_identity(
            discord_user_id=None,
            github_login="kenneth-berri",
            github_id=777001,
            mapping_source="github_only",
            confidence=1.0,
            is_maintainer_or_staff=True,
        )
        self.store.upsert_contributor_identity(
            discord_user_id=anubhav_id,
            discord_username="anewbhav",
            discord_display_name="Anubhav Jain",
            github_login="kenneth-berri",
            github_id=777001,
            mapping_source="inferred",
            confidence=0.94,
            evidence=[{"signal": "first_person_pr", "score": 0.65, "entity": "pr:berriai/litellm#100"}],
        )
        self.store.save_confirmed_match(
            "kenneth-berri",
            anubhav_id,
            method="dfs",
            confidence=0.94,
            matched_at="2026-12-01T00:00:00+00:00",
            github_user_id=777001,
        )
        seen_org_members: list[frozenset[str]] = []

        def fake_links(cfg, store, **_kw):
            return LinksBackfillResult(0, 0, 0, 0, 0, 0)

        def fake_history(cfg, store, *, org_members=frozenset(), **_kw):
            seen_org_members.append(frozenset(org_members))
            return {"manual_synced": 0, "users_scanned": 0, "inferred_accepted": 0, "candidates_recorded": 0}

        with (
            mock.patch("aria.engagement.links_backfill.run_links_backfill", side_effect=fake_links),
            mock.patch("aria.engagement.contributors.backfill_contributors_from_history", side_effect=fake_history),
        ):
            res = github_crawl.run_contributor_mapping_refresh(
                self.cfg,
                self.store,
                org_members=frozenset({"org-staff-dev"}),
                reason="boot",
            )

        self.assertEqual(seen_org_members, [frozenset({"org-staff-dev"})])
        self.assertGreaterEqual(int(res.get("purged_invalid") or 0), 1)
        discord_row = self.store.get_contributor_by_discord(anubhav_id)
        self.assertIsNotNone(discord_row)
        self.assertEqual(discord_row["mapping_source"], "unmapped")
        self.assertIsNone(discord_row["github_login"])
        self.assertIsNone(self.store.get_confirmed_match("kenneth-berri"))
        gh_row = self.store.get_contributor("gh:777001")
        self.assertIsNotNone(gh_row)
        self.assertEqual(gh_row["github_login"], "kenneth-berri")
        self.assertIsNone(gh_row["discord_user_id"])


class WeeklyPrePostRefreshTests(unittest.TestCase):
    def setUp(self) -> None:
        weekly.reset_org_members_cache()
        weekly.reset_weekly_scheduler_state()
        patcher = mock.patch(
            "aria.engagement.weekly.fetch_org_public_members",
            return_value=frozenset(),
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = Store(str(Path(self.temp.name) / "roles.db"))
        self.addCleanup(self.store.close)
        self.cfg = _make_config()
        self.friday = datetime(2026, 12, 18, 15, 5, tzinfo=timezone.utc)  # Fri 10:05 AM EST
        self.guild = SimpleNamespace(
            id=333444555666777888,
            members=[
                SimpleNamespace(
                    id=200000000000000001,
                    name="fresh_contrib",
                    display_name="Fresh Contrib",
                    global_name="Fresh Contrib",
                    nick=None,
                    bot=False,
                ),
            ],
        )

    def _fake_report(self) -> weekly.WeeklyReport:
        return weekly.WeeklyReport(
            chunks=[f"{weekly.WEEKLY_HEADER}\n\n<@200000000000000001> - fix thing (<https://github.com/BerriAI/litellm/pull/1>)"],
            matched_count=1,
            skipped_count=0,
            since=self.friday - timedelta(days=7),
            rate_limited=False,
        )

    def test_post_weekly_runs_links_and_history_refresh_before_build_weekly_report(self) -> None:
        order: list[str] = []
        posted: list[tuple[str, dict]] = []

        def fake_links(cfg, store, **_kw):
            order.append("links_backfill")
            return LinksBackfillResult(0, 0, 1, 5, 1, 5)

        def fake_hist(cfg, store, **_kw):
            order.append("history_backfill")
            store.upsert_contributor_identity(
                discord_user_id="200000000000000001",
                discord_username="fresh_contrib",
                github_login="fresh-gh-dev",
                mapping_source="inferred",
                confidence=0.92,
                evidence=[{"signal": "pr_author", "score": 0.92}],
                seen_at=iso(self.friday),
                updated_at=iso(self.friday),
            )
            return {"manual_synced": 0, "users_scanned": 1, "inferred_accepted": 1, "candidates_recorded": 1}

        def fake_build(cfg, store, moment, **_kw):
            order.append("build_weekly_report")
            # Confirm the freshly populated contributor mapping is already present before building.
            row = store.get_contributor_by_github_login("fresh-gh-dev")
            self.assertIsNotNone(row)
            self.assertEqual(row["discord_user_id"], "200000000000000001")
            return self._fake_report()

        with (
            mock.patch("aria.engagement.links_backfill.run_links_backfill", side_effect=fake_links),
            mock.patch("aria.engagement.contributors.backfill_contributors_from_history", side_effect=fake_hist),
            mock.patch("aria.engagement.weekly.build_weekly_report", side_effect=fake_build),
        ):
            result = weekly.post_weekly_if_due(
                self.cfg,
                self.store,
                self.friday,
                post=lambda ch, _tok, msg: (order.append("post"), posted.append((ch, msg))),
                guild=self.guild,
                messages_fetcher=lambda *_a, **_k: [],
            )

        self.assertIsNotNone(result)
        self.assertEqual(order, ["links_backfill", "history_backfill", "build_weekly_report", "post"])
        self.assertEqual(len(posted), 1)
        self.assertTrue(self.store.merged_week_posted("BerriAI/litellm", weekly.week_key(self.friday)))

    def test_post_weekly_continues_when_pre_post_refresh_errors(self) -> None:
        posted: list[tuple[str, dict]] = []

        with (
            mock.patch("aria.engagement.links_backfill.run_links_backfill", side_effect=RuntimeError("discord down")),
            mock.patch("aria.engagement.contributors.backfill_contributors_from_history", side_effect=RuntimeError("db error")),
            mock.patch("aria.engagement.weekly.build_weekly_report", return_value=self._fake_report()),
            self.assertLogs(level="WARNING"),
        ):
            result = weekly.post_weekly_if_due(
                self.cfg,
                self.store,
                self.friday,
                post=lambda ch, _tok, msg: posted.append((ch, msg)),
                guild=self.guild,
                messages_fetcher=lambda *_a, **_k: [],
            )

        self.assertIsNotNone(result)
        self.assertEqual(len(posted), 1)
        self.assertTrue(self.store.merged_week_posted("BerriAI/litellm", weekly.week_key(self.friday)))

    def test_post_weekly_continues_when_pre_post_refresh_times_out(self) -> None:
        release = threading.Event()
        self.addCleanup(release.set)
        posted: list[tuple[str, dict]] = []

        def hanging_links(cfg, store, **_kw):
            release.wait(timeout=5.0)
            return LinksBackfillResult(0, 0, 0, 0, 0, 0)

        with (
            mock.patch.object(weekly, "WEEKLY_CONTRIBUTOR_REFRESH_TIMEOUT_SECONDS", 0.1),
            mock.patch("aria.engagement.links_backfill.run_links_backfill", side_effect=hanging_links),
            mock.patch("aria.engagement.weekly.build_weekly_report", return_value=self._fake_report()),
            self.assertLogs("aria.engagement.github_crawl", level="WARNING") as logs,
        ):
            result = weekly.post_weekly_if_due(
                self.cfg,
                self.store,
                self.friday,
                post=lambda ch, _tok, msg: posted.append((ch, msg)),
                guild=self.guild,
                messages_fetcher=lambda *_a, **_k: [],
            )

        self.assertIsNotNone(result)
        self.assertEqual(len(posted), 1)
        self.assertIn("timed out", "\n".join(logs.output).lower())
        release.set()


class MatcherNoMatchCacheInvalidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = Store(str(Path(self.temp.name) / "roles.db"))
        self.addCleanup(self.store.close)
        self.cfg = _make_config(github_token=None)
        self.now = datetime(2026, 12, 15, 15, 0, tzinfo=timezone.utc)
        self.members = [
            DiscordMemberInfo("700000000000000001", username="dev_mira_a", global_name="Mira A"),
            DiscordMemberInfo("700000000000000002", username="dev_mira_other", global_name="Mira Other"),
        ]
        self.groups = [
            {
                "login": "dev-mira-x",
                "user_id": 99001,
                "discord_id": None,
                "pulls": [{"number": 101, "title": "feat: add thing", "url": "https://github.com/BerriAI/litellm/pull/101"}],
            }
        ]

    def test_no_match_cache_bypassed_when_contributors_row_updated_at_is_newer(self) -> None:
        # Seed a static member identity note before Day 0 so the attempt signature stays
        # identical across runs while allowing LLM acceptance once the negative cache is bypassed.
        self.store.save_member_identity_note(
            "700000000000000001",
            inferred_github_login="dev-mira-x",
            evidence=["Discussed PR #101 in #contributing"],
            confidence=0.60,
            updated_at=iso(self.now - timedelta(days=2)),
        )
        llm_calls: list[int] = []
        should_match = {"value": False}

        def fake_llm(_model, _messages):
            llm_calls.append(1)
            if should_match["value"]:
                return json.dumps({
                    "discord_id": "700000000000000001",
                    "confidence": 0.90,
                    "reason": "matched after contributor update",
                    "evidence": ["handle dev-mira-x matches dev_mira_a", "discussed PR #101 in Discord"],
                })
            return json.dumps({
                "discord_id": None,
                "confidence": 0.2,
                "reason": "none of these",
                "evidence": [],
            })

        # Day 0: LLM declines -> stored as no_match in match_attempts.
        matched0, skipped0, _d0, diag0 = match_community_contributors_with_diagnostics(
            self.groups,
            self.cfg,
            self.store,
            now=self.now,
            members=self.members,
            skip_github_enrichment=True,
            llm_complete=fake_llm,
        )
        self.assertEqual((len(matched0), skipped0), (0, 1))
        self.assertEqual(len(llm_calls), 1)
        self.assertEqual(dict(diag0.skip_reasons), {"llm_none_of_these": 1})

        # Seed a contributors row OLDER than the cached no_match -> 7-day cache must STILL hit.
        older_ts = iso(self.now - timedelta(hours=2))
        self.store.upsert_contributor_identity(
            discord_user_id=None,
            github_login="dev-mira-x",
            github_id=99001,
            mapping_source="github_only",
            confidence=1.0,
            seen_at=older_ts,
            updated_at=older_ts,
        )
        llm_calls.clear()
        matched1, skipped1, _d1, diag1 = match_community_contributors_with_diagnostics(
            self.groups,
            self.cfg,
            self.store,
            now=self.now + timedelta(days=1),
            members=self.members,
            skip_github_enrichment=True,
            llm_complete=fake_llm,
        )
        self.assertEqual((len(matched1), skipped1), (0, 1))
        self.assertEqual(len(llm_calls), 0)
        self.assertEqual(dict(diag1.skip_reasons), {"cached_negative": 1})

        # Now update the contributors row with updated_at NEWER than the no_match attempt -> cache bypassed!
        newer_ts = iso(self.now + timedelta(days=1, hours=1))
        self.store.upsert_contributor_identity(
            discord_user_id=None,
            github_login="dev-mira-x",
            github_id=99001,
            mapping_source="github_only",
            confidence=1.0,
            seen_at=newer_ts,
            updated_at=newer_ts,
        )
        should_match["value"] = True
        llm_calls.clear()
        matched2, skipped2, _d2, diag2 = match_community_contributors_with_diagnostics(
            self.groups,
            self.cfg,
            self.store,
            now=self.now + timedelta(days=2),
            members=self.members,
            skip_github_enrichment=True,
            llm_complete=fake_llm,
        )
        self.assertEqual((len(matched2), skipped2), (1, 0))
        self.assertEqual(len(llm_calls), 1)
        self.assertEqual(matched2[0]["discord_id"], "700000000000000001")
        self.assertNotIn("cached_negative", dict(diag2.skip_reasons))

    def test_newly_inferred_contributors_mapping_overrides_fresh_no_match_cache(self) -> None:
        def decline_llm(_model, _messages):
            return json.dumps({
                "discord_id": None,
                "confidence": 0.1,
                "reason": "none of these",
                "evidence": [],
            })

        # Day 0: cached as no_match.
        matched0, skipped0, _d0, _diag0 = match_community_contributors_with_diagnostics(
            self.groups,
            self.cfg,
            self.store,
            now=self.now,
            members=self.members,
            skip_github_enrichment=True,
            llm_complete=decline_llm,
        )
        self.assertEqual((len(matched0), skipped0), (0, 1))
        self.assertIsNotNone(self.store.get_match_attempt("dev-mira-x"))

        # Day 1: DFS history inference populates a contributors row for dev-mira-x.
        inferred_ts = iso(self.now + timedelta(days=1))
        self.store.upsert_contributor_identity(
            discord_user_id="700000000000000001",
            discord_username="dev_mira_a",
            github_login="dev-mira-x",
            github_id=99001,
            mapping_source="inferred",
            confidence=0.88,
            evidence=[{"signal": "pr_author", "score": 0.88}],
            seen_at=inferred_ts,
            updated_at=inferred_ts,
        )

        # Day 2 (still within 7-day negative cache): resolves immediately from contributors without LLM.
        llm_called = {"n": 0}

        def fail_if_called(_model, _messages):
            llm_called["n"] += 1
            raise AssertionError("LLM should not be called when contributors already has an accepted mapping")

        matched1, skipped1, _d1, diag1 = match_community_contributors_with_diagnostics(
            self.groups,
            self.cfg,
            self.store,
            now=self.now + timedelta(days=2),
            members=self.members,
            skip_github_enrichment=True,
            llm_complete=fail_if_called,
        )
        self.assertEqual((len(matched1), skipped1), (1, 0))
        self.assertEqual(llm_called["n"], 0)
        self.assertEqual(matched1[0]["discord_id"], "700000000000000001")
        self.assertEqual(matched1[0]["match_method"], "contributor:inferred")
        self.assertNotIn("cached_negative", dict(diag1.skip_reasons))


if __name__ == "__main__":
    unittest.main()
