"""Tests for the one-shot startup weekly repost mechanism (WEEKLY_REPOST_ONCE)."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from aria.core.config import Config, get_config
from aria.core.store import Store
from aria.engagement.weekly import (
    WEEKLY_HEADER,
    WeeklyReport,
    build_weekly_report,
    log_weekly_boot_status,
    post_weekly_if_due,
    reset_org_members_cache,
    reset_weekly_scheduler_state,
    run_weekly_repost_once,
    should_run_weekly_repost_once,
    weekly_repost_marker_path,
)


def _base_env() -> dict[str, str]:
    return {
        "DISCORD_BOT_TOKEN": "discord-token",
        "OSS_CONTRIBUTIONS_CHANNEL_ID": "123456789012345678",
        "ANNOUNCEMENTS_CHANNEL_ID": "1175143623420035123",
    }


def _search_item(number: int, login: str, user_id: int, merged_at: str) -> dict:
    return {
        "number": number,
        "title": f"feat: change {number}",
        "html_url": f"https://github.com/BerriAI/litellm/pull/{number}",
        "user": {"login": login, "type": "User", "id": user_id},
        "author_association": "CONTRIBUTOR",
        "closed_at": merged_at,
        "pull_request": {"merged_at": merged_at},
    }


class WeeklyRepostOnceConfigTests(unittest.TestCase):
    def test_unset_or_blank_defaults_to_none(self) -> None:
        cfg_unset = get_config(_base_env())
        self.assertIsNone(cfg_unset.weekly_repost_once)

        cfg_blank = get_config(_base_env() | {"WEEKLY_REPOST_ONCE": "   "})
        self.assertIsNone(cfg_blank.weekly_repost_once)

    def test_valid_iso_week_parsed_and_normalized(self) -> None:
        cfg = get_config(_base_env() | {"WEEKLY_REPOST_ONCE": "2026-W49"})
        self.assertEqual(cfg.weekly_repost_once, "2026-W49")

        cfg_lower = get_config(_base_env() | {"WEEKLY_REPOST_ONCE": " 2026-w49 "})
        self.assertEqual(cfg_lower.weekly_repost_once, "2026-W49")

    def test_invalid_iso_week_rejected(self) -> None:
        for bad in ("2026-W00", "2025-W53", "2026-W54", "2026-49", "true", "2026-W9", "../2026-W49"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "WEEKLY_REPOST_ONCE"):
                get_config(_base_env() | {"WEEKLY_REPOST_ONCE": bad})


class WeeklyRepostOnceTests(unittest.TestCase):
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

    def test_clears_partial_week_uses_previous_friday_lookback_and_blocks_restarts(self) -> None:
        store = Store(self.db_path)
        self.addCleanup(store.close)
        prev_friday = "2026-11-27T20:00:00+00:00"
        partial_today = "2026-12-04T20:30:27Z"  # 3:30 PM America/Toronto
        store.mark_merged_week("BerriAI/litellm", "2026-W48", prev_friday, via="scheduler")
        store.mark_merged_week("BerriAI/litellm", "2026-W49", partial_today, via="scheduler")

        # 5:00 PM Toronto (> 1h after 3:30 PM partial post).
        repost_time = datetime(2026, 12, 4, 22, 0, tzinfo=timezone.utc)
        cfg = self._config("2026-W49")
        seen_since: list[datetime] = []

        # PRs merged throughout the week (both well before 3:30 PM Dec 4).
        week_items = [
            _search_item(90001, "alice-dev", 101, "2026-11-30T14:00:00Z"),
            _search_item(90002, "unmatched-contrib", 102, "2026-12-02T16:00:00Z"),
        ]

        def fake_gh(url: str, _token=None, **_kwargs):
            if "/orgs/" in url:
                return []
            if "/search/issues" in url:
                if "author%3A" in url:
                    return {"total_count": 3}
                return {"items": week_items}
            if "/pulls/" in url and "/commits" not in url:
                num = int(url.rsplit("/pulls/", 1)[1].split("?", 1)[0])
                return {"number": num, "body": "", "merge_commit_sha": None}
            if "/commits" in url:
                return []
            if "/users/" in url:
                return {"login": url.rsplit("/users/", 1)[1], "name": ""}
            return {}

        real_build = build_weekly_report

        def spy_build(*args, **kwargs):
            report = real_build(*args, **kwargs)
            seen_since.append(report.since)
            return report

        posted: list[tuple[str, dict]] = []
        with mock.patch("aria.engagement.weekly.github_get_json", side_effect=fake_gh), \
                mock.patch("aria.engagement.matcher.search_guild_messages", return_value={"messages": []}), \
                mock.patch("aria.engagement.weekly.build_weekly_report", side_effect=spy_build):
            result = run_weekly_repost_once(
                cfg,
                store,
                repost_time,
                post=lambda ch, _tok, msg: posted.append((ch, msg)),
                guild=self.guild,
                once_per_boot=True,
            )

        self.assertIsNotNone(result)
        self.assertEqual(len(posted), 1)
        self.assertEqual(posted[0][0], self.channel_id)
        # Lookback used previous Friday (2026-W48), NOT today's 3:30 PM partial post.
        self.assertEqual(seen_since, [datetime(2026, 11, 27, 20, 0, tzinfo=timezone.utc)])

        content = posted[0][1]["content"]
        self.assertTrue(content.startswith(f"{WEEKLY_HEADER}\n\n"))
        self.assertIn("<@200000000000000001>", content)
        self.assertNotIn("unmatched-contrib", content)
        self.assertNotIn("https://github.com/unmatched-contrib", content)

        # SQLite merged_weeks updated for 2026-W49 via repost_once.
        info = store.merged_week_info("BerriAI/litellm", "2026-W49")
        self.assertIsNotNone(info)
        self.assertEqual(info["via"], "repost_once")
        self.assertEqual(info["posted_at"], "2026-12-04T22:00:00+00:00")

        # Persistent marker lives under the same .data directory as the SQLite DB.
        marker = weekly_repost_marker_path(cfg, store, "2026-W49")
        self.assertEqual(marker.parent, self.data_dir)
        self.assertTrue(marker.is_file())
        marker_data = json.loads(marker.read_text(encoding="utf-8"))
        self.assertEqual(marker_data["week_key"], "2026-W49")
        self.assertEqual(marker_data["repository"], "BerriAI/litellm")
        self.assertEqual(marker_data["via"], "repost_once")
        self.assertFalse(should_run_weekly_repost_once(cfg, store))

        # Simulate worker restart/redeploy with WEEKLY_REPOST_ONCE=2026-W49 still set.
        store.close()
        reset_weekly_scheduler_state()
        restarted_store = Store(self.db_path)
        self.addCleanup(restarted_store.close)
        restart_time = datetime(2026, 12, 4, 23, 30, tzinfo=timezone.utc)

        with mock.patch("aria.engagement.weekly.build_weekly_report", side_effect=AssertionError("must not rebuild")), \
                self.assertLogs(level="INFO") as logs:
            log_weekly_boot_status(cfg, restarted_store, restart_time, messages_fetcher=lambda *_a, **_k: [])
            again = run_weekly_repost_once(
                cfg,
                restarted_store,
                restart_time,
                post=lambda ch, _tok, msg: posted.append((ch, msg)),
                guild=self.guild,
                once_per_boot=True,
            )
            sched = post_weekly_if_due(
                cfg,
                restarted_store,
                restart_time,
                post=lambda ch, _tok, msg: posted.append((ch, msg)),
                guild=self.guild,
                messages_fetcher=lambda *_a, **_k: [],
            )

        self.assertIsNone(again)
        self.assertIsNone(sched)
        self.assertEqual(len(posted), 1)
        self.assertTrue(any("already completed" in line for line in logs.output))
        # Existing 2026-W49 row was NOT cleared on restart.
        self.assertEqual(
            restarted_store.merged_week_info("BerriAI/litellm", "2026-W49")["posted_at"],
            "2026-12-04T22:00:00+00:00",
        )

    def test_falls_back_to_seven_day_lookback_when_no_previous_week_exists(self) -> None:
        store = Store(self.db_path)
        self.addCleanup(store.close)
        # Only today's partial 2026-W49 row exists; no 2026-W48 row.
        store.mark_merged_week("BerriAI/litellm", "2026-W49", "2026-12-04T20:30:27Z", via="scheduler")

        repost_time = datetime(2026, 12, 4, 22, 0, tzinfo=timezone.utc)
        cfg = self._config("2026-W49")
        observed_since: list[datetime] = []

        def fake_build(config, st, moment, **_kwargs):
            from aria.engagement.weekly import weekly_lookback_since

            since = weekly_lookback_since(st, config.github_repository, moment)
            observed_since.append(since)
            return WeeklyReport(
                chunks=[f"{WEEKLY_HEADER}\n\n<@200000000000000001> - fix bug"],
                matched_count=1,
                skipped_count=0,
                since=since,
                rate_limited=False,
                contributor_count=1,
            )

        posted: list[tuple[str, dict]] = []
        with mock.patch("aria.engagement.weekly.build_weekly_report", side_effect=fake_build):
            result = run_weekly_repost_once(
                cfg,
                store,
                repost_time,
                post=lambda ch, _tok, msg: posted.append((ch, msg)),
            )

        self.assertIsNotNone(result)
        self.assertEqual(len(posted), 1)
        self.assertEqual(observed_since, [repost_time - timedelta(days=7)])
        self.assertTrue(weekly_repost_marker_path(cfg, store, "2026-W49").is_file())

    def test_post_failure_does_not_write_marker_restores_prior_row_and_allows_retry_on_restart(self) -> None:
        store = Store(self.db_path)
        self.addCleanup(store.close)
        prev_friday = "2026-11-27T20:00:00+00:00"
        partial_today = "2026-12-04T20:30:27Z"
        store.mark_merged_week("BerriAI/litellm", "2026-W48", prev_friday, via="scheduler")
        store.mark_merged_week("BerriAI/litellm", "2026-W49", partial_today, via="scheduler")

        repost_time = datetime(2026, 12, 4, 22, 0, tzinfo=timezone.utc)
        cfg = self._config("2026-W49")
        marker = weekly_repost_marker_path(cfg, store, "2026-W49")

        def fake_build(_config, st, moment, **_kwargs):
            from aria.engagement.weekly import weekly_lookback_since

            since = weekly_lookback_since(st, _config.github_repository, moment)
            return WeeklyReport(
                chunks=[f"{WEEKLY_HEADER}\n\n<@200000000000000001> - fix bug"],
                matched_count=1,
                skipped_count=0,
                since=since,
                rate_limited=False,
                contributor_count=1,
            )

        # First attempt fails when posting to Discord.
        with mock.patch("aria.engagement.weekly.build_weekly_report", side_effect=fake_build):
            with self.assertRaisesRegex(RuntimeError, "Discord HTTP 500"):
                run_weekly_repost_once(
                    cfg,
                    store,
                    repost_time,
                    post=mock.Mock(side_effect=RuntimeError("Discord HTTP 500")),
                    once_per_boot=True,
                )

        # Marker MUST NOT exist so a restart can retry.
        self.assertFalse(marker.exists())
        self.assertTrue(should_run_weekly_repost_once(cfg, store))
        # Prior 2026-W49 row is restored so the normal Friday scheduler cannot sneak in and duplicate.
        restored = store.merged_week_info("BerriAI/litellm", "2026-W49")
        self.assertIsNotNone(restored)
        self.assertEqual(restored["posted_at"], partial_today)
        self.assertEqual(restored["via"], "scheduler")

        # Normal scheduler on the same Friday skips (no rogue post while marker is absent).
        rogue_posts: list[tuple[str, dict]] = []
        with mock.patch("aria.engagement.weekly.build_weekly_report", side_effect=AssertionError("scheduler must not run")):
            self.assertIsNone(
                post_weekly_if_due(
                    cfg,
                    store,
                    repost_time + timedelta(minutes=5),
                    post=lambda ch, _tok, msg: rogue_posts.append((ch, msg)),
                    messages_fetcher=lambda *_a, **_k: [],
                )
            )
        self.assertEqual(rogue_posts, [])

        # Same boot: once_per_boot=True prevents tight retry loop until next restart.
        self.assertIsNone(
            run_weekly_repost_once(
                cfg,
                store,
                repost_time + timedelta(minutes=6),
                post=lambda ch, _tok, msg: rogue_posts.append((ch, msg)),
                once_per_boot=True,
            )
        )
        self.assertEqual(rogue_posts, [])

        # Simulate restart: marker still absent -> retry succeeds!
        reset_weekly_scheduler_state()
        retry_posts: list[tuple[str, dict]] = []
        with mock.patch("aria.engagement.weekly.build_weekly_report", side_effect=fake_build):
            res = run_weekly_repost_once(
                cfg,
                store,
                repost_time + timedelta(minutes=10),
                post=lambda ch, _tok, msg: retry_posts.append((ch, msg)),
                once_per_boot=True,
            )
        self.assertIsNotNone(res)
        self.assertEqual(len(retry_posts), 1)
        self.assertTrue(marker.is_file())
        self.assertEqual(store.merged_week_info("BerriAI/litellm", "2026-W49")["via"], "repost_once")

        # Next restart after success does not repost.
        reset_weekly_scheduler_state()
        with mock.patch("aria.engagement.weekly.build_weekly_report", side_effect=AssertionError("must not rebuild")):
            self.assertIsNone(
                run_weekly_repost_once(
                    cfg,
                    store,
                    repost_time + timedelta(minutes=20),
                    post=lambda ch, _tok, msg: retry_posts.append((ch, msg)),
                    once_per_boot=True,
                )
            )
        self.assertEqual(len(retry_posts), 1)

    def test_rate_limited_or_empty_report_defers_without_marker_or_losing_prior_row(self) -> None:
        store = Store(self.db_path)
        self.addCleanup(store.close)
        partial_today = "2026-12-04T20:30:27Z"
        store.mark_merged_week("BerriAI/litellm", "2026-W49", partial_today, via="scheduler")
        cfg = self._config("2026-W49")
        marker = weekly_repost_marker_path(cfg, store, "2026-W49")
        repost_time = datetime(2026, 12, 4, 22, 0, tzinfo=timezone.utc)

        for label, report in (
            (
                "rate_limited",
                WeeklyReport(
                    chunks=[f"{WEEKLY_HEADER}\n\n<@200000000000000001> - partial"],
                    matched_count=1,
                    skipped_count=0,
                    since=repost_time - timedelta(days=7),
                    rate_limited=True,
                    contributor_count=1,
                ),
            ),
            (
                "zero_contributors",
                WeeklyReport(
                    chunks=["no community pull requests merged."],
                    matched_count=0,
                    skipped_count=0,
                    since=repost_time - timedelta(days=7),
                    rate_limited=False,
                    contributor_count=0,
                ),
            ),
        ):
            with self.subTest(case=label):
                reset_weekly_scheduler_state()
                posted: list[tuple[str, dict]] = []
                with mock.patch("aria.engagement.weekly.build_weekly_report", return_value=report):
                    res = run_weekly_repost_once(
                        cfg,
                        store,
                        repost_time,
                        post=lambda ch, _tok, msg: posted.append((ch, msg)),
                    )
                self.assertIsNone(res)
                self.assertEqual(posted, [])
                self.assertFalse(marker.exists())
                restored = store.merged_week_info("BerriAI/litellm", "2026-W49")
                self.assertIsNotNone(restored)
                self.assertEqual(restored["posted_at"], partial_today)

    def test_default_behavior_with_env_unset_is_unchanged(self) -> None:
        store = Store(self.db_path)
        self.addCleanup(store.close)
        partial_today = "2026-12-04T20:30:27Z"
        store.mark_merged_week("BerriAI/litellm", "2026-W49", partial_today, via="scheduler")
        cfg = self._config(None)

        self.assertFalse(should_run_weekly_repost_once(cfg, store))
        with mock.patch("aria.engagement.weekly.build_weekly_report", side_effect=AssertionError("must not run")):
            res = run_weekly_repost_once(
                cfg,
                store,
                datetime(2026, 12, 4, 22, 0, tzinfo=timezone.utc),
                post=mock.Mock(side_effect=AssertionError("must not post")),
            )
        self.assertIsNone(res)
        self.assertEqual(store.merged_week_info("BerriAI/litellm", "2026-W49")["posted_at"], partial_today)
        self.assertEqual(list(self.data_dir.glob("weekly_repost_once_*.done")), [])

    def test_repost_after_week_rollover_marks_target_week_not_next_week(self) -> None:
        store = Store(self.db_path)
        self.addCleanup(store.close)
        store.mark_merged_week("BerriAI/litellm", "2026-W48", "2026-11-27T20:00:00+00:00", via="scheduler")
        store.mark_merged_week("BerriAI/litellm", "2026-W49", "2026-12-04T20:30:27Z", via="scheduler")
        cfg = self._config("2026-W49")

        # Monday Dec 7, 2026 is ISO week 2026-W50.
        monday_w50 = datetime(2026, 12, 7, 15, 0, tzinfo=timezone.utc)
        report = WeeklyReport(
            chunks=[f"{WEEKLY_HEADER}\n\n<@200000000000000001> - fix bug"],
            matched_count=1,
            skipped_count=0,
            since=datetime(2026, 11, 27, 20, 0, tzinfo=timezone.utc),
            rate_limited=False,
            contributor_count=1,
        )
        posted: list[tuple[str, dict]] = []
        with mock.patch("aria.engagement.weekly.build_weekly_report", return_value=report):
            res = run_weekly_repost_once(
                cfg,
                store,
                monday_w50,
                post=lambda ch, _tok, msg: posted.append((ch, msg)),
            )

        self.assertIsNotNone(res)
        self.assertEqual(len(posted), 1)
        self.assertIsNotNone(store.merged_week_info("BerriAI/litellm", "2026-W49"))
        self.assertIsNone(store.merged_week_info("BerriAI/litellm", "2026-W50"))

    def test_partial_multichunk_failure_does_not_write_marker_or_overwrite_new_mark(self) -> None:
        store = Store(self.db_path)
        self.addCleanup(store.close)
        partial_today = "2026-12-04T20:30:27Z"
        store.mark_merged_week("BerriAI/litellm", "2026-W49", partial_today, via="scheduler")
        cfg = self._config("2026-W49")
        marker = weekly_repost_marker_path(cfg, store, "2026-W49")
        repost_time = datetime(2026, 12, 4, 22, 0, tzinfo=timezone.utc)

        report = WeeklyReport(
            chunks=[
                f"{WEEKLY_HEADER}\n\n<@200000000000000001> - chunk 1",
                "[unmatched-dev](<https://github.com/unmatched-dev>) - chunk 2",
            ],
            matched_count=1,
            skipped_count=1,
            since=repost_time - timedelta(days=7),
            rate_limited=False,
            contributor_count=2,
        )
        calls = {"n": 0}

        def fail_second_chunk(_ch, _tok, _msg):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("Discord HTTP 502 on chunk 2")

        with mock.patch("aria.engagement.weekly.build_weekly_report", return_value=report):
            with self.assertRaisesRegex(RuntimeError, "chunk 2"):
                run_weekly_repost_once(cfg, store, repost_time, post=fail_second_chunk)

        self.assertFalse(marker.exists())
        info = store.merged_week_info("BerriAI/litellm", "2026-W49")
        self.assertIsNotNone(info)
        self.assertEqual(info["via"], "repost_once")
        self.assertEqual(info["posted_at"], "2026-12-04T22:00:00+00:00")

    def test_main_run_loop_triggers_repost_once_on_startup_and_skips_when_marker_present(self) -> None:
        from aria import main as bot_main

        store = Store(self.db_path)
        self.addCleanup(store.close)
        cfg = self._config("2026-W49")

        ran = threading.Event()
        calls: list[str] = []

        def fake_repost(config, st, **_kwargs):
            calls.append(config.weekly_repost_once or "")
            marker = weekly_repost_marker_path(config, st, config.weekly_repost_once)
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text('{"week_key": "2026-W49"}\n', encoding="utf-8")
            ran.set()
            return "posted"

        class OneTickEvent(threading.Event):
            def wait(self, timeout=None):
                self.set()
                return True

        with mock.patch("aria.main.log_weekly_boot_status"), \
                mock.patch("aria.main.post_weekly_if_due") as sched_mock, \
                mock.patch("aria.main.run_weekly_repost_once", side_effect=fake_repost), \
                mock.patch("aria.support.support_agent.refresh_knowledge_base"):
            bot_main._run_loop(cfg, OneTickEvent(), store=store, gateway=None)

        self.assertTrue(ran.wait(timeout=2.0))
        self.assertEqual(calls, ["2026-W49"])
        # On the tick that launched the one-shot repost, the watchdog did not race it.
        sched_mock.assert_not_called()

        # Second startup (simulated restart) with marker now present: never calls run_weekly_repost_once.
        reset_weekly_scheduler_state()
        with mock.patch("aria.main.log_weekly_boot_status"), \
                mock.patch("aria.main.post_weekly_if_due"), \
                mock.patch("aria.main.run_weekly_repost_once", side_effect=AssertionError("must not run again")), \
                mock.patch("aria.support.support_agent.refresh_knowledge_base"):
            bot_main._run_loop(cfg, OneTickEvent(), store=store, gateway=None)

        # Startup with WEEKLY_REPOST_ONCE unset: never calls run_weekly_repost_once.
        cfg_unset = self._config(None)
        with mock.patch("aria.main.log_weekly_boot_status"), \
                mock.patch("aria.main.post_weekly_if_due") as sched_unset, \
                mock.patch("aria.main.run_weekly_repost_once", side_effect=AssertionError("must not run when unset")), \
                mock.patch("aria.support.support_agent.refresh_knowledge_base"):
            bot_main._run_loop(cfg_unset, OneTickEvent(), store=store, gateway=None)
        sched_unset.assert_called_once()


if __name__ == "__main__":
    unittest.main()
