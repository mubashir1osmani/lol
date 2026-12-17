"""Offline unit tests for role callouts in Aria's weekly shoutout and /merged-this-week preview."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

from aria.core.config import Config, get_config
from aria.core.interactions import _finish_merged_preview
from aria.core.schedule import iso
from aria.core.store import Store
from aria.engagement.matcher import DiscordMemberInfo, reset_guild_members_cache
from aria.engagement.rewards import apply_roles
from aria.engagement.roles_sync import rehydrate_grants_from_discord
from aria.engagement.weekly import (
    SUPPRESS_EMBEDS_FLAG,
    WEEKLY_CHUNK_LIMIT,
    build_weekly_report,
    chunk_mention_user_ids,
    format_role_callout,
    post_weekly_if_due,
    reset_org_members_cache,
    reset_weekly_scheduler_state,
    weekly_chunks,
)

ROLE_IDS = {
    "contributor": "910000000000000001",
    "oss_champion": "910000000000000002",
    "agent_builder": "910000000000000003",
    "provider_wizard": "910000000000000004",
}

FRIDAY_W51 = datetime(2026, 12, 18, 15, 0, tzinfo=timezone.utc)  # Fri 10:00 America/Toronto
THURSDAY_W51 = datetime(2026, 12, 17, 20, 0, tzinfo=timezone.utc)
FRIDAY_W52 = datetime(2026, 12, 25, 15, 0, tzinfo=timezone.utc)


def _roles_config(**overrides) -> Config:
    params = {
        "discord_token": "token",
        "contributions_channel_id": "123000000000000001",
        "announcements_channel_id": "456000000000000001",
        "discord_guild_id": "333000000000000001",
        "discord_application_id": "444000000000000001",
        "github_repository": "BerriAI/litellm",
        "merged_weekly_enabled": True,
        "contributor_roles_enabled": True,
        "role_ids": dict(ROLE_IDS),
        "roles_announce_enabled": False,
        "discord_members_intent": True,
    }
    params.update(overrides)
    return Config(**params)


def _guild(members: list[DiscordMemberInfo]):
    return types.SimpleNamespace(
        id=333000000000000001,
        members=[
            types.SimpleNamespace(
                id=int(m.discord_id),
                name=m.username,
                global_name=m.global_name or None,
                nick=m.nick or None,
                display_name=m.display_name or m.username,
                bot=False,
                roles=[types.SimpleNamespace(id=int(rid)) for rid in m.role_ids],
            )
            for m in members
        ],
        text_channels=[
            types.SimpleNamespace(id=456000000000000001, name="announcements", type=0),
        ],
    )


def _search_item(
    number: int,
    login: str,
    user_id: int,
    *,
    title: str = "fix timeout handling",
    association: str = "CONTRIBUTOR",
    merged_at: str = "2026-12-16T18:00:00Z",
    labels: tuple[str, ...] = (),
) -> dict:
    return {
        "number": number,
        "title": title,
        "html_url": f"https://github.com/BerriAI/litellm/pull/{number}",
        "user": {"login": login, "type": "User", "id": user_id},
        "author_association": association,
        "closed_at": merged_at,
        "pull_request": {"merged_at": merged_at},
        "labels": [{"name": lbl} for lbl in labels],
    }


def _make_fake_github(search_items: list[dict], author_totals: dict[str, int] | None = None):
    totals = {k.lower(): v for k, v in (author_totals or {}).items()}

    def fake_github(url, _token, **_kwargs):
        if "/orgs/" in url:
            return []
        if "/users/" in url:
            login = url.rsplit("/users/", 1)[1].split("?", 1)[0]
            return {"login": login, "name": ""}
        if "/commits" in url:
            return []
        if "/pulls/" in url:
            return {"body": "", "merge_commit_sha": None}
        if "/search/issues" in url:
            low_url = url.lower()
            if "author%3a" in low_url or "author:" in low_url:
                for login_low, total in totals.items():
                    if f"author%3a{login_low}" in low_url or f"author:{login_low}" in low_url:
                        return {"total_count": total, "items": []}
                return {"total_count": 5, "items": []}
            # Return items only on their matching UTC day window so per-day pagination doesn't duplicate.
            matched_items = []
            for item in search_items:
                day = (item.get("closed_at") or "")[:10]
                if not day or f"merged%3A{day}..{day}" in url or f"merged:{day}..{day}" in url:
                    matched_items.append(item)
            return {"total_count": len(matched_items), "items": matched_items}
        return []

    return fake_github


class WeeklyRoleCalloutTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_org_members_cache()
        reset_guild_members_cache()
        reset_weekly_scheduler_state()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = Store(str(Path(self.temp.name) / "roles.db"))
        self.addCleanup(self.store.close)

    def test_format_role_callout_single_multiple_dedupe_and_sanitization(self) -> None:
        self.assertEqual(format_role_callout([]), "")
        self.assertEqual(format_role_callout(["Contributor"]), "new Contributor")
        self.assertEqual(
            format_role_callout(["Contributor", "OSS Champion"]),
            "new Contributor & OSS Champion",
        )
        self.assertEqual(
            format_role_callout(["Contributor", "OSS Champion", "Agent Builder"]),
            "new Contributor, OSS Champion & Agent Builder",
        )
        self.assertEqual(
            format_role_callout(["Contributor", "contributor", "Provider Wizard"]),
            "new Contributor & Provider Wizard",
        )
        sanitized = format_role_callout(["@everyone <@&999999999999999999>\nChampion"])
        self.assertNotIn("@everyone", sanitized)
        self.assertNotIn("<@&", sanitized)
        self.assertNotIn("\n", sanitized)

    def test_single_and_multiple_newly_earned_roles_in_weekly_and_preview(self) -> None:
        cfg = _roles_config()
        alice_id = "100000000000000001"
        bob_id = "100000000000000002"
        carol_id = "100000000000000003"
        dave_id = "100000000000000004"

        # Alice: granted Contributor earlier this week (Wed) and already holds it on live Discord.
        self.store.record_grant(
            alice_id,
            "contributor",
            "Contributor",
            "2026-12-16T15:00:00+00:00",
            announced_at="2026-12-16T15:00:00+00:00",
        )

        # Carol: already had Contributor from 2 months ago; now hits 10 lifetime PRs (metrics had 9
        # refreshed on Mon, +1 PR merged Thu) AND has 3 stored PRs under litellm/llms/ for Provider Wizard.
        self.store.record_grant(
            carol_id,
            "contributor",
            "Contributor",
            "2026-10-01T15:00:00+00:00",
            announced_at="2026-10-01T15:00:00+00:00",
        )
        contrib_carol = self.store.upsert_contributor_identity(
            discord_user_id=carol_id,
            discord_username="carol_dev",
            github_login="carol-dev",
            github_id=103,
            mapping_source="manual",
            confidence=1.0,
            seen_at="2026-10-01T15:00:00+00:00",
            updated_at="2026-12-14T10:00:00+00:00",
        )
        self.store.upsert_contributor_metrics(
            contrib_carol["contributor_key"],
            "BerriAI/litellm",
            {
                "merged_prs": 9,
                "earned_roles": ["contributor"],
                "activity_tier": "active",
                "refreshed_at": "2026-12-14T10:00:00+00:00",
            },
        )
        for pr_num, ts in (
            (8001, "2026-10-10T10:00:00+00:00"),
            (8002, "2026-11-05T10:00:00+00:00"),
            (8003, "2026-12-17T12:00:00+00:00"),
        ):
            self.store.upsert_pull(
                repository="BerriAI/litellm",
                number=pr_num,
                github_user_id=103,
                github_login="carol-dev",
                merged_at=ts,
                labels=[],
                files=["litellm/llms/anthropic/chat.py"],
                title="provider update",
            )

        # Dave: veteran with Contributor & OSS Champion from earlier months.
        self.store.record_grant(
            dave_id,
            "contributor",
            "Contributor",
            "2026-08-01T15:00:00+00:00",
            announced_at="2026-08-01T15:00:00+00:00",
        )
        self.store.record_grant(
            dave_id,
            "oss_champion",
            "OSS Champion",
            "2026-09-01T15:00:00+00:00",
            announced_at="2026-09-01T15:00:00+00:00",
        )

        members = [
            DiscordMemberInfo(alice_id, username="alice_dev", role_ids=(ROLE_IDS["contributor"],)),
            # Bob: merged 3 PRs this week (same month, one with "agents" label) BEFORE Friday role sync.
            DiscordMemberInfo(bob_id, username="bob_dev", role_ids=()),
            DiscordMemberInfo(carol_id, username="carol_dev", role_ids=(ROLE_IDS["contributor"],)),
            DiscordMemberInfo(
                dave_id,
                username="dave_dev",
                role_ids=(ROLE_IDS["contributor"], ROLE_IDS["oss_champion"]),
            ),
        ]
        guild = _guild(members)

        items = [
            _search_item(
                9001,
                "alice-dev",
                101,
                title="feat: add gemini cache",
                association="FIRST_TIME_CONTRIBUTOR",
                merged_at="2026-12-15T18:00:00Z",
            ),
            _search_item(
                9002,
                "bob-dev",
                102,
                title="feat: add mcp tool router",
                association="FIRST_TIME_CONTRIBUTOR",
                merged_at="2026-12-17T10:00:00Z",
                labels=("agents",),
            ),
            _search_item(
                9003,
                "bob-dev",
                102,
                title="fix: retry streaming errors",
                association="CONTRIBUTOR",
                merged_at="2026-12-17T14:00:00Z",
            ),
            _search_item(
                9004,
                "bob-dev",
                102,
                title="fix: handle proxy headers",
                association="CONTRIBUTOR",
                merged_at="2026-12-17T18:00:00Z",
            ),
            _search_item(
                8003,
                "carol-dev",
                103,
                title="feat: add anthropic batch support",
                association="CONTRIBUTOR",
                merged_at="2026-12-17T12:00:00Z",
            ),
            _search_item(
                9005,
                "dave-dev",
                104,
                title="docs: clarify fallback timeout",
                association="CONTRIBUTOR",
                merged_at="2026-12-16T12:00:00Z",
            ),
        ]
        fake_gh = _make_fake_github(
            items,
            author_totals={"carol-dev": 10, "dave-dev": 22},
        )

        # 1) /merged-this-week preview on Thursday night (before Friday role sync & post).
        edits: list[tuple] = []
        with mock.patch("aria.engagement.weekly.github_get_json", side_effect=fake_gh), \
                mock.patch("aria.core.interactions.edit_original_interaction", side_effect=lambda *a: edits.append(a)), \
                mock.patch("aria.core.interactions.post_interaction_followup") as followup:
            _finish_merged_preview(cfg, self.store, "tokentokentoken", "444000000000000001", guild=guild, now=THURSDAY_W51)

        self.assertEqual(len(edits), 1)
        followup.assert_not_called()
        preview_payload = edits[0][2]
        preview_text = preview_payload["content"]
        self.assertIn(f"<@{alice_id}> 🎉 (new Contributor) - add gemini cache", preview_text)
        self.assertIn(f"<@{bob_id}> 🎉 (new Contributor, OSS Champion & Agent Builder) - ", preview_text)
        self.assertIn(f"<@{carol_id}> (new OSS Champion & Provider Wizard) - add anthropic batch support", preview_text)
        self.assertIn(f"<@{dave_id}> - clarify fallback timeout", preview_text)
        self.assertNotIn(f"<@{dave_id}> (", preview_text)
        # Never ping Discord role IDs.
        for rid in ROLE_IDS.values():
            self.assertNotIn(rid, preview_text)
        self.assertEqual(preview_payload["allowed_mentions"]["parse"], [])
        # Preview must stay strictly read-only (does not record merged_weeks or weekly_role_callouts).
        self.assertEqual(self.store.weekly_announced_role_keys("BerriAI/litellm", bob_id), set())
        self.assertFalse(self.store.merged_week_posted("BerriAI/litellm", "2026-W51"))

        # 2) Live Friday post produces the same role callouts and records them in weekly_role_callouts.
        posted: list[tuple[str, dict]] = []
        with mock.patch("aria.engagement.weekly.github_get_json", side_effect=fake_gh):
            result = post_weekly_if_due(
                cfg,
                self.store,
                FRIDAY_W51,
                post=lambda ch, _tok, msg: posted.append((ch, msg)),
                guild=guild,
                messages_fetcher=lambda *_a, **_k: [],
            )

        self.assertIsNotNone(result)
        self.assertEqual(len(posted), 1)
        live_content = posted[0][1]["content"]
        self.assertEqual(live_content, preview_text)
        self.assertEqual(posted[0][1]["flags"], SUPPRESS_EMBEDS_FLAG)
        self.assertEqual(
            self.store.weekly_announced_role_keys("BerriAI/litellm", alice_id),
            {"contributor"},
        )
        self.assertEqual(
            self.store.weekly_announced_role_keys("BerriAI/litellm", bob_id),
            {"contributor", "oss_champion", "agent_builder"},
        )
        self.assertEqual(
            self.store.weekly_announced_role_keys("BerriAI/litellm", carol_id),
            {"oss_champion", "provider_wizard"},
        )
        self.assertEqual(
            self.store.weekly_announced_role_keys("BerriAI/litellm", dave_id),
            set(),
        )

    def test_previously_held_and_rehydrated_roles_are_not_reannounced(self) -> None:
        cfg = _roles_config()
        rehydrated_id = "200000000000000001"
        live_only_id = "200000000000000002"
        already_held_id = "200000000000000003"
        old_grant_id = "200000000000000004"

        members = [
            DiscordMemberInfo(
                rehydrated_id,
                username="rehyd_dev",
                role_ids=(ROLE_IDS["contributor"], ROLE_IDS["oss_champion"]),
            ),
            DiscordMemberInfo(
                live_only_id,
                username="live_dev",
                role_ids=(ROLE_IDS["contributor"],),
            ),
            DiscordMemberInfo(
                already_held_id,
                username="held_dev",
                role_ids=(ROLE_IDS["contributor"], ROLE_IDS["oss_champion"]),
            ),
            # Old grant in DB from prior month even if member roles are empty.
            DiscordMemberInfo(
                old_grant_id,
                username="old_dev",
                role_ids=(),
            ),
        ]
        guild = _guild(members)

        # Boot rehydration runs mid-week inside this weekly window (Wed Dec 16).
        rehydrate_grants_from_discord(
            cfg,
            self.store,
            members=[members[0]],
            now=datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc),
        )

        # apply_roles backfills an already-held Contributor role AND newly grants OSS Champion mid-week.
        self.store.upsert_pull(
            repository="BerriAI/litellm",
            number=7101,
            github_user_id=203,
            github_login="held-dev",
            merged_at="2026-12-16T10:00:00+00:00",
            labels=[],
            files=[],
            title="big milestone pr",
        )
        with mock.patch("aria.engagement.rewards.add_member_role", return_value=None), \
                mock.patch("aria.engagement.rewards.datetime") as dt_mock:
            dt_mock.now.return_value = datetime(2026, 12, 16, 15, 0, tzinfo=timezone.utc)
            apply_roles(
                cfg,
                self.store,
                already_held_id,
                203,
                announce=False,
                lifetime_merged_count=10,
                member_role_ids=frozenset({ROLE_IDS["contributor"]}),
            )

        # Old grant from before window_since.
        self.store.record_grant(
            old_grant_id,
            "contributor",
            "Contributor",
            "2026-11-01T15:00:00+00:00",
            announced_at="2026-11-01T15:00:00+00:00",
        )

        items = [
            _search_item(7201, "rehyd-dev", 201, title="fix rehyd cache", merged_at="2026-12-16T18:00:00Z"),
            _search_item(7202, "live-dev", 202, title="fix live timeout", merged_at="2026-12-16T18:00:00Z"),
            _search_item(7101, "held-dev", 203, title="big milestone pr", merged_at="2026-12-16T10:00:00Z"),
            _search_item(7204, "old-dev", 204, title="fix old parser", merged_at="2026-12-16T18:00:00Z"),
        ]
        fake_gh = _make_fake_github(
            items,
            author_totals={"rehyd-dev": 15, "live-dev": 4, "held-dev": 10, "old-dev": 3},
        )
        with mock.patch("aria.engagement.weekly.github_get_json", side_effect=fake_gh):
            report = build_weekly_report(cfg, self.store, FRIDAY_W51, guild=guild)

        text = "\n\n".join(report.chunks)
        # Rehydrated, live-only, and old-grant veterans must NOT be re-announced.
        self.assertIn(f"<@{rehydrated_id}> - fix rehyd cache", text)
        self.assertNotIn(f"<@{rehydrated_id}> (", text)
        self.assertIn(f"<@{live_only_id}> - fix live timeout", text)
        self.assertNotIn(f"<@{live_only_id}> (", text)
        self.assertIn(f"<@{old_grant_id}> - fix old parser", text)
        self.assertNotIn(f"<@{old_grant_id}> (", text)
        # held_dev already held Contributor (backfilled via already_held) and newly earned OSS Champion.
        self.assertIn(f"<@{already_held_id}> (new OSS Champion) - big milestone pr", text)
        self.assertNotIn("new Contributor", text)

    def test_friday_post_before_daily_roles_sync_does_not_reannounce_next_week(self) -> None:
        cfg = _roles_config()
        bob_id = "300000000000000001"
        member_before_sync = DiscordMemberInfo(bob_id, username="bob_dev", role_ids=())
        member_after_sync = DiscordMemberInfo(bob_id, username="bob_dev", role_ids=(ROLE_IDS["contributor"],))

        week1_items = [
            _search_item(
                6001,
                "bob-dev",
                301,
                title="feat: add first pr",
                association="FIRST_TIME_CONTRIBUTOR",
                merged_at="2026-12-17T20:00:00Z",
            ),
        ]
        # Week 1 Friday 15:00:00 UTC: post_weekly_if_due runs BEFORE Friday's daily role sync.
        posted_w1: list[tuple[str, dict]] = []
        with mock.patch("aria.engagement.weekly.github_get_json", side_effect=_make_fake_github(week1_items, {"bob-dev": 1})):
            post_weekly_if_due(
                cfg,
                self.store,
                FRIDAY_W51,
                post=lambda ch, _tok, msg: posted_w1.append((ch, msg)),
                guild=_guild([member_before_sync]),
                messages_fetcher=lambda *_a, **_k: [],
            )
        self.assertEqual(len(posted_w1), 1)
        self.assertIn(f"<@{bob_id}> 🎉 (new Contributor) - add first pr", posted_w1[0][1]["content"])

        # 30 seconds later (Fri 15:00:30 UTC), daily roles_sync grants Bob Contributor in role_grants.
        post_sync_ts = FRIDAY_W51 + timedelta(seconds=30)
        self.store.record_grant(
            bob_id,
            "contributor",
            "Contributor",
            iso(post_sync_ts),
            announced_at=iso(post_sync_ts),
        )

        # Same-week /merged-this-week preview later on Friday still reflects Week 1's callout.
        with mock.patch("aria.engagement.weekly.github_get_json", side_effect=_make_fake_github(week1_items, {"bob-dev": 1})):
            same_week_preview = build_weekly_report(
                cfg,
                self.store,
                FRIDAY_W51 + timedelta(hours=1),
                guild=_guild([member_after_sync]),
            )
        self.assertIn("(new Contributor)", "\n\n".join(same_week_preview.chunks))

        # Next week (Week 2, Fri Dec 25): Bob merges a 2nd PR. Because post_sync_ts is inside
        # [FRIDAY_W51, FRIDAY_W52], weekly_role_callouts must prevent re-announcing Contributor!
        week2_items = [
            _search_item(
                6050,
                "bob-dev",
                301,
                title="fix: second pr polish",
                association="CONTRIBUTOR",
                merged_at="2026-12-22T15:00:00Z",
            ),
        ]
        posted_w2: list[tuple[str, dict]] = []
        with mock.patch("aria.engagement.weekly.github_get_json", side_effect=_make_fake_github(week2_items, {"bob-dev": 2})):
            w2_preview = build_weekly_report(
                cfg,
                self.store,
                FRIDAY_W52 - timedelta(hours=4),
                guild=_guild([member_after_sync]),
            )
            post_weekly_if_due(
                cfg,
                self.store,
                FRIDAY_W52,
                post=lambda ch, _tok, msg: posted_w2.append((ch, msg)),
                guild=_guild([member_after_sync]),
                messages_fetcher=lambda *_a, **_k: [],
            )

        self.assertNotIn("new Contributor", "\n\n".join(w2_preview.chunks))
        self.assertEqual(len(posted_w2), 1)
        self.assertIn(f"<@{bob_id}> - fix second pr polish", posted_w2[0][1]["content"])
        self.assertNotIn("new Contributor", posted_w2[0][1]["content"])

    def test_snapshot_and_github_total_count_detect_pre_sync_milestones(self) -> None:
        cfg = _roles_config()
        wiz_id = "400000000000000001"
        champ_id = "400000000000000002"

        # wiz-dev has Provider Wizard in contributor_role_snapshots, holds only Contributor on Discord.
        self.store.save_contributor_role_snapshots(
            "BerriAI/litellm",
            [
                {
                    "github_login": "wiz-dev",
                    "github_user_id": 401,
                    "authored_prs": 3,
                    "coauthor_credits": 0,
                    "total_prs": 3,
                    "max_prs_in_month": 2,
                    "roles": ["contributor", "provider_wizard"],
                    "in_discord": True,
                    "discord_id": wiz_id,
                }
            ],
            "2026-12-17T10:00:00+00:00",
        )

        # champ-dev has empty DB tables, holds Contributor on Discord, and GitHub search reports 10 merged PRs.
        members = [
            DiscordMemberInfo(wiz_id, username="wiz_dev", role_ids=(ROLE_IDS["contributor"],)),
            DiscordMemberInfo(champ_id, username="champ_dev", role_ids=(ROLE_IDS["contributor"],)),
        ]
        items = [
            _search_item(5101, "wiz-dev", 401, title="feat: add mistral embedding", merged_at="2026-12-17T12:00:00Z"),
            _search_item(5102, "champ-dev", 402, title="fix: stream usage count", merged_at="2026-12-17T12:00:00Z"),
        ]
        fake_gh = _make_fake_github(items, author_totals={"wiz-dev": 3, "champ-dev": 10})
        with mock.patch("aria.engagement.weekly.github_get_json", side_effect=fake_gh):
            report = build_weekly_report(cfg, self.store, FRIDAY_W51, guild=_guild(members))

        text = "\n\n".join(report.chunks)
        self.assertIn(f"<@{wiz_id}> (new Provider Wizard) - add mistral embedding", text)
        self.assertIn(f"<@{champ_id}> (new OSS Champion) - stream usage count", text)

    def test_graceful_fallback_when_role_or_db_data_missing_and_default_announce_off(self) -> None:
        # ROLES_ANNOUNCE_ENABLED must keep defaulting to False.
        env_cfg = get_config({
            "DISCORD_BOT_TOKEN": "token",
            "OSS_CONTRIBUTIONS_CHANNEL_ID": "123000000000000001",
            "ANNOUNCEMENTS_CHANNEL_ID": "456000000000000001",
            "DISCORD_GUILD_ID": "333000000000000001",
            "DISCORD_APPLICATION_ID": "444000000000000001",
            "ROLE_CONTRIBUTOR_ID": ROLE_IDS["contributor"],
            "ROLE_OSS_CHAMPION_ID": ROLE_IDS["oss_champion"],
            "ROLE_AGENT_BUILDER_ID": ROLE_IDS["agent_builder"],
            "ROLE_PROVIDER_WIZARD_ID": ROLE_IDS["provider_wizard"],
            "ROLES_DB_PATH": str(Path(self.temp.name) / "env.db"),
        })
        self.assertFalse(env_cfg.roles_announce_enabled)

        alice_id = "500000000000000001"
        members = [DiscordMemberInfo(alice_id, username="alice_dev", role_ids=())]
        items = [
            _search_item(
                4001,
                "alice-dev",
                501,
                title="fix: fallback safety",
                association="CONTRIBUTOR",
                merged_at="2026-12-16T18:00:00Z",
            ),
        ]
        fake_gh = _make_fake_github(items, author_totals={"alice-dev": 3})

        # 1) store=None and roles disabled -> clean render without crash or false callout.
        minimal_cfg = Config(
            "token",
            "123000000000000001",
            "456000000000000001",
            discord_guild_id="333000000000000001",
            discord_members_intent=True,
        )
        with mock.patch("aria.engagement.weekly.github_get_json", side_effect=fake_gh):
            report_none = build_weekly_report(minimal_cfg, None, FRIDAY_W51, guild=_guild(members))
        text_none = "\n\n".join(report_none.chunks)
        self.assertIn(f"<@{alice_id}> - fallback safety", text_none)
        self.assertNotIn("(new ", text_none)

        # 2) Failing role/metrics DB methods when roles enabled -> logs warnings, never crashes, still builds report.
        failing_methods = {
            "grants_for_discord",
            "pulls_for_author",
            "pulls_for_author_login",
            "weekly_announced_role_keys",
            "get_author_merged_count",
            "get_contributor_role_snapshot",
            "get_contributor_by_discord",
            "get_contributor_metrics",
        }
        backing_store = self.store

        class _BrokenRoleStore:
            def __getattr__(self, name):
                if name in failing_methods:
                    def _boom(*_a, **_kw):
                        raise RuntimeError(f"db failure in {name}")
                    return _boom
                return getattr(backing_store, name)

        with mock.patch("aria.engagement.weekly.github_get_json", side_effect=fake_gh):
            report_broken = build_weekly_report(_roles_config(), _BrokenRoleStore(), FRIDAY_W51, guild=_guild(members))
        text_broken = "\n\n".join(report_broken.chunks)
        self.assertIn(f"<@{alice_id}>", text_broken)
        self.assertIn("fallback safety", text_broken)

        # 3) Missing member role info (discord_role_ids=None) with no DB history does not falsely call out.
        from aria.engagement.weekly import _resolve_contributor_new_roles

        class _AllBrokenStore:
            def __getattr__(self, name):
                def _boom(*_a, **_kw):
                    raise RuntimeError(f"db failure in {name}")
                return _boom

        keys, names = _resolve_contributor_new_roles(
            {
                "discord_id": alice_id,
                "login": "alice-dev",
                "user_id": 501,
                "first_time": False,
                "discord_role_ids": None,
                "pulls": [{"number": 4001, "title": "fix: x", "merged_at": "2026-12-16T18:00:00Z"}],
            },
            _roles_config(),
            _AllBrokenStore(),
            window_since=FRIDAY_W51 - timedelta(days=7),
            window_until=FRIDAY_W51,
        )
        self.assertEqual(keys, ())
        self.assertEqual(names, ())

    def test_role_callouts_respect_2000_char_limit_and_splitting(self) -> None:
        groups = [
            {
                "login": f"dev-{i:02d}",
                "discord_id": str(600000000000000000 + i),
                "first_time": i % 2 == 0,
                "new_roles": (
                    ("Contributor", "OSS Champion", "Agent Builder")
                    if i % 3 == 0
                    else ("Provider Wizard",)
                    if i % 3 == 1
                    else ()
                ),
                "pulls": [
                    {
                        "number": 10000 + i * 100 + j,
                        "title": f"feat(provider-{i}): add streaming handler and retry logic batch {j}",
                        "url": f"https://github.com/BerriAI/litellm/pull/{10000 + i * 100 + j}",
                    }
                    for j in range(26 if i == 0 else 1)
                ],
            }
            for i in range(25)
        ]

        chunks = weekly_chunks(groups, since=FRIDAY_W51 - timedelta(days=7))
        self.assertGreaterEqual(len(chunks), 3)
        for chunk in chunks:
            utf16_len = len(chunk.encode("utf-16-le")) // 2
            self.assertLessEqual(utf16_len, WEEKLY_CHUNK_LIMIT)
            self.assertLessEqual(utf16_len, 2000)
            self.assertLessEqual(len(chunk_mention_user_ids(chunk)), 100)

        combined = "\n".join(chunks)
        # Prolific contributor 0 wraps onto multiple lines without duplicating the role callout.
        self.assertEqual(combined.count("<@600000000000000000> 🎉 (new Contributor, OSS Champion & Agent Builder) - "), 1)
        self.assertGreaterEqual(combined.count("<@600000000000000000> - "), 1)
        # Every contributor appears in the split output.
        for i in range(25):
            self.assertIn(f"<@{600000000000000000 + i}>", combined)


if __name__ == "__main__":
    unittest.main()
