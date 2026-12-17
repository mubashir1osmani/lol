"""Offline mock-only tests for the monthly Top Contributors card generator."""

from __future__ import annotations

import base64
import io
import json
import os
import struct
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError, URLError
from urllib.request import Request

from aria.core.config import Config, get_config
from aria.core.interactions import CONTRIBUTOR_SLASH_COMMANDS, handle_interaction
from aria.core.internal_api import dispatch_internal_request
from aria.core.store import Store
from aria.engagement import card as card_mod
from aria.engagement.card import (
    _SafeAvatarRedirects,
    build_monthly_card_data,
    card_filename,
    fetch_github_avatar,
    generate_monthly_contributors_card,
    get_or_generate_card_background,
    monthly_card_data_from_dict,
    monthly_card_data_to_dict,
    parse_card_limit,
    parse_card_month,
    parse_card_size,
    render_monthly_contributors_card_from_data,
    reset_card_caches_for_tests,
)


def _png_dimensions(png_bytes: bytes) -> tuple[int, int]:
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n"), "not a PNG"
    assert png_bytes[12:16] == b"IHDR", "missing IHDR"
    width, height = struct.unpack(">II", png_bytes[16:24])
    return width, height


def _tiny_valid_png(width: int = 16, height: int = 16) -> bytes:
    """Create a valid minimal RGB PNG using stdlib only."""
    import zlib

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = b"\x00" + b"\x44\x55\x99" * width
    raw = row * height
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw)) + _chunk(b"IEND", b"")


class _FakeHTTPResponse:
    def __init__(self, raw: bytes, *, status: int = 200) -> None:
        self.status = status
        self._raw = raw

    def read(self, limit: int = -1) -> bytes:
        return self._raw if limit < 0 else self._raw[:limit]

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *_args: object) -> bool:
        return False


def _seed_sample_store(store: Store) -> None:
    """Populate a deterministic in-memory store covering bots, coauthors, boundaries, and badges."""
    repo = "BerriAI/litellm"

    # Alice: 5 authored + 1 coauthored in March 2026 = 6 (plus duplicate coauthor on #101 -> still 6)
    # Also has 1 PR in Feb 2026 and 1 PR in Apr 2026 (must be excluded from 2026-03)
    store.upsert_contributor_identity(
        discord_user_id="100000000000000001",
        discord_username="alice_dc",
        discord_display_name="Alice Display",
        github_login="alice-dev",
        github_id=1001,
        mapping_source="verified_oauth",
        confidence=1.0,
    )
    store.save_cached_github_user(
        "alice-dev",
        name="Alice Chen",
        fetched_at="2026-03-01T00:00:00+00:00",
    )
    store.record_grant(
        "100000000000000001",
        "oss_champion",
        "OSS Champion",
        "2026-03-01T00:00:00+00:00",
    )
    for idx, pr_num in enumerate((101, 102, 103, 104, 105), start=1):
        store.upsert_contributor_pr(
            repository=repo,
            pr_number=pr_num,
            contributor_key="gh:1001",
            role="author",
            title=f"Alice PR {pr_num}",
            state="merged",
            created_at=f"2026-03-0{idx}T00:00:00+00:00",
            merged_at=f"2026-03-0{idx}T12:00:00+00:00",
            url=f"https://github.com/{repo}/pull/{pr_num}",
        )
    # Duplicate role on #101 must NOT double-count
    store.upsert_contributor_pr(
        repository=repo,
        pr_number=101,
        contributor_key="gh:1001",
        role="coauthor",
        title="Alice PR 101",
        state="merged",
        created_at="2026-03-01T00:00:00+00:00",
        merged_at="2026-03-01T12:00:00+00:00",
    )
    # Distinct coauthored PR #200 -> brings Alice to 6
    store.upsert_contributor_pr(
        repository=repo,
        pr_number=200,
        contributor_key="gh:1001",
        role="coauthor",
        title="Coauthored PR 200",
        state="merged",
        created_at="2026-03-15T00:00:00+00:00",
        merged_at="2026-03-15T18:00:00+00:00",
    )
    # Boundary PRs (Feb 28 23:59:59 UTC and Apr 1 00:00:00 UTC) -> excluded
    store.upsert_contributor_pr(
        repository=repo,
        pr_number=99,
        contributor_key="gh:1001",
        role="author",
        title="Feb boundary",
        state="merged",
        created_at="2026-02-28T20:00:00+00:00",
        merged_at="2026-02-28T23:59:59+00:00",
    )
    store.upsert_contributor_pr(
        repository=repo,
        pr_number=300,
        contributor_key="gh:1001",
        role="author",
        title="Apr boundary",
        state="merged",
        created_at="2026-03-31T23:00:00+00:00",
        merged_at="2026-04-01T00:00:00+00:00",
    )
    # Open PR -> excluded
    store.upsert_contributor_pr(
        repository=repo,
        pr_number=301,
        contributor_key="gh:1001",
        role="author",
        title="Still open",
        state="open",
        created_at="2026-03-20T00:00:00+00:00",
        merged_at=None,
    )
    # Wrong repository -> excluded
    store.upsert_contributor_pr(
        repository="BerriAI/other-repo",
        pr_number=302,
        contributor_key="gh:1001",
        role="author",
        title="Other repo",
        state="merged",
        created_at="2026-03-20T00:00:00+00:00",
        merged_at="2026-03-20T01:00:00+00:00",
    )

    # Bob: 3 authored + 2 coauthored via legacy merged_pull_requests + pull_request_coauthors = 5
    # Qualifies for OSS Champion via contributor_metrics (5 PRs + 600 LOC)
    store.upsert_contributor_identity(
        discord_user_id=None,
        github_login="bob-gh",
        github_id=1002,
        mapping_source="github_only",
        confidence=1.0,
    )
    store.upsert_contributor_metrics(
        "gh:1002",
        repo,
        {
            "merged_prs": 10,
            "coauthored_prs": 2,
            "earned_roles": ["oss_champion"],
            "activity_tier": "core",
        },
    )
    for pr_num, ts in (
        (201, "2026-03-01T00:00:00+00:00"),
        (202, "2026-03-10T10:00:00+00:00"),
        (203, "2026-03-31T23:59:59+00:00"),
    ):
        store.upsert_contributor_pr(
            repository=repo,
            pr_number=pr_num,
            contributor_key="gh:1002",
            role="author",
            title=f"Bob PR {pr_num}",
            state="merged",
            created_at=ts,
            merged_at=ts,
        )
    store.save_cached_github_user(
        "bob-gh",
        commit_name="Bob Legacy",
        fetched_at="2026-03-01T00:00:00+00:00",
    )
    # Legacy merged_pull_requests + pull_request_coauthors (PRs 204 and 205)
    store.upsert_pull(
        repository=repo,
        number=204,
        github_user_id=1003,
        github_login="carol-wiz",
        title="Carol + Bob PR 204",
        merged_at="2026-03-18T09:00:00+00:00",
        labels=[],
        files=[],
    )
    store.upsert_pull(
        repository=repo,
        number=205,
        github_user_id=1003,
        github_login="carol-wiz",
        title="Carol + Bob PR 205",
        merged_at="2026-03-19T09:00:00+00:00",
        labels=[],
        files=[],
    )
    store.upsert_pull_coauthor(
        repository=repo,
        number=204,
        github_login="bob-gh",
        github_user_id=1002,
        merged_at="2026-03-18T09:00:00+00:00",
        title="Carol + Bob PR 204",
    )
    store.upsert_pull_coauthor(
        repository=repo,
        number=205,
        github_login="bob-gh",
        github_user_id=1002,
        merged_at="2026-03-19T09:00:00+00:00",
        title="Carol + Bob PR 205",
    )

    # Carol: 2 merged PRs (204, 205) + Provider Wizard role grant + untrusted display name
    store.upsert_contributor_identity(
        discord_user_id="100000000000000003",
        discord_username="carol @everyone ghp_123456789012345678901234567890123456",
        discord_display_name="Carol @here <@&999999>",
        github_login="carol-wiz",
        github_id=1003,
        mapping_source="verified_oauth",
        confidence=1.0,
    )
    store.record_grant(
        "100000000000000003",
        "provider_wizard",
        "Provider Wizard",
        "2026-03-01T00:00:00+00:00",
    )

    # Bots with LOTS of merged PRs -> must be excluded completely
    for bot_login, bot_id, start_pr in (
        ("dependabot[bot]", 9001, 500),
        ("cursoragent", 9002, 520),
        ("claude", 9003, 540),
        ("Copilot", 9004, 560),
        ("renovate[bot]", 9005, 580),
        ("litellm-bot", 9006, 600),
    ):
        store.upsert_contributor_identity(
            discord_user_id=None,
            github_login=bot_login,
            github_id=bot_id,
            mapping_source="github_only",
            confidence=1.0,
        )
        for offset in range(10):
            store.upsert_contributor_pr(
                repository=repo,
                pr_number=start_pr + offset,
                contributor_key=f"gh:{bot_id}",
                role="author",
                title=f"Bot PR {start_pr + offset}",
                state="merged",
                created_at="2026-03-10T00:00:00+00:00",
                merged_at="2026-03-10T01:00:00+00:00",
            )


class CardValidationTests(unittest.TestCase):
    def test_parse_card_month_defaults_and_rejects_invalid(self) -> None:
        now = datetime(2026, 12, 17, 14, 0, tzinfo=timezone.utc)
        self.assertEqual(
            parse_card_month(None, now=now),
            (
                "2026-12",
                datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc),
                datetime(2027, 1, 1, 0, 0, tzinfo=timezone.utc),
                "December 2026",
            ),
        )
        self.assertEqual(parse_card_month("", now=now)[0], "2026-12")
        self.assertEqual(
            parse_card_month(" 2026-03 ", now=now),
            (
                "2026-03",
                datetime(2026, 3, 1, 0, 0, tzinfo=timezone.utc),
                datetime(2026, 4, 1, 0, 0, tzinfo=timezone.utc),
                "March 2026",
            ),
        )
        for bad in ("2026-00", "2026-13", "2026-3", "2026", "March 2026", "2026/03", "1999-01"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_card_month(bad, now=now)

    def test_parse_card_limit_and_size(self) -> None:
        self.assertEqual(parse_card_limit(None), 8)
        self.assertEqual(parse_card_limit("12"), 12)
        self.assertEqual(parse_card_limit(1), 1)
        for bad in (0, -1, 13, "0", "13", "abc"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_card_limit(bad)

        self.assertEqual(parse_card_size(None), ("portrait", (1080, 1350)))
        self.assertEqual(parse_card_size("portrait"), ("portrait", (1080, 1350)))
        self.assertEqual(parse_card_size("1080x1350"), ("portrait", (1080, 1350)))
        self.assertEqual(parse_card_size("story"), ("story", (1080, 1920)))
        self.assertEqual(parse_card_size("1080x1920"), ("story", (1080, 1920)))
        with self.assertRaises(ValueError):
            parse_card_size("square")

        self.assertEqual(card_filename("2026-03", size_name="portrait"), "litellm-top-contributors-2026-03.png")
        self.assertEqual(card_filename("2026-03", size_name="story"), "litellm-top-contributors-2026-03-story.png")

    def test_config_card_env_vars(self) -> None:
        base = {
            "DISCORD_BOT_TOKEN": "discord-bot-token",
            "OSS_CONTRIBUTIONS_CHANNEL_ID": "111111111111111111",
            "ANNOUNCEMENTS_CHANNEL_ID": "222222222222222222",
        }
        default_cfg = get_config(base)
        self.assertEqual(default_cfg.contributor_card_image_model, "gpt-image-1")
        self.assertEqual(default_cfg.contributor_card_cache_dir, ".data/contributor_cards")

        custom_cfg = get_config(
            {
                **base,
                "CONTRIBUTOR_CARD_IMAGE_MODEL": "gpt-image-1.5",
                "CONTRIBUTOR_CARD_CACHE_DIR": "/tmp/aria-card-cache",
            }
        )
        self.assertEqual(custom_cfg.contributor_card_image_model, "gpt-image-1.5")
        self.assertEqual(custom_cfg.contributor_card_cache_dir, "/tmp/aria-card-cache")

        with self.assertRaises(ValueError):
            get_config({**base, "CONTRIBUTOR_CARD_IMAGE_MODEL": "bad model with spaces"})


class MonthlyRankingTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_card_caches_for_tests()
        self.store = Store(":memory:")
        self.addCleanup(self.store.close)
        _seed_sample_store(self.store)

    def test_ranks_humans_excludes_bots_counts_coauthors_and_sanitizes(self) -> None:
        data = build_monthly_card_data(self.store, repository="BerriAI/litellm", month="2026-03", limit=8)
        self.assertEqual(data.month, "2026-03")
        self.assertEqual(data.month_label, "March 2026")
        self.assertEqual(data.total_contributors, 3)
        # Distinct human PRs in March: 101-105 (5) + 200 (1) + 201-203 (3) + 204-205 (2) = 11
        self.assertEqual(data.total_merged_prs, 11)
        self.assertEqual([c.github_login for c in data.contributors], ["alice-dev", "bob-gh", "carol-wiz"])

        alice, bob, carol = data.contributors
        self.assertEqual(alice.rank, 1)
        self.assertEqual(alice.merged_prs, 6)
        self.assertEqual(alice.coauthored_prs, 1)
        self.assertEqual(alice.display_name, "Alice Chen")
        self.assertEqual(alice.discord_name, "alice_dc")
        self.assertEqual(alice.role_badge, "OSS Champion")
        self.assertEqual(alice.role_key, "oss_champion")

        self.assertEqual(bob.rank, 2)
        self.assertEqual(bob.merged_prs, 5)
        self.assertEqual(bob.coauthored_prs, 2)
        self.assertEqual(bob.display_name, "Bob Legacy")
        self.assertEqual(bob.discord_name, "")
        self.assertEqual(bob.role_badge, "OSS Champion")

        self.assertEqual(carol.rank, 3)
        self.assertEqual(carol.merged_prs, 2)
        self.assertEqual(carol.role_badge, "Provider Wizard")
        self.assertNotIn("@everyone", carol.display_name)
        self.assertNotIn("@here", carol.display_name)
        self.assertNotIn("<@&999999>", carol.display_name)
        self.assertTrue(carol.discord_name)
        self.assertNotIn("ghp_1234567890", carol.discord_name)
        self.assertNotIn("@everyone", carol.discord_name)

        # Roundtrip serialization preserves every field
        roundtripped = monthly_card_data_from_dict(monthly_card_data_to_dict(data))
        self.assertEqual(roundtripped, data)

    def test_limit_and_empty_month(self) -> None:
        top2 = build_monthly_card_data(self.store, repository="BerriAI/litellm", month="2026-03", limit=2)
        self.assertEqual([c.github_login for c in top2.contributors], ["alice-dev", "bob-gh"])
        self.assertEqual(top2.total_contributors, 3)
        self.assertEqual(top2.total_merged_prs, 11)

        empty = build_monthly_card_data(self.store, repository="BerriAI/litellm", month="2026-01", limit=8)
        self.assertEqual(empty.contributors, ())
        self.assertEqual(empty.total_merged_prs, 0)
        self.assertEqual(empty.total_contributors, 0)


class BackgroundAndAvatarMockTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_card_caches_for_tests()

    def test_background_skips_api_without_key(self) -> None:
        calls: list[Request] = []

        def opener(req: Request, timeout: float = 0.0) -> _FakeHTTPResponse:
            calls.append(req)
            return _FakeHTTPResponse(b"{}")

        with tempfile.TemporaryDirectory() as tmp:
            bg = get_or_generate_card_background(
                "2026-03",
                (1080, 1350),
                openai_api_key=None,
                cache_dir=tmp,
                opener=opener,
            )
            self.assertIsNone(bg)
            self.assertEqual(calls, [])

    def test_background_calls_openai_api_and_caches_per_month(self) -> None:
        sample_png = _tiny_valid_png(32, 40)
        calls: list[tuple[str, str | None, dict[str, object]]] = []

        def opener(req: Request, timeout: float = 0.0) -> _FakeHTTPResponse:
            body = json.loads((req.data or b"{}").decode("utf-8"))
            calls.append((req.full_url, req.get_header("Authorization"), body))
            payload = {"data": [{"b64_json": base64.b64encode(sample_png).decode("ascii")}]}
            return _FakeHTTPResponse(json.dumps(payload).encode("utf-8"))

        with tempfile.TemporaryDirectory() as tmp:
            first = get_or_generate_card_background(
                "2026-03",
                (1080, 1350),
                openai_api_key="sk-test-fake-key-1234567890",
                image_model="gpt-image-1",
                cache_dir=tmp,
                opener=opener,
            )
            self.assertEqual(first, sample_png)
            self.assertEqual(len(calls), 1)
            url, auth, body = calls[0]
            self.assertEqual(url, "https://api.openai.com/v1/images/generations")
            self.assertEqual(auth, "Bearer sk-test-fake-key-1234567890")
            self.assertEqual(body["model"], "gpt-image-1")
            self.assertEqual(body["size"], "1024x1536")
            self.assertTrue((Path(tmp) / "bg_2026-03_1080x1350_gpt-image-1.png").is_file())

            # Second call hits memory cache (0 new calls)
            second = get_or_generate_card_background(
                "2026-03",
                (1080, 1350),
                openai_api_key="sk-test-fake-key-1234567890",
                cache_dir=tmp,
                opener=opener,
            )
            self.assertEqual(second, sample_png)
            self.assertEqual(len(calls), 1)

            # After clearing in-memory cache, hits disk cache (0 new calls)
            reset_card_caches_for_tests()
            third = get_or_generate_card_background(
                "2026-03",
                (1080, 1350),
                openai_api_key="sk-test-fake-key-1234567890",
                cache_dir=tmp,
                opener=opener,
            )
            self.assertEqual(third, sample_png)
            self.assertEqual(len(calls), 1)

            # Different month triggers a fresh API call
            fourth = get_or_generate_card_background(
                "2026-04",
                (1080, 1350),
                openai_api_key="sk-test-fake-key-1234567890",
                cache_dir=tmp,
                opener=opener,
            )
            self.assertEqual(fourth, sample_png)
            self.assertEqual(len(calls), 2)

    def test_background_falls_back_on_api_failure_without_leaking_key(self) -> None:
        secret = "sk-proj-supersecretkeyvalue1234567890"

        def failing_opener(req: Request, timeout: float = 0.0) -> _FakeHTTPResponse:
            raise HTTPError(
                req.full_url,
                401,
                "Unauthorized",
                hdrs=None,  # type: ignore[arg-type]
                fp=io.BytesIO(f"invalid api key {secret}".encode()),
            )

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertLogs("aria.engagement.card", level="WARNING") as logs:
                result = get_or_generate_card_background(
                    "2026-05",
                    (1080, 1350),
                    openai_api_key=secret,
                    cache_dir=tmp,
                    opener=failing_opener,
                )
            self.assertIsNone(result)
            joined = "\n".join(logs.output)
            self.assertNotIn(secret, joined)

    def test_background_ignores_symlink_cache_target(self) -> None:
        sample_png = _tiny_valid_png(16, 16)

        def opener(_req: Request, timeout: float = 0.0) -> _FakeHTTPResponse:
            payload = {"data": [{"b64_json": base64.b64encode(sample_png).decode("ascii")}]}
            return _FakeHTTPResponse(json.dumps(payload).encode("utf-8"))

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "outside.txt"
            target.write_bytes(b"original-sentinel")
            link = Path(tmp) / "bg_2026-06_1080x1350_gpt-image-1.png"
            os.symlink(target, link)

            result = get_or_generate_card_background(
                "2026-06",
                (1080, 1350),
                openai_api_key="sk-test-fake-key-1234567890",
                cache_dir=tmp,
                opener=opener,
            )
            self.assertEqual(result, sample_png)
            self.assertEqual(target.read_bytes(), b"original-sentinel")

    def test_avatar_fetch_mocks_redirect_policy_and_fallback(self) -> None:
        sample_avatar = _tiny_valid_png(24, 24)
        seen_urls: list[tuple[str, str | None]] = []

        def opener(req: Request, timeout: float = 0.0) -> _FakeHTTPResponse:
            seen_urls.append((req.full_url, req.get_header("Authorization")))
            return _FakeHTTPResponse(sample_avatar)

        got = fetch_github_avatar("alice-dev", opener=opener)
        self.assertEqual(got, sample_avatar)
        self.assertEqual(seen_urls, [("https://github.com/alice-dev.png?size=160", None)])

        # Cached in memory on second call
        self.assertEqual(fetch_github_avatar("alice-dev", opener=opener), sample_avatar)
        self.assertEqual(len(seen_urls), 1)

        # Invalid login rejected before network
        self.assertIsNone(fetch_github_avatar("../etc/passwd", opener=opener))

        # Network failure returns None cleanly
        def boom(_req: Request, timeout: float = 0.0) -> _FakeHTTPResponse:
            raise URLError("offline")

        self.assertIsNone(fetch_github_avatar("bob-gh", opener=boom))

        # Redirect handler blocks off-host or non-HTTPS targets
        handler = _SafeAvatarRedirects()
        req = Request("https://github.com/alice-dev.png?size=240")
        with self.assertRaises(RuntimeError):
            handler.redirect_request(req, None, 302, "Found", {}, "https://evil.example.com/a.png")
        with self.assertRaises(RuntimeError):
            handler.redirect_request(req, None, 302, "Found", {}, "http://avatars.githubusercontent.com/u/1")
        allowed = handler.redirect_request(
            req, None, 302, "Found", {}, "https://avatars.githubusercontent.com/u/1?v=4"
        )
        self.assertIsNotNone(allowed)
        self.assertEqual(allowed.full_url, "https://avatars.githubusercontent.com/u/1?v=4")


class CardRenderingTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_card_caches_for_tests()
        self.store = Store(":memory:")
        self.addCleanup(self.store.close)
        _seed_sample_store(self.store)

    def test_render_portrait_and_story_with_mocked_deps(self) -> None:
        avatar_png = _tiny_valid_png(32, 32)
        bg_png = _tiny_valid_png(64, 80)

        for size_arg, expected_dims in (("portrait", (1080, 1350)), ("story", (1080, 1920))):
            with self.subTest(size=size_arg):
                data, png_bytes, filename = generate_monthly_contributors_card(
                    self.store,
                    repository="BerriAI/litellm",
                    month="2026-03",
                    limit=8,
                    size=size_arg,
                    avatar_fetcher=lambda login: avatar_png if login == "alice-dev" else None,
                    background_fetcher=lambda _m, _s: bg_png,
                )
                self.assertEqual(_png_dimensions(png_bytes), expected_dims)
                self.assertEqual(data.month, "2026-03")
                self.assertTrue(filename.endswith(".png"))

    def test_render_empty_month_and_twelve_contributors_without_bg(self) -> None:
        # Empty month
        data_empty, png_empty, _ = generate_monthly_contributors_card(
            self.store,
            repository="BerriAI/litellm",
            month="2026-01",
            limit=8,
            size="portrait",
            avatar_fetcher=lambda _login: None,
            background_fetcher=lambda _m, _s: None,
        )
        self.assertEqual(_png_dimensions(png_empty), (1080, 1350))
        self.assertEqual(data_empty.contributors, ())

        # 12 contributors
        twelve_items = tuple(
            card_mod.CardContributor(
                rank=i,
                github_login=f"contributor-{i:02d}",
                display_name=f"Contributor Number {i}",
                discord_name=f"dc_user_{i}" if i % 2 == 0 else "",
                merged_prs=20 - i,
                authored_prs=(20 - i) - (1 if i % 3 == 0 else 0),
                coauthored_prs=1 if i % 3 == 0 else 0,
                lifetime_merged_prs=30 - i,
                role_badge="OSS Champion" if i <= 2 else ("Provider Wizard" if i <= 5 else "Contributor"),
                role_key="oss_champion" if i <= 2 else ("provider_wizard" if i <= 5 else "contributor"),
                avatar_url=f"https://github.com/contributor-{i:02d}.png?size=240",
            )
            for i in range(1, 13)
        )
        twelve_data = card_mod.MonthlyCardData(
            repository="BerriAI/litellm",
            month="2026-03",
            month_label="March 2026",
            limit=12,
            total_merged_prs=150,
            total_contributors=30,
            contributors=twelve_items,
        )
        _, png_12, _ = render_monthly_contributors_card_from_data(
            twelve_data,
            size="portrait",
            avatar_fetcher=lambda _login: None,
            background_fetcher=lambda _m, _s: None,
        )
        self.assertEqual(_png_dimensions(png_12), (1080, 1350))

        _, png_12_story, _ = render_monthly_contributors_card_from_data(
            twelve_data,
            size="story",
            avatar_fetcher=lambda _login: None,
            background_fetcher=lambda _m, _s: None,
        )
        self.assertEqual(_png_dimensions(png_12_story), (1080, 1920))

        # Stdlib fallback also yields exact dimensions
        stdlib_png = card_mod._render_card_stdlib(twelve_data, width=1080, height=1350)
        self.assertEqual(_png_dimensions(stdlib_png), (1080, 1350))

    def test_strip_and_prompt_have_no_wrapped_or_spotify_wording(self) -> None:
        strip_parts = card_mod._strip_text_parts("November 2026", 142)
        self.assertEqual(strip_parts, ("NOVEMBER 2026", "142", "PRs"))
        joined_strip = " ".join(strip_parts).lower()
        self.assertNotIn("wrapped", joined_strip)
        self.assertNotIn("spotify", joined_strip)

        prompt = card_mod._background_prompt_for_month("2026-11").lower()
        self.assertNotIn("wrapped", prompt)
        self.assertNotIn("spotify", prompt)


class SlashCommandAndInternalApiTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_card_caches_for_tests()
        self.store = Store(":memory:")
        self.addCleanup(self.store.close)
        _seed_sample_store(self.store)
        self.cfg = Config(
            "discord-tok",
            "111",
            "222",
            discord_guild_id="999000000000000001",
            review_maintainer_role_id="777000000000000001",
            discord_application_id="555000000000000001",
            internal_api_token="internal-card-secret-xyz",
        )

    def test_slash_command_schema_includes_card_action(self) -> None:
        cmd = CONTRIBUTOR_SLASH_COMMANDS[0]
        self.assertEqual(cmd["name"], "contributor")
        opts = {opt["name"]: opt for opt in cmd["options"]}
        action_values = {c["value"] for c in opts["action"]["choices"]}
        self.assertIn("card", action_values)
        self.assertIn("month", opts)
        self.assertIn("n", opts)
        self.assertIn("size", opts)

    def test_contributor_card_rejects_non_maintainer_ephemerally(self) -> None:
        payload = {
            "type": 2,
            "token": "interaction-tok-1",
            "application_id": "555000000000000001",
            "guild_id": "999000000000000001",
            "data": {
                "name": "contributor",
                "options": [
                    {"name": "action", "value": "card"},
                    {"name": "month", "value": "2026-03"},
                ],
            },
            "member": {"user": {"id": "888000000000000001"}, "roles": [], "permissions": "0"},
        }
        with (
            mock.patch("aria.core.interactions.threading.Thread") as thread_cls,
            mock.patch("aria.core.interactions.edit_original_interaction") as edit_fn,
            mock.patch("aria.core.api.post_message") as post_msg,
            mock.patch("aria.core.api.post_interaction_followup") as followup_fn,
        ):
            resp = handle_interaction(self.cfg, self.store, payload)
        self.assertEqual(resp["type"], 4)
        self.assertEqual(resp["data"]["flags"], 64)
        self.assertIn("only mods", resp["data"]["content"].lower())
        thread_cls.assert_not_called()
        edit_fn.assert_not_called()
        post_msg.assert_not_called()
        followup_fn.assert_not_called()

    def test_contributor_card_rejects_bad_month_ephemerally(self) -> None:
        payload = {
            "type": 2,
            "token": "interaction-tok-bad",
            "application_id": "555000000000000001",
            "guild_id": "999000000000000001",
            "data": {
                "name": "contributor",
                "options": [
                    {"name": "action", "value": "card"},
                    {"name": "month", "value": "2026-99"},
                ],
            },
            "member": {
                "user": {"id": "100000000000000009"},
                "roles": ["777000000000000001"],
                "permissions": str(0x2000),
            },
        }
        resp = handle_interaction(self.cfg, self.store, payload)
        self.assertEqual(resp["type"], 4)
        self.assertEqual(resp["data"]["flags"], 64)
        self.assertIn("YYYY-MM", resp["data"]["content"])

    def test_contributor_card_defers_ephemerally_and_uploads_png_never_public(self) -> None:
        edits: list[tuple[tuple[object, ...], dict[str, object]]] = []

        import threading as _threading

        real_thread = _threading.Thread

        def _thread_factory(*, target, args=(), kwargs=None, name=None, daemon=True):
            if name == "contributor-card":
                class _Inline:
                    def start(self) -> None:
                        target(*args, **(kwargs or {}))
                return _Inline()
            return real_thread(target=target, args=args, kwargs=kwargs, name=name, daemon=daemon)

        for label, options in (
            (
                "flat_options",
                [
                    {"name": "action", "value": "card"},
                    {"name": "month", "value": "2026-03"},
                    {"name": "n", "value": 8},
                ],
            ),
            (
                "subcommand_shape",
                [
                    {
                        "type": 1,
                        "name": "card",
                        "options": [{"name": "month", "value": "2026-03"}],
                    }
                ],
            ),
        ):
            edits.clear()
            payload = {
                "type": 2,
                "token": f"interaction-tok-{label}",
                "application_id": "555000000000000001",
                "guild_id": "999000000000000001",
                "data": {"name": "contributor", "options": options},
                "member": {
                    "user": {"id": "100000000000000009"},
                    "roles": ["777000000000000001"],
                    "permissions": str(0x2000),
                },
            }
            with self.subTest(shape=label):
                with (
                    mock.patch("aria.core.interactions.threading.Thread", side_effect=_thread_factory),
                    mock.patch("aria.engagement.card.fetch_avatars_for_card", return_value={}),
                    mock.patch("aria.engagement.card.get_or_generate_card_background", return_value=None),
                    mock.patch(
                        "aria.core.interactions.edit_original_interaction",
                        side_effect=lambda *args, **kwargs: edits.append((args, kwargs)),
                    ),
                    mock.patch("aria.core.api.post_message") as post_msg,
                    mock.patch("aria.core.api.post_interaction_followup") as followup_fn,
                ):
                    resp = handle_interaction(self.cfg, self.store, payload)

                # Deferred ephemeral response (type 5, flags 64)
                self.assertEqual(resp, {"type": 5, "data": {"flags": 64}})
                self.assertEqual(len(edits), 1)
                args, kwargs = edits[0]
                self.assertEqual(args[0], "555000000000000001")
                self.assertEqual(args[1], f"interaction-tok-{label}")
                body_payload = args[2]
                self.assertIsInstance(body_payload, dict)
                assert isinstance(body_payload, dict)
                self.assertEqual(body_payload.get("flags"), 64)
                self.assertEqual(body_payload.get("allowed_mentions"), {"parse": []})
                self.assertIn("March 2026", str(body_payload.get("content", "")))
                files = kwargs.get("files")
                self.assertIsInstance(files, list)
                assert isinstance(files, list)
                self.assertEqual(len(files), 1)
                fname, png_bytes, content_type = files[0]
                self.assertEqual(fname, "litellm-top-contributors-2026-03.png")
                self.assertEqual(content_type, "image/png")
                self.assertEqual(_png_dimensions(png_bytes), (1080, 1350))
                post_msg.assert_not_called()
                followup_fn.assert_not_called()

    def test_internal_api_monthly_top_endpoint(self) -> None:
        token = self.cfg.internal_api_token
        assert token is not None

        status_unauth, _ = dispatch_internal_request(
            self.store,
            "BerriAI/litellm",
            token,
            method="GET",
            target="/internal/contributors/monthly-top?month=2026-03&n=8",
            authorization=None,
        )
        self.assertEqual(status_unauth, 401)

        status_bad, payload_bad = dispatch_internal_request(
            self.store,
            "BerriAI/litellm",
            token,
            method="GET",
            target="/internal/contributors/monthly-top?month=bad-month",
            authorization=f"Bearer {token}",
        )
        self.assertEqual(status_bad, 400)
        self.assertIn("error", payload_bad)

        status_ok, payload_ok = dispatch_internal_request(
            self.store,
            "BerriAI/litellm",
            token,
            method="GET",
            target="/internal/contributors/monthly-top?month=2026-03&n=2",
            authorization=f"Bearer {token}",
        )
        self.assertEqual(status_ok, 200)
        parsed = monthly_card_data_from_dict(payload_ok)
        self.assertEqual(parsed.month, "2026-03")
        self.assertEqual(parsed.total_merged_prs, 11)
        self.assertEqual(parsed.total_contributors, 3)
        self.assertEqual([c.github_login for c in parsed.contributors], ["alice-dev", "bob-gh"])


if __name__ == "__main__":
    unittest.main()
