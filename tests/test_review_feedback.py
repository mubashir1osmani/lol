"""Offline stdlib-only unit tests for Aria's Lens self-improvement feedback loop."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from urllib.error import HTTPError, URLError
from urllib.request import Request

from aria.core import api
from aria.core.config import Config
from aria.core.gateway import commands_for_guild
from aria.core.interactions import handle_interaction
from aria.core.schedule import UTC, iso
from aria.core.store import Store
from aria.pr_review import pr_review_agent, review_examples
from aria.pr_review.review_examples import (
    DEFAULT_DATASET_ID,
    KIND_FOLLOWUP,
    KIND_PLANNER,
    KIND_PR_REVIEW,
    KIND_RECHECK,
    parse_dataset_cases,
    reset_examples_cache,
)
from aria.pr_review.review_feedback import (
    FeedbackPRContext,
    MAX_DATASET_CASES,
    build_feedback_case,
    case_dedupe_key,
    extract_case_pr_number,
    flush_feedback_queue,
    handle_feedback_command,
    handle_reaction_feedback,
    is_discord_maintainer,
    is_feedback_case,
    is_github_maintainer,
    is_maintainer_correction_message,
    maybe_capture_thread_feedback,
    merge_dataset_cases,
    poll_github_maintainer_feedback,
    record_and_flush_feedback,
    reset_github_permission_cache,
    write_cases_to_lens,
)

BOT_ID = "999999999999999999"
GUILD_ID = "300000000000000001"
CHANNEL_ID = "1391835163780186154"
THREAD_ID = "777000000000000099"
MAINTAINER_ROLE_ID = "555000000000000001"
MAINTAINER_DISCORD_ID = "111111111111111111"
MAPPED_MAINTAINER_DISCORD_ID = "111111111111111112"
CONTRIBUTOR_DISCORD_ID = "222222222222222222"
LENS_URL = "https://lens.example.test"
LENS_TOKEN = "lens_admin_test_token_123456"
SHA_1 = "1" * 40
SHA_2 = "2" * 40


class _FakeHTTPResponse:
    def __init__(self, body: bytes | str) -> None:
        self._data = body.encode("utf-8") if isinstance(body, str) else body

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *_args) -> bool:
        return False


def _seed_cases(count: int = 13) -> list[dict]:
    cases: list[dict] = []
    for idx in range(1, count + 1):
        cases.append(
            {
                "id": f"seed-{idx}",
                "included": True,
                "input": f"PR #{40000 + idx}: seed fix {idx}\nFiles: litellm/seed_{idx}.py",
                "expected": f"[source: trace-seed-{idx}]\n\nneeds work\n- litellm/seed_{idx}.py:10 - seed finding {idx}",
            }
        )
    return cases


def _make_config(db_path: Path, **overrides) -> Config:
    base = Config(
        discord_token="test-discord-token-secret",
        contributions_channel_id="100000000000000001",
        announcements_channel_id="100000000000000002",
        github_repository="BerriAI/litellm",
        github_token="ghp_testtoken123456789012345",
        discord_application_id=BOT_ID,
        discord_guild_id=GUILD_ID,
        roles_db_path=str(db_path),
        pr_review_enabled=True,
        review_channel_ids=(CHANNEL_ID,),
        review_model="anthropic/claude-sonnet-4-5",
        review_maintainer_role_id=MAINTAINER_ROLE_ID,
        maintainer_logins=("alice-maint", "bob-core"),
        github_discord_map={"alice-maint": MAPPED_MAINTAINER_DISCORD_ID},
    )
    for k, v in overrides.items():
        object.__setattr__(base, k, v)
    return base


TRAIN_DATASET_ID = "train-dataset-1111"


class _FakeLensServer:
    """In-memory mock of Lens ``/lens/admin/datasets`` supporting GET, POST revisions, and conflicts."""

    def __init__(
        self,
        *,
        dataset_id: str = TRAIN_DATASET_ID,
        dataset_name: str = "aria-train",
        revision: int = 10,
        cases: list[dict] | None = None,
    ) -> None:
        self.dataset_id = dataset_id
        self.dataset_name = dataset_name
        self.revision = revision
        self.cases: list[dict] = list(cases if cases is not None else _seed_cases(13))
        self.requests: list[tuple[str, str, dict | None]] = []
        self.conflict_next_posts: int = 0
        self.concurrent_case_on_conflict: dict | None = None
        self.fail_all_with: Exception | None = None
        self.not_found_id: str | None = None

    def opener(self, req: Request, timeout: float = 8.0) -> _FakeHTTPResponse:
        method = req.get_method()
        url = req.full_url
        body = json.loads(req.data.decode("utf-8")) if req.data else None
        self.requests.append((method, url, body))

        if self.fail_all_with is not None:
            raise self.fail_all_with

        if method == "GET" and url.endswith("/lens/admin/datasets"):
            return _FakeHTTPResponse(
                json.dumps([{"id": self.dataset_id, "name": self.dataset_name, "revision": self.revision}])
            )

        if method == "GET" and f"/lens/admin/datasets/{self.not_found_id}" in url and self.not_found_id:
            raise HTTPError(url, 404, "Not Found", {}, io.BytesIO(b"not found"))

        if method == "GET" and f"/lens/admin/datasets/{self.dataset_id}" in url:
            return _FakeHTTPResponse(
                json.dumps(
                    {
                        "id": self.dataset_id,
                        "name": self.dataset_name,
                        "revision": self.revision,
                        "cases": list(self.cases),
                    }
                )
            )

        if method == "POST" and url.endswith(f"/lens/admin/datasets/{self.dataset_id}/revisions"):
            assert isinstance(body, dict)
            if self.conflict_next_posts > 0:
                self.conflict_next_posts -= 1
                self.revision += 1
                if self.concurrent_case_on_conflict is not None:
                    self.cases.append(dict(self.concurrent_case_on_conflict))
                    self.concurrent_case_on_conflict = None
                raise HTTPError(
                    url,
                    409,
                    "Conflict",
                    {},
                    io.BytesIO(b'{"error": "base_revision mismatch"}'),
                )
            if body.get("base_revision") != self.revision:
                raise HTTPError(
                    url,
                    409,
                    "Conflict",
                    {},
                    io.BytesIO(b'{"error": "stale base_revision"}'),
                )
            self.revision += 1
            self.cases = list(body["cases"])
            return _FakeHTTPResponse(
                json.dumps(
                    {
                        "id": self.dataset_id,
                        "revision": self.revision,
                        "cases": list(self.cases),
                    }
                )
            )

        raise AssertionError(f"Unexpected request: {method} {url}")


class CaseBuildingAndDedupeTests(unittest.TestCase):
    def test_build_cases_for_all_four_kinds_round_trip_with_review_examples(self) -> None:
        cases = [
            build_feedback_case(
                kind=KIND_PR_REVIEW,
                pr_number=55001,
                title="fix(proxy): guard sentinel team",
                file_paths=("litellm/proxy/auth/user_api_key_auth.py",),
                diff_hunks="@@ -10,2 +10,4 @@\n+if team_id != UI_TEAM_ID:",
                expected_body="looks good",
                maintainer="alice-maint",
                date_str="2026-11-29",
            ),
            build_feedback_case(
                kind=KIND_RECHECK,
                pr_number=55002,
                reviewed_sha=SHA_1,
                new_head_sha=SHA_2,
                raised_issues=({"id": 1, "path": "litellm/proxy/server.py", "line": 42, "summary": "route via llm_router"},),
                file_paths=("litellm/proxy/server.py",),
                diff_hunks="+await llm_router.acompletion(...)",
                expected_body='{"items": [{"id": 1, "status": "resolved", "note": "uses llm_router"}]}',
                maintainer="alice-maint",
                date_str="2026-11-29",
            ),
            build_feedback_case(
                kind=KIND_FOLLOWUP,
                pr_number=55003,
                file_paths=("litellm/proxy/summarize.py",),
                thread_history="contributor: why is direct acompletion bad?",
                expected_body="Direct litellm.acompletion bypasses llm_router retries and spend tracking.",
                maintainer="bob-core",
                date_str="2026-11-29",
            ),
            build_feedback_case(
                kind=KIND_PLANNER,
                pr_number=55004,
                user_message="hey can you fix those comments",
                thread_history="bot: needs work...",
                expected_body='{"intent": "other", "pr_numbers": [], "specific_asks": [], "reason": "maintainer nudge"}',
                maintainer="bob-core",
                date_str="2026-11-29",
            ),
        ]

        parsed = parse_dataset_cases({"cases": cases})
        self.assertEqual(len(parsed), 4)
        self.assertEqual([ex.kind for ex in parsed], [KIND_PR_REVIEW, KIND_RECHECK, KIND_FOLLOWUP, KIND_PLANNER])
        self.assertTrue(all(is_feedback_case(c) for c in cases))
        self.assertTrue(str(cases[0]["expected"]).startswith("[source: maintainer-feedback 2026-11-29 alice-maint]\n\n"))
        self.assertEqual(parsed[0].expected, "looks good")
        self.assertIn("litellm/proxy/auth/user_api_key_auth.py", parsed[0].file_paths)

    def test_secrets_and_discord_mentions_are_redacted_in_cases(self) -> None:
        with mock.patch.dict(os.environ, {"LENS_ADMIN_TOKEN": "super_secret_lens_token_xyz"}, clear=False):
            case = build_feedback_case(
                kind=KIND_PR_REVIEW,
                pr_number=55010,
                title="fix auth @everyone with ghp_abcdefghijklmnopqrstuvwxyz123456",
                file_paths=("litellm/auth.py",),
                diff_hunks="token = 'sk-abcdefghijklmnopqrstuvwxyz123456'\nauth = 'Bearer super_secret_lens_token_xyz'",
                expected_body="needs work @here <@&999999999999999999> leak super_secret_lens_token_xyz",
                maintainer="alice",
                date_str="2026-11-29",
            )
        blob = json.dumps(case)
        self.assertNotIn("ghp_abcdefghijklmnopqrstuvwxyz123456", blob)
        self.assertNotIn("sk-abcdefghijklmnopqrstuvwxyz123456", blob)
        self.assertNotIn("super_secret_lens_token_xyz", blob)
        self.assertNotIn("@everyone", blob)
        self.assertNotIn("@here", blob)
        self.assertNotIn("<@&999999999999999999>", blob)
        self.assertIn("[redacted]", blob)

    def test_dedupe_by_pr_number_kind_and_content_hash(self) -> None:
        c1 = build_feedback_case(
            kind=KIND_PR_REVIEW,
            pr_number=55020,
            title="PR A",
            expected_body="needs work\n- litellm/a.py:10 - missing guard",
            maintainer="alice",
            date_str="2026-11-28",
        )
        # Same PR, same kind, same expected text (different whitespace/date/maintainer) -> deduped!
        c1_dup = build_feedback_case(
            kind=KIND_PR_REVIEW,
            pr_number=55020,
            title="PR A updated title",
            expected_body="needs work\n  - litellm/a.py:10 - missing   guard ",
            maintainer="bob",
            date_str="2026-11-29",
        )
        # Same PR, same kind, DIFFERENT expected text -> kept!
        c1_diff_text = build_feedback_case(
            kind=KIND_PR_REVIEW,
            pr_number=55020,
            title="PR A",
            expected_body="looks good",
            maintainer="alice",
            date_str="2026-11-29",
        )
        # Different PR, same kind, SAME expected text -> kept!
        c2_diff_pr = build_feedback_case(
            kind=KIND_PR_REVIEW,
            pr_number=55021,
            title="PR B",
            expected_body="needs work\n- litellm/a.py:10 - missing guard",
            maintainer="alice",
            date_str="2026-11-29",
        )
        # Same PR, DIFFERENT kind, same expected text -> kept!
        c1_diff_kind = build_feedback_case(
            kind=KIND_FOLLOWUP,
            pr_number=55020,
            thread_history="q: why?",
            expected_body="needs work\n- litellm/a.py:10 - missing guard",
            maintainer="alice",
            date_str="2026-11-29",
        )

        self.assertEqual(case_dedupe_key(c1), case_dedupe_key(c1_dup))
        self.assertNotEqual(case_dedupe_key(c1), case_dedupe_key(c1_diff_text))
        self.assertNotEqual(case_dedupe_key(c1), case_dedupe_key(c2_diff_pr))
        self.assertNotEqual(case_dedupe_key(c1), case_dedupe_key(c1_diff_kind))

        merged, added = merge_dataset_cases([c1], [c1_dup, c1_diff_text, c2_diff_pr, c1_diff_kind])
        self.assertEqual(added, 3)
        self.assertEqual(len(merged), 4)

    def test_cap_at_200_preserves_all_13_seed_cases_and_evicts_oldest_feedback(self) -> None:
        seeds = _seed_cases(13)
        existing_feedback = [
            build_feedback_case(
                kind=KIND_PR_REVIEW,
                pr_number=60000 + i,
                title=f"Old feedback {i}",
                expected_body=f"old correction {i}",
                maintainer="alice",
                date_str="2026-11-20",
            )
            for i in range(187)
        ]
        # Currently 13 seeds + 187 feedback = 200. Add 5 new feedback cases.
        new_feedback = [
            build_feedback_case(
                kind=KIND_PR_REVIEW,
                pr_number=70000 + i,
                title=f"New feedback {i}",
                expected_body=f"new correction {i}",
                maintainer="bob",
                date_str="2026-11-29",
            )
            for i in range(5)
        ]

        merged, added = merge_dataset_cases(seeds + existing_feedback, new_feedback, max_cases=MAX_DATASET_CASES)
        self.assertEqual(added, 5)
        self.assertEqual(len(merged), 200)
        # All 13 seed cases must remain untouched.
        merged_ids = [c["id"] for c in merged]
        for seed in seeds:
            self.assertIn(seed["id"], merged_ids)
        # Oldest 5 feedback cases (0..4) evicted; feedback 5..186 and new 0..4 kept.
        for i in range(5):
            self.assertNotIn(existing_feedback[i]["id"], merged_ids)
        self.assertIn(existing_feedback[5]["id"], merged_ids)
        for nf in new_feedback:
            self.assertIn(nf["id"], merged_ids)


class LensWriteConflictAndQueueTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.db_path = Path(self._tmp.name) / "roles.db"
        self.store = Store(str(self.db_path))
        self.addCleanup(self.store.close)
        reset_examples_cache()
        reset_github_permission_cache()

    def test_full_list_replace_and_cache_invalidation(self) -> None:
        server = _FakeLensServer(revision=10, cases=_seed_cases(13))
        # Prime review_examples cache first.
        cached = review_examples._DEFAULT_CACHE.get(
            lens_url=LENS_URL,
            admin_token=LENS_TOKEN,
            opener=server.opener,
        )
        self.assertEqual(len(cached), 13)

        new_case = build_feedback_case(
            kind=KIND_PR_REVIEW,
            pr_number=56001,
            title="fix(proxy): router bypass",
            file_paths=("litellm/proxy/endpoints.py",),
            expected_body="needs work\n- litellm/proxy/endpoints.py:20 - use llm_router",
            maintainer="alice-maint",
            date_str="2026-11-29",
        )
        res = write_cases_to_lens(
            [new_case],
            lens_url=LENS_URL,
            admin_token=LENS_TOKEN,
            opener=server.opener,
        )
        self.assertTrue(res.ok)
        self.assertEqual(res.added, 1)
        self.assertEqual(res.revision, 11)
        self.assertEqual(res.total_cases, 14)

        # Verify POST payload carried base_revision=10 and ALL 14 cases.
        post_calls = [r for r in server.requests if r[0] == "POST"]
        self.assertEqual(len(post_calls), 1)
        _method, url, body = post_calls[0]
        self.assertEqual(url, f"{LENS_URL}/lens/admin/datasets/{TRAIN_DATASET_ID}/revisions")
        assert body is not None
        self.assertEqual(body["base_revision"], 10)
        self.assertEqual(len(body["cases"]), 14)
        self.assertEqual([c["id"] for c in body["cases"][:13]], [f"seed-{i}" for i in range(1, 14)])
        self.assertEqual(body["cases"][-1]["id"], new_case["id"])

        # Cache must have been invalidated so the next get() sees all 14 cases.
        refreshed = review_examples._DEFAULT_CACHE.get(
            lens_url=LENS_URL,
            admin_token=LENS_TOKEN,
            opener=server.opener,
        )
        self.assertEqual(len(refreshed), 14)

    def test_conflict_retry_once_and_preserves_concurrent_case(self) -> None:
        server = _FakeLensServer(revision=10, cases=_seed_cases(13))
        concurrent = build_feedback_case(
            kind=KIND_PR_REVIEW,
            pr_number=56002,
            title="concurrent PR",
            expected_body="concurrent maintainer review",
            maintainer="bob-core",
            date_str="2026-11-29",
        )
        server.conflict_next_posts = 1
        server.concurrent_case_on_conflict = concurrent

        ours = build_feedback_case(
            kind=KIND_PR_REVIEW,
            pr_number=56003,
            title="our PR",
            expected_body="our maintainer review",
            maintainer="alice-maint",
            date_str="2026-11-29",
        )
        res = write_cases_to_lens(
            [ours],
            lens_url=LENS_URL,
            admin_token=LENS_TOKEN,
            opener=server.opener,
        )
        self.assertTrue(res.ok)
        self.assertTrue(res.retried_conflict)
        self.assertEqual(res.revision, 12)
        self.assertEqual(len(server.cases), 15)  # 13 seeds + concurrent + ours
        post_calls = [r for r in server.requests if r[0] == "POST"]
        self.assertEqual(len(post_calls), 2)
        self.assertEqual(post_calls[0][2]["base_revision"], 10)
        self.assertEqual(post_calls[1][2]["base_revision"], 11)

    def test_conflict_exhausted_fails_open_after_one_retry(self) -> None:
        server = _FakeLensServer(revision=10, cases=_seed_cases(13))
        server.conflict_next_posts = 5  # Both initial attempt and 1 retry conflict.
        ours = build_feedback_case(
            kind=KIND_PR_REVIEW,
            pr_number=56004,
            expected_body="still conflicts",
            maintainer="alice-maint",
            date_str="2026-11-29",
        )
        res = write_cases_to_lens(
            [ours],
            lens_url=LENS_URL,
            admin_token=LENS_TOKEN,
            opener=server.opener,
        )
        self.assertFalse(res.ok)
        self.assertTrue(res.conflict)
        self.assertTrue(res.retried_conflict)
        post_calls = [r for r in server.requests if r[0] == "POST"]
        self.assertEqual(len(post_calls), 2)

    def test_queue_persists_when_lens_is_down_and_flushes_later(self) -> None:
        server = _FakeLensServer(revision=10, cases=_seed_cases(13))
        server.fail_all_with = URLError("connection refused")

        c1 = build_feedback_case(
            kind=KIND_PR_REVIEW,
            pr_number=56010,
            expected_body="queued while lens down 1",
            maintainer="alice-maint",
            date_str="2026-11-29",
        )
        c2 = build_feedback_case(
            kind=KIND_FOLLOWUP,
            pr_number=56011,
            thread_history="q: does this leak?",
            expected_body="queued while lens down 2",
            maintainer="bob-core",
            date_str="2026-11-29",
        )

        r1 = record_and_flush_feedback(
            self.store,
            c1,
            pr_number=56010,
            kind=KIND_PR_REVIEW,
            source="slash_command",
            maintainer="alice-maint",
            lens_url=LENS_URL,
            admin_token=LENS_TOKEN,
            opener=server.opener,
        )
        r2 = record_and_flush_feedback(
            self.store,
            c2,
            pr_number=56011,
            kind=KIND_FOLLOWUP,
            source="discord_thread_correction",
            maintainer="bob-core",
            lens_url=LENS_URL,
            admin_token=LENS_TOKEN,
            opener=server.opener,
        )
        self.assertFalse(r1["ok"])
        self.assertTrue(r1["queued"])
        self.assertFalse(r2["ok"])
        pending = self.store.pending_feedback_cases()
        self.assertEqual(len(pending), 2)
        self.assertGreaterEqual(pending[0]["attempts"], 1)

        # Now Lens comes back up -> flush writes both cases in one revision and empties queue!
        server.fail_all_with = None
        flushed = flush_feedback_queue(
            self.store,
            lens_url=LENS_URL,
            admin_token=LENS_TOKEN,
            opener=server.opener,
        )
        self.assertTrue(flushed["ok"])
        self.assertEqual(flushed["flushed"], 2)
        self.assertEqual(flushed["added"], 2)
        self.assertEqual(flushed["remaining"], 0)
        self.assertEqual(len(self.store.pending_feedback_cases()), 0)
        self.assertEqual(len(server.cases), 15)

    def test_skip_silently_when_lens_admin_token_unset(self) -> None:
        opener = mock.Mock()
        case = build_feedback_case(
            kind=KIND_PR_REVIEW,
            pr_number=56020,
            expected_body="looks good",
            maintainer="alice",
            date_str="2026-11-29",
        )
        with mock.patch.dict(os.environ, {"LENS_URL": LENS_URL, "LENS_ADMIN_TOKEN": ""}, clear=False):
            w_res = write_cases_to_lens([case], opener=opener)
            r_res = record_and_flush_feedback(
                self.store,
                case,
                pr_number=56020,
                kind=KIND_PR_REVIEW,
                opener=opener,
            )
            f_res = flush_feedback_queue(self.store, opener=opener)
        self.assertTrue(w_res.skipped)
        self.assertFalse(w_res.ok)
        self.assertTrue(r_res["skipped"])
        self.assertTrue(f_res["skipped"])
        opener.assert_not_called()
        self.assertEqual(self.store.pending_feedback_cases(), [])

    def test_dataset_id_404_falls_back_to_name_lookup(self) -> None:
        server = _FakeLensServer(dataset_id="resolved-uuid-42", revision=5, cases=_seed_cases(3))
        server.not_found_id = "stale-id-404"
        case = build_feedback_case(
            kind=KIND_PR_REVIEW,
            pr_number=56030,
            expected_body="looks good",
            maintainer="alice",
            date_str="2026-11-29",
        )
        res = write_cases_to_lens(
            [case],
            lens_url=LENS_URL,
            admin_token=LENS_TOKEN,
            dataset_id="stale-id-404",
            dataset_name="aria-train",
            opener=server.opener,
        )
        self.assertTrue(res.ok)
        self.assertEqual(res.revision, 6)
        self.assertEqual(len(server.cases), 4)


class MaintainerGatingAndTriggerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.db_path = Path(self._tmp.name) / "roles.db"
        self.store = Store(str(self.db_path))
        self.addCleanup(self.store.close)
        self.config = _make_config(self.db_path)
        reset_examples_cache()
        reset_github_permission_cache()

        self.store.save_review_thread(
            repository="BerriAI/litellm",
            number=54722,
            channel_id=CHANNEL_ID,
            message_id="888000000000000001",
            thread_id=THREAD_ID,
            created_at="2026-11-28T10:00:00+00:00",
        )
        self.store.mark_review_done(
            "BerriAI/litellm",
            54722,
            "2026-11-28T10:05:00+00:00",
            SHA_1,
            raised_issues=[{"id": 1, "path": "litellm/proxy/server.py", "line": 120, "summary": "missing timeout"}],
            verdict="needs work",
        )

    def _ctx_fetcher(self, _cfg, _st, pr_num: int, **kw) -> FeedbackPRContext:
        return FeedbackPRContext(
            pr_number=pr_num,
            repository="BerriAI/litellm",
            title="fix(proxy): stream timeout wrapper",
            file_paths=("litellm/proxy/server.py",),
            diff_hunks="@@ -118,3 +118,6 @@\n+return stream",
            thread_history=kw.get("thread_history", ""),
            user_message=kw.get("user_message", ""),
        )

    def test_discord_and_github_maintainer_gating(self) -> None:
        # Discord: role match -> allowed
        ok, label = is_discord_maintainer(
            self.config,
            self.store,
            discord_id=MAINTAINER_DISCORD_ID,
            role_ids=(MAINTAINER_ROLE_ID,),
            username="maint_user",
        )
        self.assertTrue(ok)
        self.assertEqual(label, "maint_user")

        # Discord: mapped maintainer login -> allowed even without role
        ok, label = is_discord_maintainer(
            self.config,
            self.store,
            discord_id=MAPPED_MAINTAINER_DISCORD_ID,
            role_ids=(),
            username="alice_discord",
        )
        self.assertTrue(ok)
        self.assertEqual(label, "alice-maint")

        # Discord: role resolved via guild.get_member fallback -> allowed
        fake_guild = SimpleNamespace(
            get_member=lambda uid: SimpleNamespace(
                name="guild_maint",
                roles=[SimpleNamespace(id=MAINTAINER_ROLE_ID)],
            )
            if uid == int(MAINTAINER_DISCORD_ID)
            else None
        )
        ok, label = is_discord_maintainer(
            self.config,
            self.store,
            discord_id=MAINTAINER_DISCORD_ID,
            role_ids=(),
            guild=fake_guild,
        )
        self.assertTrue(ok)
        self.assertEqual(label, "guild_maint")

        # Discord: regular contributor -> rejected
        ok, _ = is_discord_maintainer(
            self.config,
            self.store,
            discord_id=CONTRIBUTOR_DISCORD_ID,
            role_ids=("999000000000000000",),
            username="random_contrib",
        )
        self.assertFalse(ok)

        # GitHub: configured maintainer_logins -> allowed
        self.assertTrue(is_github_maintainer("BerriAI/litellm", "alice-maint", "tok", self.config))
        # GitHub: write / maintain / admin permission -> allowed
        self.assertTrue(
            is_github_maintainer(
                "BerriAI/litellm",
                "carol",
                "tok",
                self.config,
                permission_fetcher=lambda _r, _u, _t: {"permission": "write", "role_name": "maintain"},
            )
        )
        self.assertTrue(
            is_github_maintainer(
                "BerriAI/litellm",
                "dave",
                "tok",
                self.config,
                permission_fetcher=lambda _r, _u, _t: {"permission": "admin", "role_name": "admin"},
            )
        )
        # GitHub: read/none permission -> rejected
        self.assertFalse(
            is_github_maintainer(
                "BerriAI/litellm",
                "eve",
                "tok",
                self.config,
                permission_fetcher=lambda _r, _u, _t: {"permission": "read", "role_name": "read"},
            )
        )
        # GitHub: bot -> rejected
        self.assertFalse(is_github_maintainer("BerriAI/litellm", "cursor[bot]", "tok", self.config))
        # GitHub: 403 permission API falls back to author_association (MEMBER allowed, CONTRIBUTOR rejected)
        def _deny(_r, _u, _t):
            raise RuntimeError("403")

        self.assertTrue(
            is_github_maintainer(
                "BerriAI/litellm",
                "org-member",
                "tok",
                self.config,
                author_association="MEMBER",
                permission_fetcher=_deny,
            )
        )
        self.assertFalse(
            is_github_maintainer(
                "BerriAI/litellm",
                "outside-contrib",
                "tok",
                self.config,
                author_association="CONTRIBUTOR",
                permission_fetcher=_deny,
            )
        )

    def test_slash_command_maintainer_only_good_and_correction(self) -> None:
        server = _FakeLensServer(revision=10, cases=_seed_cases(13))

        # Non-maintainer rejected ephemerally (flags=64), no Lens calls
        non_maint_payload = {
            "type": 2,
            "guild_id": GUILD_ID,
            "application_id": BOT_ID,
            "channel_id": THREAD_ID,
            "member": {"user": {"id": CONTRIBUTOR_DISCORD_ID, "username": "contrib"}, "roles": []},
            "data": {"name": "aria-feedback", "options": [{"name": "correction", "value": "looks good"}]},
        }
        resp = handle_interaction(self.config, self.store, non_maint_payload)
        self.assertEqual(resp["type"], 4)
        self.assertEqual(resp["data"]["flags"], 64)
        self.assertIn("only maintainers", resp["data"]["content"].lower())
        self.assertEqual(server.requests, [])

        # Maintainer runs /aria-feedback verdict:good -> saves Aria's own review as positive example
        good_payload = {
            "type": 2,
            "guild_id": GUILD_ID,
            "application_id": BOT_ID,
            "channel_id": THREAD_ID,
            "member": {
                "user": {"id": MAINTAINER_DISCORD_ID, "username": "maint_alice"},
                "roles": [MAINTAINER_ROLE_ID],
            },
            "data": {"name": "aria-feedback", "options": [{"name": "verdict", "value": "good"}]},
        }
        aria_msg = {
            "id": "888000000000000050",
            "author": {"id": BOT_ID, "bot": True, "username": "Aria"},
            "content": "needs work\n- litellm/proxy/server.py:120 - stream returns before timeout wrapper",
        }
        resp_good = handle_feedback_command(
            self.config,
            self.store,
            good_payload,
            opener=server.opener,
            context_fetcher=self._ctx_fetcher,
            recent_messages_fetcher=lambda _c, _t, _l: [aria_msg],
            lens_url=LENS_URL,
            admin_token=LENS_TOKEN,
            now=datetime(2026, 11, 29, 12, 0, tzinfo=UTC),
        )
        self.assertEqual(resp_good["data"]["flags"], 64)
        self.assertIn("saved maintainer feedback", resp_good["data"]["content"].lower())
        self.assertEqual(len(server.cases), 14)
        self.assertIn("[source: maintainer-feedback 2026-11-29 maint_alice]", server.cases[-1]["expected"])
        self.assertIn("stream returns before timeout wrapper", server.cases[-1]["expected"])

        # Maintainer runs /aria-feedback with correction text -> saves correction
        corr_payload = {
            "type": 2,
            "guild_id": GUILD_ID,
            "application_id": BOT_ID,
            "channel_id": THREAD_ID,
            "member": {
                "user": {"id": MAPPED_MAINTAINER_DISCORD_ID, "username": "alice_d"},
                "roles": [],
            },
            "data": {
                "name": "aria-feedback",
                "options": [
                    {"name": "verdict", "value": "correction"},
                    {"name": "correction", "value": "looks good - timeout is already applied by upstream middleware"},
                ],
            },
        }
        resp_corr = handle_feedback_command(
            self.config,
            self.store,
            corr_payload,
            opener=server.opener,
            context_fetcher=self._ctx_fetcher,
            recent_messages_fetcher=lambda _c, _t, _l: [aria_msg],
            lens_url=LENS_URL,
            admin_token=LENS_TOKEN,
            now=datetime(2026, 11, 29, 12, 5, tzinfo=UTC),
        )
        self.assertIn("saved maintainer feedback", resp_corr["data"]["content"].lower())
        self.assertEqual(len(server.cases), 15)
        self.assertIn("[source: maintainer-feedback 2026-11-29 alice-maint]", server.cases[-1]["expected"])
        self.assertIn("upstream middleware", server.cases[-1]["expected"])

    def test_reactions_positive_and_negative_with_followup_reply(self) -> None:
        server = _FakeLensServer(revision=10, cases=_seed_cases(13))
        aria_msg = {
            "id": "888000000000000050",
            "author": {"id": BOT_ID, "bot": True, "username": "Aria"},
            "content": "needs work\n- litellm/proxy/server.py:120 - missing timeout",
        }

        # Non-maintainer ✅ is ignored
        ignored = handle_reaction_feedback(
            self.config,
            self.store,
            {
                "guild_id": GUILD_ID,
                "channel_id": THREAD_ID,
                "message_id": aria_msg["id"],
                "user_id": CONTRIBUTOR_DISCORD_ID,
                "role_ids": [],
                "emoji": "✅",
                "bot_user_id": BOT_ID,
                "message": aria_msg,
            },
            opener=server.opener,
            context_fetcher=self._ctx_fetcher,
            recent_messages_fetcher=lambda _c, _t, _l: [aria_msg],
            lens_url=LENS_URL,
            admin_token=LENS_TOKEN,
        )
        self.assertEqual(ignored["reason"], "not_maintainer")
        self.assertEqual(len(server.cases), 13)

        # Maintainer ✅ captures Aria's own review as a positive example
        pos = handle_reaction_feedback(
            self.config,
            self.store,
            {
                "guild_id": GUILD_ID,
                "channel_id": THREAD_ID,
                "message_id": aria_msg["id"],
                "user_id": MAINTAINER_DISCORD_ID,
                "username": "maint_alice",
                "role_ids": [MAINTAINER_ROLE_ID],
                "emoji": "✅",
                "bot_user_id": BOT_ID,
                "message": aria_msg,
            },
            opener=server.opener,
            context_fetcher=self._ctx_fetcher,
            recent_messages_fetcher=lambda _c, _t, _l: [aria_msg],
            lens_url=LENS_URL,
            admin_token=LENS_TOKEN,
            now=datetime(2026, 11, 29, 13, 0, tzinfo=UTC),
        )
        self.assertEqual(pos["status"], "recorded")
        self.assertEqual(len(server.cases), 14)

        # Maintainer ❌ without prior reply records pending state; next thread reply captures correction
        neg = handle_reaction_feedback(
            self.config,
            self.store,
            {
                "guild_id": GUILD_ID,
                "channel_id": THREAD_ID,
                "message_id": aria_msg["id"],
                "user_id": MAINTAINER_DISCORD_ID,
                "username": "maint_alice",
                "role_ids": [MAINTAINER_ROLE_ID],
                "emoji": "❌",
                "bot_user_id": BOT_ID,
                "message": aria_msg,
            },
            opener=server.opener,
            context_fetcher=self._ctx_fetcher,
            recent_messages_fetcher=lambda _c, _t, _l: [aria_msg],
            lens_url=LENS_URL,
            admin_token=LENS_TOKEN,
            now=datetime(2026, 11, 29, 13, 1, tzinfo=UTC),
        )
        self.assertEqual(neg["status"], "pending_correction")
        self.assertEqual(len(server.cases), 14)

        # Maintainer posts follow-up correction in thread (even without disagreement keyword)
        captured = maybe_capture_thread_feedback(
            self.config,
            self.store,
            {
                "id": "888000000000000060",
                "channel_id": THREAD_ID,
                "guild_id": GUILD_ID,
                "author": {"id": MAINTAINER_DISCORD_ID, "bot": False, "username": "maint_alice"},
                "member": {"roles": [MAINTAINER_ROLE_ID]},
                "content": "looks good - stream wrapper handles timeout in caller",
            },
            opener=server.opener,
            context_fetcher=self._ctx_fetcher,
            recent_messages_fetcher=lambda _c, _t, _l: [aria_msg],
            lens_url=LENS_URL,
            admin_token=LENS_TOKEN,
            now=datetime(2026, 11, 29, 13, 2, tzinfo=UTC),
        )
        assert captured is not None
        self.assertEqual(captured["status"], "recorded")
        self.assertEqual(len(server.cases), 15)
        self.assertIn("stream wrapper handles timeout in caller", server.cases[-1]["expected"])

    def test_thread_maintainer_disagreement_reply_captured_and_non_maintainer_ignored(self) -> None:
        server = _FakeLensServer(revision=10, cases=_seed_cases(13))
        self.assertTrue(is_maintainer_correction_message("false positive, that sentinel is handled upstream"))
        self.assertFalse(is_maintainer_correction_message("thanks!"))

        # Non-maintainer saying "false positive" is ignored
        res_contrib = maybe_capture_thread_feedback(
            self.config,
            self.store,
            {
                "id": "888000000000000070",
                "channel_id": THREAD_ID,
                "guild_id": GUILD_ID,
                "author": {"id": CONTRIBUTOR_DISCORD_ID, "bot": False, "username": "contrib"},
                "member": {"roles": []},
                "content": "false positive, this is not a bug",
            },
            opener=server.opener,
            context_fetcher=self._ctx_fetcher,
            recent_messages_fetcher=lambda _c, _t, _l: [],
            lens_url=LENS_URL,
            admin_token=LENS_TOKEN,
        )
        self.assertIsNone(res_contrib)
        self.assertEqual(len(server.cases), 13)

        # Maintainer replying in thread disagreeing with Aria IS captured
        res_maint = maybe_capture_thread_feedback(
            self.config,
            self.store,
            {
                "id": "888000000000000071",
                "channel_id": THREAD_ID,
                "guild_id": GUILD_ID,
                "author": {"id": MAINTAINER_DISCORD_ID, "bot": False, "username": "maint_alice"},
                "member": {"roles": [MAINTAINER_ROLE_ID]},
                "content": "false positive, the timeout is enforced by the outer middleware so this looks good",
            },
            opener=server.opener,
            context_fetcher=self._ctx_fetcher,
            recent_messages_fetcher=lambda _c, _t, _l: [],
            lens_url=LENS_URL,
            admin_token=LENS_TOKEN,
            now=datetime(2026, 11, 29, 14, 0, tzinfo=UTC),
        )
        assert res_maint is not None
        self.assertEqual(res_maint["status"], "recorded")
        self.assertEqual(len(server.cases), 14)

    def test_handle_thread_followup_captures_feedback_even_when_reply_is_skipped(self) -> None:
        # Maintainer addresses contributor while noting Aria's false positive -> Aria stays quiet in thread
        # (skip_reason=addressed_to_other_user) but STILL invokes maybe_capture_thread_feedback!
        msg = {
            "id": "888000000000000080",
            "channel_id": THREAD_ID,
            "guild_id": GUILD_ID,
            "author": {"id": MAINTAINER_DISCORD_ID, "bot": False, "username": "maint_alice"},
            "member": {"roles": [MAINTAINER_ROLE_ID]},
            "mentions": [{"id": CONTRIBUTOR_DISCORD_ID, "bot": False, "username": "contrib"}],
            "content": f"<@{CONTRIBUTOR_DISCORD_ID}> ignore that finding, false positive",
        }
        with mock.patch.object(pr_review_agent, "maybe_capture_thread_feedback") as capture:
            pr_review_agent.handle_thread_followup(self.config, self.store, msg)
        capture.assert_called_once_with(self.config, self.store, msg)

    def test_github_maintainer_feedback_polling_captures_and_dedupes(self) -> None:
        server = _FakeLensServer(revision=10, cases=_seed_cases(13))
        now = datetime(2026, 11, 29, 15, 0, tzinfo=UTC)
        # Mark PR #54722 as reviewed with "looks good"
        self.store.mark_review_done(
            "BerriAI/litellm",
            54722,
            iso(datetime(2026, 11, 29, 10, 0, tzinfo=UTC)),
            SHA_1,
            raised_issues=[],
            verdict="looks good",
        )

        reviews = [
            {
                "id": 9001,
                "user": {"login": "bob-core"},
                "author_association": "MEMBER",
                "state": "CHANGES_REQUESTED",
                "body": "needs work: litellm/proxy/server.py:120 leaks stream on timeout",
                "submitted_at": "2026-11-29T11:00:00Z",
            },
            {
                "id": 9002,
                "user": {"login": "random-user"},
                "author_association": "CONTRIBUTOR",
                "state": "CHANGES_REQUESTED",
                "body": "non-maintainer review should be ignored",
                "submitted_at": "2026-11-29T11:05:00Z",
            },
        ]
        comments = [
            {
                "id": 8001,
                "user": {"login": "carol-maint"},
                "author_association": "COLLABORATOR",
                "body": "Aria missed a bug here: stream cancel doesn't close the httpx response",
                "created_at": "2026-11-29T11:10:00Z",
            },
        ]

        def _perm_fetcher(_repo: str, login: str, _tok: str | None) -> dict:
            if login == "carol-maint":
                return {"permission": "write", "role_name": "maintain"}
            return {"permission": "read", "role_name": "read"}

        summary = poll_github_maintainer_feedback(
            self.config,
            self.store,
            now=now,
            reviews_fetcher=lambda _r, _n, _t: reviews,
            comments_fetcher=lambda _r, _n, _t: comments,
            permission_fetcher=_perm_fetcher,
            context_fetcher=self._ctx_fetcher,
            opener=server.opener,
            lens_url=LENS_URL,
            admin_token=LENS_TOKEN,
        )
        self.assertEqual(summary["checked_prs"], 1)
        self.assertEqual(summary["captured"], 2)
        self.assertEqual(summary["flushed"], 2)
        self.assertEqual(len(server.cases), 15)  # 13 seeds + bob-core review + carol-maint comment

        # Repeat poll sees both items as already processed -> 0 captured
        summary2 = poll_github_maintainer_feedback(
            self.config,
            self.store,
            now=now,
            reviews_fetcher=lambda _r, _n, _t: reviews,
            comments_fetcher=lambda _r, _n, _t: comments,
            permission_fetcher=_perm_fetcher,
            context_fetcher=self._ctx_fetcher,
            opener=server.opener,
            lens_url=LENS_URL,
            admin_token=LENS_TOKEN,
        )
        self.assertEqual(summary2["captured"], 0)
        self.assertEqual(len(server.cases), 15)

    def test_guild_commands_include_aria_feedback_only_when_lens_configured(self) -> None:
        with mock.patch.dict(os.environ, {"LENS_URL": "", "LENS_ADMIN_TOKEN": ""}, clear=False):
            names_off = [c["name"] for c in commands_for_guild(self.config)]
        self.assertNotIn("aria-feedback", names_off)

        with mock.patch.dict(os.environ, {"LENS_URL": LENS_URL, "LENS_ADMIN_TOKEN": LENS_TOKEN}, clear=False):
            names_on = [c["name"] for c in commands_for_guild(self.config)]
        self.assertIn("aria-feedback", names_on)

    def test_github_collaborator_permission_endpoint_is_read_only(self) -> None:
        # GET collaborator permission allowed
        api._validate_request(
            Request("https://api.github.com/repos/BerriAI/litellm/collaborators/alice/permission", method="GET")
        )
        # Mutating collaborator endpoints stay strictly blocked
        for method in ("PUT", "DELETE", "POST"):
            with self.subTest(method=method), self.assertRaises(ValueError):
                api._validate_request(
                    Request("https://api.github.com/repos/BerriAI/litellm/collaborators/alice/permission", method=method)
                )

    def test_fail_open_on_unexpected_errors_and_existing_reply_on_negative_reaction(self) -> None:
        server = _FakeLensServer(revision=10, cases=_seed_cases(13))
        aria_msg = {
            "id": "888000000000000050",
            "author": {"id": BOT_ID, "bot": True, "username": "Aria"},
            "content": "needs work\n- litellm/proxy/server.py:120 - missing timeout",
        }
        prior_maint_reply = {
            "id": "888000000000000055",
            "author": {"id": MAINTAINER_DISCORD_ID, "bot": False, "username": "maint_alice"},
            "message_reference": {"message_id": aria_msg["id"]},
            "content": "looks good - timeout is already wrapped in middleware",
        }
        # ❌ reaction immediately picks up maintainer's already-posted reply in thread
        res = handle_reaction_feedback(
            self.config,
            self.store,
            {
                "guild_id": GUILD_ID,
                "channel_id": THREAD_ID,
                "message_id": aria_msg["id"],
                "user_id": MAINTAINER_DISCORD_ID,
                "username": "maint_alice",
                "role_ids": [MAINTAINER_ROLE_ID],
                "emoji": "❌",
                "bot_user_id": BOT_ID,
                "message": aria_msg,
            },
            opener=server.opener,
            context_fetcher=self._ctx_fetcher,
            recent_messages_fetcher=lambda _c, _t, _l: [prior_maint_reply, aria_msg],
            lens_url=LENS_URL,
            admin_token=LENS_TOKEN,
            now=datetime(2026, 11, 29, 16, 0, tzinfo=UTC),
        )
        self.assertEqual(res["status"], "recorded")
        self.assertEqual(len(server.cases), 14)
        self.assertIn("wrapped in middleware", server.cases[-1]["expected"])

        # Unexpected runtime error during message fetch fails open (never raises)
        err_res = handle_reaction_feedback(
            self.config,
            self.store,
            {
                "guild_id": GUILD_ID,
                "channel_id": THREAD_ID,
                "message_id": aria_msg["id"],
                "user_id": MAINTAINER_DISCORD_ID,
                "role_ids": [MAINTAINER_ROLE_ID],
                "emoji": "✅",
                "bot_user_id": BOT_ID,
            },
            message_fetcher=lambda _c, _m, _t: (_ for _ in ()).throw(RuntimeError("boom")),
            lens_url=LENS_URL,
            admin_token=LENS_TOKEN,
        )
        self.assertEqual(err_res["status"], "error")

        # HTTP 500 from Lens fails open on direct write
        server.fail_all_with = HTTPError(LENS_URL, 500, "Internal Server Error", {}, io.BytesIO(b"err"))
        case = build_feedback_case(
            kind=KIND_PR_REVIEW,
            pr_number=56099,
            expected_body="looks good",
            maintainer="alice",
            date_str="2026-11-29",
        )
        w_res = write_cases_to_lens([case], lens_url=LENS_URL, admin_token=LENS_TOKEN, opener=server.opener)
        self.assertFalse(w_res.ok)
        self.assertEqual(w_res.reason, "http_500")


class PostedReviewTraceCaptureTests(unittest.TestCase):
    """Automatic capture of finished posted PR review traces into Lens aria-pr-review-cases."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.tmp.name) / "state.db")

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def test_build_and_capture_posted_review_trace_reuses_existing_lens_env_and_does_not_leak_unlabelled_examples(self) -> None:
        from aria.pr_review.review_examples import parse_dataset_cases
        from aria.pr_review.review_feedback import (
            build_posted_review_trace_case,
            capture_posted_review_trace,
        )

        # Unconfigured (no LENS_URL / LENS_ADMIN_TOKEN): skips silently without touching queue.
        with mock.patch.dict(os.environ, {"LENS_URL": "", "LENS_ADMIN_TOKEN": ""}):
            skipped = capture_posted_review_trace(
                self.store,
                pr_number=56004,
                posted_body="Thank you for the PR! Here are some things that can be done differently:",
                verdict="needs work",
            )
        self.assertTrue(skipped["skipped"])
        self.assertEqual(self.store.pending_feedback_cases(), [])

        # Build sanitized case with trace_id + span_id and verify secret/mention sanitization.
        case = build_posted_review_trace_case(
            pr_number=56004,
            repository="BerriAI/litellm",
            posted_body="Thank you @everyone token ghp_1234567890abcdefghij1234567890",
            verdict="needs work",
            title="fix: compression test",
            head_sha="a" * 40,
            files=[{"filename": "tests/unit/compression/test_compress.py", "patch": "@@ -270,1 +270,2 @@\n+a = cast(str, x)\n"}],
            model_used="anthropic/claude-opus-5-5",
            trace_id="a087a7fc5f758a54e481dab39552ab7e",
            span_id="1234567890abcdef",
        )
        self.assertEqual(case["id"], "tr-56004-a087a7fc5f75")
        self.assertEqual(case["expected"], "")
        self.assertFalse(case["included"])
        self.assertEqual(case["source"]["trace_id"], "a087a7fc5f758a54e481dab39552ab7e")
        self.assertEqual(case["source"]["span_id"], "1234567890abcdef")
        self.assertNotIn("ghp_1234567890", case["reply"])
        self.assertNotIn("@everyone", case["reply"])
        self.assertEqual(extract_case_pr_number(case), 56004)
        self.assertTrue(is_feedback_case(case))
        # Unlabelled trace cases are NOT injected as few-shot ground-truth examples.
        self.assertEqual(parse_dataset_cases({"cases": [case]}), ())
        # Once an expected outcome is supplied, build_posted_review_trace_case sets included=True.
        labelled = build_posted_review_trace_case(
            pr_number=56004,
            repository="BerriAI/litellm",
            posted_body="Thank you for the PR! Here are some things that can be done differently:",
            verdict="needs work",
            title="fix: compression test",
            head_sha="a" * 40,
            files=[{"filename": "tests/unit/compression/test_compress.py", "patch": "@@ -270,1 +270,2 @@\n+a = cast(str, x)\n"}],
            model_used="anthropic/claude-opus-5-5",
            trace_id="a087a7fc5f758a54e481dab39552ab7e",
            span_id="1234567890abcdef",
            expected="Needs work: remove bare cast(str, ...) calls.",
        )
        self.assertTrue(labelled["included"])
        self.assertEqual(len(parse_dataset_cases({"cases": [labelled]})), 1)

        # Capture requires a non-empty expected outcome before saving or flushing.
        server = _FakeLensServer(revision=19)
        initial_case_count = len(server.cases)
        with mock.patch.dict(os.environ, {"LENS_URL": LENS_URL, "LENS_ADMIN_TOKEN": LENS_TOKEN}):
            skipped_unlabelled = capture_posted_review_trace(
                self.store,
                pr_number=56004,
                posted_body="Thank you for the PR! Here are some things that can be done differently:",
                verdict="needs work",
                trace_id="a087a7fc5f758a54e481dab39552ab7e",
                span_id="1234567890abcdef",
                opener=server.opener,
            )
            self.assertTrue(skipped_unlabelled["skipped"])
            self.assertEqual(skipped_unlabelled["reason"], "missing_expected")
            self.assertEqual(self.store.pending_feedback_cases(), [])
            self.assertEqual(len(server.cases), initial_case_count)

            res = capture_posted_review_trace(
                self.store,
                pr_number=56004,
                posted_body="Thank you for the PR! Here are some things that can be done differently:",
                verdict="needs work",
                title="fix: compression test",
                files=[{"filename": "tests/unit/compression/test_compress.py", "patch": "@@ -1,1 +1,2 @@\n+x\n"}],
                model_used="anthropic/claude-opus-5-5",
                trace_id="a087a7fc5f758a54e481dab39552ab7e",
                span_id="1234567890abcdef",
                expected="Needs work: remove bare cast(str, ...) calls.",
                opener=server.opener,
            )
            # Duplicate capture for same PR + trace_id is deduped cleanly.
            res_dup = capture_posted_review_trace(
                self.store,
                pr_number=56004,
                posted_body="Thank you for the PR! Here are some things that can be done differently:",
                verdict="needs work",
                trace_id="a087a7fc5f758a54e481dab39552ab7e",
                span_id="1234567890abcdef",
                expected="Needs work: remove bare cast(str, ...) calls.",
                opener=server.opener,
            )
        self.assertTrue(res["ok"])
        self.assertEqual(res["revision"], 20)
        self.assertEqual(server.cases[-1]["id"], "tr-56004-a087a7fc5f75")
        self.assertTrue(server.cases[-1]["included"])
        self.assertEqual(server.cases[-1]["source"]["trace_id"], "a087a7fc5f758a54e481dab39552ab7e")
        self.assertTrue(res_dup["ok"])
        matching = [c for c in server.cases if c.get("id") == "tr-56004-a087a7fc5f75"]
        self.assertEqual(len(matching), 1)

    def test_merge_evicts_unlabelled_traces_before_labelled_feedback_and_seed_cases(self) -> None:
        from aria.pr_review.review_feedback import build_posted_review_trace_case

        seed = {"id": "seed-1", "included": True, "input": "PR #1: seed", "expected": "seed review"}
        fb = build_feedback_case(
            kind=KIND_PR_REVIEW,
            pr_number=2,
            expected_body="maintainer correction",
            maintainer="alice",
            date_str="2026-12-03",
        )
        tr_old = build_posted_review_trace_case(
            pr_number=3,
            posted_body="old trace",
            trace_id="11111111111111111111111111111111",
        )
        tr_new = build_posted_review_trace_case(
            pr_number=4,
            posted_body="new trace",
            trace_id="22222222222222222222222222222222",
        )
        merged, added = merge_dataset_cases([seed, fb, tr_old], [tr_new], max_cases=3)
        self.assertEqual(added, 1)
        ids = [c["id"] for c in merged]
        self.assertIn("seed-1", ids)
        self.assertIn(fb["id"], ids)
        self.assertIn(tr_new["id"], ids)
        self.assertNotIn(tr_old["id"], ids)

    def test_execute_review_plan_captures_posted_review_trace_when_lens_configured(self) -> None:
        from aria.pr_review import review_job
        from aria.pr_review.review_planner import ReviewPlan

        cfg = _make_config(Path(self.tmp.name) / "state.db")
        review_job.reset_plan_dedupe_for_tests()
        captured_calls: list[dict] = []

        def fake_perform(_cfg, _store, number, **_kw):
            return {
                "status": "reviewed",
                "verdict": "needs work",
                "verdict_posted": True,
                "ready": False,
                "head_sha": "b" * 40,
                "pr_title": "fix: test",
                "model_used": "anthropic/claude-opus-5-5",
                "files": [{"filename": "tests/test_x.py", "patch": "@@ -1,1 +1,2 @@\n+x = 1\n"}],
                "bullets": ["tests/test_x.py:2: fix x"],
                "findings": [{"path": "tests/test_x.py", "line": 2, "text": "fix x"}],
                "reply": {
                    "verdict": "needs work",
                    "findings": [{"path": "tests/test_x.py", "line": 2, "text": "fix x"}],
                },
            }

        plan = ReviewPlan(
            intent="review",
            pr_numbers=(56004,),
            specific_asks=(),
            should_act=True,
            reason="t",
            model_id="t",
            source="t",
            raw_text="review 56004",
            user_id="",
        )
        with (
            mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "", "OPENAI_API_KEY": ""}),
            mock.patch.object(review_job, "start_public_thread", return_value={"id": "1578059371357675610"}),
            mock.patch.object(review_job, "perform_review", side_effect=fake_perform),
            mock.patch.object(
                review_job,
                "post_message",
                return_value={"id": "1578059371357675699", "channel_id": "1578059371357675610"},
            ),
            mock.patch(
                "aria.pr_review.review_feedback.capture_posted_review_trace",
                side_effect=lambda _store, **kw: captured_calls.append(kw) or {"ok": True},
            ),
        ):
            res = review_job.execute_review_plan(
                cfg,
                self.store,
                plan,
                channel_id="1391835163780186154",
                message_id="1578059371357675610",
            )
        self.assertEqual(res["status"], "posted")
        self.assertEqual(len(captured_calls), 1)
        self.assertEqual(captured_calls[0]["pr_number"], 56004)
        self.assertEqual(captured_calls[0]["verdict"], "needs work")
        self.assertEqual(captured_calls[0]["posted_message_id"], "1578059371357675699")
        self.assertIn("tests/test_x.py:2", captured_calls[0]["posted_body"])


if __name__ == "__main__":
    unittest.main()
