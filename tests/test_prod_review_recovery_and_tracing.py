"""Tests for prod post-PR-#34 fixes:

1. Boot recovery duplicate prevention (channel_self_heal for PR reviews).
2. Lens trace nesting for pr_review_agent (single trace per review, non-empty
   review_bundle input/output, no orphan acompletion/review_bundle traces).
3. Shared background asyncio event loop eliminating litellm LoggingWorker
   'Task was destroyed but it is pending!' errors.
4. engagement_agent root span emitted & flushed immediately at run start and
   progressively flushed during long daily/backfill runs.
"""

from __future__ import annotations

import asyncio
import contextvars
import importlib.util
import io
import json
import logging
import os
import tempfile
import threading
import unittest
from contextlib import redirect_stderr
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from contributor_bot import (
    async_loop,
    pr_review_agent,
    review_agent,
    review_job,
    tracing,
)
from contributor_bot.config import Config
from contributor_bot.review_agent import AgentResult, ReviewContext, execute_tool
from contributor_bot.review_github import Snapshot
from contributor_bot.review_job import (
    perform_review,
    reconcile_review_from_discord,
    recover_pending_reviews,
)
from contributor_bot.roles_sync import RolesPollResult, poll_merged_prs_for_roles, run_daily_roles_if_due
from contributor_bot.schedule import iso
from contributor_bot.store import Store
from contributor_bot.tracing import (
    AGENT_ENGAGEMENT,
    AGENT_PR_REVIEW,
    AGENT_SOURCE_TITLE_ATTR,
    AGENT_SOURCE_TYPE_ATTR,
    AGENT_SOURCE_URL_ATTR,
    OPENINFERENCE_AGENT_NAME_ATTR,
    OPENINFERENCE_INPUT_VALUE_ATTR,
    OPENINFERENCE_OUTPUT_VALUE_ATTR,
    OPENINFERENCE_SESSION_ID_ATTR,
    OPENINFERENCE_SPAN_KIND_AGENT,
    OPENINFERENCE_SPAN_KIND_ATTR,
    OPENINFERENCE_SPAN_KIND_CHAIN,
    OPENINFERENCE_SPAN_KIND_TOOL,
    OPENINFERENCE_TOOL_NAME_ATTR,
)

def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


UTC = timezone.utc
HAS_OTEL = _has_module("opentelemetry.sdk.trace")
HAS_LITELLM_AND_AGENTS = (
    HAS_OTEL
    and _has_module("litellm")
    and _has_module("agents")
    and _has_module("openinference.instrumentation.litellm")
)


def _make_snapshot(number: int, head_sha: str = "a" * 40) -> Snapshot:
    return Snapshot(
        number=number,
        title=f"fix: handle null config in router (#{number})",
        head_sha=head_sha,
        draft=False,
        merged=False,
        state="open",
        mergeable=True,
        mergeable_state="clean",
        author_login="contrib-dev",
        author_id=42,
        reviews=[],
        comments=[],
        threads=[],
        check_runs=[],
        combined_state="success",
        diff="diff --git a/litellm/router.py b/litellm/router.py\n@@ -1 +1 @@\n-x\n+y\n",
        body="Fixes null deref",
    )


def _make_config(db_path: Path, **overrides) -> Config:
    base = dict(
        discord_token="bot-token",
        contributions_channel_id="1391835163780186154",
        announcements_channel_id="1391835163780186154",
        discord_guild_id="123456789012345678",
        github_repository="BerriAI/litellm",
        github_token="ghp_test",
        roles_db_path=str(db_path),
        role_announcements_channel_id="1391835163780186154",
        roles_announce_enabled=False,
        contributor_roles_enabled=True,
        pr_review_enabled=True,
        review_channel_ids=("1391835163780186154",),
        review_cooldown_seconds=1800,
        review_daily_run_budget=0,
        review_classify=False,
        maintainer_logins=frozenset({"ishaan-jaff"}),
        merged_timezone="America/Los_Angeles",
        roles_daily_time="10:00",
    )
    base.update(overrides)
    return Config(**base)


def _span_attrs(span) -> dict:
    return dict(getattr(span, "attributes", None) or {})


def _span_trace_id(span) -> int:
    return int(span.context.trace_id)


def _span_id(span) -> int:
    return int(span.context.span_id)


def _parent_span_id(span) -> int | None:
    parent = getattr(span, "parent", None)
    return int(parent.span_id) if parent is not None else None


class _CountingTracerProviderWrapper:
    """Wraps a real TracerProvider so tests can assert exact force_flush call timing."""

    def __init__(self, inner) -> None:
        self._inner = inner
        self.flush_calls = 0

    def get_tracer(self, *args, **kwargs):
        return self._inner.get_tracer(*args, **kwargs)

    def force_flush(self, timeout_millis: int = 30000):
        self.flush_calls += 1
        return self._inner.force_flush(timeout_millis=timeout_millis)

    def shutdown(self):
        return self._inner.shutdown()


class BootRecoveryDuplicatePreventionTests(unittest.TestCase):
    """Issue #1: boot recovery must scan Discord history (channel_self_heal) and never double-post."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "bot.db"
        self.config = _make_config(self.db_path)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_boot_recovery_skips_already_reviewed_multi_pr_thread_when_discord_omits_thread_field(self) -> None:
        """Exact prod scenario: wiped DB, starter msg 1576292666428104857 omits 'thread',
        thread 1576292666428104857 already has Aria's two Mateo-style reviews + tag lines."""
        store = Store(self.db_path)
        now = datetime(2026, 11, 28, 21, 42, tzinfo=UTC)
        starter_id = "1576292666428104857"
        channel_id = "1391835163780186154"

        # Discord GET /channels/{id}/messages omits the "thread" object on starter messages!
        channel_messages = [
            {
                "id": starter_id,
                "timestamp": iso(datetime(2026, 11, 28, 18, 20, tzinfo=UTC)),
                "author": {"id": "222000000000000001", "bot": False},
                "content": (
                    "Hey team, can I get a review on "
                    "https://github.com/BerriAI/litellm/pull/54805 and "
                    "https://github.com/BerriAI/litellm/pull/54852"
                ),
            }
        ]
        # Thread ID == starter_id in Discord; Aria posted 2 Mateo-style reviews (no #54805/#54852) + 2 tag lines.
        thread_messages = [
            {
                "id": "1576293400000000004",
                "timestamp": iso(datetime(2026, 11, 28, 18, 24, tzinfo=UTC)),
                "author": {"id": "999999999999999999", "bot": True},
                "content": "<@222000000000000001> <@&888888888888888888>",
            },
            {
                "id": "1576293300000000003",
                "timestamp": iso(datetime(2026, 11, 28, 18, 23, 30, tzinfo=UTC)),
                "author": {"id": "999999999999999999", "bot": True},
                "content": "looks good — clean fix and tests cover the edge case.",
            },
            {
                "id": "1576293200000000002",
                "timestamp": iso(datetime(2026, 11, 28, 18, 23, 10, tzinfo=UTC)),
                "author": {"id": "999999999999999999", "bot": True},
                "content": "<@222000000000000001>",
            },
            {
                "id": "1576293100000000001",
                "timestamp": iso(datetime(2026, 11, 28, 18, 23, tzinfo=UTC)),
                "author": {"id": "999999999999999999", "bot": True},
                "content": "few things:\n- missing null check in `router.py`; guard `config.get(...)` before indexing.",
            },
        ]

        def fake_fetch_recent(target_id: str, token: str, limit: int = 50) -> list[dict]:
            if target_id == channel_id:
                return list(channel_messages)
            if target_id == starter_id:
                return list(thread_messages)
            return []

        def fake_pull_fetcher(_repo: str, num: int) -> dict:
            return {"number": num, "head": {"sha": f"{num:040x}"}}

        scheduled: list = []
        with (
            mock.patch.object(review_job, "fetch_recent_messages", side_effect=fake_fetch_recent),
            mock.patch.object(review_job, "_spawn", side_effect=lambda fn: scheduled.append(fn)),
        ):
            queued = recover_pending_reviews(
                self.config,
                store,
                now=now,
                pull_fetcher=fake_pull_fetcher,
            )

        self.assertEqual(queued, [])
        self.assertEqual(scheduled, [])
        for num in (54805, 54852):
            rec = store.review_thread("BerriAI/litellm", num)
            self.assertIsNotNone(rec)
            self.assertEqual(rec["thread_id"], starter_id)
            self.assertIsNotNone(rec["last_reviewed_at"])
            self.assertEqual(rec["head_sha"], f"{num:040x}")
            req = store.get_review_request("BerriAI/litellm", num, starter_id)
            self.assertIsNotNone(req)
            self.assertEqual(req["status"], "done")
        store.close()

    def test_boot_recovery_does_not_skip_second_pr_when_only_one_review_plus_tag_exist(self) -> None:
        """Pure tag lines (<@123>) must not count as a second review in a multi-PR thread."""
        store = Store(self.db_path)
        now = datetime(2026, 11, 28, 21, 42, tzinfo=UTC)
        starter_id = "1576292666428104857"
        channel_id = "1391835163780186154"

        channel_messages = [
            {
                "id": starter_id,
                "timestamp": iso(now - timedelta(hours=1)),
                "author": {"id": "222000000000000001", "bot": False},
                "content": (
                    "please review https://github.com/BerriAI/litellm/pull/54805 "
                    "and https://github.com/BerriAI/litellm/pull/54852"
                ),
            }
        ]
        # Only #54805 was reviewed (explicitly mentions #54805) + 1 pure mention tag line.
        thread_messages = [
            {
                "id": "1576293200000000002",
                "timestamp": iso(now - timedelta(minutes=50)),
                "author": {"id": "999999999999999999", "bot": True},
                "content": "<@222000000000000001> <@&888888888888888888>",
            },
            {
                "id": "1576293100000000001",
                "timestamp": iso(now - timedelta(minutes=51)),
                "author": {"id": "999999999999999999", "bot": True},
                "content": "for #54805: looks good, ready for maintainers.",
            },
        ]

        def fake_fetch_recent(target_id: str, token: str, limit: int = 50) -> list[dict]:
            if target_id == channel_id:
                return list(channel_messages)
            if target_id == starter_id:
                return list(thread_messages)
            return []

        scheduled: list = []
        with (
            mock.patch.object(review_job, "fetch_recent_messages", side_effect=fake_fetch_recent),
            mock.patch.object(review_job, "_spawn", side_effect=lambda fn: scheduled.append(fn)),
        ):
            queued = recover_pending_reviews(
                self.config,
                store,
                now=now,
                pull_fetcher=lambda _r, n: {"number": n, "head": {"sha": "a" * 40}},
            )

        self.assertEqual(queued, [54852])
        self.assertIsNotNone(store.review_thread("BerriAI/litellm", 54805)["last_reviewed_at"])
        store.close()

    def test_reconcile_checks_embedded_head_sha_and_channel_fallback(self) -> None:
        store = Store(self.db_path)
        now = datetime(2026, 11, 28, 21, 42, tzinfo=UTC)
        starter_id = "1576292666428104857"
        channel_id = "1391835163780186154"

        thread_msgs = [
            {
                "id": "1576293100000000001",
                "timestamp": iso(now - timedelta(hours=1)),
                "author": {"id": "999999999999999999", "bot": True},
                "content": "reviewed #54805 at commit aaaa111: looks good.",
            }
        ]
        # Different head SHA on PR -> must NOT skip (new commits pushed).
        with mock.patch.object(review_job, "fetch_recent_messages", return_value=thread_msgs):
            mismatch = reconcile_review_from_discord(
                self.config,
                store,
                54805,
                channel_id=channel_id,
                message_id=starter_id,
                pull_fetcher=lambda _r, _n: {"head": {"sha": "bbbb222" + "0" * 33}},
                now=now,
            )
        self.assertIsNone(mismatch)

        # Matching head SHA -> self-heals and marks done.
        with mock.patch.object(review_job, "fetch_recent_messages", return_value=thread_msgs):
            matched = reconcile_review_from_discord(
                self.config,
                store,
                54805,
                channel_id=channel_id,
                message_id=starter_id,
                pull_fetcher=lambda _r, _n: {"head": {"sha": "aaaa111" + "0" * 33}},
                now=now,
            )
        self.assertIsNotNone(matched)
        self.assertEqual(matched["via"], "channel_self_heal")
        self.assertEqual(store.review_thread("BerriAI/litellm", 54805)["head_sha"], "aaaa111" + "0" * 33)

        # Channel fallback: empty thread, older bot review ignored, newer bot review heals.
        channel_msgs = [
            {
                "id": "1576200000000000001",
                "timestamp": iso(now - timedelta(hours=5)),
                "author": {"id": "999999999999999999", "bot": True},
                "content": "old review for #54900",
            }
        ]
        with mock.patch.object(review_job, "fetch_recent_messages", return_value=[]):
            too_old = reconcile_review_from_discord(
                self.config,
                store,
                54900,
                channel_id=channel_id,
                message_id="1576292666428109999",
                channel_messages=channel_msgs,
                created_at=now - timedelta(hours=1),
                pull_fetcher=lambda _r, _n: {"head": {"sha": "c" * 40}},
                now=now,
            )
        self.assertIsNone(too_old)

        channel_msgs.insert(
            0,
            {
                "id": "1576293900000000009",
                "timestamp": iso(now - timedelta(minutes=20)),
                "author": {"id": "999999999999999999", "bot": True},
                "content": "review for #54900: looks good!",
            },
        )
        with mock.patch.object(review_job, "fetch_recent_messages", return_value=[]):
            healed_ch = reconcile_review_from_discord(
                self.config,
                store,
                54900,
                channel_id=channel_id,
                message_id="1576292666428109999",
                channel_messages=channel_msgs,
                created_at=now - timedelta(hours=1),
                pull_fetcher=lambda _r, _n: {"head": {"sha": "c" * 40}},
                now=now,
            )
        self.assertIsNotNone(healed_ch)
        self.assertEqual(healed_ch["via"], "channel_self_heal")
        store.close()

    def test_perform_review_recovery_guard_never_double_posts(self) -> None:
        """Defense in depth: even a direct perform_review(source='recovery') checks Discord history first."""
        store = Store(self.db_path)
        now = datetime(2026, 11, 28, 21, 42, tzinfo=UTC)
        starter_id = "1576292666428104857"
        channel_id = "1391835163780186154"
        store.upsert_review_request(
            repository="BerriAI/litellm",
            number=54805,
            channel_id=channel_id,
            message_id=starter_id,
            status="pending",
            source="recovery",
            now_iso=iso(now - timedelta(hours=2)),
        )
        thread_messages = [
            {
                "id": "1576293100000000001",
                "timestamp": iso(now - timedelta(hours=1)),
                "author": {"id": "999999999999999999", "bot": True},
                "content": "looks good — clean fix and tests pass.",
            }
        ]
        with (
            mock.patch.object(review_job, "fetch_recent_messages", return_value=thread_messages),
            mock.patch.object(review_job, "fetch_pull_request", return_value={"head": {"sha": "d" * 40}}),
            mock.patch.object(review_job, "start_public_thread", return_value={"id": starter_id}),
            mock.patch.object(review_job, "run_review_session") as mock_session,
        ):
            outcome = perform_review(
                self.config,
                store,
                54805,
                channel_id=channel_id,
                message_id=starter_id,
                source="recovery",
            )
        self.assertEqual(outcome["status"], "already_reviewed")
        self.assertEqual(outcome["skip_reason"], "channel_self_heal")
        mock_session.assert_not_called()
        self.assertEqual(store.get_review_request("BerriAI/litellm", 54805, starter_id)["status"], "done")
        store.close()


class SharedAsyncLoopAndLoggingWorkerTests(unittest.TestCase):
    """Issue #3: shared persistent event loop eliminates LoggingWorker pending-task errors."""

    def tearDown(self) -> None:
        async_loop.shutdown_shared_loop()

    def test_shared_loop_preserves_contextvars_and_shuts_down_cleanly_across_threads(self) -> None:
        tag_var: contextvars.ContextVar[str] = contextvars.ContextVar("test_tag", default="unset")
        loop_ids: list[int] = []
        seen_tags: list[tuple[str, str]] = []
        errors: list[BaseException] = []

        async def _check_coro(expected: str) -> tuple[int, str]:
            await asyncio.sleep(0.01)
            return id(asyncio.get_running_loop()), tag_var.get()

        def _worker(label: str) -> None:
            token = tag_var.set(label)
            try:
                lid, got = async_loop.run_coro_sync(_check_coro(label))
                loop_ids.append(lid)
                seen_tags.append((label, got))
            except BaseException as exc:
                errors.append(exc)
            finally:
                tag_var.reset(token)

        threads = [threading.Thread(target=_worker, args=(f"worker-{i}",)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)

        self.assertEqual(errors, [])
        self.assertEqual(len(seen_tags), 6)
        for expected, got in seen_tags:
            self.assertEqual(expected, got)
        # All 6 worker threads executed on ONE persistent event loop!
        self.assertEqual(len(set(loop_ids)), 1)

        # Spawn a lingering background task (simulating litellm LoggingWorker._worker_loop)
        # and verify shutdown_shared_loop cancels/drains it with zero pending-task errors.
        async def _spawn_background_task() -> None:
            async def _forever() -> None:
                await asyncio.sleep(3600)

            asyncio.create_task(_forever())

        stderr_buf = io.StringIO()
        asyncio_logger = logging.getLogger("asyncio")
        records: list[logging.LogRecord] = []

        class _Capture(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                records.append(record)

        handler = _Capture()
        asyncio_logger.addHandler(handler)
        try:
            with redirect_stderr(stderr_buf):
                async_loop.run_coro_sync(_spawn_background_task())
                async_loop.shutdown_shared_loop()
        finally:
            asyncio_logger.removeHandler(handler)

        combined = stderr_buf.getvalue() + "\n".join(r.getMessage() for r in records)
        self.assertNotIn("Task was destroyed but it is pending", combined)

    @unittest.skipUnless(HAS_LITELLM_AND_AGENTS, "litellm/agents/opentelemetry not installed")
    def test_real_litellm_logging_worker_no_pending_task_errors(self) -> None:
        from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

        called = []

        async def _fake_log(idx: int) -> None:
            called.append(idx)

        async def _enqueue(idx: int) -> None:
            GLOBAL_LOGGING_WORKER.start()
            GLOBAL_LOGGING_WORKER.enqueue(coroutine=_fake_log(idx))
            await asyncio.sleep(0.01)

        stderr_buf = io.StringIO()
        asyncio_logger = logging.getLogger("asyncio")
        records: list[logging.LogRecord] = []

        class _Capture(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                records.append(record)

        handler = _Capture()
        asyncio_logger.addHandler(handler)
        try:
            with redirect_stderr(stderr_buf):
                threads = [
                    threading.Thread(target=lambda i=i: async_loop.run_coro_sync(_enqueue(i)))
                    for i in range(4)
                ]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=5.0)
                async_loop.shutdown_shared_loop()
        finally:
            asyncio_logger.removeHandler(handler)

        combined = stderr_buf.getvalue() + "\n".join(r.getMessage() for r in records)
        self.assertNotIn("Task was destroyed but it is pending", combined)
        self.assertEqual(sorted(called), [0, 1, 2, 3])


@unittest.skipUnless(HAS_OTEL, "opentelemetry-sdk not installed")
class LensNestingAndEngagementFlushTests(unittest.TestCase):
    """Issues #2 & #4: verified against real OpenTelemetry SDK + InMemorySpanExporter."""

    def setUp(self) -> None:
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "bot.db"
        self.config = _make_config(self.db_path)
        self.store = Store(self.db_path)

        self.exporter = InMemorySpanExporter()
        self.inner_provider = TracerProvider()
        self.inner_provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self.provider = _CountingTracerProviderWrapper(self.inner_provider)
        tracing._reset_tracing_state()
        tracing.install_tracer_provider(self.provider)

    def tearDown(self) -> None:
        async_loop.shutdown_shared_loop()
        tracing._reset_tracing_state()
        self.inner_provider.shutdown()
        self.store.close()
        self.tmp.cleanup()

    def test_pr_review_routed_message_nests_session_llm_and_review_bundle_in_single_trace(self) -> None:
        """Issue #2: routed PR review must keep all LLM & tool spans under ONE pr_review_agent trace."""
        snapshot = _make_snapshot(54805, head_sha="a" * 40)

        def fake_sdk_session(ctx: ReviewContext, prompt: str, config) -> AgentResult:
            # Simulate Runner.run executing on the shared background event loop!
            async def _run_in_shared_loop() -> None:
                # 1. Zero-arg review_bundle tool call (as invoked by Agents SDK).
                with mock.patch.object(review_agent, "_snapshot", return_value=snapshot):
                    out = await asyncio.to_thread(execute_tool, ctx, "review_bundle", {})
                parsed_out = json.loads(out)
                self.assertEqual(parsed_out["number"], 54805)

                # 2. Simulated LiteLLM acompletion LLM span inside the same async loop.
                tracer = self.inner_provider.get_tracer("openinference.instrumentation.litellm")
                with tracer.start_as_current_span("acompletion") as llm_span:
                    llm_span.set_attribute(OPENINFERENCE_SPAN_KIND_ATTR, "LLM")

            async_loop.run_coro_sync(_run_in_shared_loop())
            ctx.verdict_posted = True
            ctx.verdict = "ready"
            ctx.verdict_ready = True
            ctx.posted_ids.append("1576299999999999999")
            return AgentResult(
                text="looks good",
                verdict_posted=True,
                ready=True,
                head_sha=snapshot.head_sha,
                verdict="ready",
                posted_message_ids=("1576299999999999999",),
            )

        message = {
            "id": "1576292666428104857",
            "channel_id": "1391835163780186154",
            "guild_id": "123456789012345678",
            "author": {"id": "222000000000000001", "bot": False},
            "content": "please review https://github.com/BerriAI/litellm/pull/54805",
        }
        with (
            mock.patch.object(review_job, "acknowledge_message"),
            mock.patch.object(review_job, "start_public_thread", return_value={"id": "1576292666428104857"}),
            mock.patch.object(review_job, "fetch_recent_messages", return_value=[]),
            mock.patch.object(review_job, "post_message", return_value={"id": "1576299999999999999"}),
            mock.patch.object(review_agent, "_files", return_value=[]),
            mock.patch.object(review_agent, "_run_sdk_session", side_effect=fake_sdk_session),
        ):
            pr_review_agent.handle_routed_message(
                self.config,
                self.store,
                "1391835163780186154",
                message,
                route_info={"target": AGENT_PR_REVIEW, "reason": "explicit_pr_review", "pr_numbers": [54805]},
                compose_complete_fn=lambda _m, _msgs, **_kw: "<@222000000000000001>\n\n**#54805** - looks good.",
            )

        spans = self.exporter.get_finished_spans()
        by_name = {s.name: s for s in spans}
        for required in (
            "pr_review_agent",
            "pr_review_plan",
            "review_pr",
            "pr_review_session",
            "review_bundle",
            "acompletion",
            "pr_review_compose",
        ):
            self.assertIn(required, by_name, f"missing span {required}; got {[s.name for s in spans]}")

        # Single trace across the entire review!
        trace_ids = {_span_trace_id(s) for s in spans}
        self.assertEqual(len(trace_ids), 1, f"expected 1 trace_id, got {[(s.name, _span_trace_id(s), _parent_span_id(s)) for s in spans]}")

        # Exactly 1 root span: pr_review_agent with Discord source metadata.
        roots = [s for s in spans if _parent_span_id(s) is None]
        self.assertEqual([r.name for r in roots], [AGENT_PR_REVIEW])
        root_attrs = _span_attrs(roots[0])
        self.assertEqual(root_attrs[OPENINFERENCE_SPAN_KIND_ATTR], OPENINFERENCE_SPAN_KIND_AGENT)
        self.assertEqual(root_attrs[OPENINFERENCE_AGENT_NAME_ATTR], AGENT_PR_REVIEW)
        self.assertEqual(root_attrs[AGENT_SOURCE_TYPE_ATTR], "discord")
        self.assertEqual(
            root_attrs[AGENT_SOURCE_URL_ATTR],
            "https://discord.com/channels/123456789012345678/1391835163780186154/1576292666428104857",
        )
        self.assertTrue(root_attrs[AGENT_SOURCE_TITLE_ATTR])

        # Parent links:
        # pr_review_agent -> pr_review_plan
        # pr_review_agent -> review_pr -> pr_review_session -> (review_bundle, acompletion)
        # pr_review_agent -> pr_review_compose
        self.assertEqual(_parent_span_id(by_name["pr_review_plan"]), _span_id(roots[0]))
        self.assertEqual(_parent_span_id(by_name["review_pr"]), _span_id(roots[0]))
        self.assertEqual(_parent_span_id(by_name["pr_review_session"]), _span_id(by_name["review_pr"]))
        self.assertEqual(_parent_span_id(by_name["review_bundle"]), _span_id(by_name["pr_review_session"]))
        self.assertEqual(_parent_span_id(by_name["acompletion"]), _span_id(by_name["pr_review_session"]))
        self.assertEqual(_parent_span_id(by_name["pr_review_compose"]), _span_id(roots[0]))

        # review_bundle carries meaningful input & output (never '{}') and is a TOOL span.
        rb_attrs = _span_attrs(by_name["review_bundle"])
        self.assertEqual(rb_attrs[OPENINFERENCE_SPAN_KIND_ATTR], OPENINFERENCE_SPAN_KIND_TOOL)
        self.assertEqual(rb_attrs[OPENINFERENCE_TOOL_NAME_ATTR], "review_bundle")
        rb_in = json.loads(rb_attrs[OPENINFERENCE_INPUT_VALUE_ATTR])
        self.assertEqual(rb_in["pr_number"], 54805)
        self.assertEqual(rb_in["repository"], "BerriAI/litellm")
        rb_out = json.loads(rb_attrs[OPENINFERENCE_OUTPUT_VALUE_ATTR])
        self.assertEqual(rb_out["number"], 54805)

    def test_recover_pending_reviews_creates_nested_trace_per_pr_and_no_empty_classifier_root(self) -> None:
        """Issue #2: boot recovery must not emit an empty classifier-only pr_review_agent root,
        and each recovered PR must have its own pr_review_agent trace with nested LLM/tool spans."""
        now = datetime(2026, 11, 28, 21, 42, tzinfo=UTC)
        starter_id = "1576292666428104857"
        channel_id = "1391835163780186154"
        channel_messages = [
            {
                "id": starter_id,
                "timestamp": iso(now - timedelta(minutes=30)),
                "author": {"id": "222000000000000001", "bot": False},
                "content": (
                    "please review https://github.com/BerriAI/litellm/pull/54805 "
                    "and https://github.com/BerriAI/litellm/pull/54852"
                ),
            }
        ]

        def fake_fetch_recent(target_id: str, token: str, limit: int = 50) -> list[dict]:
            return list(channel_messages) if target_id == channel_id else []

        def fake_sdk_session(ctx: ReviewContext, prompt: str, config) -> AgentResult:
            snap = _make_snapshot(ctx.number, head_sha="e" * 40)
            ctx.snapshot = snap

            async def _do() -> None:
                await asyncio.to_thread(execute_tool, ctx, "review_bundle", {})
                tracer = self.inner_provider.get_tracer("openinference.instrumentation.litellm")
                with tracer.start_as_current_span("acompletion") as llm_span:
                    llm_span.set_attribute(OPENINFERENCE_SPAN_KIND_ATTR, "LLM")

            async_loop.run_coro_sync(_do())
            ctx.verdict_posted = True
            ctx.verdict = "ready"
            ctx.verdict_ready = True
            return AgentResult(text="looks good", verdict_posted=True, ready=True, head_sha=snap.head_sha, verdict="ready")

        spawned_threads: list[threading.Thread] = []
        real_spawn = review_job._spawn

        def track_spawn(fn):
            t = real_spawn(fn)
            spawned_threads.append(t)
            return t

        with (
            mock.patch.object(review_job, "fetch_recent_messages", side_effect=fake_fetch_recent),
            mock.patch.object(review_job, "start_public_thread", return_value={"id": starter_id}),
            mock.patch.object(review_job, "_spawn", side_effect=track_spawn),
            mock.patch.object(review_agent, "_files", return_value=[]),
            mock.patch.object(review_agent, "_run_sdk_session", side_effect=fake_sdk_session),
        ):
            queued = recover_pending_reviews(self.config, self.store, now=now)
            for t in spawned_threads:
                t.join(timeout=10.0)

        self.assertEqual(sorted(queued), [54805, 54852])
        spans = self.exporter.get_finished_spans()

        # Exactly 2 root traces (one per recovered PR) — NO empty classifier-only root trace,
        # NO orphan acompletion or review_bundle root traces!
        roots = [s for s in spans if _parent_span_id(s) is None]
        self.assertEqual(len(roots), 2, f"unexpected roots: {[r.name for r in roots]}")
        self.assertTrue(all(r.name == AGENT_PR_REVIEW for r in roots))
        self.assertEqual(len({_span_trace_id(r) for r in roots}), 2)

        for root in roots:
            tid = _span_trace_id(root)
            trace_spans = {s.name: s for s in spans if _span_trace_id(s) == tid}
            self.assertIn("pr_review_session", trace_spans)
            self.assertIn("review_bundle", trace_spans)
            self.assertIn("acompletion", trace_spans)
            self.assertEqual(_parent_span_id(trace_spans["pr_review_session"]), _span_id(root))
            self.assertEqual(_parent_span_id(trace_spans["review_bundle"]), _span_id(trace_spans["pr_review_session"]))
            self.assertEqual(_parent_span_id(trace_spans["acompletion"]), _span_id(trace_spans["pr_review_session"]))
            self.assertEqual(_span_attrs(root)[AGENT_SOURCE_TYPE_ATTR], "discord")
            self.assertIn("discord.com/channels/", _span_attrs(root)[AGENT_SOURCE_URL_ATTR])

    def test_daily_roles_emits_single_engagement_root_with_per_run_session_and_no_stub(self) -> None:
        """Goals 2 & 3: one engagement_agent root per run (no ~3ms started stub) and zero spans when skipped."""
        now = datetime(2026, 11, 28, 21, 42, tzinfo=UTC)
        seen_during_poll: dict = {}

        def slow_poll_fn(cfg, st, **_kwargs) -> RolesPollResult:
            # No stub '(started)' root span should be emitted before the run completes.
            finished_so_far = list(self.exporter.get_finished_spans())
            seen_during_poll["spans"] = finished_so_far
            return RolesPollResult(
                discovered=12,
                stored=5,
                skipped_existing=4,
                skipped_excluded=3,
                authors_evaluated=5,
                authors_matched=2,
                roles_granted=2,
            )

        result = run_daily_roles_if_due(self.config, self.store, now, poll_fn=slow_poll_fn)
        self.assertIsNotNone(result)

        start_stubs = [
            s for s in seen_during_poll["spans"]
            if _span_attrs(s).get(OPENINFERENCE_SPAN_KIND_ATTR) == OPENINFERENCE_SPAN_KIND_AGENT
            and s.name == AGENT_ENGAGEMENT
        ]
        self.assertEqual(len(start_stubs), 0)

        all_agent_spans = [
            s for s in self.exporter.get_finished_spans()
            if _span_attrs(s).get(OPENINFERENCE_SPAN_KIND_ATTR) == OPENINFERENCE_SPAN_KIND_AGENT
            and s.name == AGENT_ENGAGEMENT
        ]
        self.assertEqual(len(all_agent_spans), 1)
        completed_attrs = _span_attrs(all_agent_spans[0])
        self.assertEqual(completed_attrs["engagement.phase"], "completed")
        self.assertEqual(completed_attrs[AGENT_SOURCE_TYPE_ATTR], "discord")
        self.assertIn(AGENT_SOURCE_URL_ATTR, completed_attrs)
        self.assertEqual(completed_attrs[AGENT_SOURCE_TITLE_ATTR], "Daily contributor role match")
        sid = completed_attrs[OPENINFERENCE_SESSION_ID_ATTR]
        self.assertTrue(sid.startswith("engagement_agent:daily_roles:BerriAI/litellm:2026-11-28:"))
        self.assertGreater(len(sid), len("engagement_agent:daily_roles:BerriAI/litellm:2026-11-28:"))
        self.assertEqual(completed_attrs["engagement.prs_discovered"], 12)
        self.assertEqual(completed_attrs["engagement.roles_granted"], 2)
        self.assertGreaterEqual(self.provider.flush_calls, 1)

        # Second invocation on the same day is skipped (already completed) and emits zero spans.
        second = run_daily_roles_if_due(self.config, self.store, now, poll_fn=slow_poll_fn)
        self.assertIsNone(second)
        all_agent_spans_after = [
            s for s in self.exporter.get_finished_spans()
            if _span_attrs(s).get(OPENINFERENCE_SPAN_KIND_ATTR) == OPENINFERENCE_SPAN_KIND_AGENT
            and s.name == AGENT_ENGAGEMENT
        ]
        self.assertEqual(len(all_agent_spans_after), 1)

    def test_poll_merged_prs_emits_ingest_span_and_flushes_progressively(self) -> None:
        """Issue #4: long poll stages (ingest_merged_prs, role_matcher, grant_roles, announcement) flush progressively."""
        now = datetime(2026, 11, 28, 21, 42, tzinfo=UTC)
        res = poll_merged_prs_for_roles(
            self.config,
            self.store,
            now=now,
            search_merged_fn=lambda _r, _s, _e, _t: [],
            org_members_fetcher=lambda _org, _t: frozenset(),
            members=[],
            sleep_fn=lambda _s: None,
        )
        self.assertIsNotNone(res)
        spans = self.exporter.get_finished_spans()
        by_name = {s.name: s for s in spans}
        self.assertIn(AGENT_ENGAGEMENT, by_name)
        self.assertIn("ingest_merged_prs", by_name)
        self.assertEqual(_parent_span_id(by_name["ingest_merged_prs"]), _span_id(by_name[AGENT_ENGAGEMENT]))
        self.assertEqual(_span_attrs(by_name["ingest_merged_prs"])[OPENINFERENCE_SPAN_KIND_ATTR], OPENINFERENCE_SPAN_KIND_CHAIN)
        # Progressive flushes happened during the run (ingest, matcher, grant, announce, root exit).
        self.assertGreaterEqual(self.provider.flush_calls, 4)

    @unittest.skipUnless(HAS_LITELLM_AND_AGENTS, "litellm/agents/openinference not installed")
    def test_real_agents_sdk_and_openinference_litellm_nest_under_single_pr_review_trace(self) -> None:
        """End-to-end check with real openai-agents Runner + OpenInference LiteLLMInstrumentor."""
        import litellm
        from litellm.types.utils import Choices, Message, ModelResponse, Usage
        from openinference.instrumentation.litellm import LiteLLMInstrumentor

        instrumentor = LiteLLMInstrumentor()
        if instrumentor.is_instrumented_by_opentelemetry:
            instrumentor.uninstrument()
        snapshot = _make_snapshot(54805, head_sha="a" * 40)

        turn = {"n": 0}

        async def fake_llm_call(*args, **kwargs):
            turn["n"] += 1
            if turn["n"] == 1:
                msg = Message(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        {
                            "id": "call_rb_1",
                            "type": "function",
                            "function": {"name": "review_bundle", "arguments": "{}"},
                        }
                    ],
                )
                finish = "tool_calls"
            elif turn["n"] == 2:
                msg = Message(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        {
                            "id": "call_verdict_1",
                            "type": "function",
                            "function": {
                                "name": "submit_verdict",
                                "arguments": json.dumps({"verdict": "looks good", "findings_json": "[]"}),
                            },
                        }
                    ],
                )
                finish = "tool_calls"
            else:
                msg = Message(role="assistant", content="done")
                finish = "stop"
            return ModelResponse(
                id=f"chatcmpl-{turn['n']}",
                model="anthropic/claude-sonnet-4-6",
                choices=[Choices(index=0, message=msg, finish_reason=finish)],
                usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            )

        message = {
            "id": "1576292666428104857",
            "channel_id": "1391835163780186154",
            "guild_id": "123456789012345678",
            "author": {"id": "222000000000000001", "bot": False},
            "content": "please review https://github.com/BerriAI/litellm/pull/54805",
        }
        # Patch litellm.acompletion BEFORE instrumenting so LiteLLMInstrumentor's real
        # AsyncCompletionWrapper wraps fake_llm_call and emits genuine `acompletion` LLM spans!
        with (
            mock.patch.object(litellm, "acompletion", side_effect=fake_llm_call),
            mock.patch.object(review_job, "acknowledge_message"),
            mock.patch.object(review_job, "start_public_thread", return_value={"id": "1576292666428104857"}),
            mock.patch.object(review_job, "fetch_recent_messages", return_value=[]),
            mock.patch.object(review_agent, "_snapshot", return_value=snapshot),
            mock.patch.object(review_agent, "_files", return_value=[]),
            mock.patch.object(review_agent, "post_message", return_value={"id": "1576299999999999999"}),
            mock.patch.object(review_agent, "_capable_model", return_value="anthropic/claude-sonnet-4-6"),
            mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}),
        ):
            instrumentor.instrument(tracer_provider=self.inner_provider)
            try:
                pr_review_agent.handle_routed_message(
                    self.config,
                    self.store,
                    "1391835163780186154",
                    message,
                    route_info={"target": AGENT_PR_REVIEW, "reason": "explicit_pr_review", "pr_numbers": [54805]},
                    compose_complete_fn=lambda _m, _msgs, **_kw: "<@222000000000000001>\n\n**#54805** - looks good.",
                )
            finally:
                if instrumentor.is_instrumented_by_opentelemetry:
                    instrumentor.uninstrument()

        spans = self.exporter.get_finished_spans()
        trace_ids = {_span_trace_id(s) for s in spans}
        self.assertEqual(
            len(trace_ids),
            1,
            f"expected ONE trace across real SDK + LiteLLMInstrumentor, got {[(s.name, hex(_span_trace_id(s)), _parent_span_id(s)) for s in spans]}",
        )
        roots = [s for s in spans if _parent_span_id(s) is None]
        self.assertEqual([r.name for r in roots], [AGENT_PR_REVIEW])
        names = [s.name for s in spans]
        for expected_span in ("pr_review_plan", "review_pr", "pr_review_session", "review_bundle", "submit_verdict", "pr_review_compose"):
            self.assertIn(expected_span, names)
        llm_spans = [s for s in spans if _span_attrs(s).get(OPENINFERENCE_SPAN_KIND_ATTR) == "LLM"]
        self.assertGreaterEqual(len(llm_spans), 2, f"expected real LLM spans; got {names}")
        session_span = next(s for s in spans if s.name == "pr_review_session")
        review_pr_span = next(s for s in spans if s.name == "review_pr")
        self.assertEqual(_parent_span_id(review_pr_span), _span_id(roots[0]))
        self.assertEqual(_parent_span_id(session_span), _span_id(review_pr_span))
        for llm_span in llm_spans:
            self.assertEqual(_span_trace_id(llm_span), _span_trace_id(roots[0]))
            self.assertEqual(_parent_span_id(llm_span), _span_id(session_span))
        rb_span = next(s for s in spans if s.name == "review_bundle")
        self.assertEqual(_parent_span_id(rb_span), _span_id(session_span))
        rb_in = json.loads(_span_attrs(rb_span)[OPENINFERENCE_INPUT_VALUE_ATTR])
        self.assertEqual(rb_in["pr_number"], 54805)
        self.assertNotEqual(_span_attrs(rb_span)[OPENINFERENCE_INPUT_VALUE_ATTR], "{}")
        self.assertTrue(_span_attrs(rb_span)[OPENINFERENCE_OUTPUT_VALUE_ATTR])


if __name__ == "__main__":
    unittest.main()
