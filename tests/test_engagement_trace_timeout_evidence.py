"""Tests for engagement_agent root span export on timeout/error, nested litellm.responses
LLM spans under match_contributor, incremental poll windowing + resume, and requiring
Discord message-based evidence for LLM contributor matches (without revoking existing grants).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from datetime import datetime, timedelta
from unittest import mock

from contributor_bot.config import Config, get_config
from contributor_bot.matcher import (
    DiscordMemberInfo,
    match_community_contributors_with_diagnostics,
)
from contributor_bot.roles_sync import (
    POLL_INGEST_WORKERS,
    POLL_INITIAL_LOOKBACK_HOURS,
    POLL_OVERLAP_MINUTES,
    ROLES_DAILY_TIMEOUT_RETRY_SECONDS,
    _compute_poll_search_window,
    _iter_poll_search_chunks,
    poll_merged_prs_for_roles,
    reset_roles_daily_scheduler_state,
    run_daily_roles_if_due,
)
from contributor_bot.schedule import UTC
from contributor_bot.store import Store
from contributor_bot.tracing import (
    AGENT_ENGAGEMENT,
    OPENINFERENCE_SPAN_KIND_AGENT,
    OPENINFERENCE_SPAN_KIND_ATTR,
    OPENINFERENCE_SPAN_KIND_CHAIN,
    OPENINFERENCE_SPAN_KIND_LLM,
    _reset_tracing_state,
    _RetryingSpanExporter,
    agent_span,
    child_span,
    install_tracer_provider,
)

try:
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from opentelemetry.trace import StatusCode

    _HAS_OTEL_SDK = True
except ImportError:
    _HAS_OTEL_SDK = False

try:
    from openinference.instrumentation.litellm import LiteLLMInstrumentor as _RealLiteLLMInstrumentor
    import litellm as _real_litellm  # noqa: F401

    _HAS_OPENINFERENCE_LITELLM = True
except ImportError:
    _RealLiteLLMInstrumentor = None
    _HAS_OPENINFERENCE_LITELLM = False


def _roles_config(tmp_dir: str, **extra: str) -> Config:
    env = {
        "DISCORD_BOT_TOKEN": "bot-tok",
        "DISCORD_GUILD_ID": "300000000000000001",
        "ANNOUNCEMENTS_CHANNEL_ID": "300000000000000002",
        "OSS_CONTRIBUTIONS_CHANNEL_ID": "300000000000000003",
        "GITHUB_TOKEN": "ghp-test",
        "GITHUB_REPOSITORY": "BerriAI/litellm",
        "CONTRIBUTOR_ROLES_ENABLED": "true",
        "ROLE_CONTRIBUTOR_ID": "400000000000000001",
        "ROLE_OSS_CHAMPION_ID": "400000000000000002",
        "ROLE_AGENT_BUILDER_ID": "400000000000000003",
        "ROLE_PROVIDER_WIZARD_ID": "400000000000000004",
        "ROLES_DB_PATH": f"{tmp_dir}/roles.sqlite3",
        "ROLES_DAILY_TIME": "09:00",
        "MERGED_TIMEZONE": "UTC",
        "MATCH_MODEL": "anthropic/claude-sonnet-4-5",
    }
    env.update(extra)
    return get_config(env)


def _member(
    uid: str,
    username: str,
    global_name: str = "",
    *,
    role_ids: tuple[str, ...] = (),
) -> DiscordMemberInfo:
    return DiscordMemberInfo(
        discord_id=uid,
        username=username,
        global_name=global_name or username,
        role_ids=role_ids,
    )


def _gql_nodes(nodes_by_login: dict[str, dict]):
    def _caller(_token, query, variables):
        if "BatchProfiles" not in query:
            return {"data": {}}
        data = {}
        for k, login in (variables or {}).items():
            idx = k[1:]
            data[f"u{idx}"] = nodes_by_login.get(login)
        return {"data": data}

    return _caller


class RetryingSpanExporterTests(unittest.TestCase):
    def test_retrying_span_exporter_recovers_after_transient_failure_and_exception(self):
        class _Result:
            def __init__(self, name: str) -> None:
                self.name = name

        calls = []
        sleeps = []

        class _FlakyExporter:
            def export(self, spans):
                calls.append(len(spans))
                if len(calls) == 1:
                    raise ConnectionResetError("stale keep-alive")
                if len(calls) == 2:
                    return _Result("FAILURE")
                return _Result("SUCCESS")

            def force_flush(self, timeout_millis: int = 30_000):
                return True

            def shutdown(self):
                return None

        retrying = _RetryingSpanExporter(_FlakyExporter(), max_retries=2, sleep_fn=sleeps.append)
        res = retrying.export([types.SimpleNamespace(name="engagement_agent")])
        self.assertEqual(res.name, "SUCCESS")
        self.assertEqual(len(calls), 3)
        self.assertEqual(len(sleeps), 2)

    def test_timeout_path_ends_and_flushes_engagement_root_span_offline_without_otel_sdk(self):
        import contextvars
        from contextlib import contextmanager

        active_span: contextvars.ContextVar = contextvars.ContextVar("_offline_active_span", default=None)

        class _Span:
            def __init__(self, name: str, parent=None) -> None:
                self.name = name
                self.parent = parent
                self.attributes: dict[str, object] = {}
                self.ended = False

            def set_attribute(self, k: str, v: object) -> None:
                self.attributes[k] = v

            def add_event(self, _n: str, _a=None) -> None:
                pass

            def record_exception(self, _e) -> None:
                pass

            def set_status(self, _s) -> None:
                pass

        recorded: list[_Span] = []

        class _Tracer:
            @contextmanager
            def start_as_current_span(self, name: str):
                sp = _Span(name, parent=active_span.get())
                recorded.append(sp)
                tok = active_span.set(sp)
                try:
                    yield sp
                finally:
                    sp.ended = True
                    active_span.reset(tok)

        class _Provider:
            def __init__(self) -> None:
                self.flushes = 0

            def get_tracer(self, _name: str):
                return _Tracer()

            def force_flush(self, timeout_millis: int = 5000):
                self.flushes += 1
                return True

        tmp = tempfile.TemporaryDirectory()
        store = None
        try:
            cfg = _roles_config(tmp.name)
            store = Store(cfg.roles_db_path)
            reset_roles_daily_scheduler_state()
            _reset_tracing_state()
            prov = _Provider()
            install_tracer_provider(prov, instrument_litellm=False)

            now = datetime(2026, 11, 28, 22, 18, tzinfo=UTC)
            pulls = {
                n: {
                    "number": n,
                    "title": f"PR {n}",
                    "merged": True,
                    "merged_at": (now - timedelta(hours=2)).isoformat(),
                    "author_association": "CONTRIBUTOR",
                    "user": {"login": f"u-{n}", "id": 700 + n, "type": "User"},
                    "labels": [],
                }
                for n in (11, 12, 13)
            }
            res = run_daily_roles_if_due(
                cfg,
                store,
                now,
                force=True,
                search_merged_fn=lambda _r, _s, _e, _t: list(pulls.values()),
                pull_fetcher=lambda _r, num, _t: pulls[num],
                files_fetcher=lambda _r, _num, _t: ["README.md"],
                count_fetcher=lambda _r, _login, _t: 1,
                org_members_fetcher=lambda _org, _t: frozenset(),
                members=[],
                max_pulls=1,
            )
            self.assertIsNotNone(res)
            self.assertTrue(res.timed_out)
            self.assertGreaterEqual(prov.flushes, 1)

            ingest = [s for s in recorded if s.name == "ingest_merged_prs"][0]
            root = ingest.parent
            self.assertIsNotNone(root)
            self.assertEqual(root.name, AGENT_ENGAGEMENT)
            self.assertEqual(root.attributes[OPENINFERENCE_SPAN_KIND_ATTR], OPENINFERENCE_SPAN_KIND_AGENT)
            self.assertTrue(root.ended)
            self.assertEqual(root.attributes["engagement.phase"], "incomplete")
            self.assertIs(root.attributes["engagement.timed_out"], True)
            for child_name in ("role_matcher", "grant_roles", "announcement_decision", "run_summary"):
                child = [s for s in recorded if s.name == child_name][0]
                self.assertIs(child.parent, root)
                self.assertTrue(child.ended)
        finally:
            _reset_tracing_state()
            reset_roles_daily_scheduler_state()
            if store is not None:
                store.close()
            tmp.cleanup()


@unittest.skipUnless(_HAS_OTEL_SDK, "opentelemetry-sdk not installed")
class EngagementRootSpanAndNestedLLMTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.config = _roles_config(self.temp.name)
        self.store = Store(self.config.roles_db_path)
        reset_roles_daily_scheduler_state()
        _reset_tracing_state()
        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider()
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        install_tracer_provider(self.provider, instrument_litellm=False)

    def tearDown(self) -> None:
        _reset_tracing_state()
        reset_roles_daily_scheduler_state()
        self.store.close()
        self.temp.cleanup()

    def test_daily_roles_timeout_path_ends_and_exports_root_engagement_agent_span(self):
        now = datetime(2026, 11, 28, 22, 18, tzinfo=UTC)
        pulls = {
            101: {
                "number": 101,
                "title": "PR 101",
                "merged": True,
                "merged_at": "2026-11-28T10:00:00Z",
                "author_association": "CONTRIBUTOR",
                "user": {"login": "dev-one", "id": 1001, "type": "User"},
                "labels": [],
            },
            102: {
                "number": 102,
                "title": "PR 102",
                "merged": True,
                "merged_at": "2026-11-28T11:00:00Z",
                "author_association": "CONTRIBUTOR",
                "user": {"login": "dev-two", "id": 1002, "type": "User"},
                "labels": [],
            },
            103: {
                "number": 103,
                "title": "PR 103",
                "merged": True,
                "merged_at": "2026-11-28T12:00:00Z",
                "author_association": "CONTRIBUTOR",
                "user": {"login": "dev-three", "id": 1003, "type": "User"},
                "labels": [],
            },
        }
        flush_calls = []
        orig_flush = self.provider.force_flush

        def _counting_flush(*args, **kwargs):
            flush_calls.append((args, kwargs))
            return orig_flush(*args, **kwargs)

        with (
            mock.patch.object(self.provider, "force_flush", side_effect=_counting_flush),
            mock.patch("contributor_bot.rewards.add_member_role"),
            mock.patch("contributor_bot.rewards.post_message", return_value={"id": "m1"}),
        ):
            res = run_daily_roles_if_due(
                self.config,
                self.store,
                now,
                force=True,
                search_merged_fn=lambda _r, _s, _e, _t: list(pulls.values()),
                pull_fetcher=lambda _r, num, _t: pulls[num],
                files_fetcher=lambda _r, _num, _t: ["README.md"],
                count_fetcher=lambda _r, _login, _t: 1,
                org_members_fetcher=lambda _org, _t: frozenset(),
                members=[_member("500000000000000001", "dev-one", "Dev One")],
                github_getter=lambda _u, _t, **_kw: {},
                graphql_caller=lambda _t, _q, _v: {"data": {}},
                max_pulls=1,
                sleep_fn=lambda _s: None,
            )

        self.assertIsNotNone(res)
        self.assertTrue(res.timed_out)
        self.assertEqual(res.stored, 1)
        self.assertGreaterEqual(len(flush_calls), 1)

        spans = self.exporter.get_finished_spans()
        by_name = {}
        for s in spans:
            by_name.setdefault(s.name, []).append(s)

        # Find the main daily run's root engagement_agent span (not the brief started span).
        ingest_span = by_name["ingest_merged_prs"][0]
        main_roots = [
            s for s in by_name[AGENT_ENGAGEMENT]
            if s.context.trace_id == ingest_span.context.trace_id
        ]
        self.assertEqual(len(main_roots), 1, "Root engagement_agent span must end and export on timeout")
        root = main_roots[0]
        self.assertIsNone(root.parent)
        self.assertEqual(root.attributes[OPENINFERENCE_SPAN_KIND_ATTR], OPENINFERENCE_SPAN_KIND_AGENT)
        self.assertEqual(root.attributes["engagement.phase"], "incomplete")
        self.assertIs(root.attributes["engagement.timed_out"], True)
        self.assertEqual(root.attributes["engagement.prs_discovered"], 3)
        self.assertEqual(root.attributes["engagement.prs_stored"], 1)

        # Every step span is a direct child of the exported root engagement_agent span.
        for child_name in ("ingest_merged_prs", "role_matcher", "grant_roles", "announcement_decision", "run_summary"):
            self.assertIn(child_name, by_name, f"Missing expected span {child_name}")
            child = by_name[child_name][0]
            self.assertEqual(child.context.trace_id, root.context.trace_id)
            self.assertEqual(child.parent.span_id, root.context.span_id)

    def test_daily_roles_exception_path_ends_records_error_and_exports_root_agent_span(self):
        now = datetime(2026, 11, 28, 22, 18, tzinfo=UTC)

        def exploding_search(_r, _s, _e, _t):
            raise RuntimeError("unexpected github parser crash")

        with self.assertRaisesRegex(RuntimeError, "unexpected github parser crash"):
            run_daily_roles_if_due(
                self.config,
                self.store,
                now,
                force=True,
                search_merged_fn=exploding_search,
                org_members_fetcher=lambda _org, _t: frozenset(),
            )

        spans = self.exporter.get_finished_spans()
        ingest_spans = [s for s in spans if s.name == "ingest_merged_prs"]
        self.assertEqual(len(ingest_spans), 1)
        main_roots = [
            s for s in spans
            if s.name == AGENT_ENGAGEMENT and s.context.trace_id == ingest_spans[0].context.trace_id
        ]
        self.assertEqual(len(main_roots), 1)
        root = main_roots[0]
        self.assertEqual(root.status.status_code, StatusCode.ERROR)
        self.assertEqual(root.attributes["engagement.phase"], "error")
        self.assertEqual(root.attributes["engagement.error_type"], "RuntimeError")

    def test_poll_direct_exception_marks_root_agent_span_error_via_exitstack(self):
        now = datetime(2026, 11, 28, 22, 18, tzinfo=UTC)
        with self.assertRaisesRegex(ValueError, "direct poll failure"):
            poll_merged_prs_for_roles(
                self.config,
                self.store,
                now=now,
                search_merged_fn=lambda _r, _s, _e, _t: (_ for _ in ()).throw(ValueError("direct poll failure")),
                org_members_fetcher=lambda _org, _t: frozenset(),
            )
        spans = self.exporter.get_finished_spans()
        roots = [
            s for s in spans
            if s.name == AGENT_ENGAGEMENT and s.attributes.get(OPENINFERENCE_SPAN_KIND_ATTR) == OPENINFERENCE_SPAN_KIND_AGENT
        ]
        self.assertEqual(len(roots), 1)
        self.assertEqual(roots[0].status.status_code, StatusCode.ERROR)

    def test_uninstrumented_litellm_responses_emits_llm_spans_as_children_of_match_contributor(self):
        now = datetime(2026, 11, 28, 22, 18, tzinfo=UTC)
        members = [
            _member("600000000000000001", "alex_dev", "Alex Rivera"),
            _member("600000000000000002", "priya_ops", "Priya Nair"),
        ]
        groups = [
            {"login": "alex-builds", "user_id": 2001, "pulls": [{"number": 501, "title": "fix a"}]},
            {"login": "priya-ships", "user_id": 2002, "pulls": [{"number": 502, "title": "fix b"}]},
        ]
        self.store.save_member_identity_note(
            "600000000000000001",
            inferred_github_login="alex-builds",
            confidence=0.65,
            evidence=["discussed fix a in #contributors"],
            message_links=["https://discord.com/channels/300000000000000001/1/1001"],
            updated_at=now.isoformat(),
        )
        gql = _gql_nodes({
            "alex-builds": {
                "login": "alex-builds", "name": "Alex Rivera", "bio": "backend", "company": "Acme",
                "email": "", "twitterUsername": None, "websiteUrl": None,
                "socialAccounts": {"nodes": []}, "profileRepo": None,
            },
            "priya-ships": {
                "login": "priya-ships", "name": "Priya Nair", "bio": "infra", "company": "Beta",
                "email": "", "twitterUsername": None, "websiteUrl": None,
                "socialAccounts": {"nodes": []}, "profileRepo": None,
            },
        })

        # Uninstrumented fake litellm.responses (does NOT emit its own span!).
        def plain_responses(**kwargs):
            inp = str(kwargs.get("input") or "")
            if "alex-builds" in inp:
                args = {
                    "discord_id": "600000000000000001",
                    "confidence": 0.93,
                    "reason": "name and Discord message evidence match",
                    "evidence": ["full_name:Alex Rivera", "message_evidence:discussed fix a"],
                }
            else:
                args = {
                    "discord_id": None,
                    "confidence": 0.1,
                    "reason": "no Discord message evidence",
                    "evidence": [],
                }
            return {
                "id": "resp_plain",
                "output": [
                    {
                        "type": "function_call",
                        "call_id": "call_dec",
                        "name": "submit_match_decision",
                        "arguments": json.dumps(args),
                    }
                ],
                "usage": {"input_tokens": 320, "output_tokens": 45, "total_tokens": 365},
            }

        fake_litellm = types.ModuleType("litellm")
        fake_litellm.responses = plain_responses

        with (
            mock.patch.dict(sys.modules, {"litellm": fake_litellm}),
            mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}),
        ):
            matched, skipped, _details, _diag = match_community_contributors_with_diagnostics(
                groups,
                self.config,
                self.store,
                now=now,
                members=members,
                graphql_caller=gql,
            )

        self.assertEqual([m["login"] for m in matched], ["alex-builds"])
        self.assertEqual(skipped, 1)

        spans = self.exporter.get_finished_spans()
        roots = [s for s in spans if s.attributes.get(OPENINFERENCE_SPAN_KIND_ATTR) == OPENINFERENCE_SPAN_KIND_AGENT]
        self.assertEqual(len(roots), 1)
        root = roots[0]

        mc_spans = [
            s for s in spans
            if s.name == "match_contributor" and s.attributes.get(OPENINFERENCE_SPAN_KIND_ATTR) == OPENINFERENCE_SPAN_KIND_CHAIN
        ]
        self.assertEqual(len(mc_spans), 2)
        mc_ids = {s.context.span_id for s in mc_spans}

        llm_spans = [s for s in spans if s.attributes.get(OPENINFERENCE_SPAN_KIND_ATTR) == OPENINFERENCE_SPAN_KIND_LLM]
        self.assertEqual(len(llm_spans), 2)
        for lspan in llm_spans:
            self.assertEqual(lspan.context.trace_id, root.context.trace_id)
            self.assertIn(lspan.parent.span_id, mc_ids)
            self.assertEqual(lspan.attributes["llm.model_name"], "anthropic/claude-sonnet-4-5")
            self.assertEqual(lspan.attributes["llm.token_count.prompt"], 320)
            self.assertEqual(lspan.attributes["llm.token_count.completion"], 45)
            self.assertEqual(lspan.attributes["llm.token_count.total"], 365)
            self.assertTrue(str(lspan.attributes.get("session.id") or "").startswith(f"{AGENT_ENGAGEMENT}:"))

    @unittest.skipUnless(_HAS_OPENINFERENCE_LITELLM, "openinference-instrumentation-litellm not installed")
    def test_litellm_instrumentor_rebinds_stale_provider_and_emits_single_nested_llm_span(self):
        from concurrent.futures import ThreadPoolExecutor
        from contributor_bot.review_llm import responses_litellm
        from contributor_bot.tracing import submit_with_context

        # Simulate LiteLLMInstrumentor previously bound to a stale TracerProvider.
        stale_exporter = InMemorySpanExporter()
        stale_provider = TracerProvider()
        stale_provider.add_span_processor(SimpleSpanProcessor(stale_exporter))
        install_tracer_provider(stale_provider, instrument_litellm=True)

        # Now install a fresh TracerProvider — _instrument_litellm must rebind LiteLLMInstrumentor!
        fresh_exporter = InMemorySpanExporter()
        fresh_provider = TracerProvider()
        fresh_provider.add_span_processor(SimpleSpanProcessor(fresh_exporter))
        install_tracer_provider(fresh_provider, instrument_litellm=True)

        orig_fn = _RealLiteLLMInstrumentor.original_litellm_funcs["responses"]
        try:
            _RealLiteLLMInstrumentor.original_litellm_funcs["responses"] = lambda **kw: {
                "id": "resp_rebound",
                "output": [
                    {
                        "type": "function_call",
                        "call_id": "c1",
                        "name": "submit_match_decision",
                        "arguments": json.dumps({"discord_id": None, "confidence": 0.0, "reason": "none", "evidence": []}),
                    }
                ],
            }
            with agent_span(AGENT_ENGAGEMENT, session_id="engagement_agent:test:rebind"):
                with child_span("role_matcher"):
                    def _worker():
                        with child_span("match_contributor"):
                            return responses_litellm("anthropic/claude-sonnet-4-5", "hi", instructions="sys")

                    with ThreadPoolExecutor(max_workers=2) as pool:
                        submit_with_context(pool, _worker).result()
        finally:
            _RealLiteLLMInstrumentor.original_litellm_funcs["responses"] = orig_fn
            try:
                _RealLiteLLMInstrumentor().uninstrument()
            except Exception:
                pass

        self.assertEqual(list(stale_exporter.get_finished_spans()), [])
        spans = fresh_exporter.get_finished_spans()
        mc_spans = [s for s in spans if s.name == "match_contributor"]
        llm_spans = [s for s in spans if s.attributes.get(OPENINFERENCE_SPAN_KIND_ATTR) == OPENINFERENCE_SPAN_KIND_LLM]
        self.assertEqual(len(mc_spans), 1)
        self.assertEqual(len(llm_spans), 1, "Must emit exactly one LLM span (no duplicates)")
        self.assertEqual(llm_spans[0].parent.span_id, mc_spans[0].context.span_id)
        self.assertEqual(llm_spans[0].context.trace_id, mc_spans[0].context.trace_id)


class IncrementalWindowingAndConcurrencyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.config = _roles_config(self.temp.name)
        self.store = Store(self.config.roles_db_path)
        reset_roles_daily_scheduler_state()

    def tearDown(self) -> None:
        reset_roles_daily_scheduler_state()
        self.store.close()
        self.temp.cleanup()

    def test_compute_poll_search_window_priority_and_chunking(self):
        now = datetime(2026, 11, 28, 22, 18, tzinfo=UTC)
        repo = self.config.github_repository

        # 1) Cold start (no checkpoint, no stored PRs) -> 24h initial lookback (1 chunk).
        start, src = _compute_poll_search_window(self.store, repo, now)
        self.assertEqual(src, "initial_24h")
        self.assertEqual(start, now - timedelta(hours=POLL_INITIAL_LOOKBACK_HOURS))
        self.assertEqual(len(_iter_poll_search_chunks(start, now)), 1)

        # 2) Stored PR within 7 days (no checkpoint) -> resume from latest stored PR - overlap.
        latest_ts = datetime(2026, 11, 25, 12, 0, tzinfo=UTC)
        self.store.upsert_pull(
            repository=repo,
            number=9001,
            github_user_id=777,
            github_login="prior-dev",
            merged_at=latest_ts.isoformat(),
            title="prior pr",
            labels=[],
            files=[],
        )
        start2, src2 = _compute_poll_search_window(self.store, repo, now)
        self.assertEqual(src2, "latest_stored_pr")
        self.assertEqual(start2, latest_ts - timedelta(minutes=POLL_OVERLAP_MINUTES))
        chunks2 = _iter_poll_search_chunks(start2, now)
        self.assertEqual(len(chunks2), 2)
        self.assertEqual(chunks2[0][0], start2)
        self.assertEqual(chunks2[-1][1], now)

        # 3) Saved checkpoint takes priority -> normal daily 24h run is a single chunk.
        ckpt_ts = now - timedelta(hours=24)
        self.store.set_roles_meta(f"last_merged_checkpoint:{repo.lower()}", ckpt_ts.isoformat(), now.isoformat())
        start3, src3 = _compute_poll_search_window(self.store, repo, now)
        self.assertEqual(src3, "checkpoint")
        self.assertEqual(start3, ckpt_ts - timedelta(minutes=POLL_OVERLAP_MINUTES))
        self.assertEqual(len(_iter_poll_search_chunks(start3, now)), 1)

    def test_timeout_resume_skips_already_stored_prs_and_respects_timeout_cooldown(self):
        now = datetime(2026, 11, 28, 22, 18, tzinfo=UTC)
        pulls = {
            n: {
                "number": n,
                "title": f"PR {n}",
                "merged": True,
                "merged_at": (now - timedelta(hours=10 - i)).isoformat(),
                "author_association": "CONTRIBUTOR",
                "user": {"login": f"contrib-{n}", "id": 5000 + n, "type": "User"},
                "labels": [],
            }
            for i, n in enumerate((201, 202, 203, 204, 205))
        }
        fetched_prs: list[int] = []
        fake_clock = {"t": 1000.0}

        def fetch_pr(_repo, num, _tok):
            fetched_prs.append(num)
            return pulls[num]

        with (
            mock.patch("contributor_bot.rewards.add_member_role"),
            mock.patch("contributor_bot.rewards.post_message", return_value={"id": "m1"}),
        ):
            # Run 1: hits max_pulls=2 -> stores 201 & 202 (oldest first), timed_out=True.
            r1 = run_daily_roles_if_due(
                self.config,
                self.store,
                now,
                clock=lambda: fake_clock["t"],
                search_merged_fn=lambda _r, _s, _e, _t: list(pulls.values()),
                pull_fetcher=fetch_pr,
                files_fetcher=lambda _r, _num, _t: ["README.md"],
                count_fetcher=lambda _r, _login, _t: 1,
                org_members_fetcher=lambda _org, _t: frozenset(),
                members=[],
                max_pulls=2,
            )
            self.assertIsNotNone(r1)
            self.assertTrue(r1.timed_out)
            self.assertEqual(r1.stored, 2)
            self.assertEqual(sorted(fetched_prs), [201, 202])

            # Immediate retry before cooldown expires must be skipped (don't spam GitHub!).
            r_cooldown = run_daily_roles_if_due(
                self.config,
                self.store,
                now + timedelta(seconds=30),
                clock=lambda: fake_clock["t"] + 30.0,
                search_merged_fn=lambda _r, _s, _e, _t: (_ for _ in ()).throw(AssertionError("should not search during cooldown")),
                org_members_fetcher=lambda _org, _t: frozenset(),
                members=[],
            )
            self.assertIsNone(r_cooldown)

            # Run 2 after cooldown: skips 201 & 202 (0 duplicate GETs!), ingests 203..205, completes!
            fetched_prs.clear()
            fake_clock["t"] += ROLES_DAILY_TIMEOUT_RETRY_SECONDS + 5.0
            r2 = run_daily_roles_if_due(
                self.config,
                self.store,
                now + timedelta(seconds=130),
                clock=lambda: fake_clock["t"],
                search_merged_fn=lambda _r, _s, _e, _t: list(pulls.values()),
                pull_fetcher=fetch_pr,
                files_fetcher=lambda _r, _num, _t: ["README.md"],
                count_fetcher=lambda _r, _login, _t: 1,
                org_members_fetcher=lambda _org, _t: frozenset(),
                members=[],
                max_pulls=10,
            )
            self.assertIsNotNone(r2)
            self.assertFalse(r2.timed_out)
            self.assertEqual(r2.skipped_existing, 2)
            self.assertEqual(r2.stored, 3)
            self.assertEqual(sorted(fetched_prs), [203, 204, 205])
            self.assertIsNotNone(self.store.get_roles_meta("last_merged_checkpoint:berriai/litellm"))
            self.assertIsNotNone(self.store.roles_day_info("BerriAI/litellm", now.date().isoformat()))

    def test_poll_ingests_prs_with_bounded_concurrency(self):
        now = datetime(2026, 11, 28, 22, 18, tzinfo=UTC)
        pulls = {
            n: {
                "number": n,
                "title": f"PR {n}",
                "merged": True,
                "merged_at": (now - timedelta(minutes=20 - i)).isoformat(),
                "author_association": "CONTRIBUTOR",
                "user": {"login": f"par-user-{n}", "id": 6000 + n, "type": "User"},
                "labels": [],
            }
            for i, n in enumerate(range(301, 309))
        }
        lock = threading.Lock()
        in_flight = {"cur": 0, "max": 0}

        def concurrent_pull_fetch(_repo, num, _tok):
            with lock:
                in_flight["cur"] += 1
                in_flight["max"] = max(in_flight["max"], in_flight["cur"])
            time.sleep(0.03)
            with lock:
                in_flight["cur"] -= 1
            return pulls[num]

        res = poll_merged_prs_for_roles(
            self.config,
            self.store,
            now=now,
            search_merged_fn=lambda _r, _s, _e, _t: list(pulls.values()),
            pull_fetcher=concurrent_pull_fetch,
            files_fetcher=lambda _r, _num, _t: ["README.md"],
            count_fetcher=lambda _r, _login, _t: 1,
            org_members_fetcher=lambda _org, _t: frozenset(),
            members=[],
        )
        self.assertIsNotNone(res)
        self.assertEqual(res.stored, 8)
        self.assertGreater(in_flight["max"], 1, "Expected concurrent PR fetches")
        self.assertLessEqual(in_flight["max"], POLL_INGEST_WORKERS)


class LLMMessageEvidenceRuleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.config = _roles_config(self.temp.name)
        self.store = Store(self.config.roles_db_path)

    def tearDown(self) -> None:
        self.store.close()
        self.temp.cleanup()

    def test_sandy_sachin7_profile_and_twitter_llm_match_without_message_evidence_is_blocked(self):
        now = datetime(2026, 11, 28, 22, 18, tzinfo=UTC)
        members = [_member("700000000000000001", "sachin_twit", "Sachin Sharma")]
        group = [{"login": "sandy-sachin7", "user_id": 8801, "pulls": [{"number": 8801, "title": "add provider"}]}]
        gql = _gql_nodes({
            "sandy-sachin7": {
                "login": "sandy-sachin7",
                "name": "Sachin Sharma",
                "bio": "ML engineer",
                "company": "",
                "email": "",
                "twitterUsername": "sachin_twit",
                "websiteUrl": None,
                "socialAccounts": {"nodes": []},
                "profileRepo": None,
            }
        })

        def llm_high_conf_profile_only(_model, _messages):
            return json.dumps({
                "discord_id": "700000000000000001",
                "confidence": 0.92,
                "reason": "name similarity and matching Twitter handle",
                "evidence": ["name matches Sachin Sharma", "twitter matches sachin_twit"],
            })

        matched, skipped, details, diag = match_community_contributors_with_diagnostics(
            group,
            self.config,
            self.store,
            now=now,
            members=members,
            graphql_caller=gql,
            llm_complete=llm_high_conf_profile_only,
        )
        self.assertEqual(matched, [])
        self.assertEqual(skipped, 1)
        self.assertEqual(details, [])
        self.assertEqual(dict(diag.skip_reasons), {"llm_no_message_evidence": 1})
        self.assertIsNone(self.store.get_confirmed_match("sandy-sachin7"))
        # Must NOT be negative-cached (pending evidence, so future Discord message immediately unlocks matching).
        self.assertIsNone(self.store.get_match_attempt("sandy-sachin7"))

        # Once the member has Discord message evidence, the same LLM match succeeds!
        self.store.save_member_identity_note(
            "700000000000000001",
            inferred_github_login="sandy-sachin7",
            confidence=0.65,
            evidence=["discussed add provider PR in #contributors"],
            message_links=["https://discord.com/channels/300000000000000001/1/8801"],
            updated_at=now.isoformat(),
        )
        matched2, skipped2, details2, _diag2 = match_community_contributors_with_diagnostics(
            group,
            self.config,
            self.store,
            now=now,
            members=members,
            graphql_caller=gql,
            llm_complete=llm_high_conf_profile_only,
        )
        self.assertEqual(len(matched2), 1)
        self.assertEqual(matched2[0]["login"], "sandy-sachin7")
        self.assertEqual(matched2[0]["discord_id"], "700000000000000001")
        self.assertEqual(matched2[0]["match_method"], "llm")
        self.assertEqual(skipped2, 0)
        self.assertEqual(len(details2), 1)

    def test_existing_llm_grants_without_message_evidence_are_not_revoked(self):
        now = datetime(2026, 11, 28, 22, 18, tzinfo=UTC)
        # Pre-existing confirmed LLM grant (e.g. granted earlier before the rule change).
        self.store.save_confirmed_match(
            "legacy-llm-user",
            "700000000000000099",
            method="llm",
            confidence=0.92,
            matched_at=(now - timedelta(days=1)).isoformat(),
            github_user_id=9901,
        )
        self.store.record_grant(
            "700000000000000099",
            "contributor",
            "Contributor",
            (now - timedelta(days=1)).isoformat(),
        )
        self.store.mark_grants_announced("700000000000000099", ["contributor"], (now - timedelta(days=1)).isoformat())
        members = [_member("700000000000000099", "legacy_user", "Legacy User")]

        with (
            mock.patch("contributor_bot.rewards.remove_member_role") as remove_role,
            mock.patch("contributor_bot.rewards.add_member_role"),
        ):
            res = poll_merged_prs_for_roles(
                self.config,
                self.store,
                now=now,
                search_merged_fn=lambda _r, _s, _e, _t: [],
                count_fetcher=lambda _r, _login, _t: 1,
                org_members_fetcher=lambda _org, _t: frozenset(),
                members=members,
            )

        self.assertIsNotNone(res)
        remove_role.assert_not_called()
        self.assertIsNotNone(self.store.get_confirmed_match("legacy-llm-user"))
        self.assertIn("contributor", self.store.grant_keys("700000000000000099"))


class LiveDiscordRoleCheckAndBootRehydrationTests(unittest.TestCase):
    """Issue 5: check live Discord roles before granting (already_held backfill, no API call,
    no grant_role span counted in roles_granted, no announcement eligibility) and rehydrate
    grant state from live Discord roles on boot.
    """

    def setUp(self):
        reset_roles_daily_scheduler_state()
        _reset_tracing_state()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(_reset_tracing_state)
        self.config = _roles_config(
            self.tmp.name,
            ROLES_ANNOUNCE_ENABLED="true",
            ROLE_ANNOUNCEMENTS_CHANNEL_ID="300000000000000009",
        )
        self.store = Store(self.config.roles_db_path)
        self.addCleanup(self.store.close)
        self.now = datetime(2026, 11, 28, 12, 0, tzinfo=UTC)

    def _install_exporter(self):
        if not _HAS_OTEL_SDK:
            return None
        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        install_tracer_provider(provider)
        return exporter

    def test_daily_run_records_already_held_without_api_grant_span_or_announcement(self):
        """After a DB wipe on deploy, a member who already holds Contributor + OSS Champion
        on Discord (e.g. Bytechoreographer) must NOT be re-granted, counted in roles_granted,
        emitted as a grant_role span, or announced.
        """
        exporter = self._install_exporter()
        byte_id = "800000000000000001"
        pr_num = 12001
        pr_merged = (self.now - timedelta(hours=2)).isoformat()

        members = [
            _member(
                byte_id,
                "bytechoreographer",
                "Bytechoreographer",
                role_ids=(
                    self.config.role_ids["contributor"],
                    self.config.role_ids["oss_champion"],
                ),
            ),
        ]

        def fake_pull(_repo, number, _tok):
            return {
                "number": number,
                "merged": True,
                "merged_at": pr_merged,
                "title": "feat: add provider helper",
                "user": {"login": "bytechoreographer", "id": 8001, "type": "User"},
                "author_association": "CONTRIBUTOR",
                "labels": [],
            }

        with (
            mock.patch("contributor_bot.rewards.add_member_role") as add_role,
            mock.patch("contributor_bot.rewards.post_message") as post_msg,
        ):
            res = poll_merged_prs_for_roles(
                self.config,
                self.store,
                now=self.now,
                search_merged_fn=lambda _r, _s, _e, _t: {pr_num},
                pull_fetcher=fake_pull,
                files_fetcher=lambda _r, _n, _t: ["README.md"],
                count_fetcher=lambda _r, _login, _t: 10,
                org_members_fetcher=lambda _org, _t: frozenset(),
                github_getter=lambda _path, _tok, **_kw: {
                    "login": "bytechoreographer",
                    "name": "Bytechoreographer",
                    "bio": "",
                    "blog": "",
                    "company": "",
                    "twitter_username": "",
                    "html_url": "https://github.com/bytechoreographer",
                },
                members=members,
            )

        self.assertIsNotNone(res)
        self.assertEqual(res.roles_granted, 0)
        self.assertEqual(res.roles_already_held, 2)
        add_role.assert_not_called()
        post_msg.assert_not_called()

        # DB rows were backfilled as already_held with announced_at set (zero announcement eligibility).
        self.assertEqual(self.store.grant_keys(byte_id), {"contributor", "oss_champion"})
        grants = {g["role_key"]: g for g in self.store.grants_for_discord(byte_id)}
        for key in ("contributor", "oss_champion"):
            self.assertEqual(grants[key]["source"], "already_held")
            self.assertIsNotNone(grants[key]["announced_at"])
        self.assertEqual(self.store.unannounced_grants(byte_id), [])
        self.assertEqual(self.store.all_unannounced_grants(), [])

        if exporter is not None:
            spans = exporter.get_finished_spans()
            grant_spans = [s for s in spans if s.name == "grant_role"]
            self.assertEqual(grant_spans, [])
            agent_spans = [s for s in spans if s.name == AGENT_ENGAGEMENT]
            self.assertEqual(len(agent_spans), 1)
            attrs = dict(agent_spans[0].attributes or {})
            self.assertEqual(attrs.get("engagement.roles_granted"), 0)
            self.assertEqual(attrs.get("engagement.roles_already_held"), 2)

    def test_partial_already_held_grants_and_announces_only_newly_earned_role(self):
        """Member already holds Contributor on Discord but newly qualifies for OSS Champion:
        Contributor is recorded as already_held (no API/span/announcement), while ONLY
        OSS Champion is granted via API, counted in roles_granted, traced, and announced.
        """
        exporter = self._install_exporter()
        member_id = "800000000000000002"
        pr_num = 12002
        pr_merged = (self.now - timedelta(hours=1)).isoformat()

        members = [
            _member(
                member_id,
                "risingstar",
                "Rising Star",
                role_ids=(self.config.role_ids["contributor"],),
            ),
        ]

        def fake_pull(_repo, number, _tok):
            return {
                "number": number,
                "merged": True,
                "merged_at": pr_merged,
                "title": "feat: fifth merged PR",
                "user": {"login": "risingstar", "id": 8002, "type": "User"},
                "author_association": "CONTRIBUTOR",
                "labels": [],
            }

        with (
            mock.patch("contributor_bot.rewards.add_member_role") as add_role,
            mock.patch(
                "contributor_bot.rewards.post_message",
                return_value={"id": "901", "channel_id": "300000000000000009"},
            ) as post_msg,
        ):
            res = poll_merged_prs_for_roles(
                self.config,
                self.store,
                now=self.now,
                search_merged_fn=lambda _r, _s, _e, _t: {pr_num},
                pull_fetcher=fake_pull,
                files_fetcher=lambda _r, _n, _t: ["README.md"],
                count_fetcher=lambda _r, _login, _t: 10,
                org_members_fetcher=lambda _org, _t: frozenset(),
                github_getter=lambda _path, _tok, **_kw: {
                    "login": "risingstar",
                    "name": "Rising Star",
                    "bio": "",
                    "blog": "",
                    "company": "",
                    "twitter_username": "",
                    "html_url": "https://github.com/risingstar",
                },
                members=members,
            )

        self.assertIsNotNone(res)
        self.assertEqual(res.roles_granted, 1)
        self.assertEqual(res.roles_already_held, 1)
        add_role.assert_called_once()
        self.assertEqual(add_role.call_args.args[2], self.config.role_ids["oss_champion"])

        post_msg.assert_called_once()
        announced_text = post_msg.call_args.args[2]["content"]
        self.assertIn("oss champion", announced_text.lower())
        self.assertNotIn("contributor", announced_text.lower())

        grants = {g["role_key"]: g for g in self.store.grants_for_discord(member_id)}
        self.assertEqual(grants["contributor"]["source"], "already_held")
        self.assertIsNotNone(grants["contributor"]["announced_at"])
        self.assertEqual(grants["oss_champion"]["source"], "granted")
        self.assertIsNotNone(grants["oss_champion"]["announced_at"])

        if exporter is not None:
            spans = exporter.get_finished_spans()
            grant_spans = [s for s in spans if s.name == "grant_role"]
            self.assertEqual(len(grant_spans), 1)
            self.assertEqual(dict(grant_spans[0].attributes or {}).get("grant.role_key"), "oss_champion")

    def test_apply_roles_falls_back_to_live_fetch_guild_member_when_role_ids_omitted(self):
        """Direct apply_roles callers (e.g. webhook/OAuth paths) that do not pass preloaded
        member_role_ids still check the member's live Discord roles via fetch_guild_member.
        """
        from contributor_bot.rewards import apply_roles

        member_id = "800000000000000003"
        self.store.upsert_pull(
            repository="BerriAI/litellm",
            number=12003,
            github_user_id=8003,
            github_login="webhook-holder",
            merged_at=self.now.isoformat(),
            title="fix",
            labels=[],
            files=["README.md"],
        )

        held_out: list[str] = []
        with (
            mock.patch("contributor_bot.rewards.add_member_role") as add_role,
            mock.patch("contributor_bot.rewards.post_message") as post_msg,
        ):
            granted = apply_roles(
                self.config,
                self.store,
                member_id,
                8003,
                lifetime_merged_count=10,
                github_login="webhook-holder",
                member_fetcher=lambda _g, _u, _t: {
                    "roles": [
                        self.config.role_ids["contributor"],
                        self.config.role_ids["oss_champion"],
                    ],
                },
                already_held_out=held_out,
            )

        self.assertEqual(granted, [])
        self.assertEqual(held_out, ["contributor", "oss_champion"])
        add_role.assert_not_called()
        post_msg.assert_not_called()
        self.assertEqual(self.store.grant_keys(member_id), {"contributor", "oss_champion"})
        self.assertEqual(self.store.unannounced_grants(member_id), [])

        # If live fetch returns None (HTTP 404: member left guild), apply_roles grants nothing.
        departed_id = "800000000000000004"
        self.store.upsert_pull(
            repository="BerriAI/litellm",
            number=12004,
            github_user_id=8004,
            github_login="left-guild-user",
            merged_at=self.now.isoformat(),
            title="fix",
            labels=[],
            files=["README.md"],
        )
        with mock.patch("contributor_bot.rewards.add_member_role") as add_role_404:
            granted_404 = apply_roles(
                self.config,
                self.store,
                departed_id,
                8004,
                lifetime_merged_count=1,
                github_login="left-guild-user",
                member_fetcher=lambda _g, _u, _t: None,
            )
        self.assertEqual(granted_404, [])
        add_role_404.assert_not_called()

    def test_boot_rehydration_populates_db_idempotently_and_never_triggers_announcements_or_revocations(self):
        """On boot after a DB wipe, rehydrate_grants_from_discord_on_boot populates role_grants
        from live Discord roles with source='already_held' and announced_at set, is idempotent,
        and never causes revalidate_all_grants_on_boot to revoke rehydrated roles.
        """
        from contributor_bot.roles_sync import (
            rehydrate_grants_from_discord_on_boot,
            revalidate_all_grants_on_boot,
        )

        byte_id = "800000000000000010"
        alice_id = "800000000000000011"
        bob_id = "800000000000000012"
        unrelated_role = "999000000000000001"

        live_members = [
            _member(
                byte_id,
                "bytechoreographer",
                "Bytechoreographer",
                role_ids=(
                    self.config.role_ids["contributor"],
                    self.config.role_ids["oss_champion"],
                    unrelated_role,
                ),
            ),
            _member(
                alice_id,
                "alice_agent",
                "Alice",
                role_ids=(self.config.role_ids["agent_builder"],),
            ),
            _member(
                bob_id,
                "bob_plain",
                "Bob",
                role_ids=(unrelated_role,),
            ),
        ]

        res1 = rehydrate_grants_from_discord_on_boot(
            self.config,
            self.store,
            members=live_members,
            now=self.now,
        )
        self.assertIsNotNone(res1)
        self.assertEqual(res1.members_scanned, 3)
        self.assertEqual(res1.members_with_roles, 2)
        self.assertEqual(res1.roles_recorded, 3)
        self.assertEqual(res1.roles_already_in_db, 0)

        self.assertEqual(self.store.grant_keys(byte_id), {"contributor", "oss_champion"})
        self.assertEqual(self.store.grant_keys(alice_id), {"agent_builder"})
        self.assertEqual(self.store.grant_keys(bob_id), set())
        self.assertEqual(self.store.all_unannounced_grants(), [])

        for uid in (byte_id, alice_id):
            for row in self.store.grants_for_discord(uid):
                self.assertEqual(row["source"], "already_held")
                self.assertIsNotNone(row["announced_at"])

        # Idempotent on repeat run.
        res2 = rehydrate_grants_from_discord_on_boot(
            self.config,
            self.store,
            members=live_members,
            now=self.now,
        )
        self.assertIsNotNone(res2)
        self.assertEqual(res2.roles_recorded, 0)
        self.assertEqual(res2.roles_already_in_db, 3)

        # Boot revalidation must NEVER revoke rehydrated already_held grants (even if run after rehydration).
        with mock.patch("contributor_bot.rewards.remove_member_role") as remove_role:
            reval = revalidate_all_grants_on_boot(
                self.config,
                self.store,
                members=live_members,
                now=self.now,
                org_members_fetcher=lambda _org, _t: frozenset(),
            )
        self.assertIsNotNone(reval)
        self.assertEqual(reval.revoked, 0)
        self.assertEqual(reval.roles_removed, 0)
        remove_role.assert_not_called()
        self.assertEqual(self.store.grant_keys(byte_id), {"contributor", "oss_champion"})
        self.assertEqual(self.store.grant_keys(alice_id), {"agent_builder"})

    def test_main_run_loop_rehydrates_on_boot_before_daily_roles_and_retries_until_ready(self):
        """_run_loop runs rehydrate_grants_from_discord_on_boot before daily roles, retries if
        guild members were initially unavailable (None), and stops once rehydration succeeds.
        """
        from contributor_bot.main import _run_loop
        from contributor_bot.roles_sync import GrantRehydrationResult

        stop_event = threading.Event()
        events: list[str] = []
        rehydrate_attempts = {"n": 0}
        daily_ticks = {"n": 0}

        def fake_rehydrate(cfg, st, **kwargs):
            rehydrate_attempts["n"] += 1
            events.append(f"rehydrate_{rehydrate_attempts['n']}")
            if rehydrate_attempts["n"] == 1:
                return None  # guild not ready yet -> retry on next tick
            return GrantRehydrationResult(10, 2, 3, 0, "gateway")

        def fake_daily(cfg, st, **kwargs):
            daily_ticks["n"] += 1
            events.append(f"daily_{daily_ticks['n']}")
            if daily_ticks["n"] >= 3:
                stop_event.set()

        cfg = _roles_config(
            self.tmp.name,
            ANNOUNCEMENTS_ENABLED="false",
            MERGED_WEEKLY_ENABLED="false",
            POLL_INTERVAL_SECONDS="0",
        )
        with (
            mock.patch("contributor_bot.main.should_run_grants_revalidation", return_value=False),
            mock.patch("contributor_bot.main.rehydrate_grants_from_discord_on_boot", side_effect=fake_rehydrate),
            mock.patch("contributor_bot.main.run_daily_roles_if_due", side_effect=fake_daily),
            mock.patch.object(stop_event, "wait", side_effect=lambda _t=None: False),
        ):
            _run_loop(cfg, stop_event, store=self.store, gateway=None)

        # Tick 1: rehydrate returns None, daily runs.
        # Tick 2: rehydrate succeeds, daily runs.
        # Tick 3: rehydrate is NOT called again, daily runs and stops loop.
        self.assertEqual(events, ["rehydrate_1", "daily_1", "rehydrate_2", "daily_2", "daily_3"])

    def test_api_allowlist_and_fetch_guild_member_404(self):
        """GET /guilds/{id}/members/{id} is permitted by the Discord egress allowlist,
        mutations remain blocked, and fetch_guild_member maps HTTP 404 to None.
        """
        from urllib.request import Request

        from contributor_bot.api import _validate_request, fetch_guild_member

        _validate_request(Request("https://discord.com/api/v10/guilds/300000000000000001/members/800000000000000001"))
        with self.assertRaises(ValueError):
            _validate_request(
                Request(
                    "https://discord.com/api/v10/guilds/300000000000000001/members/800000000000000001",
                    method="PATCH",
                )
            )
        with mock.patch(
            "contributor_bot.api._request_json",
            return_value={"roles": ["400000000000000001"]},
        ):
            member = fetch_guild_member("300000000000000001", "800000000000000001", "bot-tok")
        self.assertEqual(member, {"roles": ["400000000000000001"]})

        with mock.patch(
            "contributor_bot.api._request_json",
            side_effect=RuntimeError("discord.com returned HTTP 404"),
        ):
            missing = fetch_guild_member("300000000000000001", "800000000000000001", "bot-tok")
        self.assertIsNone(missing)


if __name__ == "__main__":
    unittest.main()
