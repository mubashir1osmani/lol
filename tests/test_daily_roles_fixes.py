import contextvars
import json
import os
import sys
import tempfile
import threading
import types
import unittest
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from contributor_bot.config import get_config
from contributor_bot.matcher import DiscordMemberInfo, match_community_contributors_with_diagnostics
from contributor_bot.rewards import apply_roles
from contributor_bot.roles_sync import (
    POLL_INITIAL_LOOKBACK_HOURS,
    POLL_OVERLAP_MINUTES,
    poll_merged_prs_for_roles,
    rehydrate_grants_from_discord,
    reset_roles_daily_scheduler_state,
    revalidate_all_grants_on_boot,
    run_daily_roles_if_due,
)
from contributor_bot.store import Store
from contributor_bot.tracing import (
    AGENT_ENGAGEMENT,
    OPENINFERENCE_LLM_MODEL_ATTR,
    OPENINFERENCE_SPAN_KIND_AGENT,
    OPENINFERENCE_SPAN_KIND_ATTR,
    OPENINFERENCE_SPAN_KIND_LLM,
    _reset_tracing_state,
    install_tracer_provider,
)

UTC = timezone.utc

try:
    from opentelemetry import trace as _real_otel_trace
    from opentelemetry.sdk.trace import TracerProvider as _RealTracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor as _RealSimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter as _RealInMemorySpanExporter,
    )
    _HAS_REAL_OTEL = True
except ImportError:
    _HAS_REAL_OTEL = False


def _roles_env(temp_dir: str, **extra: str) -> dict[str, str]:
    env = {
        "DISCORD_BOT_TOKEN": "discord-token",
        "DISCORD_GUILD_ID": "333000000000000000",
        "OSS_CONTRIBUTIONS_CHANNEL_ID": "123456789012345678",
        "ANNOUNCEMENTS_CHANNEL_ID": "223456789012345678",
        "ROLE_ANNOUNCEMENTS_CHANNEL_ID": "323456789012345678",
        "DISCORD_APPLICATION_ID": "999999999999999999",
        "GITHUB_TOKEN": "gh-token",
        "GITHUB_REPO": "BerriAI/litellm",
        "ROLES_DB_PATH": str(Path(temp_dir) / "roles.db"),
        "STATE_FILE": str(Path(temp_dir) / "state.json"),
        "CONTRIBUTOR_ROLES_ENABLED": "true",
        "ROLES_ANNOUNCE_ENABLED": "true",
        "ROLE_CONTRIBUTOR_ID": "1001",
        "ROLE_OSS_CHAMPION_ID": "1002",
        "ROLE_AGENT_BUILDER_ID": "1003",
        "ROLE_PROVIDER_WIZARD_ID": "1004",
        "ROLES_DAILY_TIME": "00:00",
        "ROLES_DAILY_TIMEZONE": "UTC",
        "MATCH_MODEL": "anthropic/claude-sonnet-4-5",
    }
    env.update(extra)
    return env


def _gql_user(login: str, *, name: str = "", bio: str = "", twitter: str | None = None) -> dict:
    return {
        "login": login,
        "name": name,
        "bio": bio,
        "company": "",
        "twitterUsername": twitter,
        "websiteUrl": None,
        "location": None,
        "email": None,
        "socialAccounts": {"nodes": []},
        "readme": None,
    }


def _stub_gql(nodes_by_login: dict[str, dict]):
    def _caller(_token: str, query: str, variables: dict):
        if "BatchProfiles" not in query:
            return {"data": {}}
        out = {}
        for key, login in (variables or {}).items():
            idx = key[1:]
            out[f"u{idx}"] = nodes_by_login.get(login)
        return {"data": out}

    return _caller


class _MemSpan:
    def __init__(self, name: str, trace_id: int, span_id: int, parent_id: int | None):
        self.name = name
        self.trace_id = trace_id
        self.span_id = span_id
        self.parent_id = parent_id
        self.attributes: dict[str, object] = {}
        self.events: list[tuple[str, dict[str, object]]] = []
        self.exceptions: list[BaseException] = []
        self.status_ok: bool | None = None
        self.status_desc: str | None = None
        self.ended = False

    def set_attribute(self, key: str, value: object) -> None:
        self.attributes[key] = value

    def add_event(self, name: str, attributes: dict[str, object] | None = None) -> None:
        self.events.append((name, dict(attributes or {})))

    def record_exception(self, exc: BaseException) -> None:
        self.exceptions.append(exc)

    def set_status(self, status) -> None:
        code = getattr(status, "status_code", status)
        self.status_ok = "OK" in str(code)
        self.status_desc = getattr(status, "description", None)


class _InMemoryExporter:
    """Stdlib-only in-memory span exporter with contextvar propagation across threads."""

    def __init__(self, *, flush_results: list[bool] | None = None):
        self.finished_spans: list[_MemSpan] = []
        self.flush_calls: list[int] = []
        self._flush_results = list(flush_results or [])
        self._lock = threading.Lock()
        self._next_id = 1
        self._current_stack = threading.local()
        self._ctx_span: contextvars.ContextVar[_MemSpan | None] = contextvars.ContextVar(
            f"mem_span_{id(self)}",
            default=None,
        )

    def _alloc_id(self) -> int:
        with self._lock:
            val = self._next_id
            self._next_id += 1
            return val

    def get_tracer(self, _name: str = "contributor_bot"):
        return self

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        with self._lock:
            self.flush_calls.append(timeout_millis)
            if self._flush_results:
                return self._flush_results.pop(0)
        return True

    @contextmanager
    def start_as_current_span(self, name: str):
        parent = self._ctx_span.get()
        trace_id = parent.trace_id if parent is not None else self._alloc_id()
        span_id = self._alloc_id()
        span = _MemSpan(name, trace_id, span_id, parent.span_id if parent is not None else None)
        token = self._ctx_span.set(span)
        try:
            yield span
        finally:
            self._ctx_span.reset(token)
            span.ended = True
            with self._lock:
                self.finished_spans.append(span)


class DailyRolesTracingAndReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = Store(str(Path(self.tmp.name) / "roles.db"))
        self.addCleanup(self.store.close)
        self.config = get_config(_roles_env(self.tmp.name))
        self.now = datetime(2026, 11, 28, 22, 18, tzinfo=UTC)
        reset_roles_daily_scheduler_state()
        _reset_tracing_state()
        self.addCleanup(_reset_tracing_state)
        self.addCleanup(reset_roles_daily_scheduler_state)

    def test_timeout_path_always_ends_and_exports_root_agent_span_with_no_orphans(self):
        exporter = _InMemoryExporter(flush_results=[False, True])
        install_tracer_provider(exporter)

        clock_state = {"t": 0.0}

        def advancing_clock() -> float:
            return clock_state["t"]

        prs = {
            501: {
                "number": 501,
                "title": "Fix timeout handling",
                "merged": True,
                "merged_at": "2026-11-28T20:00:00+00:00",
                "closed_at": "2026-11-28T20:00:00+00:00",
                "author_association": "CONTRIBUTOR",
                "user": {"login": "alice-dev", "id": 501, "type": "User"},
            },
            502: {
                "number": 502,
                "title": "Second PR after deadline",
                "merged": True,
                "merged_at": "2026-11-28T21:00:00+00:00",
                "closed_at": "2026-11-28T21:00:00+00:00",
                "author_association": "CONTRIBUTOR",
                "user": {"login": "bob-dev", "id": 502, "type": "User"},
            },
        }

        def slow_pull_fetcher(_repo, num, _tok):
            if num == 501:
                clock_state["t"] = 95.0
            return prs[num]

        members = [
            DiscordMemberInfo("100000000000000501", username="alice-dev", global_name="Alice"),
        ]
        gql = _stub_gql({
            "alice-dev": _gql_user("alice-dev", name="Alice"),
            "bob-dev": _gql_user("bob-dev", name="Bob"),
        })

        with mock.patch("contributor_bot.roles_sync.time.monotonic", side_effect=advancing_clock), \
             mock.patch("contributor_bot.rewards.add_member_role"), \
             mock.patch("contributor_bot.rewards.post_message", return_value={"id": "msg1"}):
            result = run_daily_roles_if_due(
                self.config,
                self.store,
                now=self.now,
                search_merged_fn=lambda _r, _s, _e, _t: list(prs.values()),
                pull_fetcher=slow_pull_fetcher,
                files_fetcher=lambda _r, _n, _t: ["litellm/main.py"],
                count_fetcher=lambda _r, _login, _t: 1,
                org_members_fetcher=lambda _org, _t: frozenset(),
                members=members,
                graphql_caller=gql,
                deadline_seconds=100.0,
                clock=advancing_clock,
                sleep_fn=lambda _s: None,
            )

        self.assertIsNotNone(result)
        self.assertTrue(result.timed_out)
        self.assertEqual(result.stored, 1)
        # First flush returned False, so agent_span retried.
        self.assertGreaterEqual(len(exporter.flush_calls), 2)

        spans = exporter.finished_spans
        root_spans = [
            s for s in spans
            if s.attributes.get(OPENINFERENCE_SPAN_KIND_ATTR) == OPENINFERENCE_SPAN_KIND_AGENT
            and s.attributes.get("engagement.phase") != "started"
        ]
        self.assertEqual(len(root_spans), 1)
        root = root_spans[0]
        self.assertEqual(root.name, AGENT_ENGAGEMENT)
        self.assertTrue(root.ended)
        self.assertIsNone(root.parent_id)
        self.assertTrue(root.attributes.get("engagement.timed_out"))
        self.assertEqual(root.attributes.get("engagement.phase"), "incomplete")

        run_spans = [s for s in spans if s.trace_id == root.trace_id]
        exported_ids = {s.span_id for s in run_spans}
        for span in run_spans:
            self.assertTrue(span.ended)
            if span.span_id != root.span_id:
                self.assertIn(span.parent_id, exported_ids, f"orphan span {span.name}")

        child_names = {s.name for s in run_spans if s.span_id != root.span_id}
        self.assertIn("ingest_merged_prs", child_names)
        self.assertIn("role_matcher", child_names)
        self.assertIn("grant_roles", child_names)
        self.assertIn("announcement_decision", child_names)
        self.assertIn("run_summary", child_names)

    def test_raised_timeout_error_still_ends_and_exports_root_agent_span(self):
        exporter = _InMemoryExporter()
        install_tracer_provider(exporter)

        def exploding_search(_repo, _start, _end, _tok):
            raise TimeoutError("GitHub search socket timed out")

        with self.assertRaises(TimeoutError):
            run_daily_roles_if_due(
                self.config,
                self.store,
                now=self.now,
                search_merged_fn=exploding_search,
                org_members_fetcher=lambda _org, _t: frozenset(),
                members=[],
            )

        self.assertGreaterEqual(len(exporter.flush_calls), 1)
        root_spans = [
            s for s in exporter.finished_spans
            if s.attributes.get(OPENINFERENCE_SPAN_KIND_ATTR) == OPENINFERENCE_SPAN_KIND_AGENT
            and s.attributes.get("engagement.phase") != "started"
        ]
        self.assertEqual(len(root_spans), 1)
        root = root_spans[0]
        self.assertEqual(root.name, AGENT_ENGAGEMENT)
        self.assertTrue(root.ended)
        self.assertTrue(root.attributes.get("engagement.timed_out"))
        self.assertEqual(root.attributes.get("engagement.phase"), "timeout")
        self.assertEqual(len(root.exceptions), 1)

        run_spans = [s for s in exporter.finished_spans if s.trace_id == root.trace_id]
        exported_ids = {s.span_id for s in run_spans}
        for span in run_spans:
            if span.span_id != root.span_id:
                self.assertIn(span.parent_id, exported_ids)

    def test_llm_responses_spans_nest_under_match_contributor_across_worker_threads(self):
        exporter = _InMemoryExporter()
        install_tracer_provider(exporter)

        members = [
            DiscordMemberInfo("200000000000000001", username="maya_builds", global_name="Maya Chen"),
            DiscordMemberInfo("200000000000000002", username="liam_oss", global_name="Liam Brooks"),
        ]
        for uid, login, text in (
            ("200000000000000001", "maya-litellm", "Maya Chen mentioning her LiteLLM PR"),
            ("200000000000000002", "liam-litellm", "Liam Brooks discussing his LiteLLM PR"),
        ):
            self.store.save_member_identity_note(
                uid,
                inferred_github_login=login,
                evidence=[text],
                confidence=0.60,
                updated_at=self.now.isoformat(),
            )

        prs = {
            601: {
                "number": 601,
                "title": "Maya PR",
                "merged": True,
                "merged_at": "2026-11-28T19:00:00+00:00",
                "closed_at": "2026-11-28T19:00:00+00:00",
                "author_association": "CONTRIBUTOR",
                "user": {"login": "maya-litellm", "id": 601, "type": "User"},
            },
            602: {
                "number": 602,
                "title": "Liam PR",
                "merged": True,
                "merged_at": "2026-11-28T20:00:00+00:00",
                "closed_at": "2026-11-28T20:00:00+00:00",
                "author_association": "CONTRIBUTOR",
                "user": {"login": "liam-litellm", "id": 602, "type": "User"},
            },
        }
        gql = _stub_gql({
            "maya-litellm": _gql_user("maya-litellm", name="Maya Chen", bio="litellm"),
            "liam-litellm": _gql_user("liam-litellm", name="Liam Brooks", bio="litellm"),
        })

        def fake_responses(**kwargs):
            raw = str(kwargs.get("input") or "")
            uid = "200000000000000001" if "maya-litellm" in raw else "200000000000000002"
            from contributor_bot.tracing import llm_span

            with llm_span("litellm_request", model=kwargs.get("model")):
                return {
                    "id": f"resp_{uid}",
                    "output": [
                        {
                            "type": "function_call",
                            "call_id": f"call_{uid}",
                            "name": "submit_match_decision",
                            "arguments": json.dumps({
                                "discord_id": uid,
                                "confidence": 0.93,
                                "reason": "Full name and Discord message evidence match",
                                "evidence": ["full_name match", "message_evidence confirms PR"],
                            }),
                        }
                    ],
                }

        fake_litellm = types.ModuleType("litellm")
        fake_litellm.__file__ = "/opt/site-packages/litellm/__init__.py"
        fake_litellm.responses = fake_responses

        with mock.patch.dict(sys.modules, {"litellm": fake_litellm}), \
             mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}), \
             mock.patch("contributor_bot.rewards.add_member_role"), \
             mock.patch("contributor_bot.rewards.post_message", return_value={"id": "m1"}):
            result = run_daily_roles_if_due(
                self.config,
                self.store,
                now=self.now,
                search_merged_fn=lambda _r, _s, _e, _t: list(prs.values()),
                pull_fetcher=lambda _r, n, _t: prs[n],
                files_fetcher=lambda _r, _n, _t: ["litellm/proxy/proxy_server.py"],
                count_fetcher=lambda _r, _login, _t: 1,
                org_members_fetcher=lambda _org, _t: frozenset(),
                members=members,
                graphql_caller=gql,
                sleep_fn=lambda _s: None,
            )

        self.assertIsNotNone(result)
        self.assertEqual(result.authors_matched, 2)
        self.assertEqual(result.roles_granted, 2)

        spans = exporter.finished_spans
        by_id = {s.span_id: s for s in spans}
        root = [
            s for s in spans
            if s.attributes.get(OPENINFERENCE_SPAN_KIND_ATTR) == OPENINFERENCE_SPAN_KIND_AGENT
            and s.attributes.get("engagement.phase") != "started"
        ][0]
        match_spans = {s.span_id: s for s in spans if s.name == "match_contributor"}
        llm_spans = [s for s in spans if s.attributes.get(OPENINFERENCE_SPAN_KIND_ATTR) == OPENINFERENCE_SPAN_KIND_LLM]

        self.assertEqual(len(match_spans), 2)
        self.assertEqual(len(llm_spans), 2)
        for llm_s in llm_spans:
            self.assertEqual(llm_s.trace_id, root.trace_id)
            self.assertIn(llm_s.parent_id, match_spans)
            self.assertEqual(llm_s.attributes.get(OPENINFERENCE_LLM_MODEL_ATTR), "anthropic/claude-sonnet-4-5")
            parent_match = by_id[llm_s.parent_id]
            self.assertEqual(by_id[parent_match.parent_id].name, "role_matcher")

    @unittest.skipUnless(_HAS_REAL_OTEL, "opentelemetry-sdk not installed in offline stdlib mode")
    def test_real_otel_in_memory_exporter_timeout_and_threaded_llm_parentage(self):
        exporter = _RealInMemorySpanExporter()
        provider = _RealTracerProvider()
        provider.add_span_processor(_RealSimpleSpanProcessor(exporter))
        _real_otel_trace.set_tracer_provider(provider)
        install_tracer_provider(provider)

        members = [
            DiscordMemberInfo("300000000000000001", username="nina_dev", global_name="Nina Patel"),
        ]
        self.store.save_member_identity_note(
            "300000000000000001",
            inferred_github_login="nina-oss",
            evidence=["Nina mentioned her LiteLLM PR in #contributing"],
            confidence=0.60,
            updated_at=self.now.isoformat(),
        )
        prs = {
            701: {
                "number": 701,
                "title": "Nina PR",
                "merged": True,
                "merged_at": "2026-11-28T20:00:00+00:00",
                "closed_at": "2026-11-28T20:00:00+00:00",
                "author_association": "CONTRIBUTOR",
                "user": {"login": "nina-oss", "id": 701, "type": "User"},
            },
            702: {
                "number": 702,
                "title": "Deferred PR",
                "merged": True,
                "merged_at": "2026-11-28T21:00:00+00:00",
                "closed_at": "2026-11-28T21:00:00+00:00",
                "author_association": "CONTRIBUTOR",
                "user": {"login": "later-dev", "id": 702, "type": "User"},
            },
        }
        gql = _stub_gql({"nina-oss": _gql_user("nina-oss", name="Nina Patel", bio="litellm")})

        def fake_responses(**kwargs):
            from contributor_bot.tracing import llm_span

            with llm_span("litellm_request", model=kwargs.get("model")):
                return {
                    "id": "resp_nina",
                    "output": [
                        {
                            "type": "function_call",
                            "call_id": "call_nina",
                            "name": "submit_match_decision",
                            "arguments": json.dumps({
                                "discord_id": "300000000000000001",
                                "confidence": 0.94,
                                "reason": "Full name and message evidence match",
                                "evidence": ["full_name", "message_evidence"],
                            }),
                        }
                    ],
                }

        fake_litellm = types.ModuleType("litellm")
        fake_litellm.__file__ = "/opt/site-packages/litellm/__init__.py"
        fake_litellm.responses = fake_responses

        with mock.patch.dict(sys.modules, {"litellm": fake_litellm}), \
             mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}), \
             mock.patch("contributor_bot.rewards.add_member_role"), \
             mock.patch("contributor_bot.rewards.post_message", return_value={"id": "m1"}):
            result = run_daily_roles_if_due(
                self.config,
                self.store,
                now=self.now,
                search_merged_fn=lambda _r, _s, _e, _t: list(prs.values()),
                pull_fetcher=lambda _r, n, _t: prs[n],
                files_fetcher=lambda _r, _n, _t: ["litellm/main.py"],
                count_fetcher=lambda _r, _login, _t: 1,
                org_members_fetcher=lambda _org, _t: frozenset(),
                members=members,
                graphql_caller=gql,
                max_pulls=1,
                sleep_fn=lambda _s: None,
            )

        self.assertIsNotNone(result)
        self.assertTrue(result.timed_out)
        spans = list(exporter.get_finished_spans())
        roots = [
            s for s in spans
            if (s.attributes or {}).get(OPENINFERENCE_SPAN_KIND_ATTR) == OPENINFERENCE_SPAN_KIND_AGENT
            and (s.attributes or {}).get("engagement.phase") != "started"
        ]
        self.assertEqual(len(roots), 1)
        root = roots[0]
        self.assertEqual(root.name, AGENT_ENGAGEMENT)
        self.assertIsNone(root.parent)
        run_spans = [s for s in spans if s.context.trace_id == root.context.trace_id]
        by_id = {s.context.span_id: s for s in run_spans}
        for span in run_spans:
            if span.context.span_id != root.context.span_id:
                self.assertIsNotNone(span.parent)
                self.assertIn(span.parent.span_id, by_id)

        match_ids = {s.context.span_id for s in run_spans if s.name == "match_contributor"}
        llm_spans = [s for s in run_spans if (s.attributes or {}).get(OPENINFERENCE_SPAN_KIND_ATTR) == OPENINFERENCE_SPAN_KIND_LLM]
        self.assertEqual(len(llm_spans), 1)
        self.assertIn(llm_spans[0].parent.span_id, match_ids)

    def test_incremental_window_and_bounded_resume_completes_without_timeout(self):
        seen_windows: list[tuple[datetime, datetime]] = []
        prs = {
            801: {
                "number": 801,
                "title": "PR 1",
                "merged": True,
                "merged_at": "2026-11-28T10:00:00+00:00",
                "closed_at": "2026-11-28T10:00:00+00:00",
                "author_association": "CONTRIBUTOR",
                "user": {"login": "dev-one", "id": 801, "type": "User"},
            },
            802: {
                "number": 802,
                "title": "PR 2",
                "merged": True,
                "merged_at": "2026-11-28T12:00:00+00:00",
                "closed_at": "2026-11-28T12:00:00+00:00",
                "author_association": "CONTRIBUTOR",
                "user": {"login": "dev-two", "id": 802, "type": "User"},
            },
            803: {
                "number": 803,
                "title": "PR 3",
                "merged": True,
                "merged_at": "2026-11-28T14:00:00+00:00",
                "closed_at": "2026-11-28T14:00:00+00:00",
                "author_association": "CONTRIBUTOR",
                "user": {"login": "dev-three", "id": 803, "type": "User"},
            },
            804: {
                "number": 804,
                "title": "PR 4",
                "merged": True,
                "merged_at": "2026-11-28T16:00:00+00:00",
                "closed_at": "2026-11-28T16:00:00+00:00",
                "author_association": "CONTRIBUTOR",
                "user": {"login": "dev-four", "id": 804, "type": "User"},
            },
        }
        pull_fetch_order: list[int] = []

        def fake_search(_repo, start, end, _tok):
            seen_windows.append((start, end))
            # Return newest-first to prove ingestion sorts chronologically oldest-first.
            return [
                pr for pr in sorted(prs.values(), key=lambda p: p["closed_at"], reverse=True)
                if start <= datetime.fromisoformat(pr["closed_at"]) <= end
            ]

        def fake_pull(_repo, num, _tok):
            pull_fetch_order.append(num)
            return prs[num]

        # Tick 1 on fresh/wiped DB: uses bounded 24h initial window and caps at max_pulls=2.
        r1 = run_daily_roles_if_due(
            self.config,
            self.store,
            now=self.now,
            search_merged_fn=fake_search,
            pull_fetcher=fake_pull,
            files_fetcher=lambda _r, _n, _t: ["README.md"],
            org_members_fetcher=lambda _org, _t: frozenset(),
            members=[],
            max_pulls=2,
            sleep_fn=lambda _s: None,
        )
        self.assertIsNotNone(r1)
        self.assertTrue(r1.timed_out)
        self.assertEqual(r1.stored, 2)
        self.assertEqual(pull_fetch_order, [801, 802])
        self.assertEqual(
            seen_windows[0],
            (self.now - timedelta(hours=POLL_INITIAL_LOOKBACK_HOURS), self.now),
        )
        # Day left unmarked so next tick resumes immediately.
        self.assertIsNone(self.store.roles_day_info("BerriAI/litellm", "2026-11-28"))

        # Tick 2 resumes incrementally from PR 802's merged_at minus overlap and finishes!
        pull_fetch_order.clear()
        r2 = run_daily_roles_if_due(
            self.config,
            self.store,
            now=self.now + timedelta(minutes=2),
            search_merged_fn=fake_search,
            pull_fetcher=fake_pull,
            files_fetcher=lambda _r, _n, _t: ["README.md"],
            org_members_fetcher=lambda _org, _t: frozenset(),
            members=[],
            max_pulls=2,
            sleep_fn=lambda _s: None,
        )
        self.assertIsNotNone(r2)
        self.assertFalse(r2.timed_out)
        self.assertEqual(r2.stored, 2)
        self.assertEqual(pull_fetch_order, [803, 804])
        self.assertEqual(
            seen_windows[1][0],
            datetime(2026, 11, 28, 12, 0, tzinfo=UTC) - timedelta(minutes=POLL_OVERLAP_MINUTES),
        )
        self.assertIsNotNone(self.store.roles_day_info("BerriAI/litellm", "2026-11-28"))

    def test_already_held_live_discord_roles_backfill_db_without_api_call_or_announcement(self):
        exporter = _InMemoryExporter()
        install_tracer_provider(exporter)

        uid = "400000000000000001"
        member = DiscordMemberInfo(
            uid,
            username="bytechoreographer",
            global_name="Bytechoreographer",
            role_ids=("1001", "1002"),
        )
        prs = {
            901: {
                "number": 901,
                "title": "Add provider feature",
                "merged": True,
                "merged_at": "2026-11-28T20:00:00+00:00",
                "closed_at": "2026-11-28T20:00:00+00:00",
                "author_association": "CONTRIBUTOR",
                "user": {"login": "Bytechoreographer", "id": 901, "type": "User"},
            }
        }
        api_calls: list[tuple[str, str]] = []
        posts: list[str] = []

        gql = _stub_gql({
            "Bytechoreographer": _gql_user("Bytechoreographer", name="Bytechoreographer"),
        })
        with mock.patch(
            "contributor_bot.rewards.add_member_role",
            side_effect=lambda _g, user_id, role_id, _t, **_kw: api_calls.append((user_id, role_id)),
        ), mock.patch(
            "contributor_bot.rewards.post_message",
            side_effect=lambda _ch, text, _t: (posts.append(text), {"id": "p1"})[1],
        ):
            result = poll_merged_prs_for_roles(
                self.config,
                self.store,
                now=self.now,
                search_merged_fn=lambda _r, _s, _e, _t: list(prs.values()),
                pull_fetcher=lambda _r, n, _t: prs[n],
                files_fetcher=lambda _r, _n, _t: ["litellm/main.py"],
                count_fetcher=lambda _r, _login, _t: 10,
                org_members_fetcher=lambda _org, _t: frozenset(),
                members=[member],
                graphql_caller=gql,
                sleep_fn=lambda _s: None,
            )

        # Zero Discord role-add calls, zero announcements, zero roles_granted!
        self.assertEqual(api_calls, [])
        self.assertEqual(posts, [])
        self.assertEqual(result.roles_granted, 0)
        # SQLite DB backfilled with both roles already marked announced.
        self.assertEqual(self.store.grant_keys(uid), {"contributor", "oss_champion"})
        self.assertEqual(self.store.unannounced_grants(uid), [])

        grant_role_spans = [s for s in exporter.finished_spans if s.name == "grant_role"]
        self.assertEqual(len(grant_role_spans), 2)
        self.assertEqual(
            {s.attributes.get("grant.outcome") for s in grant_role_spans},
            {"already_held"},
        )

        # Direct apply_roles call also skips already-held roles and only grants missing ones.
        self.store.upsert_pull(
            repository="BerriAI/litellm",
            number=902,
            github_user_id=902,
            github_login="partial-holder",
            merged_at=self.now.isoformat(),
            title="Another PR",
            labels=[],
            files=["litellm/main.py"],
        )
        direct_calls: list[str] = []
        with mock.patch(
            "contributor_bot.rewards.add_member_role",
            side_effect=lambda _g, _uid, role_id, _t, **_kw: direct_calls.append(role_id),
        ):
            granted = apply_roles(
                self.config,
                self.store,
                "400000000000000002",
                902,
                announce=False,
                mark_announced=False,
                lifetime_merged_count=10,
                member_role_ids=frozenset({"1001"}),
            )
        self.assertEqual(granted, ["oss_champion"])
        self.assertEqual(direct_calls, ["1002"])
        self.assertEqual(self.store.grant_keys("400000000000000002"), {"contributor", "oss_champion"})
        self.assertEqual(
            [g["role_key"] for g in self.store.unannounced_grants("400000000000000002")],
            ["oss_champion"],
        )

    def test_boot_rehydrate_grants_from_live_discord_roles_populates_wiped_db(self):
        fake_guild = types.SimpleNamespace(
            members=[
                types.SimpleNamespace(
                    id=500000000000000001,
                    name="bytechoreographer",
                    global_name="Bytechoreographer",
                    nick=None,
                    display_name="Bytechoreographer",
                    bot=False,
                    roles=[types.SimpleNamespace(id=1001), types.SimpleNamespace(id=1002), types.SimpleNamespace(id=999999)],
                ),
                types.SimpleNamespace(
                    id=500000000000000002,
                    name="regular_user",
                    global_name="Regular User",
                    nick=None,
                    display_name="Regular User",
                    bot=False,
                    roles=[types.SimpleNamespace(id=999999)],
                ),
                types.SimpleNamespace(
                    id=500000000000000003,
                    name="some_bot",
                    global_name="Some Bot",
                    nick=None,
                    display_name="Some Bot",
                    bot=True,
                    roles=[types.SimpleNamespace(id=1001)],
                ),
            ]
        )

        with mock.patch("contributor_bot.rewards.add_member_role") as add_role, \
             mock.patch("contributor_bot.rewards.remove_member_role") as remove_role:
            res = rehydrate_grants_from_discord(self.config, self.store, guild=fake_guild, now=self.now)

        self.assertIsNotNone(res)
        self.assertEqual(res.members_scanned, 2)
        self.assertEqual(res.roles_rehydrated, 2)
        self.assertEqual(res.already_recorded, 0)
        add_role.assert_not_called()
        remove_role.assert_not_called()
        self.assertEqual(self.store.grant_keys("500000000000000001"), {"contributor", "oss_champion"})
        self.assertEqual(self.store.grants_for_discord("500000000000000002"), [])
        self.assertEqual(self.store.grants_for_discord("500000000000000003"), [])
        # Rehydrated grants are NOT announcement-eligible.
        self.assertEqual(self.store.unannounced_grants("500000000000000001"), [])

        # Re-running is idempotent.
        res2 = rehydrate_grants_from_discord(self.config, self.store, guild=fake_guild, now=self.now)
        self.assertEqual(res2.roles_rehydrated, 0)
        self.assertEqual(res2.already_recorded, 2)

    def test_llm_match_without_discord_message_evidence_is_skipped_and_never_revokes_roles(self):
        members = [
            DiscordMemberInfo("600000000000000001", username="santthosh", global_name="Santosh"),
        ]
        groups = [{"login": "sandy-sachin7", "user_id": 6001, "pulls": [{"number": 999}]}]
        gql = _stub_gql({
            "sandy-sachin7": _gql_user(
                "sandy-sachin7",
                name="Santosh S",
                bio="AI engineer",
                twitter="santthosh",
            )
        })

        def high_conf_name_twitter_llm(_model, _messages):
            return json.dumps({
                "discord_id": "600000000000000001",
                "confidence": 0.92,
                "reason": "Name and Twitter handle closely match santthosh",
                "evidence": ["name similarity Santosh", "twitter handle santthosh"],
            })

        matched, skipped, _details, diag = match_community_contributors_with_diagnostics(
            groups,
            self.config,
            self.store,
            now=self.now,
            members=members,
            graphql_caller=gql,
            llm_complete=high_conf_name_twitter_llm,
        )
        self.assertEqual(matched, [])
        self.assertEqual(skipped, 1)
        self.assertEqual(dict(diag.skip_reasons), {"llm_no_message_evidence": 1})
        self.assertIsNone(self.store.get_confirmed_match("sandy-sachin7"))
        # Left pending (not negatively cached) so future Discord message evidence can match.
        self.assertIsNone(self.store.get_match_attempt("sandy-sachin7"))

        # Once the member posts Discord message evidence, the same LLM match succeeds.
        self.store.save_member_identity_note(
            "600000000000000001",
            inferred_github_login="sandy-sachin7",
            evidence=["Posted link to PR #999 claiming ownership in #contributing"],
            confidence=0.65,
            updated_at=self.now.isoformat(),
        )
        matched_after, skipped_after, _details_after, _diag_after = match_community_contributors_with_diagnostics(
            groups,
            self.config,
            self.store,
            now=self.now,
            members=members,
            graphql_caller=gql,
            llm_complete=high_conf_name_twitter_llm,
        )
        self.assertEqual(len(matched_after), 1)
        self.assertEqual(skipped_after, 0)
        self.assertEqual(matched_after[0]["discord_id"], "600000000000000001")

        # Existing roles are NEVER revoked on boot revalidation.
        self.store.record_grant("600000000000000099", "contributor", "Contributor", self.now.isoformat())
        with mock.patch("contributor_bot.rewards.remove_member_role") as remove_role:
            rev = revalidate_all_grants_on_boot(
                self.config,
                self.store,
                members=members,
                now=self.now,
                org_members_fetcher=lambda _org, _t: frozenset(),
                graphql_caller=gql,
                count_fetcher=lambda _r, _login, _t: 1,
            )
        self.assertIsNotNone(rev)
        self.assertEqual(rev.revoked, 0)
        self.assertEqual(rev.roles_removed, 0)
        remove_role.assert_not_called()
        self.assertEqual(self.store.grant_keys("600000000000000099"), {"contributor"})


if __name__ == "__main__":
    unittest.main()
