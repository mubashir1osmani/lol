"""Offline stdlib-only tests for Lens tracing audit fixes and PR review cost controls.

Covers:
1. One run = one Lens trace (session.id on all child/tool/LLM/worker/SDK spans + llm.model_name).
2. Per-run session IDs (daily_roles, classifier, support per-answer + stable conversation.id).
3. Removal of ~3ms stub engagement_agent '(started)' roots & zero spans on lease/already-completed skips.
4. user.id, metadata, tag.tags, consistent agent.source.* on engagement roots, normalized model names.
5. Cost controls: Anthropic prompt caching (cache_control), cache token extraction, diff summarization,
   tool output deduplication, cheaper sub-step routing, and hard per-review USD budget guard.
"""

from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from unittest import mock

from contributor_bot import (
    engagement_agent,
    pr_review_agent,
    review_agent,
    review_job,
    review_llm,
    review_planner,
    roles_sync,
    routing,
    support_agent,
    tracing,
)
from contributor_bot.config import Config, get_config
from contributor_bot.schedule import UTC
from contributor_bot.store import Store


class _FakeSpan:
    def __init__(self, name: str, parent: _FakeSpan | None = None) -> None:
        self.name = name
        self.parent = parent
        self.attributes: dict[str, object] = {}
        self.events: list[tuple[str, dict]] = []
        self.ended = False

    def set_attribute(self, key: str, value: object) -> None:
        self.attributes[key] = value

    def add_event(self, name: str, attributes: dict | None = None) -> None:
        self.events.append((name, dict(attributes or {})))

    def record_exception(self, exc: BaseException) -> None:
        self.events.append(("exception", {"type": type(exc).__name__, "message": str(exc)}))

    def set_status(self, *_args, **_kwargs) -> None:
        return None


class _FakeTracer:
    def __init__(self) -> None:
        self.spans: list[_FakeSpan] = []
        self._stack: list[_FakeSpan] = []

    def start_as_current_span(self, name: str):
        tracer = self

        class _CM:
            def __enter__(self) -> _FakeSpan:
                parent = tracer._stack[-1] if tracer._stack else None
                span = _FakeSpan(name, parent=parent)
                tracer.spans.append(span)
                tracer._stack.append(span)
                return span

            def __exit__(self, _exc_type, _exc, _tb) -> None:
                span = tracer._stack.pop()
                span.ended = True

        return _CM()


class _FakeProvider:
    def __init__(self, tracer: _FakeTracer) -> None:
        self._tracer = tracer
        self.processors: list[object] = []
        self.flush_calls = 0

    def add_span_processor(self, processor: object) -> None:
        self.processors.append(processor)

    def get_tracer(self, _name: str) -> _FakeTracer:
        return self._tracer

    def force_flush(self, timeout_millis: int = 5000) -> bool:
        self.flush_calls += 1
        return True

    def shutdown(self) -> None:
        return None


def _make_config(tmp_dir: str, **overrides) -> Config:
    db_file = str(Path(tmp_dir) / "state.db")
    base = dict(
        discord_token="discord-test-token",
        contributions_channel_id="222222222222222222",
        announcements_channel_id="222222222222222222",
        role_announcements_channel_id="222222222222222222",
        discord_application_id="100000000000000001",
        discord_guild_id="123456789012345678",
        review_channel_ids=("333333333333333333",),
        support_agent_enabled=True,
        support_agent_channel_ids=("444444444444444444",),
        github_repository="BerriAI/litellm",
        github_token="ghp_test_token",
        pr_review_enabled=True,
        review_classify=True,
        contributor_roles_enabled=True,
        roles_daily_time="00:00",
        merged_timezone="UTC",
        state_file=str(Path(tmp_dir) / "state.json"),
        roles_db_path=db_file,
        review_max_cost_usd=1.0,
    )
    base.update(overrides)
    return Config(**base)


class LensTracingAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.config = _make_config(self._tmp.name)
        self.store = Store(self.config.roles_db_path)
        self.tracer = _FakeTracer()
        self.provider = _FakeProvider(self.tracer)
        tracing._reset_tracing_state()
        tracing.install_tracer_provider(self.provider)
        support_agent.reset_support_cooldowns()

    def tearDown(self) -> None:
        tracing._reset_tracing_state()
        self.store.close()
        self._tmp.cleanup()

    def test_child_tool_and_llm_spans_inherit_active_session_id(self) -> None:
        sid = "pr_review_agent:run-abc12345"
        with tracing.agent_span(
            tracing.AGENT_PR_REVIEW,
            session_id=sid,
            user_id="999888777",
            metadata={"pr_numbers": [42], "channel_id": "333"},
            tags=["pr:42", "channel:333"],
        ):
            with tracing.child_span("pr_review_session"):
                with tracing.tool_span("review_bundle"):
                    pass
                with tracing.llm_span("completion", model="litellm/claude-sonnet-4-6-20250514"):
                    pass

        self.assertEqual(len(self.tracer.spans), 4)
        for sp in self.tracer.spans:
            self.assertEqual(sp.attributes.get(tracing.OPENINFERENCE_SESSION_ID_ATTR), sid)

        root = self.tracer.spans[0]
        self.assertEqual(root.attributes.get(tracing.OPENINFERENCE_USER_ID_ATTR), "999888777")
        self.assertEqual(json.loads(str(root.attributes.get(tracing.OPENINFERENCE_METADATA_ATTR))), {"pr_numbers": [42], "channel_id": "333"})
        self.assertEqual(root.attributes.get(tracing.OPENINFERENCE_TAGS_ATTR), ["pr:42", "channel:333"])

        llm_sp = self.tracer.spans[3]
        self.assertEqual(llm_sp.attributes.get("llm.model_name"), "anthropic/claude-sonnet-4-6")

    def test_submit_with_context_propagates_session_id_across_thread_pool(self) -> None:
        sid = "engagement_agent:daily_roles:BerriAI/litellm:2026-11-29:deadbeef"

        def worker(login: str) -> str:
            with tracing.child_span("match_contributor", attributes={"contributor.github_login": login}):
                with tracing.llm_span("responses", model="claude-haiku-4-5-20251001"):
                    return tracing.current_session_id() or ""

        with tracing.agent_span(tracing.AGENT_ENGAGEMENT, session_id=sid):
            with ThreadPoolExecutor(max_workers=2) as pool:
                fut = tracing.submit_with_context(pool, worker, "octocat")
                worker_sid = fut.result(timeout=5)

        self.assertEqual(worker_sid, sid)
        names = [s.name for s in self.tracer.spans]
        self.assertIn("match_contributor", names)
        self.assertIn("responses", names)
        for sp in self.tracer.spans:
            self.assertEqual(sp.attributes.get(tracing.OPENINFERENCE_SESSION_ID_ATTR), sid)
        llm_sp = next(s for s in self.tracer.spans if s.name == "responses")
        self.assertEqual(llm_sp.attributes.get("llm.model_name"), "anthropic/claude-haiku-4-5")

    def test_session_propagation_span_processor_stamps_session_and_model_on_llm_spans(self) -> None:
        proc = tracing._SessionPropagationSpanProcessor()
        llm_span = _FakeSpan("litellm_request")
        tool_span = _FakeSpan("review_bundle")

        with tracing.using_session_context("pr_review_agent:sess-99"):
            with tracing.llm_model_context("litellm/claude-opus-4-6-20260115"):
                proc.on_start(llm_span)
                proc.on_start(tool_span)

        self.assertEqual(llm_span.attributes.get(tracing.OPENINFERENCE_SESSION_ID_ATTR), "pr_review_agent:sess-99")
        self.assertEqual(llm_span.attributes.get("llm.model_name"), "anthropic/claude-opus-4-6")
        self.assertEqual(tool_span.attributes.get(tracing.OPENINFERENCE_SESSION_ID_ATTR), "pr_review_agent:sess-99")
        self.assertNotIn("llm.model_name", tool_span.attributes)

    def test_normalize_model_name(self) -> None:
        self.assertEqual(tracing.normalize_model_name("litellm/claude-opus-4-6-20260115"), "anthropic/claude-opus-4-6")
        self.assertEqual(tracing.normalize_model_name("claude-haiku-4-5-20251001"), "anthropic/claude-haiku-4-5")
        self.assertEqual(tracing.normalize_model_name("anthropic/claude-sonnet-4-6"), "anthropic/claude-sonnet-4-6")
        self.assertEqual(tracing.normalize_model_name("gpt-5.4-mini-2026-03-01"), "openai/gpt-5.4-mini")
        self.assertEqual(tracing.normalize_model_name("gemini-2.5-pro"), "gemini/gemini-2.5-pro")
        self.assertEqual(tracing.normalize_model_name("jev-haiku"), "jev-haiku")
        self.assertEqual(tracing.normalize_model_name("heuristic"), "heuristic")
        self.assertEqual(tracing.normalize_model_name("deterministic"), "deterministic")

    def test_daily_roles_per_run_session_id_no_stub_root_and_zero_spans_when_skipped(self) -> None:
        now = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
        seen_during_poll: list[int] = []

        def fake_poll(_cfg, _store, **_kwargs) -> roles_sync.RolesPollResult:
            # Verify NO ~3ms '(started)' stub root span has ended before poll finishes.
            ended_roots = [
                s for s in self.tracer.spans
                if s.ended and s.attributes.get(tracing.OPENINFERENCE_SPAN_KIND_ATTR) == tracing.OPENINFERENCE_SPAN_KIND_AGENT
            ]
            seen_during_poll.append(len(ended_roots))
            with tracing.child_span("ingest_merged_prs"):
                pass
            return roles_sync.RolesPollResult(
                discovered=3,
                stored=1,
                skipped_existing=0,
                skipped_excluded=0,
                authors_evaluated=1,
                authors_matched=1,
                roles_granted=1,
            )

        # First run succeeds -> 1 engagement_agent root, 0 stubs during poll.
        r1 = roles_sync.run_daily_roles_if_due(self.config, self.store, now, poll_fn=fake_poll)
        self.assertIsNotNone(r1)
        self.assertEqual(seen_during_poll, [0])

        roots_after_1 = [
            s for s in self.tracer.spans
            if s.attributes.get(tracing.OPENINFERENCE_SPAN_KIND_ATTR) == tracing.OPENINFERENCE_SPAN_KIND_AGENT
        ]
        self.assertEqual(len(roots_after_1), 1)
        sid1 = str(roots_after_1[0].attributes.get(tracing.OPENINFERENCE_SESSION_ID_ATTR))
        self.assertTrue(sid1.startswith("engagement_agent:daily_roles:BerriAI/litellm:2026-11-29:"))
        self.assertEqual(roots_after_1[0].attributes.get("engagement.phase"), "completed")
        self.assertEqual(roots_after_1[0].attributes.get(tracing.AGENT_SOURCE_TYPE_ATTR), "discord")
        self.assertIn("discord.com/channels/", str(roots_after_1[0].attributes.get(tracing.AGENT_SOURCE_URL_ATTR)))

        # Child span inside poll inherits the exact same per-run session_id!
        ingest_spans = [s for s in self.tracer.spans if s.name == "ingest_merged_prs"]
        self.assertEqual(len(ingest_spans), 1)
        self.assertEqual(ingest_spans[0].attributes.get(tracing.OPENINFERENCE_SESSION_ID_ATTR), sid1)

        # Second call on the same day is skipped (already completed) -> ZERO new spans!
        before_skip_count = len(self.tracer.spans)
        r_skip = roles_sync.run_daily_roles_if_due(self.config, self.store, now, poll_fn=fake_poll)
        self.assertIsNone(r_skip)
        self.assertEqual(len(self.tracer.spans), before_skip_count)

        # Forced second run emits a NEW per-run session_id (distinct trace from run 1).
        r2 = roles_sync.run_daily_roles_if_due(self.config, self.store, now, force=True, poll_fn=fake_poll)
        self.assertIsNotNone(r2)
        roots_after_2 = [
            s for s in self.tracer.spans
            if s.attributes.get(tracing.OPENINFERENCE_SPAN_KIND_ATTR) == tracing.OPENINFERENCE_SPAN_KIND_AGENT
        ]
        self.assertEqual(len(roots_after_2), 2)
        sid2 = str(roots_after_2[1].attributes.get(tracing.OPENINFERENCE_SESSION_ID_ATTR))
        self.assertTrue(sid2.startswith("engagement_agent:daily_roles:BerriAI/litellm:2026-11-29:"))
        self.assertNotEqual(sid1, sid2)

        # Held DB lease skips cleanly with ZERO spans emitted.
        lease_key = roles_sync._lease_name("roles_daily", self.config.github_repository)
        self.assertTrue(roles_sync._try_acquire_lease(self.store, lease_key, "other-instance", 600.0, now=now))
        count_before_lease_skip = len(self.tracer.spans)
        r_lease = roles_sync.run_daily_roles_if_due(self.config, self.store, now, force=True, poll_fn=fake_poll)
        self.assertIsNone(r_lease)
        self.assertEqual(len(self.tracer.spans), count_before_lease_skip)

    def test_backfill_emits_zero_spans_when_lease_held(self) -> None:
        now = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
        lease_key = roles_sync._lease_name("roles_backfill", self.config.github_repository)
        self.assertTrue(roles_sync._try_acquire_lease(self.store, lease_key, "other-instance", 600.0, now=now))
        res = roles_sync.run_roles_backfill(self.config, self.store, now=now)
        self.assertIsNone(res)
        self.assertEqual(self.tracer.spans, [])

    def test_classifier_uses_per_run_session_id_and_stamps_user_id_and_tags(self) -> None:
        msg1 = {
            "id": "5001",
            "channel_id": "333333333333333333",
            "guild_id": "123456789012345678",
            "content": "please review https://github.com/BerriAI/litellm/pull/101",
            "author": {"id": "777000111", "bot": False},
        }
        msg2 = dict(msg1, id="5002")

        with mock.patch.object(review_job, "_classify_complete", return_value='{"review": true}'):
            asked1, nums1 = review_job.message_decision(self.config, msg1)
            asked2, nums2 = review_job.message_decision(self.config, msg2)

        self.assertTrue(asked1)
        self.assertEqual(nums1, [101])
        self.assertTrue(asked2)
        self.assertEqual(nums2, [101])

        roots = [
            s for s in self.tracer.spans
            if s.attributes.get(tracing.OPENINFERENCE_SPAN_KIND_ATTR) == tracing.OPENINFERENCE_SPAN_KIND_AGENT
        ]
        self.assertEqual(len(roots), 2)
        sid1 = str(roots[0].attributes.get(tracing.OPENINFERENCE_SESSION_ID_ATTR))
        sid2 = str(roots[1].attributes.get(tracing.OPENINFERENCE_SESSION_ID_ATTR))
        self.assertTrue(sid1.startswith("pr_review_agent:classifier:333333333333333333:"))
        self.assertTrue(sid2.startswith("pr_review_agent:classifier:333333333333333333:"))
        self.assertNotEqual(sid1, sid2)
        self.assertEqual(roots[0].attributes.get(tracing.OPENINFERENCE_USER_ID_ATTR), "777000111")
        self.assertIn("channel:333333333333333333", roots[0].attributes.get(tracing.OPENINFERENCE_TAGS_ATTR) or [])

    def test_support_agent_per_answer_session_id_stable_conversation_id_and_user_id(self) -> None:
        kb = support_agent.LiteLLMKnowledgeBase(store=self.store)
        kb._docs = [
            support_agent.KBDocument(
                doc_id="doc-routing",
                url="https://docs.litellm.ai/docs/routing",
                title="Router fallbacks",
                source="docs",
                content="Configure router fallbacks with model_list and fallbacks.",
                fetched_at="2026-11-29T00:00:00+00:00",
            )
        ]

        def fake_complete(_model, _messages):
            return json.dumps({
                "action": "reply",
                "confidence": 0.9,
                "reply": "Set `fallbacks` on your router config. https://docs.litellm.ai/docs/routing",
                "citations": ["https://docs.litellm.ai/docs/routing"],
            })

        msg1 = {
            "id": "9001",
            "guild_id": "123456789012345678",
            "content": "How do I configure router fallbacks in LiteLLM?",
            "author": {"id": "888111222", "bot": False},
        }
        msg2 = dict(msg1, id="9002")

        support_agent.handle_routed_message(
            self.config,
            self.store,
            "444444444444444444",
            msg1,
            kb=kb,
            complete=fake_complete,
            poster=lambda _ch, _txt: {"id": "reply-1"},
        )
        support_agent.reset_support_cooldowns()
        support_agent.handle_routed_message(
            self.config,
            self.store,
            "444444444444444444",
            msg2,
            kb=kb,
            complete=fake_complete,
            poster=lambda _ch, _txt: {"id": "reply-2"},
        )

        roots = [
            s for s in self.tracer.spans
            if s.attributes.get(tracing.OPENINFERENCE_SPAN_KIND_ATTR) == tracing.OPENINFERENCE_SPAN_KIND_AGENT
        ]
        self.assertEqual(len(roots), 2)
        self.assertEqual(roots[0].attributes.get(tracing.OPENINFERENCE_SESSION_ID_ATTR), "support_agent:444444444444444444:9001")
        self.assertEqual(roots[1].attributes.get(tracing.OPENINFERENCE_SESSION_ID_ATTR), "support_agent:444444444444444444:9002")
        self.assertEqual(roots[0].attributes.get(tracing.OPENINFERENCE_CONVERSATION_ID_ATTR), "support_agent:444444444444444444")
        self.assertEqual(roots[1].attributes.get(tracing.OPENINFERENCE_CONVERSATION_ID_ATTR), "support_agent:444444444444444444")
        self.assertEqual(roots[0].attributes.get(tracing.OPENINFERENCE_USER_ID_ATTR), "888111222")
        # Child spans inside the first root inherit the per-answer session_id.
        child_sids = {
            s.attributes.get(tracing.OPENINFERENCE_SESSION_ID_ATTR)
            for s in self.tracer.spans
            if s.parent is roots[0]
        }
        self.assertEqual(child_sids, {"support_agent:444444444444444444:9001"})

    def test_engagement_agent_roots_carry_consistent_source_url_and_metadata(self) -> None:
        engagement_agent.run_role_matching(
            [],
            self.config,
            self.store,
            members=[],
            now=datetime(2026, 11, 29, 12, 0, tzinfo=UTC),
            skip_github_enrichment=True,
        )
        roots = [
            s for s in self.tracer.spans
            if s.attributes.get(tracing.OPENINFERENCE_SPAN_KIND_ATTR) == tracing.OPENINFERENCE_SPAN_KIND_AGENT
        ]
        self.assertEqual(len(roots), 1)
        attrs = roots[0].attributes
        self.assertEqual(attrs.get(tracing.AGENT_SOURCE_TYPE_ATTR), "discord")
        self.assertEqual(attrs.get(tracing.AGENT_SOURCE_URL_ATTR), "https://discord.com/channels/123456789012345678/222222222222222222")
        self.assertEqual(attrs.get(tracing.AGENT_SOURCE_TITLE_ATTR), "Daily contributor role match")
        self.assertIn("task:role_matching", attrs.get(tracing.OPENINFERENCE_TAGS_ATTR) or [])

    def test_pr_review_routed_message_stamps_user_id_pr_tags_and_metadata(self) -> None:
        msg = {
            "id": "6100",
            "guild_id": "123456789012345678",
            "content": "please review https://github.com/BerriAI/litellm/pull/777",
            "author": {"id": "111222333", "bot": False},
        }
        with mock.patch.object(review_job, "handle_review_channel_message", return_value={"handled": True}):
            pr_review_agent.handle_routed_message(
                self.config,
                self.store,
                "333333333333333333",
                msg,
                route_info={"reason": "pr_url", "pr_numbers": [777]},
            )
        roots = [
            s for s in self.tracer.spans
            if s.attributes.get(tracing.OPENINFERENCE_SPAN_KIND_ATTR) == tracing.OPENINFERENCE_SPAN_KIND_AGENT
        ]
        self.assertEqual(len(roots), 1)
        attrs = roots[0].attributes
        self.assertEqual(attrs.get(tracing.OPENINFERENCE_USER_ID_ATTR), "111222333")
        self.assertIn("pr:777", attrs.get(tracing.OPENINFERENCE_TAGS_ATTR) or [])
        self.assertIn("channel:333333333333333333", attrs.get(tracing.OPENINFERENCE_TAGS_ATTR) or [])
        meta = json.loads(str(attrs.get(tracing.OPENINFERENCE_METADATA_ATTR)))
        self.assertEqual(meta["pr_numbers"], [777])


class PromptCachingAndCostControlTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.config = _make_config(self._tmp.name)
        self.store = Store(self.config.roles_db_path)
        self.tracer = _FakeTracer()
        self.provider = _FakeProvider(self.tracer)
        tracing._reset_tracing_state()
        tracing.install_tracer_provider(self.provider)

    def tearDown(self) -> None:
        tracing._reset_tracing_state()
        self.store.close()
        self._tmp.cleanup()

    def test_inject_anthropic_cache_control_breakpoints_and_non_mutation(self) -> None:
        messages = [
            {"role": "system", "content": "Stable system prompt " * 200},
            {"role": "user", "content": "PR #123 diff and context prefix"},
            {"role": "assistant", "content": "Checking files"},
            {"role": "tool", "tool_call_id": "c1", "content": '{"files": ["a.py"]}'},
            {"role": "assistant", "content": "Reading diff"},
            {"role": "tool", "tool_call_id": "c2", "content": '{"patch": "@@ -1 +1 @@"}'},
        ]
        snapshot_before = json.dumps(messages)

        # Anthropic model gets system + first user + rolling tail (3 breakpoints <= 4 max).
        cached = review_llm.inject_anthropic_cache_control(messages, "anthropic/claude-opus-4-6")
        self.assertEqual(json.dumps(messages), snapshot_before)  # original not mutated

        breakpoints = []
        for idx, msg in enumerate(cached):
            content = msg.get("content")
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and "cache_control" in block:
                        breakpoints.append((idx, block["cache_control"]))
        self.assertEqual(len(breakpoints), 3)
        self.assertEqual([i for i, _ in breakpoints], [0, 1, 5])
        for _, cc in breakpoints:
            self.assertEqual(cc, {"type": "ephemeral"})

        # Re-injecting on already-cached messages strips stale breakpoints and keeps <= 4.
        extended = list(cached) + [{"role": "assistant", "content": "Next"}, {"role": "tool", "tool_call_id": "c3", "content": "ok"}]
        recached = review_llm.inject_anthropic_cache_control(extended, "anthropic/claude-opus-4-6")
        re_bp = [
            idx
            for idx, msg in enumerate(recached)
            if isinstance(msg.get("content"), list)
            and any(isinstance(b, dict) and "cache_control" in b for b in msg["content"])
        ]
        self.assertEqual(re_bp, [0, 1, 7])
        self.assertLessEqual(len(re_bp), 4)

        # Non-Anthropic model is left untouched.
        untouched = review_llm.inject_anthropic_cache_control(messages, "openai/gpt-5.4-mini")
        self.assertEqual(untouched, messages)

    def test_extract_usage_tokens_handles_anthropic_and_openai_cache_fields(self) -> None:
        anthropic_resp = {
            "usage": {
                "prompt_tokens": 20000,
                "completion_tokens": 400,
                "cache_read_input_tokens": 18000,
                "cache_creation_input_tokens": 1500,
            }
        }
        a_toks = review_llm.extract_usage_tokens(anthropic_resp)
        self.assertEqual(a_toks["input_tokens"], 20000)
        self.assertEqual(a_toks["output_tokens"], 400)
        self.assertEqual(a_toks["cache_read_tokens"], 18000)
        self.assertEqual(a_toks["cache_creation_tokens"], 1500)

        openai_style_resp = {
            "usage": {
                "prompt_tokens": 10000,
                "completion_tokens": 300,
                "prompt_tokens_details": {"cached_tokens": 8500},
            }
        }
        o_toks = review_llm.extract_usage_tokens(openai_style_resp)
        self.assertEqual(o_toks["cache_read_tokens"], 8500)

        # Cache-read cost must be dramatically cheaper than uncached input cost.
        uncached_cost = review_llm.estimate_cost_usd(
            "anthropic/claude-opus-4-6", input_tokens=20000, output_tokens=400, cache_read_tokens=0
        )
        cached_cost = review_llm.estimate_cost_usd(
            "anthropic/claude-opus-4-6", input_tokens=20000, output_tokens=400, cache_read_tokens=18000
        )
        self.assertLess(cached_cost, uncached_cost * 0.4)

    def test_complete_litellm_injects_cache_control_and_updates_cost_tracker(self) -> None:
        captured_kwargs: dict = {}

        def fake_completion(**kwargs):
            captured_kwargs.update(kwargs)
            return {
                "choices": [{"message": {"content": '{"verdict": "looks good"}'}}],
                "usage": {
                    "prompt_tokens": 12000,
                    "completion_tokens": 150,
                    "cache_read_input_tokens": 10000,
                    "cache_creation_input_tokens": 0,
                },
            }

        fake_litellm = types.SimpleNamespace(completion=fake_completion)
        with mock.patch.dict(sys.modules, {"litellm": fake_litellm}):
            with review_llm.cost_tracking_scope(1.0) as tracker:
                out = review_llm.complete_litellm(
                    "anthropic/claude-sonnet-4-6",
                    [
                        {"role": "system", "content": "Review rules"},
                        {"role": "user", "content": "PR diff"},
                    ],
                )
        self.assertIn("looks good", out)
        sent_msgs = captured_kwargs["messages"]
        self.assertIsInstance(sent_msgs[0]["content"], list)
        self.assertEqual(sent_msgs[0]["content"][0]["cache_control"], {"type": "ephemeral"})
        self.assertEqual(tracker.llm_calls, 1)
        self.assertEqual(tracker.cache_read_tokens, 10000)
        self.assertGreater(tracker.cost_usd, 0.0)

    def test_routing_uses_cheaper_models_for_substeps_and_followups(self) -> None:
        for substep in ("intent", "classify", "plan", "substep", "summarize", "triage"):
            route = routing.select_review_model(self.config, substep)
            self.assertEqual(route.primary, routing.FAST_MODEL)

        followup = routing.select_review_model(self.config, "followup")
        self.assertNotEqual(followup.primary, routing.STRONG_REVIEW_MODEL)
        self.assertEqual(followup.primary, routing.FALLBACK_REVIEW_MODEL)

        review = routing.select_review_model(self.config, "review")
        self.assertEqual(review.primary, routing.STRONG_REVIEW_MODEL)
        compose = routing.select_review_model(self.config, "compose")
        self.assertEqual(compose.primary, routing.STRONG_REVIEW_MODEL)

    def test_summarize_large_diff_and_tool_deduplication(self) -> None:
        huge_lock = "\n".join(f"+line {i}" for i in range(400))
        lock_summary = review_agent.summarize_large_diff("package-lock.json", huge_lock)
        self.assertTrue(lock_summary["generated_or_lockfile"])
        self.assertTrue(lock_summary["truncated"])
        self.assertLess(len(lock_summary["patch"]), 1000)

        huge_py = "\n".join(f"@@ -{i},1 +{i},1 @@\n+x = {i}\n" + ("# padding\n" * 4) for i in range(200))
        py_summary = review_agent.summarize_large_diff("litellm/router.py", huge_py, max_chars=2000)
        self.assertTrue(py_summary["truncated"])
        self.assertGreater(py_summary["omitted_hunks"], 0)
        self.assertLessEqual(len(py_summary["patch"]), 2200)

        # Tool output deduplication when enabled on ReviewContext.
        ctx = review_agent.ReviewContext(
            config=self.config,
            store=self.store,
            number=55,
            thread_id="777",
            files=[{"filename": "litellm/router.py", "status": "modified", "additions": 2, "deletions": 1, "patch": "@@ -1 +1 @@\n+x = 1"}],
            dedupe_repeated_tool_outputs=True,
        )
        first = json.loads(review_agent.execute_tool(ctx, "read_file_diff", {"path": "litellm/router.py"}))
        second = json.loads(review_agent.execute_tool(ctx, "read_file_diff", {"path": "litellm/router.py"}))
        self.assertIn("patch", first)
        self.assertTrue(second.get("deduplicated"))

        # After review_bundle runs, redundant list_files returns deduplicated notice.
        ctx.seen_tool_calls.add(("review_bundle", "{}"))
        redundant_files = json.loads(review_agent.execute_tool(ctx, "list_files", {}))
        self.assertTrue(redundant_files.get("deduplicated"))

    def test_run_agent_loop_budget_guard_degrades_then_stops_on_cost_cap(self) -> None:
        models_called: list[str] = []

        def fake_complete(model, _messages, _tools, *, timeout):
            models_called.append(model)
            # Each call costs $0.40 -> turn 1 ($0.40) stays Opus, turn 2 ($0.80 >= 60%) degrades to Sonnet,
            # turn 3 ($1.20 >= $1.00) stops loop with exhausted="cost".
            return review_agent.Completion(
                content=None,
                tool_calls=[review_agent.ToolCall(f"c{len(models_called)}", "list_files", {})],
                total_tokens=10000,
                input_tokens=9000,
                output_tokens=1000,
                cache_read_tokens=5000,
                cost_usd=0.40,
            )

        res = review_agent.run_agent_loop(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}],
            model=routing.STRONG_REVIEW_MODEL,
            complete=fake_complete,
            execute=lambda _n, _a: "{}",
            max_steps=10,
            max_tokens=0,
            timeout_seconds=0,
            max_cost_usd=1.0,
            degrade_model=routing.FALLBACK_REVIEW_MODEL,
        )
        self.assertEqual(res.exhausted, "cost")
        self.assertTrue(res.budget_degraded)
        self.assertEqual(models_called, [routing.STRONG_REVIEW_MODEL, routing.STRONG_REVIEW_MODEL, routing.FALLBACK_REVIEW_MODEL])
        self.assertEqual(res.cache_read_tokens, 15000)
        self.assertAlmostEqual(res.cost_usd, 1.20, places=4)

    def test_sdk_session_propagates_session_cache_control_degrades_and_records_cost_on_root(self) -> None:
        seen_model_settings: list[dict] = []
        seen_in_get_response: list[tuple[str | None, str | None]] = []
        run_models: list[str] = []

        class FakeLitellmModel:
            def __init__(self, model: str) -> None:
                self.model = model

            async def get_response(self, *args, **kwargs):
                seen_in_get_response.append((tracing.current_session_id(), tracing._ACTIVE_LLM_MODEL.get()))
                return {"ok": True}

        class FakeModelSettings:
            def __init__(self, **kwargs) -> None:
                self.kwargs = kwargs
                self.extra_args = kwargs.get("extra_args")
                seen_model_settings.append(kwargs)

        class FakeAgent:
            def __init__(self, **kwargs) -> None:
                self.model = kwargs["model"]
                self.model_settings = kwargs["model_settings"]

        class FakeRunHooks:
            pass

        class FakeRunner:
            @staticmethod
            async def run(agent_obj, _prompt, *, context, max_turns, hooks):
                run_models.append(agent_obj.model.model)
                await agent_obj.model.get_response(model_settings=agent_obj.model_settings)
                if len(run_models) == 1:
                    # Turn 1 on Opus: crosses 60% of $0.50 budget (~$0.339) while requesting tools -> triggers degrade!
                    resp1 = {
                        "usage": {
                            "input_tokens": 50000,
                            "output_tokens": 5000,
                            "cache_read_input_tokens": 8000,
                        },
                        "output": [{"type": "function_call", "name": "read_file_diff"}],
                    }
                    await hooks.on_llm_end(None, agent_obj, resp1)
                else:
                    # Finalize turn on degraded Sonnet: submits verdict cleanly with cache hits!
                    resp2 = {
                        "usage": {
                            "input_tokens": 12000,
                            "output_tokens": 500,
                            "cache_read_input_tokens": 10000,
                        },
                        "output": [],
                    }
                    context.verdict_posted = True
                    context.verdict = "looks good"
                    context.verdict_ready = True
                    await hooks.on_llm_end(None, agent_obj, resp2)
                return types.SimpleNamespace(final_output="looks good")

        fake_sdk = types.SimpleNamespace(
            Agent=FakeAgent,
            Runner=FakeRunner,
            ModelSettings=FakeModelSettings,
            RunHooks=FakeRunHooks,
            RunContextWrapper=object,
            LitellmModel=FakeLitellmModel,
            MaxTurnsExceeded=RuntimeError,
            function_tool=lambda **_kw: (lambda fn: fn),
            set_tracing_disabled=lambda _v: None,
        )

        cfg = _make_config(self._tmp.name, review_max_cost_usd=0.50)
        outer_sid = "pr_review_agent:333333333333333333:msg-999"
        with mock.patch.object(review_agent, "_load_sdk", return_value=fake_sdk):
            with tracing.agent_span(tracing.AGENT_PR_REVIEW, session_id=outer_sid):
                result = review_agent.run_review_session(
                    cfg,
                    self.store,
                    4242,
                    "777777777777777777",
                    mode="review",
                    post_to_discord=False,
                )

        # Degraded from Opus to Sonnet when crossing 60% budget.
        self.assertEqual(run_models, [routing.STRONG_REVIEW_MODEL, routing.FALLBACK_REVIEW_MODEL])
        self.assertTrue(result.budget_degraded)
        self.assertEqual(result.cache_read_tokens, 18000)
        self.assertGreater(result.cost_usd, 0.0)

        # SDK model calls carried the outer session.id and normalized llm.model_name.
        self.assertEqual(seen_in_get_response[0], (outer_sid, routing.STRONG_REVIEW_MODEL))
        self.assertEqual(seen_in_get_response[1], (outer_sid, routing.FALLBACK_REVIEW_MODEL))

        # ModelSettings injected Anthropic cache_control_injection_points and inherited outer session_id.
        self.assertIn("cache_control_injection_points", seen_model_settings[0].get("extra_args") or {})
        self.assertEqual(seen_model_settings[0]["metadata"]["session_id"], outer_sid)

        # pr_review_agent root span carries review.cost_usd and review.cache_read_tokens.
        root = self.tracer.spans[0]
        self.assertEqual(root.name, tracing.AGENT_PR_REVIEW)
        self.assertGreater(float(root.attributes.get("review.cost_usd") or 0.0), 0.0)
        self.assertEqual(root.attributes.get("review.cache_read_tokens"), 18000)
        self.assertTrue(root.attributes.get("review.budget_degraded"))

    def test_compose_skips_llm_rewrite_when_cost_tracker_over_budget(self) -> None:
        plan = review_planner.ReviewPlan(
            intent="review",
            pr_numbers=(10, 11),
            specific_asks=(),
            should_act=True,
            reason="pr_url_review_request",
            model_id="heuristic",
            source="heuristic",
        )
        outcomes = [
            review_planner.PRReviewOutcome(number=10, status="reviewed", verdict="looks good"),
            review_planner.PRReviewOutcome(number=11, status="reviewed", verdict="needs work", bullets=("a.py:1 fix bug",)),
        ]
        with mock.patch.object(review_planner, "_has_model_credentials", return_value=True):
            with mock.patch.object(review_planner, "complete_with_fallback", side_effect=AssertionError("must not call LLM when over budget")):
                with review_llm.cost_tracking_scope(0.10) as tracker:
                    tracker.record_call("anthropic/claude-opus-4-6", input_tokens=1000, output_tokens=100, cost_usd=0.12)
                    composed = review_planner.compose_consolidated_review(self.config, plan, outcomes)

        self.assertEqual(composed.model_used, "deterministic")
        self.assertFalse(composed.rewritten)
        self.assertEqual(composed.covered_prs, (10, 11))

    def test_config_review_max_cost_usd_default_and_env_override(self) -> None:
        base_env = {
            "DISCORD_BOT_TOKEN": "tok",
            "OSS_CONTRIBUTIONS_CHANNEL_ID": "222222222222222222",
            "ANNOUNCEMENTS_CHANNEL_ID": "333333333333333333",
        }
        cfg_default = get_config(base_env)
        self.assertEqual(cfg_default.review_max_cost_usd, 1.0)

        cfg_override = get_config({**base_env, "REVIEW_MAX_COST_USD": "0.65"})
        self.assertAlmostEqual(cfg_override.review_max_cost_usd, 0.65, places=4)


if __name__ == "__main__":
    unittest.main()
