import asyncio
import json
import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from contributor_bot import message_router
from contributor_bot.config import Config
from contributor_bot.routing import TierClassifier
from contributor_bot.store import Store
from contributor_bot.support_agent import (
    LiteLLMKnowledgeBase,
    reset_support_cooldowns,
)
from contributor_bot.tracing import (
    AGENT_PR_REVIEW,
    AGENT_SUPPORT,
    OPENINFERENCE_AGENT_NAME_ATTR,
    OPENINFERENCE_INPUT_VALUE_ATTR,
    OPENINFERENCE_OUTPUT_VALUE_ATTR,
    OPENINFERENCE_SPAN_KIND_AGENT,
    OPENINFERENCE_SPAN_KIND_ATTR,
    OPENINFERENCE_SPAN_KIND_CHAIN,
    _reset_tracing_state,
    install_tracer_provider,
)


class _FakeSpanContext:
    def __init__(self, trace_id: int, span_id: int) -> None:
        self.trace_id = trace_id
        self.span_id = span_id
        self.is_valid = True


class _FakeSpan:
    def __init__(self, name: str, trace_id: int, span_id: int, parent_span_id: int | None) -> None:
        self.name = name
        self._ctx = _FakeSpanContext(trace_id, span_id)
        self.parent = _FakeSpanContext(trace_id, parent_span_id) if parent_span_id is not None else None
        self.attributes: dict[str, object] = {}
        self.status = None

    def get_span_context(self) -> _FakeSpanContext:
        return self._ctx

    def set_attribute(self, key: str, value: object) -> None:
        self.attributes[key] = value

    def set_status(self, status: object) -> None:
        self.status = status

    def record_exception(self, exc: Exception) -> None:
        self.attributes["exception"] = str(exc)


class _FakeTracer:
    def __init__(self, spans: list[_FakeSpan]) -> None:
        self._spans = spans
        self._stack: list[_FakeSpan] = []
        self._next_id = 1

    def start_as_current_span(self, name: str):
        tracer = self

        class _Ctx:
            def __enter__(self) -> _FakeSpan:
                parent = tracer._stack[-1] if tracer._stack else None
                trace_id = parent.get_span_context().trace_id if parent else tracer._next_id
                span_id = tracer._next_id
                tracer._next_id += 1
                parent_id = parent.get_span_context().span_id if parent else None
                span = _FakeSpan(name, trace_id, span_id, parent_id)
                tracer._stack.append(span)
                return span

            def __exit__(self, exc_type, exc, tb) -> None:
                span = tracer._stack.pop()
                tracer._spans.append(span)

        return _Ctx()


class _FakeTracerProvider:
    def __init__(self) -> None:
        self.spans: list[_FakeSpan] = []
        self._tracer = _FakeTracer(self.spans)

    def get_tracer(self, _name: str) -> _FakeTracer:
        return self._tracer

    def force_flush(self, timeout_millis: int = 1000) -> bool:
        return True


def _base_config(db_path: str, **overrides) -> Config:
    params = dict(
        discord_token="discord-test-token",
        contributions_channel_id="111111111111111111",
        announcements_channel_id="222222222222222222",
        github_repository="BerriAI/litellm",
        roles_db_path=db_path,
        pr_review_enabled=True,
        review_channel_ids=("333333333333333333",),
        review_watch_all_channels=False,
        review_classify=True,
        typesafe_api_key="ts-test-key",
        review_decision_model="jev-latest",
        decision_reply_threshold=0.7,
        support_agent_channel_ids=(),
        support_agent_exclude_channel_ids=(),
    )
    params.update(overrides)
    return Config(**params)


def _make_mock_kb(store: Store) -> LiteLLMKnowledgeBase:
    kb = LiteLLMKnowledgeBase(
        store=store,
        repository="BerriAI/litellm",
        llms_txt_fetcher=lambda: (
            "# LiteLLM Docs\n"
            "- [Virtual Keys](https://docs.litellm.ai/docs/proxy/virtual_keys): "
            "Call POST /key/generate with max_budget and rpm_limit to create virtual keys.\n"
        ),
        blog_rss_fetcher=lambda: "",
        readme_fetcher=lambda: "",
        doc_page_fetcher=lambda _url: (
            "# Virtual Keys\nCall POST /key/generate with max_budget and rpm_limit to create virtual keys.\n"
        ),
    )
    kb.refresh()
    return kb


def _jev_payload(
    *,
    should_reply: float,
    route: str,
    score: float = 0.2,
    route_confidence: float = 0.92,
    model: str = "jev-1.14.0",
    tokens: int = 160,
) -> dict:
    return {
        "model": model,
        "answers": {
            "should_reply": {"type": "noul", "noul": should_reply},
            "route": {"type": "choice", "choice": route, "confidence": route_confidence},
            "complexity": {"type": "score", "score": score, "confidence": 0.85},
        },
        "usage": {"input_tokens": tokens, "output_tokens": 24},
    }


def _parent_name(span: _FakeSpan, spans: list[_FakeSpan]) -> str | None:
    if span.parent is None:
        return None
    for candidate in spans:
        if candidate.get_span_context().span_id == span.parent.span_id:
            return candidate.name
    return None


class JevMessageRouterTests(unittest.TestCase):
    def setUp(self) -> None:
        _reset_tracing_state()
        reset_support_cooldowns()
        message_router.reset_router_state()
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tmp.name) / "state.db")
        self.store = Store(self.db_path)

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()
        _reset_tracing_state()
        reset_support_cooldowns()
        message_router.reset_router_state()

    def test_cheap_prefilters_skip_without_calling_jev_or_emitting_spans(self) -> None:
        provider = _FakeTracerProvider()
        install_tracer_provider(provider)
        cfg = _base_config(self.db_path, support_agent_exclude_channel_ids=("888888888888888888",))

        self.store.record_support_reply(
            "710000000000000001",
            "444444444444444444",
            action="reply",
            posted_message_id="710000000000000099",
            replied_at="2026-11-28T00:00:00Z",
        )
        self.store.upsert_review_request(
            repository="BerriAI/litellm",
            number=1234,
            channel_id="333333333333333333",
            message_id="710000000000000002",
            status="done",
            source="gateway",
            now_iso="2026-11-28T00:01:00Z",
        )

        called = []

        def fail_if_called(body: bytes):
            called.append(body)
            raise AssertionError("Jev must not be called for prefiltered messages")

        cases = [
            ("444444444444444444", {"id": "710000000000000010", "guild_id": "222222222222222222", "author": {"id": "1", "bot": True}, "content": "how do I configure virtual keys?"}),
            ("444444444444444444", {"id": "710000000000000011", "guild_id": "222222222222222222", "webhook_id": "999", "author": {"id": "1", "bot": False}, "content": "how do I configure virtual keys?"}),
            ("444444444444444444", {"id": "710000000000000012", "guild_id": None, "channel_type": 1, "author": {"id": "1", "bot": False}, "content": "how do I configure virtual keys?"}),
            ("444444444444444444", {"id": "710000000000000013", "guild_id": "222222222222222222", "author": {"id": "1", "bot": False}, "content": "   "}),
            ("444444444444444444", {"id": "710000000000000001", "guild_id": "222222222222222222", "author": {"id": "1", "bot": False}, "content": "already replied support question?"}),
            ("333333333333333333", {"id": "710000000000000002", "guild_id": "222222222222222222", "author": {"id": "1", "bot": False}, "content": "please review https://github.com/BerriAI/litellm/pull/1234"}),
            ("888888888888888888", {"id": "710000000000000014", "guild_id": "222222222222222222", "author": {"id": "1", "bot": False}, "content": "how do I configure virtual keys?"}),
            ("444444444444444444", {"id": "710000000000000015", "guild_id": "222222222222222222", "author": {"id": "1", "bot": False}, "content": "thanks"}),
        ]

        for cid, msg in cases:
            decision = message_router.route_and_dispatch_message(
                cfg,
                self.store,
                cid,
                msg,
                jev_transport=fail_if_called,
                none_trace_sample_rate=1.0,
            )
            self.assertEqual(decision.target, message_router.ROUTE_NONE)
            self.assertEqual(decision.source, "prefilter")

        self.assertEqual(called, [])
        self.assertEqual(provider.spans, [])

    def test_single_jev_call_sends_sanitized_context_and_reuses_tier_without_second_call(self) -> None:
        cfg = _base_config(self.db_path)
        channel_id = "444444444444444444"
        message_router.record_channel_message(
            channel_id,
            {
                "id": "720000000000000001",
                "author": {"id": "11", "username": "alice", "bot": False},
                "content": "Trying to set up LiteLLM proxy with @everyone and sk-secret123456789012345678",
            },
        )
        message_router.record_channel_message(
            channel_id,
            {
                "id": "720000000000000002",
                "author": {"id": "12", "username": "aria", "bot": True},
                "content": "Which config setting are you stuck on?",
            },
        )

        captured_bodies: list[dict] = []

        def mock_jev(body: bytes) -> dict:
            captured_bodies.append(json.loads(body.decode("utf-8")))
            return _jev_payload(should_reply=0.92, route="support_question", score=0.35)

        msg = {
            "id": "720000000000000003",
            "guild_id": "222222222222222222",
            "channel_id": channel_id,
            "channel_name": "proxy-help",
            "channel_type": 11,
            "parent_id": "444444444444444400",
            "is_thread": True,
            "type": 19,
            "message_reference": {"message_id": "720000000000000002", "author_id": "12", "author_bot": True},
            "author": {"id": "11", "username": "alice", "bot": False},
            "content": "How do I set max_budget on a virtual key?",
        }

        decision = message_router.classify_route(cfg, channel_id, msg, store=self.store, jev_transport=mock_jev)

        self.assertEqual(len(captured_bodies), 1)
        self.assertEqual(captured_bodies[0]["model"], "jev-latest")
        self.assertEqual(set(captured_bodies[0]["questions"].keys()), {"should_reply", "route", "complexity"})
        self.assertEqual(
            set(captured_bodies[0]["questions"]["route"]["criteria"].keys()),
            {"pr_review", "support_question", "none"},
        )

        sent_state = json.loads(captured_bodies[0]["state"])
        self.assertEqual(sent_state["channel"], "proxy-help")
        self.assertEqual(sent_state["message"], "How do I set max_budget on a virtual key?")
        sent_context = json.loads(sent_state["context"])
        self.assertTrue(sent_context["is_thread"])
        self.assertTrue(sent_context["is_reply"])
        self.assertFalse(sent_context["reply_to_other_human"])
        self.assertEqual(len(sent_context["recent_messages"]), 2)
        self.assertNotIn("@everyone", sent_context["recent_messages"][0]["content"])
        self.assertNotIn("sk-secret123456789012345678", sent_context["recent_messages"][0]["content"])
        self.assertTrue(sent_context["recent_messages"][1]["is_bot"])

        self.assertEqual(decision.target, AGENT_SUPPORT)
        self.assertEqual(decision.source, "jev")
        self.assertEqual(decision.model, "jev-1.14.0")
        self.assertAlmostEqual(decision.confidence or 0.0, 0.92)
        self.assertEqual(decision.tier, "SIMPLE")

        # Autorouter TierClassifier reuses decision_tier from trace/metadata with zero second Jev call.
        tier = asyncio.run(TierClassifier().classify(types.SimpleNamespace(metadata=decision.to_trace_dict())))
        self.assertEqual(tier, "SIMPLE")
        self.assertEqual(len(captured_bodies), 1)

    def test_jev_pr_review_routes_to_pr_review_agent_with_child_route_message_span(self) -> None:
        provider = _FakeTracerProvider()
        install_tracer_provider(provider)
        cfg = _base_config(self.db_path)
        calls = []

        def mock_jev(body: bytes) -> dict:
            calls.append(body)
            return _jev_payload(should_reply=0.95, route="pr_review", score=1.8)

        msg = {
            "id": "730000000000000001",
            "guild_id": "222222222222222222",
            "channel_name": "pr-reviews",
            "author": {"id": "710000000000000001", "bot": False},
            "content": "hey aria could you review https://github.com/BerriAI/litellm/pull/4567?",
        }

        with mock.patch("contributor_bot.review_job._spawn_review") as spawn, \
             mock.patch("contributor_bot.review_job.acknowledge_message"):
            decision = message_router.route_and_dispatch_message(
                cfg,
                self.store,
                "333333333333333333",
                msg,
                jev_transport=mock_jev,
            )

        self.assertEqual(len(calls), 1)
        self.assertEqual(decision.target, AGENT_PR_REVIEW)
        self.assertEqual(decision.source, "jev")
        self.assertEqual(decision.tier, "COMPLEX")
        self.assertEqual(decision.pr_numbers, (4567,))
        spawn.assert_called_once()

        spans = provider.spans
        agent_spans = [
            s for s in spans
            if s.attributes.get(OPENINFERENCE_SPAN_KIND_ATTR) == OPENINFERENCE_SPAN_KIND_AGENT
        ]
        self.assertEqual([s.attributes.get(OPENINFERENCE_AGENT_NAME_ATTR) for s in agent_spans], [AGENT_PR_REVIEW])
        route_spans = [s for s in spans if s.name == "route_message"]
        self.assertEqual(len(route_spans), 1)
        self.assertEqual(route_spans[0].attributes.get(OPENINFERENCE_SPAN_KIND_ATTR), OPENINFERENCE_SPAN_KIND_CHAIN)
        self.assertEqual(route_spans[0].attributes.get("router.source"), "jev")
        self.assertEqual(route_spans[0].attributes.get("router.tier"), "COMPLEX")
        self.assertEqual(_parent_name(route_spans[0], spans), AGENT_PR_REVIEW)
        self.assertIn("4567", str(route_spans[0].attributes.get(OPENINFERENCE_OUTPUT_VALUE_ATTR)))
        self.assertIn("pr-reviews", str(route_spans[0].attributes.get(OPENINFERENCE_INPUT_VALUE_ATTR)))

    def test_jev_support_question_routes_to_support_agent_with_child_route_message_span(self) -> None:
        provider = _FakeTracerProvider()
        install_tracer_provider(provider)
        cfg = _base_config(self.db_path)
        kb = _make_mock_kb(self.store)
        posted: list[str] = []
        calls = []

        def mock_jev(body: bytes) -> dict:
            calls.append(body)
            return _jev_payload(should_reply=0.91, route="support_question", score=0.4)

        msg = {
            "id": "740000000000000001",
            "guild_id": "222222222222222222",
            "channel_name": "general",
            "author": {"id": "710000000000000002", "bot": False},
            "content": "How do I set per-key budget caps on LiteLLM proxy?",
        }

        decision = message_router.route_and_dispatch_message(
            cfg,
            self.store,
            "444444444444444444",
            msg,
            kb=kb,
            jev_transport=mock_jev,
            support_complete=lambda _s, _u: json.dumps({
                "action": "reply",
                "confidence": 0.92,
                "reply": "Pass `max_budget` to `POST /key/generate` to cap spend per virtual key. https://docs.litellm.ai/docs/proxy/virtual_keys",
                "citations": ["https://docs.litellm.ai/docs/proxy/virtual_keys"],
            }),
            support_poster=lambda _cid, body: posted.append(body),
        )

        self.assertEqual(len(calls), 1)
        self.assertEqual(decision.target, AGENT_SUPPORT)
        self.assertEqual(decision.source, "jev")
        self.assertEqual(decision.tier, "SIMPLE")
        self.assertEqual(len(posted), 1)

        spans = provider.spans
        agent_spans = [
            s for s in spans
            if s.attributes.get(OPENINFERENCE_SPAN_KIND_ATTR) == OPENINFERENCE_SPAN_KIND_AGENT
        ]
        self.assertEqual([s.attributes.get(OPENINFERENCE_AGENT_NAME_ATTR) for s in agent_spans], [AGENT_SUPPORT])
        route_spans = [s for s in spans if s.name == "route_message"]
        self.assertEqual(len(route_spans), 1)
        self.assertEqual(route_spans[0].attributes.get(OPENINFERENCE_SPAN_KIND_ATTR), OPENINFERENCE_SPAN_KIND_CHAIN)
        self.assertEqual(route_spans[0].attributes.get("router.source"), "jev")
        self.assertEqual(route_spans[0].attributes.get("router.tier"), "SIMPLE")
        self.assertEqual(_parent_name(route_spans[0], spans), AGENT_SUPPORT)

    def test_jev_none_and_below_threshold_do_nothing_with_sampled_root_chain_span(self) -> None:
        provider = _FakeTracerProvider()
        install_tracer_provider(provider)
        cfg = _base_config(self.db_path, decision_reply_threshold=0.7)

        msg_chat = {
            "id": "750000000000000001",
            "guild_id": "222222222222222222",
            "channel_name": "general",
            "author": {"id": "710000000000000003", "bot": False},
            "content": "haha yeah that deploy went super smoothly today",
        }
        decision_none = message_router.route_and_dispatch_message(
            cfg,
            self.store,
            "444444444444444444",
            msg_chat,
            jev_transport=lambda _b: _jev_payload(should_reply=0.12, route="none", score=0.1),
            none_trace_sample_rate=1.0,
        )
        self.assertEqual(decision_none.target, message_router.ROUTE_NONE)
        self.assertEqual(decision_none.source, "jev")
        self.assertEqual(len(provider.spans), 2)
        root_span = next(
            s for s in provider.spans
            if s.attributes.get(OPENINFERENCE_SPAN_KIND_ATTR) == OPENINFERENCE_SPAN_KIND_AGENT
        )
        route_span = next(s for s in provider.spans if s.name == "route_message")
        self.assertEqual(root_span.name, "aria-router")
        self.assertEqual(root_span.attributes.get(OPENINFERENCE_AGENT_NAME_ATTR), "aria-router")
        self.assertIsNone(root_span.parent)
        self.assertEqual(route_span.attributes.get(OPENINFERENCE_SPAN_KIND_ATTR), OPENINFERENCE_SPAN_KIND_CHAIN)
        self.assertEqual(route_span.attributes.get("router.source"), "jev")
        self.assertEqual(route_span.attributes.get("router.target"), message_router.ROUTE_NONE)
        self.assertEqual(_parent_name(route_span, provider.spans), "aria-router")

        # Below DECISION_REPLY_THRESHOLD -> silent; sample_rate=0.0 emits zero spans.
        provider.spans.clear()
        msg_low = {
            "id": "750000000000000002",
            "guild_id": "222222222222222222",
            "channel_name": "general",
            "author": {"id": "710000000000000003", "bot": False},
            "content": "maybe something with proxy config?",
        }
        decision_low = message_router.route_and_dispatch_message(
            cfg,
            self.store,
            "444444444444444444",
            msg_low,
            jev_transport=lambda _b: _jev_payload(should_reply=0.45, route="support_question", score=0.4),
            none_trace_sample_rate=0.0,
        )
        self.assertEqual(decision_low.target, message_router.ROUTE_NONE)
        self.assertEqual(decision_low.source, "jev")
        self.assertTrue(decision_low.reason.startswith("below_confidence_threshold:"))
        self.assertEqual(provider.spans, [])

    def test_missing_typesafe_key_or_jev_error_falls_back_to_haiku_json(self) -> None:
        provider = _FakeTracerProvider()
        install_tracer_provider(provider)
        kb = _make_mock_kb(self.store)

        # 1. Missing TYPESAFE_API_KEY -> existing Haiku JSON fallback (source="fallback").
        no_key_cfg = _base_config(self.db_path, typesafe_api_key=None)
        posted: list[str] = []
        with mock.patch.dict(os.environ, {}, clear=True):
            decision = message_router.route_and_dispatch_message(
                no_key_cfg,
                self.store,
                "444444444444444444",
                {
                    "id": "760000000000000001",
                    "guild_id": "222222222222222222",
                    "channel_name": "general",
                    "author": {"id": "1", "bot": False},
                    "content": "how do I set a budget per virtual key on proxy?",
                },
                kb=kb,
                haiku_complete=lambda _prompt: json.dumps({
                    "reply": True,
                    "route": "support_question",
                    "confidence": 0.9,
                    "reason": "virtual key budget question",
                }),
                support_complete=lambda _s, _u: json.dumps({
                    "action": "reply",
                    "confidence": 0.9,
                    "reply": "Pass `max_budget` to `POST /key/generate`. https://docs.litellm.ai/docs/proxy/virtual_keys",
                    "citations": ["https://docs.litellm.ai/docs/proxy/virtual_keys"],
                }),
                support_poster=lambda _cid, body: posted.append(body),
            )
        self.assertEqual(decision.target, AGENT_SUPPORT)
        self.assertEqual(decision.source, "fallback")
        self.assertEqual(decision.fallback_detail, "haiku")
        self.assertEqual(len(posted), 1)
        route_spans = [s for s in provider.spans if s.name == "route_message"]
        self.assertEqual(len(route_spans), 1)
        self.assertEqual(route_spans[0].attributes.get("router.source"), "fallback")

        # 2. Jev transport raises error -> falls back to Haiku JSON.
        key_cfg = _base_config(self.db_path, typesafe_api_key="ts-key")
        message_router.reset_router_state()

        def broken_jev(_body: bytes) -> dict:
            raise RuntimeError("typesafe 503")

        decision_err = message_router.classify_route(
            key_cfg,
            "333333333333333333",
            {
                "id": "760000000000000002",
                "guild_id": "222222222222222222",
                "channel_name": "pr-reviews",
                "author": {"id": "2", "bot": False},
                "content": "could you review https://github.com/BerriAI/litellm/pull/9991?",
            },
            store=self.store,
            jev_transport=broken_jev,
            haiku_complete=lambda _prompt: json.dumps({
                "reply": True,
                "route": "pr_review",
                "confidence": 0.93,
                "reason": "PR review request",
            }),
        )
        self.assertEqual(decision_err.target, AGENT_PR_REVIEW)
        self.assertEqual(decision_err.source, "fallback")
        self.assertEqual(decision_err.fallback_detail, "haiku")
        self.assertEqual(decision_err.pr_numbers, (9991,))


if __name__ == "__main__":
    unittest.main()
