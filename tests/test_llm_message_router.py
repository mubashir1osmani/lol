import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from contributor_bot import message_router
from contributor_bot.config import Config
from contributor_bot.review_llm import ResponsesResult, ResponseToolCall
from contributor_bot.routing import FAST_MODEL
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


def _router_response(payload: dict, *, response_id: str = "resp_route_1") -> ResponsesResult:
    raw = json.dumps(payload)
    return ResponsesResult(
        id=response_id,
        text="",
        tool_calls=(
            ResponseToolCall(
                call_id="call_route_1",
                name="submit_route_decision",
                arguments=raw,
                parsed_arguments=payload,
            ),
        ),
    )


def _parent_name(span: _FakeSpan, spans: list[_FakeSpan]) -> str | None:
    if span.parent is None:
        return None
    for candidate in spans:
        if candidate.get_span_context().span_id == span.parent.span_id:
            return candidate.name
    return None


class LLMMessageRouterTests(unittest.TestCase):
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

    def test_cheap_prefilters_skip_without_calling_router_model_or_emitting_spans(self) -> None:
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

        def fail_if_called(*args, **kwargs):
            called.append((args, kwargs))
            raise AssertionError("Router LLM must not be called for prefiltered messages")

        cases = [
            ("444444444444444444", {"id": "710000000000000010", "guild_id": "222222222222222222", "author": {"id": "1", "bot": True}, "content": "how do I configure virtual keys?"}),
            ("444444444444444444", {"id": "710000000000000011", "guild_id": "222222222222222222", "webhook_id": "999", "author": {"id": "1", "bot": False}, "content": "how do I configure virtual keys?"}),
            ("444444444444444444", {"id": "710000000000000012", "guild_id": None, "channel_type": 1, "author": {"id": "1", "bot": False}, "content": "how do I configure virtual keys?"}),
            ("444444444444444444", {"id": "710000000000000013", "guild_id": "222222222222222222", "author": {"id": "1", "bot": False}, "content": "   "}),
            ("444444444444444444", {"id": "710000000000000001", "guild_id": "222222222222222222", "author": {"id": "1", "bot": False}, "content": "already replied support question?"}),
            ("333333333333333333", {"id": "710000000000000002", "guild_id": "222222222222222222", "author": {"id": "1", "bot": False}, "content": "please review https://github.com/BerriAI/litellm/pull/1234"}),
            ("888888888888888888", {"id": "710000000000000014", "guild_id": "222222222222222222", "author": {"id": "1", "bot": False}, "content": "how do I configure virtual keys?"}),
        ]

        for cid, msg in cases:
            decision = message_router.route_and_dispatch_message(
                cfg,
                self.store,
                cid,
                msg,
                router_responses_fn=fail_if_called,
                none_trace_sample_rate=1.0,
            )
            self.assertEqual(decision.target, message_router.ROUTE_NONE)
            self.assertEqual(decision.source, "prefilter")

        self.assertEqual(called, [])
        self.assertEqual(provider.spans, [])

    def test_router_passes_context_and_strict_schema_via_litellm_responses(self) -> None:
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

        captured_calls: list[dict] = []

        def fake_litellm_responses(**kwargs):
            captured_calls.append(kwargs)
            return types.SimpleNamespace(
                id="resp_litellm_1",
                output_text="",
                output=[
                    types.SimpleNamespace(
                        type="function_call",
                        call_id="call_1",
                        name="submit_route_decision",
                        arguments=json.dumps({
                            "intent": "support_question",
                            "asking_for_review": False,
                            "pr_numbers": [],
                            "pr_urls": [],
                            "confidence": 0.92,
                            "reason": "user asking about virtual key config",
                        }),
                    )
                ],
            )

        fake_litellm = types.SimpleNamespace(responses=fake_litellm_responses)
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

        with mock.patch.dict(sys.modules, {"litellm": fake_litellm}):
            decision = message_router.classify_route(cfg, channel_id, msg, store=self.store)

        self.assertEqual(decision.target, AGENT_SUPPORT)
        self.assertEqual(decision.source, "llm")
        self.assertEqual(decision.model, FAST_MODEL)
        self.assertAlmostEqual(decision.confidence or 0.0, 0.92)
        self.assertEqual(len(captured_calls), 1)

        call_kwargs = captured_calls[0]
        self.assertEqual(call_kwargs["model"], FAST_MODEL)
        self.assertEqual(call_kwargs["tool_choice"], {"type": "function", "name": "submit_route_decision"})
        tool_spec = call_kwargs["tools"][0]
        self.assertTrue(tool_spec["strict"])
        self.assertFalse(tool_spec["parameters"]["additionalProperties"])
        self.assertEqual(
            set(tool_spec["parameters"]["required"]),
            {"intent", "asking_for_review", "pr_numbers", "pr_urls", "confidence", "reason"},
        )

        sent_input = json.loads(call_kwargs["input"])
        self.assertEqual(sent_input["channel_name"], "proxy-help")
        self.assertTrue(sent_input["is_thread"])
        self.assertTrue(sent_input["is_reply"])
        self.assertFalse(sent_input["reply_to_other_human"])
        self.assertEqual(sent_input["message_text"], "How do I set max_budget on a virtual key?")
        self.assertEqual(len(sent_input["recent_messages"]), 2)
        self.assertNotIn("@everyone", sent_input["recent_messages"][0]["content"])
        self.assertNotIn("sk-secret123456789012345678", sent_input["recent_messages"][0]["content"])
        self.assertTrue(sent_input["recent_messages"][1]["is_bot"])

    def test_llm_pr_review_routes_to_pr_review_agent_and_emits_child_route_message_span(self) -> None:
        provider = _FakeTracerProvider()
        install_tracer_provider(provider)
        cfg = _base_config(self.db_path)

        msg = {
            "id": "730000000000000001",
            "guild_id": "222222222222222222",
            "channel_name": "pr-reviews",
            "author": {"id": "710000000000000001", "bot": False},
            "content": "hey aria could you take a look at https://github.com/BerriAI/litellm/pull/4567?",
        }

        def mock_router(*args, **kwargs):
            return _router_response({
                "intent": "pr_review",
                "asking_for_review": True,
                "pr_numbers": [4567],
                "pr_urls": ["https://github.com/BerriAI/litellm/pull/4567"],
                "confidence": 0.96,
                "reason": "explicit PR review request",
            })

        with mock.patch("contributor_bot.review_job._spawn_review") as spawn, \
             mock.patch("contributor_bot.review_job.acknowledge_message"):
            decision = message_router.route_and_dispatch_message(
                cfg,
                self.store,
                "333333333333333333",
                msg,
                router_responses_fn=mock_router,
            )

        self.assertEqual(decision.target, AGENT_PR_REVIEW)
        self.assertEqual(decision.source, "llm")
        self.assertEqual(decision.pr_numbers, (4567,))
        self.assertEqual(decision.pr_urls, ("https://github.com/BerriAI/litellm/pull/4567",))
        self.assertTrue(decision.asking_for_review)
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
        self.assertEqual(_parent_name(route_spans[0], spans), AGENT_PR_REVIEW)
        self.assertIn("4567", str(route_spans[0].attributes.get(OPENINFERENCE_OUTPUT_VALUE_ATTR)))
        self.assertIn("pr-reviews", str(route_spans[0].attributes.get(OPENINFERENCE_INPUT_VALUE_ATTR)))

    def test_llm_pr_mention_without_asking_for_review_routes_to_none(self) -> None:
        cfg = _base_config(self.db_path)
        msg = {
            "id": "730000000000000002",
            "guild_id": "222222222222222222",
            "channel_name": "pr-reviews",
            "author": {"id": "710000000000000001", "bot": False},
            "content": "fyi https://github.com/BerriAI/litellm/pull/4568 just got merged!",
        }

        def mock_router(*args, **kwargs):
            return _router_response({
                "intent": "pr_review",
                "asking_for_review": False,
                "pr_numbers": [4568],
                "pr_urls": ["https://github.com/BerriAI/litellm/pull/4568"],
                "confidence": 0.94,
                "reason": "announcement of merged PR, not asking for review",
            })

        with mock.patch("contributor_bot.review_job._spawn_review") as spawn:
            decision = message_router.route_and_dispatch_message(
                cfg,
                self.store,
                "333333333333333333",
                msg,
                router_responses_fn=mock_router,
                none_trace_sample_rate=0.0,
            )

        self.assertEqual(decision.target, message_router.ROUTE_NONE)
        self.assertFalse(decision.asking_for_review)
        self.assertTrue(decision.reason.startswith("not_asking_for_review:"))
        spawn.assert_not_called()

    def test_llm_support_question_routes_to_support_agent_with_child_route_message_span(self) -> None:
        provider = _FakeTracerProvider()
        install_tracer_provider(provider)
        cfg = _base_config(self.db_path)
        kb = _make_mock_kb(self.store)
        posted: list[str] = []

        msg = {
            "id": "740000000000000001",
            "guild_id": "222222222222222222",
            "channel_name": "general",
            "author": {"id": "710000000000000002", "bot": False},
            "content": "Is there a way to set per-key budget caps on LiteLLM proxy?",
        }

        def mock_router(*args, **kwargs):
            return _router_response({
                "intent": "support_question",
                "asking_for_review": False,
                "pr_numbers": [],
                "pr_urls": [],
                "confidence": 0.91,
                "reason": "LiteLLM virtual key budget question",
            })

        decision = message_router.route_and_dispatch_message(
            cfg,
            self.store,
            "444444444444444444",
            msg,
            kb=kb,
            router_responses_fn=mock_router,
            support_complete=lambda _s, _u: json.dumps({
                "action": "reply",
                "confidence": 0.92,
                "reply": "Use `POST /key/generate` with `max_budget`. See https://docs.litellm.ai/docs/proxy/virtual_keys",
                "citations": ["https://docs.litellm.ai/docs/proxy/virtual_keys"],
            }),
            support_poster=lambda _cid, body: posted.append(body),
        )

        self.assertEqual(decision.target, AGENT_SUPPORT)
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
        self.assertEqual(_parent_name(route_spans[0], spans), AGENT_SUPPORT)

    def test_llm_none_and_low_confidence_do_nothing_with_sampled_root_chain_span(self) -> None:
        provider = _FakeTracerProvider()
        install_tracer_provider(provider)
        cfg = _base_config(self.db_path)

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
            router_responses_fn=lambda *a, **kw: _router_response({
                "intent": "none",
                "asking_for_review": False,
                "pr_numbers": [],
                "pr_urls": [],
                "confidence": 0.97,
                "reason": "casual human chit-chat",
            }),
            none_trace_sample_rate=1.0,
        )
        self.assertEqual(decision_none.target, message_router.ROUTE_NONE)
        self.assertEqual(len(provider.spans), 1)
        span = provider.spans[0]
        self.assertEqual(span.name, "route_message")
        self.assertEqual(span.attributes.get(OPENINFERENCE_SPAN_KIND_ATTR), OPENINFERENCE_SPAN_KIND_CHAIN)
        self.assertNotIn(OPENINFERENCE_AGENT_NAME_ATTR, span.attributes)
        self.assertIsNone(span.parent)
        self.assertEqual(span.attributes.get("router.target"), message_router.ROUTE_NONE)

        # Sampling rate 0.0 emits zero spans for none / below-threshold decisions.
        provider.spans.clear()
        msg_low_conf = {
            "id": "750000000000000002",
            "guild_id": "222222222222222222",
            "channel_name": "general",
            "author": {"id": "710000000000000003", "bot": False},
            "content": "maybe something with proxy?",
        }
        decision_low = message_router.route_and_dispatch_message(
            cfg,
            self.store,
            "444444444444444444",
            msg_low_conf,
            router_responses_fn=lambda *a, **kw: _router_response({
                "intent": "support_question",
                "asking_for_review": False,
                "pr_numbers": [],
                "pr_urls": [],
                "confidence": 0.45,
                "reason": "ambiguous fragment",
            }),
            confidence_threshold=0.70,
            none_trace_sample_rate=0.0,
        )
        self.assertEqual(decision_low.target, message_router.ROUTE_NONE)
        self.assertTrue(decision_low.reason.startswith("below_confidence_threshold:"))
        self.assertEqual(provider.spans, [])

    def test_router_model_failure_falls_back_conservatively_to_heuristics(self) -> None:
        provider = _FakeTracerProvider()
        install_tracer_provider(provider)
        cfg = _base_config(self.db_path)

        def broken_router(*args, **kwargs):
            raise RuntimeError("anthropic 503 overloaded")

        pr_msg = {
            "id": "760000000000000001",
            "guild_id": "222222222222222222",
            "author": {"id": "1", "bot": False},
            "content": "can you review https://github.com/BerriAI/litellm/pull/8888?",
        }
        d_pr = message_router.classify_route(
            cfg, "333333333333333333", pr_msg, store=self.store, router_responses_fn=broken_router
        )
        self.assertEqual(d_pr.target, AGENT_PR_REVIEW)
        self.assertEqual(d_pr.source, "heuristic_fallback")
        self.assertEqual(d_pr.pr_numbers, (8888,))

        support_msg = {
            "id": "760000000000000002",
            "guild_id": "222222222222222222",
            "author": {"id": "2", "bot": False},
            "content": "how do I configure virtual keys in litellm proxy?",
        }
        d_sup = message_router.classify_route(
            cfg, "444444444444444444", support_msg, store=self.store, router_responses_fn=broken_router
        )
        self.assertEqual(d_sup.target, AGENT_SUPPORT)
        self.assertEqual(d_sup.source, "heuristic_fallback")

        chatter_msg = {
            "id": "760000000000000003",
            "guild_id": "222222222222222222",
            "author": {"id": "3", "bot": False},
            "content": "thanks everyone, great work!",
        }
        d_none = message_router.route_and_dispatch_message(
            cfg,
            self.store,
            "444444444444444444",
            chatter_msg,
            router_responses_fn=broken_router,
            none_trace_sample_rate=1.0,
        )
        self.assertEqual(d_none.target, message_router.ROUTE_NONE)
        self.assertEqual(d_none.source, "heuristic_fallback")
        self.assertEqual(provider.spans, [])


if __name__ == "__main__":
    unittest.main()
