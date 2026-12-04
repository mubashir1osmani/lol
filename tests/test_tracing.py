import contextvars
import os
import sys
import types
import unittest
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from unittest import mock

from aria.engagement.matcher import (
    CandidatePair,
    DiscordMemberInfo,
    GitHubAuthorProfile,
    _select_with_llm,
    match_community_contributors_with_diagnostics,
)
from aria.support.questions import answer_question, _recent as _qa_recent
from aria.pr_review.review_agent import run_review_session
from aria.pr_review.review_job import message_decision
from aria.pr_review.review_llm import complete_litellm
from aria.pr_review.review_recheck import evaluate_recheck_llm
from aria.core.routing import decide, reset_decision_cache
from aria.core.schedule import UTC
from aria.core.tracing import (
    AGENT_ENGAGEMENT,
    AGENT_PR_RECHECK,
    AGENT_PR_REVIEW,
    AGENT_ROUTER,
    AGENT_SUPPORT,
    GEN_AI_AGENT_NAME_ATTR,
    OPENINFERENCE_AGENT_NAME_ATTR,
    OPENINFERENCE_INPUT_VALUE_ATTR,
    OPENINFERENCE_OUTPUT_VALUE_ATTR,
    OPENINFERENCE_SESSION_ID_ATTR,
    OPENINFERENCE_SPAN_KIND_AGENT,
    OPENINFERENCE_SPAN_KIND_ATTR,
    OPENINFERENCE_SPAN_KIND_CHAIN,
    TOP_LEVEL_AGENTS,
    _reset_tracing_state,
    agent_span,
    build_sdk_trace_metadata,
    build_trace_metadata,
    configure_litellm_tracing,
    flush_tracing,
    lens_config,
    lens_tracing_enabled,
    shutdown_tracing,
)
from aria.engagement.weekly import summarize_pr_titles


_ACTIVE_SPAN: contextvars.ContextVar = contextvars.ContextVar("_test_active_span", default=None)
_PINNED_LITELLM_DEP = (
    "litellm @ git+https://github.com/BerriAI/litellm.git@"
    "501367e4c8c445f9c82987731c6f6383018b31f9"
)


class _FakeSpan:
    def __init__(self, name: str, parent=None) -> None:
        self.name = name
        self.parent = parent
        self.attributes: dict[str, object] = {}
        self.events: list[tuple[str, dict[str, object]]] = []
        self.exceptions: list[Exception] = []
        self.status = None

    def set_attribute(self, key: str, value: object) -> None:
        self.attributes[key] = value

    def add_event(self, name: str, attributes: dict | None = None) -> None:
        self.events.append((name, dict(attributes or {})))

    def record_exception(self, exc: Exception) -> None:
        self.exceptions.append(exc)

    def set_status(self, status) -> None:
        self.status = status


class _FakeTracer:
    def __init__(self, recorded: list[_FakeSpan]) -> None:
        self.recorded = recorded

    @contextmanager
    def start_as_current_span(self, name: str):
        parent = _ACTIVE_SPAN.get()
        span = _FakeSpan(name, parent=parent)
        self.recorded.append(span)
        token = _ACTIVE_SPAN.set(span)
        try:
            yield span
        finally:
            _ACTIVE_SPAN.reset(token)


class _FakeProvider:
    def __init__(self, recorded: list[_FakeSpan]) -> None:
        self.tracer = _FakeTracer(recorded)
        self.flush_called = 0
        self.shutdown_called = 0

    def get_tracer(self, _name: str):
        return self.tracer

    def force_flush(self, timeout_millis=None):
        self.flush_called += 1
        return True

    def shutdown(self):
        self.shutdown_called += 1


def _fake_native_lens_modules(callbacks=None):
    """Build an in-memory fake litellm module tree with native 'lens' callback + trace_agent."""
    recorded_spans: list[_FakeSpan] = []
    provider = _FakeProvider(recorded_spans)
    state: dict[str, object] = {
        "spans": recorded_spans,
        "provider": provider,
        "trace_agent_calls": [],
    }

    class _FakeLensLogger:
        callback_name = "lens"

        def __init__(self) -> None:
            self.tracer = provider.tracer
            self._tracer_provider = provider

    lens_logger = _FakeLensLogger()
    state["lens_logger"] = lens_logger

    mod = types.ModuleType("litellm")
    mod.callbacks = [] if callbacks is None else list(callbacks)
    mod._known_custom_logger_compatible_callbacks = ["lens", "otel"]
    mod.calls = []
    mod.responses_calls = []

    class _FakeTraceAgent:
        def __init__(self, name: str) -> None:
            self._name = name
            self._cm = None

        def __enter__(self):
            state["trace_agent_calls"].append(self._name)
            self._cm = provider.tracer.start_as_current_span(self._name)
            span = self._cm.__enter__()
            span.set_attribute(OPENINFERENCE_SPAN_KIND_ATTR, OPENINFERENCE_SPAN_KIND_AGENT)
            span.set_attribute(GEN_AI_AGENT_NAME_ATTR, self._name)
            return span

        def __exit__(self, exc_type, exc, tb):
            if exc is not None:
                cur = _ACTIVE_SPAN.get()
                if cur is not None:
                    cur.set_status(types.SimpleNamespace(status_code="ERROR", description=type(exc).__name__))
            return self._cm.__exit__(exc_type, exc, tb)

    def trace_agent(name: str):
        return _FakeTraceAgent(name)

    def completion(**kwargs):
        active_parent = _ACTIVE_SPAN.get()
        if "lens" in mod.callbacks:
            child = _FakeSpan("litellm_request", parent=active_parent)
            child.set_attribute(OPENINFERENCE_SPAN_KIND_ATTR, "LLM")
            recorded_spans.append(child)
        mod.calls.append((list(mod.callbacks), kwargs, active_parent))
        return {"choices": [{"message": {"content": '{"ok": true}'}}]}

    def responses(**kwargs):
        active_parent = _ACTIVE_SPAN.get()
        if "lens" in mod.callbacks:
            child = _FakeSpan("litellm_request", parent=active_parent)
            child.set_attribute(OPENINFERENCE_SPAN_KIND_ATTR, "LLM")
            recorded_spans.append(child)
        mod.calls.append((list(mod.callbacks), kwargs, active_parent))
        mod.responses_calls.append((list(mod.callbacks), kwargs, active_parent))
        resp_id = f"resp_{len(mod.responses_calls)}"
        tool_choice = kwargs.get("tool_choice")
        if isinstance(tool_choice, dict) and tool_choice.get("name") == "submit_pr_summaries":
            return {
                "id": resp_id,
                "output": [
                    {
                        "type": "function_call",
                        "call_id": f"call_{len(mod.responses_calls)}",
                        "name": "submit_pr_summaries",
                        "arguments": '{"summaries": {"10": "add lens tracing"}}',
                    }
                ],
            }
        return {
            "id": resp_id,
            "output": [
                {
                    "type": "function_call",
                    "call_id": f"call_{len(mod.responses_calls)}",
                    "name": "submit_match_decision",
                    "arguments": '{"discord_id": null, "confidence": 0.2, "reason": "test", "evidence": []}',
                }
            ],
        }

    mod.trace_agent = trace_agent
    mod.completion = completion
    mod.responses = responses

    core_utils_pkg = types.ModuleType("litellm.litellm_core_utils")
    logging_mod = types.ModuleType("litellm.litellm_core_utils.litellm_logging")
    logging_mod.get_custom_logger_compatible_class = (
        lambda name: lens_logger if name == "lens" else None
    )

    integrations_pkg = types.ModuleType("litellm.integrations")
    agent_tracing_mod = types.ModuleType("litellm.integrations.agent_tracing")
    agent_tracing_mod._get_agent_tracer = lambda: provider.tracer

    modules = {
        "litellm": mod,
        "litellm.litellm_core_utils": core_utils_pkg,
        "litellm.litellm_core_utils.litellm_logging": logging_mod,
        "litellm.integrations": integrations_pkg,
        "litellm.integrations.agent_tracing": agent_tracing_mod,
    }
    return modules, mod, state


class TracingConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        _reset_tracing_state()

    def tearDown(self) -> None:
        _reset_tracing_state()

    def test_stays_off_when_lens_env_vars_unset_or_incomplete(self):
        modules, fake, _state = _fake_native_lens_modules()
        with mock.patch.dict(sys.modules, modules):
            self.assertFalse(configure_litellm_tracing(env={}))
            self.assertFalse(configure_litellm_tracing(env={"LENS_URL": "https://lens.example.com"}))
            self.assertFalse(configure_litellm_tracing(env={"LENS_TRACING_KEY": "lens-key"}))
            self.assertFalse(configure_litellm_tracing(env={"LENS_URL": "  ", "LENS_TRACING_KEY": "  "}))
            # Legacy OTEL_ENDPOINT / OTEL_HEADERS alone no longer enable tracing.
            self.assertFalse(
                configure_litellm_tracing(
                    env={
                        "OTEL_ENDPOINT": "https://lens.example.com/v1/traces",
                        "OTEL_HEADERS": "Authorization=Bearer secret",
                    }
                )
            )
        self.assertEqual(fake.callbacks, [])
        self.assertEqual(lens_config({"LENS_URL": " https://lens.example.com ", "LENS_TRACING_KEY": " k "}), ("https://lens.example.com", "k"))
        self.assertTrue(lens_tracing_enabled({"LENS_URL": "https://lens.example.com", "LENS_TRACING_KEY": "k"}))

    def test_stays_off_without_importing_third_party_packages(self):
        saved = {}
        for name in ("litellm", "opentelemetry", "openinference"):
            if name in sys.modules:
                saved[name] = sys.modules.pop(name)
        try:
            with mock.patch.dict(os.environ, {}, clear=True):
                self.assertFalse(configure_litellm_tracing())
                with agent_span(AGENT_ENGAGEMENT, input_value={"test": 1}) as span:
                    self.assertFalse(span.active)
                    span.set_output({"ok": True})
                self.assertNotIn("litellm", sys.modules)
                self.assertNotIn("opentelemetry", sys.modules)
                self.assertNotIn("openinference", sys.modules)
        finally:
            sys.modules.update(saved)

    def test_enables_native_lens_callback_and_is_idempotent(self):
        modules, fake, state = _fake_native_lens_modules(callbacks=["existing"])
        env = {
            "LENS_URL": "https://lens-f7cz.onrender.com",
            "LENS_TRACING_KEY": "secret-tracing-key",
        }
        with mock.patch.dict(sys.modules, modules):
            self.assertTrue(configure_litellm_tracing(env=env))
            self.assertTrue(configure_litellm_tracing(env=env))
            self.assertEqual(fake.callbacks, ["existing", "lens"])
            self.assertTrue(flush_tracing())
            shutdown_tracing()
            shutdown_tracing()

        self.assertEqual(state["provider"].flush_called, 2)
        self.assertEqual(state["provider"].shutdown_called, 1)

    def test_guards_missing_trace_agent_or_lens_callback_so_bot_still_starts(self):
        # Older litellm release without trace_agent or "lens" in known callbacks.
        old_litellm = types.ModuleType("litellm")
        old_litellm.callbacks = []
        old_litellm._known_custom_logger_compatible_callbacks = ["otel"]
        env = {
            "LENS_URL": "https://lens-f7cz.onrender.com",
            "LENS_TRACING_KEY": "secret-tracing-key",
        }
        with mock.patch.dict(sys.modules, {"litellm": old_litellm}):
            self.assertFalse(configure_litellm_tracing(env=env))
            self.assertEqual(old_litellm.callbacks, [])
            with mock.patch.dict(os.environ, env, clear=True):
                with agent_span(AGENT_PR_REVIEW, session_id="s1") as span:
                    self.assertFalse(span.active)

        # litellm has trace_agent, but "lens" callback is absent from known callbacks.
        _reset_tracing_state()
        partial_litellm = types.ModuleType("litellm")
        partial_litellm.callbacks = []
        partial_litellm.trace_agent = lambda _name: None
        partial_litellm._known_custom_logger_compatible_callbacks = ["otel"]
        with mock.patch.dict(sys.modules, {"litellm": partial_litellm}):
            self.assertFalse(configure_litellm_tracing(env=env))
            self.assertEqual(partial_litellm.callbacks, [])

    def test_defaults_otel_service_name_when_configuring_from_process_env(self):
        modules, fake, _state = _fake_native_lens_modules()
        with mock.patch.dict(sys.modules, modules):
            with mock.patch.dict(
                os.environ,
                {
                    "LENS_URL": "https://lens-f7cz.onrender.com",
                    "LENS_TRACING_KEY": "secret-key",
                },
                clear=True,
            ):
                self.assertTrue(configure_litellm_tracing())
                self.assertEqual(os.environ.get("OTEL_SERVICE_NAME"), "aria-litellm-discord")
                self.assertEqual(fake.callbacks, ["lens"])

    def test_main_startup_enables_lens_only_when_lens_env_vars_set(self):
        from aria import main as bot_main

        modules_off, fake_off, _ = _fake_native_lens_modules()
        with mock.patch.dict(sys.modules, modules_off):
            with mock.patch.dict(os.environ, {"DISCORD_BOT_TOKEN": "tok"}, clear=True):
                with mock.patch.object(bot_main, "load_dotenv"):
                    with mock.patch.object(bot_main, "send_test_message", return_value="https://discord.com/x"):
                        bot_main.main(["--test-channel-id", "123456789012345678"])
        self.assertEqual(fake_off.callbacks, [])

        _reset_tracing_state()
        modules_on, fake_on, _ = _fake_native_lens_modules()
        with mock.patch.dict(sys.modules, modules_on):
            with mock.patch.dict(
                os.environ,
                {
                    "DISCORD_BOT_TOKEN": "tok",
                    "LENS_URL": "https://lens-f7cz.onrender.com",
                    "LENS_TRACING_KEY": "secret-key",
                },
                clear=True,
            ):
                with mock.patch.object(bot_main, "load_dotenv"):
                    with mock.patch.object(bot_main, "send_test_message", return_value="https://discord.com/x"):
                        bot_main.main(["--test-channel-id", "123456789012345678"])
        self.assertEqual(fake_on.callbacks, ["lens"])

    def test_complete_litellm_sets_lens_callback_when_env_set(self):
        modules, fake, _state = _fake_native_lens_modules()
        meta = build_trace_metadata(
            AGENT_ENGAGEMENT,
            session_id="aria-engagement:role_matcher:octocat",
            extra={"github_login": "octocat"},
        )
        with mock.patch.dict(sys.modules, modules):
            with mock.patch.dict(
                os.environ,
                {
                    "LENS_URL": "https://lens-f7cz.onrender.com",
                    "LENS_TRACING_KEY": "secret-key",
                },
                clear=True,
            ):
                result = complete_litellm("openai/gpt-4o-mini", [{"role": "user", "content": "hi"}], metadata=meta)
        self.assertEqual(result, '{"ok": true}')
        self.assertEqual(len(fake.calls), 1)
        callbacks_at_call, kwargs, _parent = fake.calls[0]
        self.assertEqual(callbacks_at_call, ["lens"])
        self.assertEqual(kwargs["metadata"]["generation_name"], AGENT_ENGAGEMENT)
        self.assertEqual(kwargs["metadata"]["agent_name"], AGENT_ENGAGEMENT)
        self.assertEqual(kwargs["metadata"]["session_id"], "aria-engagement:role_matcher:octocat")
        self.assertEqual(kwargs["metadata"]["requester_metadata"]["github_login"], "octocat")

    def test_agent_span_uses_litellm_trace_agent_and_records_error_status(self):
        modules, _fake, state = _fake_native_lens_modules()
        with mock.patch.dict(sys.modules, modules):
            with mock.patch.dict(
                os.environ,
                {
                    "LENS_URL": "https://lens-f7cz.onrender.com",
                    "LENS_TRACING_KEY": "secret-key",
                },
                clear=True,
            ):
                with self.assertRaisesRegex(RuntimeError, "boom"):
                    with agent_span(AGENT_PR_REVIEW, session_id="aria-pr-review:repo#1", input_value="review #1"):
                        raise RuntimeError("boom")
        self.assertEqual(state["trace_agent_calls"], [AGENT_PR_REVIEW])
        self.assertEqual(len(state["spans"]), 1)
        span = state["spans"][0]
        self.assertEqual(span.attributes[OPENINFERENCE_SPAN_KIND_ATTR], OPENINFERENCE_SPAN_KIND_AGENT)
        self.assertEqual(span.attributes[GEN_AI_AGENT_NAME_ATTR], AGENT_PR_REVIEW)
        self.assertEqual(span.status.status_code, "ERROR")


class AgentSpanWrappingTests(unittest.TestCase):
    def setUp(self) -> None:
        _reset_tracing_state()
        reset_decision_cache()
        _qa_recent.clear()

    def tearDown(self) -> None:
        _reset_tracing_state()
        reset_decision_cache()
        _qa_recent.clear()

    def test_role_matcher_wraps_run_in_trace_agent_and_propagates_context_across_threads(self):
        modules, _fake, state = _fake_native_lens_modules()

        config = types.SimpleNamespace(
            github_repository="BerriAI/litellm",
            github_token="ghp_test",
            match_model="anthropic/claude-sonnet-4-5",
            review_model="anthropic/claude-sonnet-4-5",
            github_discord_map={},
            discord_guild_id="300000000000000001",
            discord_token="tok",
        )
        groups = [
            {"login": "alex-builds", "user_id": 1, "pulls": [{"number": 101, "title": "fix a"}]},
            {"login": "jordan-codes", "user_id": 2, "pulls": [{"number": 102, "title": "fix b"}]},
        ]
        members = [
            DiscordMemberInfo(discord_id="100000000000000001", username="alex_one", global_name="Alex Rivera"),
            DiscordMemberInfo(discord_id="100000000000000002", username="alex_two", global_name="Alex Rivera"),
            DiscordMemberInfo(discord_id="100000000000000003", username="jordan_one", global_name="Jordan Lee"),
            DiscordMemberInfo(discord_id="100000000000000004", username="jordan_two", global_name="Jordan Lee"),
        ]

        def fake_graphql(_token, query, _variables):
            if "BatchProfiles" in query:
                return {
                    "data": {
                        "u0": {
                            "login": "alex-builds", "name": "Alex Rivera", "bio": "backend", "company": "",
                            "email": "", "twitterUsername": None, "websiteUrl": None,
                            "socialAccounts": {"nodes": []}, "profileRepo": None,
                        },
                        "u1": {
                            "login": "jordan-codes", "name": "Jordan Lee", "bio": "infra", "company": "",
                            "email": "", "twitterUsername": None, "websiteUrl": None,
                            "socialAccounts": {"nodes": []}, "profileRepo": None,
                        },
                    }
                }
            return {"data": {"repository": {}}}

        with mock.patch.dict(sys.modules, modules):
            with mock.patch.dict(
                os.environ,
                {
                    "LENS_URL": "https://lens-f7cz.onrender.com",
                    "LENS_TRACING_KEY": "secret-key",
                    "ANTHROPIC_API_KEY": "test-key",
                },
                clear=True,
            ):
                match_community_contributors_with_diagnostics(
                    groups,
                    config,
                    store=None,
                    now=datetime(2026, 11, 28, 12, 0, tzinfo=UTC),
                    members=members,
                    graphql_caller=fake_graphql,
                )

        self.assertEqual(state["trace_agent_calls"], [AGENT_ENGAGEMENT])
        agent_spans = [s for s in state["spans"] if s.attributes.get(OPENINFERENCE_SPAN_KIND_ATTR) == OPENINFERENCE_SPAN_KIND_AGENT]
        chain_spans = [s for s in state["spans"] if s.attributes.get(OPENINFERENCE_SPAN_KIND_ATTR) == OPENINFERENCE_SPAN_KIND_CHAIN]
        llm_spans = [s for s in state["spans"] if s.attributes.get(OPENINFERENCE_SPAN_KIND_ATTR) == "LLM"]
        self.assertEqual(len(agent_spans), 1)
        root = agent_spans[0]
        self.assertEqual(root.name, AGENT_ENGAGEMENT)
        self.assertEqual(root.attributes[OPENINFERENCE_AGENT_NAME_ATTR], AGENT_ENGAGEMENT)
        self.assertEqual(root.attributes[GEN_AI_AGENT_NAME_ATTR], AGENT_ENGAGEMENT)
        self.assertEqual(root.attributes[OPENINFERENCE_SESSION_ID_ATTR], f"{AGENT_ENGAGEMENT}:role_matcher:BerriAI/litellm:2026-11-28")
        self.assertIn("alex-builds", str(root.attributes.get(OPENINFERENCE_INPUT_VALUE_ATTR)))
        self.assertIn("matched", str(root.attributes.get(OPENINFERENCE_OUTPUT_VALUE_ATTR)))
        rm_spans = [s for s in chain_spans if s.name == "role_matcher"]
        contrib_spans = [s for s in chain_spans if s.name == "match_contributor"]
        self.assertEqual(len(rm_spans), 1)
        rm_span = rm_spans[0]
        self.assertIs(rm_span.parent, root)
        self.assertEqual(len(contrib_spans), 2)
        for cspan in contrib_spans:
            self.assertIs(cspan.parent, rm_span)
        self.assertGreaterEqual(len(llm_spans), 2)
        for child in llm_spans:
            self.assertIn(child.parent, contrib_spans)
            self.assertIs(child.parent.parent, rm_span)
        self.assertGreaterEqual(state["provider"].flush_called, 1)

    def test_pr_review_session_wraps_in_trace_agent_and_passes_litellm_model_directly(self):
        modules, _fake, state = _fake_native_lens_modules()
        captured = {}

        class LitellmModel:
            def __init__(self, model, **kwargs):
                self.model = model
                captured["model_instance"] = self
                captured["model"] = model

        class ModelSettings:
            def __init__(self, **kwargs):
                captured["settings"] = kwargs

        class Agent:
            def __init__(self, **kwargs):
                captured["agent_name"] = kwargs.get("name")
                captured["agent_model"] = kwargs.get("model")

        class Runner:
            @staticmethod
            async def run(agent, incoming, context=None, max_turns=None, hooks=None):
                captured["active_span_in_async"] = _ACTIVE_SPAN.get()
                return type("Result", (), {"final_output": "looks good"})()

        class RunHooks:
            pass

        sdk = types.SimpleNamespace(
            Agent=Agent,
            LitellmModel=LitellmModel,
            ModelSettings=ModelSettings,
            Runner=Runner,
            RunHooks=RunHooks,
            RunContextWrapper=object,
            function_tool=lambda fn=None, **kw: fn if callable(fn) else (lambda f: f),
            set_tracing_disabled=lambda _flag: None,
        )
        config = types.SimpleNamespace(
            github_repository="BerriAI/litellm",
            review_model="anthropic/claude-sonnet-4-5",
            review_max_steps=5,
            review_timeout_seconds=30,
            review_usage_cap=0,
            review_agent_tracing=False,
            discord_token="tok",
        )
        with mock.patch.dict(sys.modules, modules):
            with mock.patch.dict(
                os.environ,
                {
                    "LENS_URL": "https://lens-f7cz.onrender.com",
                    "LENS_TRACING_KEY": "secret-key",
                },
                clear=True,
            ):
                with (
                    mock.patch("aria.pr_review.review_agent._load_sdk", return_value=sdk),
                    mock.patch("aria.pr_review.review_agent._prefetch_review_context", return_value=""),
                    mock.patch("aria.pr_review.review_agent._post_text"),
                ):
                    run_review_session(config, None, 4242, "999", mode="review")

        self.assertEqual(state["trace_agent_calls"], [AGENT_PR_REVIEW])
        # LitellmModel is passed directly (no _TracedSDKModel proxy subclass).
        self.assertIs(captured["agent_model"], captured["model_instance"])
        agent_spans = [s for s in state["spans"] if s.attributes.get(OPENINFERENCE_SPAN_KIND_ATTR) == OPENINFERENCE_SPAN_KIND_AGENT]
        chain_spans = [s for s in state["spans"] if s.attributes.get(OPENINFERENCE_SPAN_KIND_ATTR) == OPENINFERENCE_SPAN_KIND_CHAIN]
        self.assertEqual(len(agent_spans), 1)
        self.assertEqual(len(chain_spans), 1)
        root = agent_spans[0]
        session_span = chain_spans[0]
        self.assertEqual(root.name, AGENT_PR_REVIEW)
        self.assertEqual(root.attributes[OPENINFERENCE_AGENT_NAME_ATTR], AGENT_PR_REVIEW)
        self.assertEqual(root.attributes[GEN_AI_AGENT_NAME_ATTR], AGENT_PR_REVIEW)
        self.assertEqual(root.attributes[OPENINFERENCE_SESSION_ID_ATTR], f"{AGENT_PR_REVIEW}:BerriAI/litellm#4242")
        self.assertIn("4242", str(root.attributes.get(OPENINFERENCE_INPUT_VALUE_ATTR)))
        self.assertIn("looks good", str(root.attributes.get(OPENINFERENCE_OUTPUT_VALUE_ATTR)))
        self.assertEqual(session_span.name, "pr_review_session")
        self.assertIs(session_span.parent, root)
        self.assertIs(captured["active_span_in_async"], session_span)
        meta = captured["settings"]["metadata"]
        self.assertEqual(meta["agent_name"], AGENT_PR_REVIEW)
        self.assertEqual(meta["pr_number"], "4242")
        self.assertIn("cache_control_injection_points", captured["settings"].get("extra_args") or {})
        self.assertGreaterEqual(state["provider"].flush_called, 1)

    def test_all_five_agents_wrap_in_litellm_trace_agent(self):
        modules, fake, state = _fake_native_lens_modules()

        config = types.SimpleNamespace(
            github_repository="BerriAI/litellm",
            review_classifier_model="anthropic/claude-haiku-4-5",
            review_model="anthropic/claude-sonnet-4-5",
            fast_model="anthropic/claude-haiku-4-5",
            support_agent_model="anthropic/claude-haiku-4-5",
            support_kb_refresh_hours=12,
            effective_github_token=None,
            review_classify=True,
            review_require_ask=False,
            discord_token="tok",
            review_timeout_seconds=30,
        )
        with mock.patch.dict(sys.modules, modules):
            with mock.patch.dict(
                os.environ,
                {
                    "LENS_URL": "https://lens-f7cz.onrender.com",
                    "LENS_TRACING_KEY": "secret-key",
                    "ANTHROPIC_API_KEY": "test-key",
                },
                clear=True,
            ):
                # 1. aria-engagement
                summarize_pr_titles(config, [{"pulls": [{"number": 10, "title": "feat: add lens"}]}])
                # 2. aria-support
                with mock.patch("aria.support.questions.post_message"):
                    answer_question(
                        config,
                        "555666777",
                        "how do i run tests?",
                        complete=lambda _s, _b: (
                            fake.completion(
                                model="anthropic/claude-haiku-4-5",
                                messages=[{"role": "user", "content": "how do i run tests?"}],
                            )["choices"][0]["message"]["content"]
                        ),
                    )
                # 3. aria-pr-review
                message_decision(
                    config,
                    {
                        "id": "888999",
                        "channel_id": "1391835163780186154",
                        "author": {"id": "111", "bot": False},
                        "content": "can someone review https://github.com/BerriAI/litellm/pull/54805?",
                    },
                )
                # 4. aria-router (Haiku fallback when TYPESAFE_API_KEY is unset)
                decide(config, "how do I configure proxy timeout in litellm?", channel="general")
                # 5. aria-pr-recheck (incremental commit recheck LLM call)
                evaluate_recheck_llm(
                    config,
                    repository="BerriAI/litellm",
                    number=54805,
                    base_sha="a" * 40,
                    head_sha="b" * 40,
                    raised_issues=[{"id": "issue_1", "path": "litellm/main.py", "line": 10, "summary": "missing test"}],
                    diff_context={"files": []},
                )

        agent_spans = [
            s for s in state["spans"]
            if s.attributes.get(OPENINFERENCE_SPAN_KIND_ATTR) == OPENINFERENCE_SPAN_KIND_AGENT
        ]
        agent_names = {s.attributes.get(GEN_AI_AGENT_NAME_ATTR) for s in agent_spans}
        self.assertEqual(agent_names, TOP_LEVEL_AGENTS)
        self.assertEqual(
            agent_names,
            {AGENT_PR_REVIEW, AGENT_PR_RECHECK, AGENT_SUPPORT, AGENT_ROUTER, AGENT_ENGAGEMENT},
        )
        self.assertEqual(set(state["trace_agent_calls"]), TOP_LEVEL_AGENTS)
        self.assertEqual(fake.callbacks, ["lens"])
        # Every LLM request emitted during these runs nested inside an active trace_agent span.
        llm_spans = [s for s in state["spans"] if s.attributes.get(OPENINFERENCE_SPAN_KIND_ATTR) == "LLM"]
        self.assertGreaterEqual(len(llm_spans), 4)
        for sp in llm_spans:
            self.assertIsNotNone(sp.parent)

    def test_role_matcher_single_call_tags_metadata(self):
        modules, fake, _state = _fake_native_lens_modules()
        profile = GitHubAuthorProfile(login="octocat", name="Mona Octocat")
        member = DiscordMemberInfo(discord_id="123456789012345678", username="octocat", global_name="Mona")
        candidate = CandidatePair(profile=profile, member=member, heuristic_score=0.9, signals=("exact_login",))
        config = types.SimpleNamespace(match_model="anthropic/claude-sonnet-4-5", review_model="anthropic/claude-sonnet-4-5")
        with mock.patch.dict(sys.modules, modules):
            with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}, clear=True):
                _select_with_llm(config, profile, [candidate])
        self.assertEqual(len(fake.responses_calls), 1)
        _, kwargs, _ = fake.responses_calls[0]
        self.assertEqual(kwargs["metadata"]["agent_name"], AGENT_ENGAGEMENT)
        self.assertEqual(kwargs["metadata"]["generation_name"], AGENT_ENGAGEMENT)
        self.assertEqual(kwargs["metadata"]["session_id"], f"{AGENT_ENGAGEMENT}:role_matcher:octocat")
        self.assertTrue(any(t["name"] == "submit_match_decision" for t in kwargs["tools"]))

    def test_sdk_metadata_values_are_all_strings(self):
        meta = build_sdk_trace_metadata(AGENT_PR_REVIEW, session_id="s1", extra={"pr_number": 99, "empty": ""})
        self.assertTrue(all(isinstance(k, str) and isinstance(v, str) for k, v in meta.items()))
        self.assertEqual(meta["pr_number"], "99")
        self.assertNotIn("empty", meta)


class RenderBlueprintAndDependencyTests(unittest.TestCase):
    def test_render_yaml_defines_only_lens_services_and_not_bot_worker(self):
        text = (Path(__file__).resolve().parents[1] / "render.yaml").read_text(encoding="utf-8")
        self.assertIn("name: aria-litellm-discord", text)
        self.assertIn("name: lens-clickhouse", text)
        self.assertIn("name: lens", text)
        self.assertIn("ghcr.io/berriai/lens:0.9.0", text)
        self.assertIn("healthCheckPath: /health/ready", text)
        self.assertIn("key: PORT", text)
        self.assertIn('value: "4318"', text)
        self.assertNotIn("type: worker", text)
        self.assertNotIn("srv-dc4a3215efls73dg9no0", text)
        self.assertNotIn("name: lol", text)
        self.assertNotIn("name: litellm-discord", text)

    def test_requirements_pins_litellm_git_sha_drops_openinference_and_matches_ci(self):
        root = Path(__file__).resolve().parents[1]
        req_text = (root / "requirements.txt").read_text(encoding="utf-8")
        self.assertIn("TODO", req_text)
        req_lines = [
            line.strip()
            for line in req_text.splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        self.assertIn(_PINNED_LITELLM_DEP, req_lines)
        self.assertIn("opentelemetry-api==1.45.2", req_lines)
        self.assertIn("opentelemetry-sdk==1.45.2", req_lines)
        self.assertIn("opentelemetry-exporter-otlp-proto-http==1.45.2", req_lines)
        for dropped in (
            "openinference-instrumentation-litellm",
            "openinference-instrumentation",
            "openinference-semantic-conventions",
            "opentelemetry-instrumentation",
            "opentelemetry-exporter-otlp==",
        ):
            self.assertFalse(any(dep.startswith(dropped) for dep in req_lines), f"should drop {dropped}")
        ci_text = (root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        for dep in req_lines:
            self.assertIn(f'"{dep}"', ci_text)

    def test_render_build_script_overrides_readonly_cargo_home_and_system_rustc(self):
        import json as _json
        import shutil
        import stat
        import subprocess
        import tempfile

        if not shutil.which("bash"):
            self.skipTest("bash not available")

        root = Path(__file__).resolve().parents[1]
        script = root / "scripts" / "render_build.sh"
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            ro_cargo = tmp / "readonly-cargo"
            ro_rustup = tmp / "readonly-rustup"
            ro_cargo.mkdir()
            ro_rustup.mkdir()
            ro_cargo.chmod(0o555)
            ro_rustup.chmod(0o555)
            try:
                cache_root = tmp / "xdg-cache"
                fake_sys_bin = tmp / "sys-bin"
                fake_sys_bin.mkdir()
                curl_log = tmp / "curl-calls.log"
                pip_log = tmp / "pip-calls.jsonl"

                # Simulate Render's preinstalled system rustc >= 1.88 (must NOT be reused).
                sys_rustc = fake_sys_bin / "rustc"
                sys_rustc.write_text("#!/usr/bin/env bash\necho 'rustc 1.90.0 (render-system)'\n", encoding="utf-8")
                sys_rustc.chmod(0o755)

                # Fake curl returns an installer script that writes pinned rustc into $CARGO_HOME/bin.
                fake_curl = fake_sys_bin / "curl"
                fake_curl.write_text(
                    "#!/usr/bin/env bash\n"
                    f"echo \"$*\" >> {str(curl_log)!r}\n"
                    "cat <<'EOF'\n"
                    "#!/usr/bin/env sh\n"
                    "set -eu\n"
                    "mkdir -p \"${CARGO_HOME}/bin\" \"${RUSTUP_HOME}\"\n"
                    "cat > \"${CARGO_HOME}/bin/rustc\" <<'RUSTC'\n"
                    "#!/usr/bin/env bash\n"
                    "echo 'rustc 1.98.0 (pinned-test)'\n"
                    "RUSTC\n"
                    "chmod +x \"${CARGO_HOME}/bin/rustc\"\n"
                    "cat > \"${CARGO_HOME}/bin/rustup\" <<'RUSTUP'\n"
                    "#!/usr/bin/env bash\n"
                    "exit 0\n"
                    "RUSTUP\n"
                    "chmod +x \"${CARGO_HOME}/bin/rustup\"\n"
                    "EOF\n",
                    encoding="utf-8",
                )
                fake_curl.chmod(0o755)

                # Fake pip verifies CARGO_HOME is writable and records env passed to maturin/cargo.
                fake_pip = fake_sys_bin / "pip"
                fake_pip.write_text(
                    f"#!{sys.executable}\n"
                    "import json, os, pathlib, shutil, sys\n"
                    "cache_dir = pathlib.Path(os.environ['CARGO_HOME']) / 'registry' / 'cache'\n"
                    "cache_dir.mkdir(parents=True, exist_ok=True)\n"
                    "(cache_dir / 'probe').write_text('ok')\n"
                    "entry = {\n"
                    "    'args': sys.argv[1:],\n"
                    "    'CARGO_HOME': os.environ.get('CARGO_HOME'),\n"
                    "    'RUSTUP_HOME': os.environ.get('RUSTUP_HOME'),\n"
                    "    'RUSTUP_TOOLCHAIN': os.environ.get('RUSTUP_TOOLCHAIN'),\n"
                    "    'MATURIN_PEP517_ARGS': os.environ.get('MATURIN_PEP517_ARGS'),\n"
                    "    'PATH': os.environ.get('PATH'),\n"
                    "    'which_rustc': shutil.which('rustc'),\n"
                    "}\n"
                    f"with open({str(pip_log)!r}, 'a', encoding='utf-8') as f:\n"
                    "    f.write(json.dumps(entry) + '\\n')\n",
                    encoding="utf-8",
                )
                fake_pip.chmod(0o755)

                env = {
                    "PATH": f"{fake_sys_bin}:{os.environ.get('PATH', '/usr/bin:/bin')}",
                    "CARGO_HOME": str(ro_cargo),
                    "RUSTUP_HOME": str(ro_rustup),
                    "XDG_CACHE_HOME": str(cache_root),
                    "HOME": str(tmp),
                }

                # First run: must ignore read-only CARGO_HOME/RUSTUP_HOME and system rustc 1.90.0.
                proc1 = subprocess.run(
                    ["bash", str(script)],
                    cwd=str(root),
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc1.returncode, 0, f"stderr:\n{proc1.stderr}\nstdout:\n{proc1.stdout}")
                self.assertEqual(len(curl_log.read_text(encoding="utf-8").splitlines()), 1)

                pip_calls = [_json.loads(line) for line in pip_log.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(len(pip_calls), 2)
                install_call = pip_calls[1]
                expected_cargo = str(cache_root / "cargo")
                expected_rustup = str(cache_root / "rustup")
                self.assertEqual(install_call["args"], ["install", "-r", "requirements.txt"])
                self.assertEqual(install_call["CARGO_HOME"], expected_cargo)
                self.assertEqual(install_call["RUSTUP_HOME"], expected_rustup)
                self.assertEqual(install_call["RUSTUP_TOOLCHAIN"], "1.98.0")
                self.assertEqual(install_call["MATURIN_PEP517_ARGS"], "--profile ci")
                self.assertTrue(install_call["PATH"].startswith(f"{expected_cargo}/bin:"))
                self.assertEqual(install_call["which_rustc"], f"{expected_cargo}/bin/rustc")

                # Second run: pinned 1.98.0 already in CARGO_HOME/bin -> must NOT re-download rustup.
                proc2 = subprocess.run(
                    ["bash", str(script)],
                    cwd=str(root),
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc2.returncode, 0, f"stderr:\n{proc2.stderr}\nstdout:\n{proc2.stdout}")
                self.assertEqual(len(curl_log.read_text(encoding="utf-8").splitlines()), 1)
            finally:
                ro_cargo.chmod(stat.S_IRWXU)
                ro_rustup.chmod(stat.S_IRWXU)


if __name__ == "__main__":
    unittest.main()
