"""Offline tests verifying Lens trace continuity across threads, event loops, and all 5 agents.

Uses an in-memory fake OpenTelemetry context/tracer and a fake ``LensLogger``
modeled after LiteLLM's ``OpenTelemetry._get_span_context`` (Priority 1:
``litellm_parent_otel_span`` in ``metadata`` / ``litellm_metadata``; Priority 3:
ambient ``trace.get_current_span()``; Priority 4: new root trace).

Also includes a real ``opentelemetry-sdk`` ``InMemorySpanExporter`` test that
runs whenever ``opentelemetry-sdk`` is installed.
"""

from __future__ import annotations

import asyncio
import contextvars
import importlib.util
import json
import os
import sys
import tempfile
import threading
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from unittest import mock

from aria.core import async_loop, gateway, routing
from aria.core.config import Config
from aria.core.store import Store
from aria.core.tracing import (
    AGENT_ENGAGEMENT,
    AGENT_PR_RECHECK,
    AGENT_PR_REVIEW,
    AGENT_ROUTER,
    AGENT_SUPPORT,
    GEN_AI_AGENT_NAME_ATTR,
    OPENINFERENCE_SPAN_KIND_AGENT,
    OPENINFERENCE_SPAN_KIND_ATTR,
    OPENINFERENCE_SPAN_KIND_CHAIN,
    _reset_tracing_state,
    agent_span,
    build_trace_metadata,
    child_span,
    configure_litellm_tracing,
    current_otel_span,
    submit_with_context,
)
from aria.pr_review import review_agent, review_job, review_llm

def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


HAS_OTEL = _has_module("opentelemetry.sdk.trace") and _has_module("opentelemetry.context")


@dataclass(frozen=True)
class _FakeSpanContext:
    trace_id: int
    span_id: int
    is_valid: bool = True


@dataclass
class _RecordedSpan:
    name: str
    trace_id: int
    span_id: int
    parent_span_id: int | None
    attributes: dict[str, object] = field(default_factory=dict)
    ended: bool = False

    def get_span_context(self) -> _FakeSpanContext:
        return _FakeSpanContext(self.trace_id, self.span_id, is_valid=True)

    def set_attribute(self, key: str, value: object) -> None:
        self.attributes[key] = value

    def set_status(self, _status: object) -> None:
        pass

    def record_exception(self, _exc: BaseException) -> None:
        pass

    def add_event(self, _name: str, attributes: dict | None = None) -> None:
        pass

    def end(self, **_kwargs: object) -> None:
        self.ended = True


class _InMemoryOtelAndLensHarness:
    """In-memory OTel runtime + fake LiteLLM ``LensLogger`` with background callback execution."""

    def __init__(self) -> None:
        self._id_lock = threading.Lock()
        self._next_trace = 0x1000
        self._next_span = 0x100
        self.exported_spans: list[_RecordedSpan] = []
        self.attach_calls: list[tuple[int, object]] = []
        self.detach_calls: list[int] = []
        self.completion_kwargs: list[dict[str, object]] = []
        self.acompletion_kwargs: list[dict[str, object]] = []
        self.responses_kwargs: list[dict[str, object]] = []
        self.callback_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="fake-litellm-cb")
        self._ctx_var: contextvars.ContextVar[dict[str, object] | None] = contextvars.ContextVar(
            "fake_otel_runtime_ctx", default=None
        )
        self.modules = self._build_modules()

    def _new_trace_id(self) -> int:
        with self._id_lock:
            self._next_trace += 1
            return self._next_trace

    def _new_span_id(self) -> int:
        with self._id_lock:
            self._next_span += 1
            return self._next_span

    def close(self) -> None:
        self.callback_executor.shutdown(wait=True)

    def _build_modules(self) -> dict[str, types.ModuleType]:
        harness = self

        class _InvalidSpan:
            def get_span_context(self) -> _FakeSpanContext:
                return _FakeSpanContext(0, 0, is_valid=False)

        invalid_span = _InvalidSpan()

        class _FakeContext(dict):
            pass

        otel_pkg = types.ModuleType("opentelemetry")
        otel_ctx_mod = types.ModuleType("opentelemetry.context")
        otel_trace_mod = types.ModuleType("opentelemetry.trace")

        def get_current() -> _FakeContext:
            cur = harness._ctx_var.get()
            return _FakeContext(cur) if cur is not None else _FakeContext()

        def attach(ctx: dict[str, object]):
            harness.attach_calls.append((threading.get_ident(), ctx.get("span") if isinstance(ctx, dict) else None))
            return harness._ctx_var.set(_FakeContext(ctx) if isinstance(ctx, dict) else _FakeContext())

        def detach(token) -> None:
            harness.detach_calls.append(threading.get_ident())
            harness._ctx_var.reset(token)

        otel_ctx_mod.Context = _FakeContext
        otel_ctx_mod.get_current = get_current
        otel_ctx_mod.attach = attach
        otel_ctx_mod.detach = detach

        def get_current_span():
            cur = harness._ctx_var.get()
            if isinstance(cur, dict) and cur.get("span") is not None:
                return cur["span"]
            return invalid_span

        def set_span_in_context(span, ctx=None) -> _FakeContext:
            base = _FakeContext(ctx) if isinstance(ctx, dict) else _FakeContext()
            base["span"] = span
            return base

        otel_trace_mod.INVALID_SPAN = invalid_span
        otel_trace_mod.get_current_span = get_current_span
        otel_trace_mod.set_span_in_context = set_span_in_context
        otel_pkg.context = otel_ctx_mod
        otel_pkg.trace = otel_trace_mod

        class _InMemoryTracer:
            def start_span(self, name: str, *, context=None, attributes=None) -> _RecordedSpan:
                parent_span = None
                if isinstance(context, dict):
                    parent_span = context.get("span")
                else:
                    cur = get_current_span()
                    if cur.get_span_context().is_valid:
                        parent_span = cur
                if parent_span is not None and parent_span.get_span_context().is_valid:
                    pctx = parent_span.get_span_context()
                    trace_id = pctx.trace_id
                    parent_id: int | None = pctx.span_id
                else:
                    trace_id = harness._new_trace_id()
                    parent_id = None
                span = _RecordedSpan(
                    name=name,
                    trace_id=trace_id,
                    span_id=harness._new_span_id(),
                    parent_span_id=parent_id,
                    attributes=dict(attributes or {}),
                )
                return span

            @contextmanager
            def start_as_current_span(self, name: str, *, attributes=None):
                span = self.start_span(name, attributes=attributes)
                tok = attach(set_span_in_context(span, get_current()))
                try:
                    yield span
                finally:
                    span.end()
                    harness.exported_spans.append(span)
                    detach(tok)

        tracer = _InMemoryTracer()

        class _Provider:
            def get_tracer(self, _name: str):
                return tracer

            def force_flush(self, timeout_millis=None) -> bool:
                return True

            def shutdown(self) -> None:
                pass

        provider = _Provider()

        class _FakeLensLogger:
            """Mirrors ``litellm.integrations.opentelemetry.OpenTelemetry._get_span_context``."""

            callback_name = "lens"

            def __init__(self) -> None:
                self.tracer = tracer
                self._tracer_provider = provider

            def _get_span_context(self, kwargs: dict[str, object]):
                litellm_params = kwargs.get("litellm_params") or {}
                meta = litellm_params.get("metadata") or {}
                parent_otel_span = meta.get("litellm_parent_otel_span")
                if parent_otel_span is None:
                    litellm_meta = litellm_params.get("litellm_metadata") or {}
                    parent_otel_span = litellm_meta.get("litellm_parent_otel_span")
                # Priority 1: explicit parent span in metadata / litellm_metadata
                if parent_otel_span is not None:
                    return set_span_in_context(parent_otel_span)
                # Priority 3: ambient OTel span on current thread
                cur = get_current_span()
                if cur is not None and cur.get_span_context().is_valid:
                    return get_current()
                # Priority 4: no parent context -> starts a new root TraceId!
                return None

            def log_success_event(self, kwargs: dict[str, object], model: str) -> _RecordedSpan:
                ctx = self._get_span_context(kwargs)
                litellm_params = kwargs.get("litellm_params") or {}
                meta = litellm_params.get("metadata") or {}
                span_name = str(meta.get("generation_name") or "litellm_request")
                span = self.tracer.start_span(
                    span_name,
                    context=ctx,
                    attributes={
                        OPENINFERENCE_SPAN_KIND_ATTR: "LLM",
                        "gen_ai.request.model": model,
                        "gen_ai.cost.total": 0.001,
                    },
                )
                span.end()
                harness.exported_spans.append(span)
                return span

        lens_logger = _FakeLensLogger()
        litellm_mod = types.ModuleType("litellm")
        litellm_mod.callbacks = []
        litellm_mod._known_custom_logger_compatible_callbacks = ["lens", "otel"]

        def _emit_lens_on_bare_worker_thread(kwargs: dict[str, object], model: str) -> None:
            """Simulate LiteLLM submitting callback on a pool thread WITHOUT copying contextvars.

            Mirrors ``litellm_logging.py`` ``handle_sync_success_callbacks_for_async_calls``
            and verifies Priority 1 ``litellm_parent_otel_span`` prevents trace splitting.
            """
            if "lens" not in litellm_mod.callbacks:
                return
            litellm_params = {
                "metadata": kwargs.get("metadata"),
                "litellm_metadata": kwargs.get("litellm_metadata"),
            }
            payload = {"litellm_params": litellm_params}
            fut = harness.callback_executor.submit(lens_logger.log_success_event, payload, model)
            fut.result(timeout=5.0)

        def trace_agent(name: str):
            return tracer.start_as_current_span(
                name,
                attributes={
                    OPENINFERENCE_SPAN_KIND_ATTR: OPENINFERENCE_SPAN_KIND_AGENT,
                    GEN_AI_AGENT_NAME_ATTR: name,
                },
            )

        def completion(**kwargs):
            harness.completion_kwargs.append(dict(kwargs))
            _emit_lens_on_bare_worker_thread(kwargs, str(kwargs.get("model") or "anthropic/claude-haiku-4-5"))
            return {
                "model": kwargs.get("model"),
                "choices": [{"message": {"content": '{"reply": true, "route": "pr_review", "confidence": 0.95, "reason": "ok"}'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }

        async def acompletion(**kwargs):
            harness.acompletion_kwargs.append({**kwargs, "_ambient_span": get_current_span(), "_thread_id": threading.get_ident()})
            _emit_lens_on_bare_worker_thread(kwargs, str(kwargs.get("model") or "anthropic/claude-opus-5-5"))
            return types.SimpleNamespace(
                model=kwargs.get("model"),
                choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="looks good."))],
                usage={"prompt_tokens": 20, "completion_tokens": 10},
            )

        def responses(**kwargs):
            # OpenAI Responses API requires ``metadata`` (when present) to be JSON-serializable.
            if kwargs.get("metadata") is not None:
                json.dumps(kwargs["metadata"])
            harness.responses_kwargs.append(dict(kwargs))
            # Mirror litellm/responses/main.py:2012 where litellm_metadata populates litellm_params["metadata"].
            litellm_params = {
                "metadata": kwargs["litellm_metadata"] if "litellm_metadata" in kwargs else kwargs.get("metadata"),
                "litellm_metadata": kwargs.get("litellm_metadata"),
            }
            if "lens" in litellm_mod.callbacks:
                fut = harness.callback_executor.submit(
                    lens_logger.log_success_event,
                    {"litellm_params": litellm_params},
                    str(kwargs.get("model") or "openai/gpt-4o-mini"),
                )
                fut.result(timeout=5.0)
            return {
                "id": "resp_1",
                "output": [
                    {
                        "type": "function_call",
                        "call_id": "call_1",
                        "name": "submit_answer",
                        "arguments": '{"answer": "ok"}',
                    }
                ],
                "usage": {"input_tokens": 15, "output_tokens": 8},
            }

        class _FakeRouter:
            def __init__(self, **_kwargs) -> None:
                pass

            async def acompletion(self, **kwargs):
                return await acompletion(**kwargs)

        litellm_mod.trace_agent = trace_agent
        litellm_mod.completion = completion
        litellm_mod.acompletion = acompletion
        litellm_mod.responses = responses
        litellm_mod.Router = _FakeRouter
        litellm_mod.completion_cost = lambda **_kw: 0.001

        core_utils_pkg = types.ModuleType("litellm.litellm_core_utils")
        logging_mod = types.ModuleType("litellm.litellm_core_utils.litellm_logging")
        logging_mod.get_custom_logger_compatible_class = lambda name: lens_logger if name == "lens" else None
        integrations_pkg = types.ModuleType("litellm.integrations")
        agent_tracing_mod = types.ModuleType("litellm.integrations.agent_tracing")
        agent_tracing_mod._get_agent_tracer = lambda: tracer
        agent_tracing_mod._agent_scope = contextvars.ContextVar("fake_litellm_agent_scope", default=False)

        self.lens_logger = lens_logger
        self.litellm_mod = litellm_mod
        self.otel_trace_mod = otel_trace_mod
        self.otel_ctx_mod = otel_ctx_mod

        return {
            "opentelemetry": otel_pkg,
            "opentelemetry.context": otel_ctx_mod,
            "opentelemetry.trace": otel_trace_mod,
            "litellm": litellm_mod,
            "litellm.litellm_core_utils": core_utils_pkg,
            "litellm.litellm_core_utils.litellm_logging": logging_mod,
            "litellm.integrations": integrations_pkg,
            "litellm.integrations.agent_tracing": agent_tracing_mod,
        }


def _lens_env() -> dict[str, str]:
    return {
        "LENS_URL": "https://lens.example.test",
        "LENS_TRACING_KEY": "test-lens-key",
    }


def _test_config(tmp_dir: str) -> Config:
    return Config(
        discord_token="test-token",
        contributions_channel_id="222222222222222222",
        announcements_channel_id="222222222222222223",
        discord_guild_id="123456789012345678",
        github_repository="BerriAI/litellm",
        roles_db_path=os.path.join(tmp_dir, "bot.db"),
        review_model="anthropic/claude-opus-5-5",
        review_classifier_model="anthropic/claude-haiku-4-5",
        review_classify=True,
        pr_review_enabled=True,
        review_max_steps=6,
        review_timeout_seconds=30.0,
    )


class LensTraceContinuityTests(unittest.TestCase):
    def setUp(self) -> None:
        _reset_tracing_state()
        routing.reset_decision_cache()
        self.harness = _InMemoryOtelAndLensHarness()
        self._tmp = tempfile.TemporaryDirectory()
        self.config = _test_config(self._tmp.name)
        self.store = Store(self.config.roles_db_path)

    def tearDown(self) -> None:
        async_loop.shutdown_shared_loop()
        _reset_tracing_state()
        self.harness.close()
        self.store.close()
        self._tmp.cleanup()

    def test_negative_control_bare_callback_without_parent_metadata_splits_trace(self) -> None:
        """Prove the fake LensLogger reproduces the exact split-trace bug without parent metadata."""
        with mock.patch.dict(sys.modules, self.harness.modules):
            with mock.patch.dict(os.environ, _lens_env(), clear=True):
                self.assertTrue(configure_litellm_tracing())
                with agent_span(AGENT_PR_REVIEW, session_id="neg:1"):
                    # Bypass Aria's helper and call litellm.completion directly without litellm_metadata.
                    self.harness.litellm_mod.completion(
                        model="anthropic/claude-haiku-4-5",
                        messages=[{"role": "user", "content": "plan"}],
                        metadata=build_trace_metadata(AGENT_PR_REVIEW),
                    )
        root = next(s for s in self.harness.exported_spans if s.attributes.get(OPENINFERENCE_SPAN_KIND_ATTR) == "AGENT")
        llm = next(s for s in self.harness.exported_spans if s.attributes.get(OPENINFERENCE_SPAN_KIND_ATTR) == "LLM")
        self.assertIsNone(llm.parent_span_id)
        self.assertNotEqual(llm.trace_id, root.trace_id)

    def test_pr_review_planner_spawn_thread_async_loop_sdk_and_tools_share_single_trace(self) -> None:
        """aria-pr-review: planner + _spawn thread + run_coro_sync + SDK LitellmModel + tools all share root TraceId."""
        tracing_disabled_calls: list[bool] = []
        captured_model_settings: list[object] = []

        class _FakeModelSettings:
            def __init__(self, **kwargs) -> None:
                self.kwargs = kwargs
                self.metadata = kwargs.get("metadata")
                self.extra_args = kwargs.get("extra_args")
                self.temperature = kwargs.get("temperature")
                self.max_tokens = kwargs.get("max_tokens")
                captured_model_settings.append(self)

        class _FakeLitellmModel:
            def __init__(self, *, model: str) -> None:
                self.model = model

        class _FakeAgent:
            def __init__(self, **kwargs) -> None:
                self.model = kwargs["model"]
                self.model_settings = kwargs["model_settings"]
                self.tools = kwargs["tools"]

        class _FakeRunner:
            @staticmethod
            async def run(agent_obj, _prompt, *, context, max_turns, hooks):
                # Mirror openai-agents LitellmModel._fetch_response merging metadata + extra_args.
                extra_kwargs: dict[str, object] = {}
                if agent_obj.model_settings.metadata:
                    extra_kwargs["metadata"] = dict(agent_obj.model_settings.metadata)
                if agent_obj.model_settings.extra_args:
                    extra_kwargs.update(agent_obj.model_settings.extra_args)

                # Turn 1: LLM call inside shared event loop, followed by a tool call on a worker thread.
                await sys.modules["litellm"].acompletion(
                    model=agent_obj.model.model,
                    messages=[{"role": "user", "content": "review"}],
                    **extra_kwargs,
                )
                await asyncio.to_thread(review_agent.execute_tool, context, "review_bundle", {})

                # Turn 2: Second LLM call after tool execution.
                await sys.modules["litellm"].acompletion(
                    model=agent_obj.model.model,
                    messages=[{"role": "user", "content": "final verdict"}],
                    **extra_kwargs,
                )
                context.verdict_posted = True
                context.verdict = "looks good"
                context.verdict_ready = True
                return types.SimpleNamespace(final_output="looks good.")

        fake_sdk = types.SimpleNamespace(
            Agent=_FakeAgent,
            LitellmModel=_FakeLitellmModel,
            ModelSettings=_FakeModelSettings,
            Runner=_FakeRunner,
            MaxTurnsExceeded=RuntimeError,
            function_tool=lambda fn: fn,
            RunContextWrapper=object,
            RunHooks=type("RunHooks", (), {}),
            set_tracing_disabled=lambda flag: tracing_disabled_calls.append(bool(flag)),
        )

        with mock.patch.dict(sys.modules, self.harness.modules):
            with mock.patch.dict(os.environ, _lens_env(), clear=True):
                self.assertTrue(configure_litellm_tracing())
                with (
                    mock.patch.object(review_agent, "_load_sdk", return_value=fake_sdk),
                    mock.patch.object(review_agent, "_sdk_tools", return_value=[]),
                    mock.patch.object(review_agent, "tool_review_bundle", return_value='{"ok": true}'),
                    mock.patch.dict(review_agent._HANDLERS, {"review_bundle": lambda _c, _a: '{"ok": true}'}),
                ):
                    with agent_span(AGENT_PR_REVIEW, session_id="aria-pr-review:test#42"):
                        # 1. Sync Haiku planner call inside pr_review_plan child span.
                        with child_span("pr_review_plan", kind=OPENINFERENCE_SPAN_KIND_CHAIN):
                            review_llm.complete_litellm(
                                "anthropic/claude-haiku-4-5",
                                [{"role": "user", "content": "plan PR #42"}],
                                metadata=build_trace_metadata(AGENT_PR_REVIEW, extra={"step": "pr_review_plan"}),
                            )

                        # 2. Spawned worker thread (_spawn) -> pr_review_session -> run_coro_sync -> Agents SDK.
                        def _review_worker() -> None:
                            with child_span("pr_review_session", kind=OPENINFERENCE_SPAN_KIND_CHAIN):
                                ctx = review_agent.ReviewContext(
                                    config=self.config,
                                    store=self.store,
                                    number=42,
                                    thread_id="123456789012345678",
                                    post_to_discord=False,
                                )
                                review_agent._run_sdk_session(ctx, "review PR #42", self.config)

                        worker = review_job._spawn(_review_worker)
                        worker.join(timeout=10.0)
                        self.assertFalse(worker.is_alive())

                        # 3. Sync compose call inside pr_review_compose child span.
                        with child_span("pr_review_compose", kind=OPENINFERENCE_SPAN_KIND_CHAIN):
                            review_llm.complete_litellm(
                                "anthropic/claude-opus-5-5",
                                [{"role": "user", "content": "compose"}],
                                metadata=build_trace_metadata(AGENT_PR_REVIEW, extra={"step": "pr_review_compose"}),
                            )

        self.assertEqual(tracing_disabled_calls, [True])
        self.assertTrue(captured_model_settings)
        # ModelSettings.metadata stays string-only; parent span rides in extra_args["litellm_metadata"].
        ms = captured_model_settings[0]
        self.assertTrue(all(isinstance(k, str) and isinstance(v, str) for k, v in ms.metadata.items()))
        self.assertIn("litellm_metadata", ms.extra_args)
        self.assertIn("litellm_parent_otel_span", ms.extra_args["litellm_metadata"])
        self.assertIn("cache_control_injection_points", ms.extra_args)

        spans = self.harness.exported_spans
        roots = [s for s in spans if s.parent_span_id is None]
        self.assertEqual(len(roots), 1, f"Expected 1 root span, got: {[(s.name, s.trace_id, s.parent_span_id) for s in spans]}")
        root = roots[0]
        self.assertEqual(root.name, AGENT_PR_REVIEW)

        # Every single span (child, tool, sync LLM, async SDK LLM) shares the root's trace_id.
        for sp in spans:
            self.assertEqual(
                sp.trace_id,
                root.trace_id,
                f"Span {sp.name!r} split into trace {sp.trace_id:#x} != root {root.trace_id:#x}",
            )

        plan_span = next(s for s in spans if s.name == "pr_review_plan")
        session_span = next(s for s in spans if s.name == "pr_review_session")
        compose_span = next(s for s in spans if s.name == "pr_review_compose")
        tool_spans = [s for s in spans if s.name == "review_bundle"]
        llm_spans = [s for s in spans if s.attributes.get(OPENINFERENCE_SPAN_KIND_ATTR) == "LLM"]

        self.assertEqual(len(tool_spans), 1)
        self.assertEqual(tool_spans[0].parent_span_id, session_span.span_id)

        # 4 LLM calls total: planner (haiku), 2 SDK turns (opus), compose (opus).
        self.assertEqual(len(llm_spans), 4)
        self.assertEqual(llm_spans[0].parent_span_id, plan_span.span_id)
        self.assertEqual(llm_spans[1].parent_span_id, session_span.span_id)
        self.assertEqual(llm_spans[2].parent_span_id, session_span.span_id)
        self.assertEqual(llm_spans[3].parent_span_id, compose_span.span_id)

        # Inside acompletion on the shared loop thread, ambient OTel span was ALSO attached.
        self.assertEqual(len(self.harness.acompletion_kwargs), 2)
        for call in self.harness.acompletion_kwargs:
            ambient = call["_ambient_span"]
            self.assertTrue(ambient.get_span_context().is_valid)
            self.assertEqual(ambient.get_span_context().trace_id, root.trace_id)
            self.assertEqual(ambient.get_span_context().span_id, session_span.span_id)

    def test_all_other_agents_keep_llm_spans_inside_root_trace(self) -> None:
        """aria-pr-recheck, aria-support, aria-router, and aria-engagement all parent LLM spans under root."""
        with mock.patch.dict(sys.modules, self.harness.modules):
            with mock.patch.dict(os.environ, _lens_env(), clear=True):
                self.assertTrue(configure_litellm_tracing())

                # 1. aria-pr-recheck (sync complete_litellm)
                self.harness.exported_spans.clear()
                with agent_span(AGENT_PR_RECHECK, session_id="recheck:1"):
                    review_llm.complete_litellm(
                        "anthropic/claude-sonnet-5-5",
                        [{"role": "user", "content": "recheck"}],
                        metadata=build_trace_metadata(AGENT_PR_RECHECK),
                    )
                self._assert_single_trace(AGENT_PR_RECHECK, expected_llm_count=1)

                # 2. aria-support (complete_litellm + responses_litellm + complete_auto via shared loop)
                self.harness.exported_spans.clear()
                with agent_span(AGENT_SUPPORT, session_id="support:1"):
                    with child_span("kb_rerank"):
                        review_llm.complete_litellm(
                            "anthropic/claude-haiku-4-5",
                            [{"role": "user", "content": "rerank"}],
                            metadata=build_trace_metadata(AGENT_SUPPORT, extra={"step": "kb_rerank"}),
                        )
                    with child_span("support_answer"):
                        review_llm.responses_litellm(
                            "openai/gpt-4o-mini",
                            "how do I configure lens?",
                            metadata=build_trace_metadata(AGENT_SUPPORT),
                        )
                    routing.complete_auto(
                        self.config,
                        [{"role": "user", "content": "fallback"}],
                        session_id="support:1",
                        tier="SIMPLE",
                        agent=AGENT_SUPPORT,
                    )
                self._assert_single_trace(AGENT_SUPPORT, expected_llm_count=3)
                # Ensure responses_litellm kept kwargs["metadata"] JSON-serializable (span only in litellm_metadata).
                resp_kw = self.harness.responses_kwargs[-1]
                self.assertNotIn("litellm_parent_otel_span", resp_kw["metadata"])
                self.assertIn("litellm_parent_otel_span", resp_kw["litellm_metadata"])

                # 3. aria-router (_haiku_decision opens AGENT_ROUTER span)
                self.harness.exported_spans.clear()
                decision = routing._haiku_decision(self.config, "please review PR #10")
                self.assertTrue(decision.reply)
                self._assert_single_trace(AGENT_ROUTER, expected_llm_count=1)

                # 4. aria-engagement (ThreadPoolExecutor via submit_with_context + responses_litellm)
                self.harness.exported_spans.clear()
                with agent_span(AGENT_ENGAGEMENT, session_id="engagement:1"):
                    def _match_worker() -> None:
                        with child_span("match_contributor"):
                            review_llm.responses_litellm(
                                "openai/gpt-4o-mini",
                                "match octocat",
                                metadata=build_trace_metadata(AGENT_ENGAGEMENT),
                            )

                    with ThreadPoolExecutor(max_workers=2) as pool:
                        futs = [submit_with_context(pool, _match_worker) for _ in range(2)]
                        for fut in futs:
                            fut.result(timeout=5.0)
                self._assert_single_trace(AGENT_ENGAGEMENT, expected_llm_count=2)

    def test_spawn_detached_creates_independent_trace_and_gateway_worker_propagates_context(self) -> None:
        """Detached review spawn starts a fresh trace; gateway._start_worker propagates active OTel context."""
        with mock.patch.dict(sys.modules, self.harness.modules):
            with mock.patch.dict(os.environ, _lens_env(), clear=True):
                self.assertTrue(configure_litellm_tracing())

                # Detached spawn inside an outer span must NOT inherit the outer trace_id.
                with agent_span(AGENT_PR_REVIEW, session_id="outer:1"):
                    done = threading.Event()

                    def _detached_fn() -> None:
                        try:
                            with agent_span(AGENT_PR_REVIEW, session_id="detached:2"):
                                review_llm.complete_litellm(
                                    "anthropic/claude-haiku-4-5",
                                    [{"role": "user", "content": "detached"}],
                                    metadata=build_trace_metadata(AGENT_PR_REVIEW),
                                )
                        finally:
                            done.set()

                    worker = review_job._spawn_review(99, _detached_fn, detached=True)
                    worker.join(timeout=5.0)
                    self.assertTrue(done.wait(timeout=5.0))

                roots = [s for s in self.harness.exported_spans if s.parent_span_id is None]
                self.assertEqual(len(roots), 2)
                self.assertNotEqual(roots[0].trace_id, roots[1].trace_id)
                llm = next(s for s in self.harness.exported_spans if s.attributes.get(OPENINFERENCE_SPAN_KIND_ATTR) == "LLM")
                detached_root = next(r for r in roots if r.span_id == llm.parent_span_id)
                self.assertEqual(llm.trace_id, detached_root.trace_id)

                # gateway._start_worker preserves active span into worker thread.
                seen_in_worker: list[int | None] = []
                worker_done = threading.Event()
                with agent_span(AGENT_SUPPORT, session_id="gw:1") as root_handle:
                    root_tid = root_handle.raw_span.trace_id

                    def _gw_target() -> None:
                        sp = current_otel_span()
                        seen_in_worker.append(sp.trace_id if sp is not None else None)
                        worker_done.set()

                    gateway._start_worker(_gw_target, (), "test-gw-worker")
                    self.assertTrue(worker_done.wait(timeout=5.0))
                self.assertEqual(seen_in_worker, [root_tid])

    def _assert_single_trace(self, expected_agent_name: str, *, expected_llm_count: int) -> None:
        spans = list(self.harness.exported_spans)
        roots = [s for s in spans if s.parent_span_id is None]
        self.assertEqual(
            [r.name for r in roots],
            [expected_agent_name],
            f"Expected single root {expected_agent_name!r}, got: {[(s.name, s.trace_id, s.parent_span_id) for s in spans]}",
        )
        root = roots[0]
        llm_spans = [s for s in spans if s.attributes.get(OPENINFERENCE_SPAN_KIND_ATTR) == "LLM"]
        self.assertEqual(len(llm_spans), expected_llm_count)
        for sp in spans:
            self.assertEqual(sp.trace_id, root.trace_id)
        for llm in llm_spans:
            self.assertIsNotNone(llm.parent_span_id)


@unittest.skipUnless(HAS_OTEL, "opentelemetry-sdk not installed")
class RealOtelInMemoryExporterTraceContinuityTests(unittest.TestCase):
    def setUp(self) -> None:
        _reset_tracing_state()

    def tearDown(self) -> None:
        async_loop.shutdown_shared_loop()
        _reset_tracing_state()

    def test_real_in_memory_exporter_shares_trace_id_and_parent_across_thread_and_loop(self) -> None:
        from opentelemetry import trace
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

        from aria.core.tracing import attach_litellm_parent_span, install_tracer_provider

        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        install_tracer_provider(provider)
        tracer = provider.get_tracer("litellm")

        def _simulate_lens_callback_on_bare_thread(call_kwargs: dict[str, object]) -> None:
            def _worker() -> None:
                # Bare thread: ambient trace.get_current_span() is INVALID_SPAN.
                self.assertFalse(trace.get_current_span().get_span_context().is_valid)
                parent_span = (call_kwargs.get("litellm_metadata") or {}).get("litellm_parent_otel_span")
                ctx = trace.set_span_in_context(parent_span) if parent_span is not None else None
                span = tracer.start_span(AGENT_PR_REVIEW, context=ctx)
                span.set_attribute(OPENINFERENCE_SPAN_KIND_ATTR, "LLM")
                span.end()

            t = threading.Thread(target=_worker)
            t.start()
            t.join(timeout=5.0)

        with agent_span(AGENT_PR_REVIEW, session_id="real-otel:1"):
            with child_span("pr_review_plan"):
                plan_kw: dict[str, object] = {"metadata": build_trace_metadata(AGENT_PR_REVIEW)}
                attach_litellm_parent_span(plan_kw)
                _simulate_lens_callback_on_bare_thread(plan_kw)

            def _spawned() -> None:
                with child_span("pr_review_session"):
                    async def _in_loop() -> None:
                        self.assertTrue(trace.get_current_span().get_span_context().is_valid)
                        sdk_kw: dict[str, object] = {"metadata": build_trace_metadata(AGENT_PR_REVIEW)}
                        attach_litellm_parent_span(sdk_kw)
                        _simulate_lens_callback_on_bare_thread(sdk_kw)

                    async_loop.run_coro_sync(_in_loop())

            worker = review_job._spawn(_spawned)
            worker.join(timeout=5.0)

        self.assertTrue(provider.force_flush())
        spans = exporter.get_finished_spans()
        roots = [s for s in spans if s.parent is None]
        self.assertEqual([r.name for r in roots], [AGENT_PR_REVIEW])
        root_tid = roots[0].context.trace_id
        for sp in spans:
            self.assertEqual(sp.context.trace_id, root_tid)
        plan_span = next(s for s in spans if s.name == "pr_review_plan")
        session_span = next(s for s in spans if s.name == "pr_review_session")
        llm_spans = [s for s in spans if dict(s.attributes or {}).get(OPENINFERENCE_SPAN_KIND_ATTR) == "LLM"]
        self.assertEqual(len(llm_spans), 2)
        self.assertEqual({s.parent.span_id for s in llm_spans}, {plan_span.context.span_id, session_span.context.span_id})
        provider.shutdown()


if __name__ == "__main__":
    unittest.main()
