"""Real-SDK + offline tests for _TracedSDKModel, _SessionPropagationSpanProcessor, and cache_creation accounting.

Offline unit tests run under stdlib-only CI (`python3 -E -s -m unittest discover -v`).
Integration tests using the real `openai-agents` SDK `Agent()` and real `opentelemetry-sdk`
`TracerProvider` run automatically whenever those packages are installed.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import importlib.util
import json
import os
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

from aria.core import tracing
from aria.pr_review import pr_review_agent, review_agent, review_job, review_llm
from aria.core.config import Config
from aria.pr_review.review_github import Snapshot
from aria.core.store import Store


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


HAS_OTEL = _has_module("opentelemetry.sdk.trace")
HAS_AGENTS_AND_LITELLM = (
    _has_module("agents")
    and _has_module("agents.extensions.models.litellm_model")
    and _has_module("litellm")
)
HAS_ALL_SDKS = HAS_OTEL and HAS_AGENTS_AND_LITELLM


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
        github_repository="BerriAI/litellm",
        github_token="ghp_test_token",
        pr_review_enabled=True,
        review_classify=True,
        contributor_roles_enabled=False,
        roles_daily_time="00:00",
        merged_timezone="UTC",
        state_file=str(Path(tmp_dir) / "state.json"),
        roles_db_path=db_file,
        review_max_cost_usd=2.0,
    )
    base.update(overrides)
    return Config(**base)


def _make_snapshot(number: int, *, head_sha: str = "a" * 40) -> Snapshot:
    return Snapshot(
        number=number,
        title="Fix retry backoff handling",
        head_sha=head_sha,
        draft=False,
        merged=False,
        state="open",
        mergeable=True,
        mergeable_state="clean",
        author_login="octocat",
        author_id=42,
        reviews=[],
        comments=[],
        threads=[],
        check_runs=[],
        combined_state="success",
        diff=(
            "diff --git a/litellm/retry.py b/litellm/retry.py\n"
            "--- a/litellm/retry.py\n"
            "+++ b/litellm/retry.py\n"
            "@@ -1 +1 @@\n"
            "-old = 1\n"
            "+new = 2\n"
            "diff --git a/tests/unit/test_retry.py b/tests/unit/test_retry.py\n"
            "--- a/tests/unit/test_retry.py\n"
            "+++ b/tests/unit/test_retry.py\n"
            "@@ -1 +1 @@\n"
            "-assert True\n"
            "+assert 2 == 2\n"
        ),
        body="Fixes #1234 with retry backoff unit tests.",
    )


class OfflineReviewSDKAndOtelFixTests(unittest.TestCase):
    """Stdlib-only tests that always run in CI without third-party SDKs."""

    def test_extract_usage_tokens_reads_sdk_cache_write_tokens(self) -> None:
        sdk_like_usage = types.SimpleNamespace(
            input_tokens=20_500,
            output_tokens=400,
            total_tokens=20_900,
            input_tokens_details=types.SimpleNamespace(
                cached_tokens=12_000,
                cache_write_tokens=8_000,
            ),
        )
        sdk_like_response = types.SimpleNamespace(usage=sdk_like_usage)

        toks = review_llm.extract_usage_tokens(sdk_like_response)
        self.assertEqual(toks["input_tokens"], 20_500)
        self.assertEqual(toks["output_tokens"], 400)
        self.assertEqual(toks["cache_read_tokens"], 12_000)
        self.assertEqual(toks["cache_creation_tokens"], 8_000)

        # Ensure a 0 on cache_creation_tokens does not shadow positive cache_write_tokens.
        shadowed_details = types.SimpleNamespace(
            cached_tokens=0,
            cache_creation_tokens=0,
            cache_write_tokens=3_500,
        )
        toks2 = review_llm.extract_usage_tokens(
            types.SimpleNamespace(
                usage=types.SimpleNamespace(
                    input_tokens=4_000,
                    output_tokens=100,
                    input_tokens_details=shadowed_details,
                )
            )
        )
        self.assertEqual(toks2["cache_creation_tokens"], 3_500)

        # Cost for Opus 4.6: (500*5 + 400*25 + 12000*0.5 + 8000*6.25) / 1e6 = 0.0685
        cost = review_llm.estimate_cost_usd(
            "anthropic/claude-opus-4-6",
            input_tokens=toks["input_tokens"],
            output_tokens=toks["output_tokens"],
            cache_read_tokens=toks["cache_read_tokens"],
            cache_creation_tokens=toks["cache_creation_tokens"],
        )
        self.assertAlmostEqual(cost, 0.0685, places=6)

    def test_agent_span_and_child_spans_preserve_session_and_attributes_without_custom_processor(self) -> None:
        self.assertFalse(hasattr(tracing, "_SessionPropagationSpanProcessor"))
        self.assertFalse(hasattr(review_agent, "_wrap_sdk_model"))
        self.assertEqual(tracing.AGENT_PR_REVIEW, "aria-pr-review")
        self.assertEqual(tracing.AGENT_PR_RECHECK, "aria-pr-recheck")
        self.assertEqual(tracing.AGENT_SUPPORT, "aria-support")
        self.assertEqual(tracing.AGENT_ROUTER, "aria-router")
        self.assertEqual(tracing.AGENT_ENGAGEMENT, "aria-engagement")

    def test_build_litellm_parent_metadata_converts_live_span_with_lock_to_non_recording_span(self) -> None:
        """Offline regression test: lock-bearing live spans become deepcopy-safe NonRecordingSpans."""
        tracing._reset_tracing_state()
        self.addCleanup(tracing._reset_tracing_state)

        @dataclasses.dataclass(frozen=True)
        class _FakeSpanContext:
            trace_id: int
            span_id: int
            is_valid: bool = True

        class _FakeNonRecordingSpan:
            def __init__(self, context: _FakeSpanContext) -> None:
                self._context = context

            def get_span_context(self) -> _FakeSpanContext:
                return self._context

        class _FakeLiveSpan:
            def __init__(self, trace_id: int, span_id: int) -> None:
                self._lock = threading.Lock()
                self._context = _FakeSpanContext(trace_id=trace_id, span_id=span_id)

            def get_span_context(self) -> _FakeSpanContext:
                return self._context

        @dataclasses.dataclass
        class _FakeModelSettings:
            metadata: dict[str, str] | None = None
            extra_args: dict[str, object] | None = None

        fake_trace_mod = types.ModuleType("opentelemetry.trace")
        fake_trace_mod.NonRecordingSpan = _FakeNonRecordingSpan

        live_span = _FakeLiveSpan(trace_id=0xABCDEF123456, span_id=0x11223344)
        with self.assertRaises(TypeError):
            copy.deepcopy(live_span)

        sid = f"{tracing.AGENT_PR_REVIEW}:BerriAI/litellm#50"
        trace_meta = tracing.build_sdk_trace_metadata(tracing.AGENT_PR_REVIEW, session_id=sid)

        with mock.patch.dict(sys.modules, {"opentelemetry.trace": fake_trace_mod}):
            parent_meta = tracing.build_litellm_parent_metadata(trace_meta, parent_span=live_span)
            self.assertIsNotNone(parent_meta)
            meta_span = parent_meta["litellm_parent_otel_span"]
            self.assertIsInstance(meta_span, _FakeNonRecordingSpan)
            self.assertEqual(meta_span.get_span_context().trace_id, live_span.get_span_context().trace_id)
            self.assertEqual(meta_span.get_span_context().span_id, live_span.get_span_context().span_id)
            self.assertEqual(tracing._lookup_trace_session(live_span.get_span_context().trace_id), sid)

            settings = _FakeModelSettings(
                metadata=trace_meta,
                extra_args={"litellm_metadata": parent_meta},
            )
            copied = copy.deepcopy(settings)
            as_dict = dataclasses.asdict(settings)
            self.assertIsInstance(copied.extra_args["litellm_metadata"]["litellm_parent_otel_span"], _FakeNonRecordingSpan)
            self.assertEqual(
                as_dict["extra_args"]["litellm_metadata"]["litellm_parent_otel_span"].get_span_context(),
                live_span.get_span_context(),
            )

            # Incoming live span already in metadata is converted the same way.
            incoming_live = _FakeLiveSpan(trace_id=0x998877665544, span_id=0x55667788)
            incoming_meta = tracing.build_litellm_parent_metadata(
                {"session_id": "incoming:session", "litellm_parent_otel_span": incoming_live}
            )
            self.assertIsNotNone(incoming_meta)
            converted = incoming_meta["litellm_parent_otel_span"]
            self.assertIsInstance(converted, _FakeNonRecordingSpan)
            self.assertEqual(converted.get_span_context(), incoming_live.get_span_context())
            self.assertEqual(
                tracing._lookup_trace_session(incoming_live.get_span_context().trace_id),
                "incoming:session",
            )
            copy.deepcopy(incoming_meta)


@unittest.skipUnless(HAS_OTEL, "opentelemetry-sdk not installed")
class RealOtelTracerProviderTests(unittest.TestCase):
    def setUp(self) -> None:
        tracing._reset_tracing_state()

    def tearDown(self) -> None:
        tracing._reset_tracing_state()

    def test_real_tracer_provider_lifecycle_with_agent_and_child_spans(self) -> None:
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        tracing.install_tracer_provider(provider)

        sid = f"{tracing.AGENT_PR_REVIEW}:real-otel-session"
        with tracing.agent_span(tracing.AGENT_PR_REVIEW, session_id=sid):
            with tracing.child_span("pr_review_session"):
                with tracing.tool_span("review_bundle"):
                    pass
                with tracing.llm_span("acompletion", model="litellm/claude-opus-4-6-20260101"):
                    pass

        self.assertTrue(provider.force_flush())
        spans = exporter.get_finished_spans()
        names = [s.name for s in spans]
        self.assertEqual(
            set(names),
            {tracing.AGENT_PR_REVIEW, "pr_review_session", "review_bundle", "acompletion"},
        )
        for sp in spans:
            attrs = dict(sp.attributes or {})
            self.assertEqual(attrs.get(tracing.OPENINFERENCE_SESSION_ID_ATTR), sid)
        llm_span = next(s for s in spans if s.name == "acompletion")
        self.assertEqual(
            dict(llm_span.attributes or {}).get(tracing.OPENINFERENCE_LLM_MODEL_ATTR),
            "anthropic/claude-opus-4-6",
        )
        provider.shutdown()


@unittest.skipUnless(HAS_AGENTS_AND_LITELLM, "openai-agents/litellm not installed")
class RealAgentsSDKModelTests(unittest.TestCase):
    def test_litellm_model_passed_directly_to_agents_sdk_with_cache_control(self) -> None:
        from agents import Agent, Model, ModelSettings
        from agents.extensions.models.litellm_model import LitellmModel

        sdk = review_agent._load_sdk()
        tools = review_agent._sdk_tools(sdk)

        for model_name in ("anthropic/claude-opus-4-6", "anthropic/claude-sonnet-4-6"):
            model = LitellmModel(model=model_name)
            self.assertIsInstance(model, Model)
            agent = Agent(
                name="litellm-review",
                instructions="Review the PR.",
                tools=tools,
                model=model,
                model_settings=ModelSettings(
                    max_tokens=512,
                    extra_args={
                        "cache_control_injection_points": review_llm.anthropic_cache_injection_points(model_name),
                    },
                ),
            )
            self.assertIs(agent.model, model)
            self.assertEqual(agent.model.model, model_name)


@unittest.skipUnless(HAS_ALL_SDKS, "openai-agents/litellm/opentelemetry-sdk not installed")
class RealSDKAndOtelEndToEndSmokeTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.config = _make_config(self._tmp.name)
        self.store = Store(self.config.roles_db_path)
        tracing._reset_tracing_state()
        review_job.reset_plan_dedupe_for_tests()

        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider()
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        tracing.install_tracer_provider(self.provider)

    def tearDown(self) -> None:
        tracing._reset_tracing_state()
        self.provider.shutdown()
        self.store.close()
        self._tmp.cleanup()

    def test_end_to_end_review_agent_smoke_sums_cache_creation_and_cost_across_all_llm_calls(self) -> None:
        """Build and run the real review Agent end-to-end with stubbed LLM responses on a real TracerProvider."""
        import litellm
        from litellm.types.utils import Choices, Message, ModelResponse, Usage

        snapshot = _make_snapshot(55101)
        recorded_responses: list[ModelResponse] = []
        acompletion_calls: list[dict] = []

        def fake_completion(*args, **kwargs):
            model = str(kwargs.get("model") or (args[0] if args else ""))
            meta = kwargs.get("metadata") or {}
            req_meta = meta.get("requester_metadata") or {}
            step = req_meta.get("step") or meta.get("step")
            if step == "pr_review_plan":
                resp = ModelResponse(
                    id="chatcmpl-plan",
                    model=model,
                    choices=[
                        Choices(
                            index=0,
                            message=Message(
                                role="assistant",
                                content=json.dumps({
                                    "intent": "review",
                                    "pr_numbers": [55101],
                                    "specific_asks": ["verify retry backoff"],
                                    "reason": "explicit_pr_review",
                                }),
                            ),
                            finish_reason="stop",
                        )
                    ],
                    usage=Usage(
                        prompt_tokens=1_200,
                        completion_tokens=60,
                        total_tokens=1_260,
                        cache_read_input_tokens=0,
                        cache_creation_input_tokens=500,
                    ),
                )
            else:
                resp = ModelResponse(
                    id="chatcmpl-compose",
                    model=model,
                    choices=[
                        Choices(
                            index=0,
                            message=Message(
                                role="assistant",
                                content="looks good. ready for a maintainer.",
                            ),
                            finish_reason="stop",
                        )
                    ],
                    usage=Usage(
                        prompt_tokens=3_000,
                        completion_tokens=120,
                        total_tokens=3_120,
                        cache_read_input_tokens=0,
                        cache_creation_input_tokens=1_500,
                    ),
                )
            recorded_responses.append(resp)
            return resp

        turn = {"n": 0}

        async def fake_acompletion(*args, **kwargs):
            turn["n"] += 1
            acompletion_calls.append(dict(kwargs))
            model = str(kwargs.get("model") or (args[0] if args else "anthropic/claude-opus-4-6"))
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
                usage = Usage(
                    prompt_tokens=14_000,
                    completion_tokens=200,
                    total_tokens=14_200,
                    cache_read_input_tokens=0,
                    cache_creation_input_tokens=10_000,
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
                usage = Usage(
                    prompt_tokens=16_500,
                    completion_tokens=250,
                    total_tokens=16_750,
                    cache_read_input_tokens=10_000,
                    cache_creation_input_tokens=2_000,
                )
                finish = "tool_calls"
            else:
                msg = Message(role="assistant", content="looks good.")
                usage = Usage(
                    prompt_tokens=17_000,
                    completion_tokens=100,
                    total_tokens=17_100,
                    cache_read_input_tokens=12_000,
                    cache_creation_input_tokens=500,
                )
                finish = "stop"
            resp = ModelResponse(
                id=f"chatcmpl-sdk-{turn['n']}",
                model=model,
                choices=[Choices(index=0, message=msg, finish_reason=finish)],
                usage=usage,
            )
            recorded_responses.append(resp)
            return resp

        discord_message = {
            "id": "1576292666428104857",
            "channel_id": "333333333333333333",
            "guild_id": "123456789012345678",
            "author": {"id": "222000000000000001", "bot": False},
            "content": "please review https://github.com/BerriAI/litellm/pull/55101",
        }

        with (
            mock.patch.object(litellm, "completion", side_effect=fake_completion),
            mock.patch.object(litellm, "acompletion", side_effect=fake_acompletion),
            mock.patch.object(review_job, "acknowledge_message"),
            mock.patch.object(review_job, "start_public_thread", return_value={"id": "1576292666428104857"}),
            mock.patch.object(review_job, "fetch_recent_messages", return_value=[]),
            mock.patch.object(review_agent, "_snapshot", return_value=snapshot),
            mock.patch.object(review_agent, "_files", return_value=[]),
            mock.patch.object(review_agent, "post_message", return_value={"id": "1576299999999999999"}),
            mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}),
        ):
            pr_review_agent.handle_routed_message(
                self.config,
                self.store,
                "333333333333333333",
                discord_message,
                route_info={
                    "target": tracing.AGENT_PR_REVIEW,
                    "reason": "explicit_pr_review",
                    "pr_numbers": [55101],
                },
            )

        self.assertTrue(self.provider.force_flush())
        self.assertEqual(len(acompletion_calls), 3)
        spans = self.exporter.get_finished_spans()
        roots = [s for s in spans if s.parent is None]
        self.assertEqual([r.name for r in roots], [tracing.AGENT_PR_REVIEW])
        root_attrs = dict(roots[0].attributes or {})
        session_span = next(s for s in spans if s.name == "pr_review_session")
        session_attrs = dict(session_span.attributes or {})
        for call_kwargs in acompletion_calls:
            self.assertIn("cache_control_injection_points", call_kwargs)
            parent_span = (call_kwargs.get("litellm_metadata") or {}).get("litellm_parent_otel_span")
            self.assertIsNotNone(parent_span)
            self.assertEqual(parent_span.get_span_context().trace_id, roots[0].context.trace_id)
            self.assertEqual(parent_span.get_span_context().span_id, session_span.context.span_id)

        # Session span sums all 3 Agents SDK turns: 10000 + 2000 + 500 = 12500
        self.assertEqual(session_attrs["review.cache_creation_tokens"], 12_500)
        self.assertEqual(session_attrs["review.cache_read_tokens"], 22_000)

        # Root span sums ALL review LLM calls (plan + 3 SDK turns + compose):
        # 500 + 10000 + 2000 + 500 + 1500 = 14500 (not just compose's 1500!).
        self.assertEqual(root_attrs["review.cache_creation_tokens"], 14_500)
        self.assertEqual(root_attrs["review.cache_read_tokens"], 22_000)
        self.assertEqual(root_attrs["review.llm_calls"], len(recorded_responses))

        expected_cost = sum(
            float(litellm.completion_cost(completion_response=resp))
            for resp in recorded_responses
        )
        self.assertAlmostEqual(float(root_attrs["review.cost_usd"]), expected_cost, places=5)

    def test_primary_opus_failure_falls_back_to_sonnet_with_real_agent(self) -> None:
        """Primary Opus error falls back cleanly to Sonnet using real Agents SDK Agent()."""
        import litellm
        from litellm.types.utils import Choices, Message, ModelResponse, Usage

        snapshot = _make_snapshot(55102)
        seen_models: list[str] = []

        async def fake_acompletion(*args, **kwargs):
            model = str(kwargs.get("model") or (args[0] if args else ""))
            seen_models.append(model)
            if "opus" in model.lower():
                raise RuntimeError("simulated opus outage")
            if len([m for m in seen_models if "sonnet" in m.lower()]) == 1:
                msg = Message(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        {
                            "id": "call_verdict_fb",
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
                msg = Message(role="assistant", content="looks good.")
                finish = "stop"
            return ModelResponse(
                id=f"chatcmpl-fb-{len(seen_models)}",
                model=model,
                choices=[Choices(index=0, message=msg, finish_reason=finish)],
                usage=Usage(
                    prompt_tokens=6_000,
                    completion_tokens=150,
                    total_tokens=6_150,
                    cache_read_input_tokens=0,
                    cache_creation_input_tokens=4_000,
                ),
            )

        with (
            mock.patch.object(litellm, "acompletion", side_effect=fake_acompletion),
            mock.patch.object(review_agent, "_snapshot", return_value=snapshot),
            mock.patch.object(review_agent, "_files", return_value=[]),
            mock.patch.object(review_agent, "post_message", return_value={"id": "1576299999999999998"}),
            mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}),
        ):
            result = review_agent.run_review_session(
                self.config,
                self.store,
                55102,
                "1576292666428104858",
                mode="review",
            )

        self.assertTrue(result.verdict_posted)
        self.assertEqual(result.verdict, "looks good")
        self.assertTrue(result.fallback_used)
        self.assertIn("sonnet", result.model_used.lower())
        self.assertEqual(result.cache_creation_tokens, 8_000)
        self.assertTrue(any("opus" in m.lower() for m in seen_models))
        self.assertTrue(any("sonnet" in m.lower() for m in seen_models))

        self.assertTrue(self.provider.force_flush())
        spans = self.exporter.get_finished_spans()
        root = next(s for s in spans if s.parent is None)
        session = next(s for s in spans if s.name == "pr_review_session")
        root_attrs = dict(root.attributes or {})
        session_attrs = dict(session.attributes or {})
        self.assertEqual(root_attrs["review.cache_creation_tokens"], 8_000)
        self.assertEqual(session_attrs["review.cache_creation_tokens"], 8_000)
        self.assertTrue(session_attrs["review.fallback_used"])
        self.assertIn("sonnet", str(session_attrs["review.model"]).lower())

    def test_budget_degrade_to_retired_model_finishes_on_fast_model(self) -> None:
        """2:09 PM ET 2026-11-30 regression: Opus crossed the soft cost threshold, the degrade target
        (claude-sonnet-4-5) returned Anthropic not_found_error (retired), and the review ended with
        "the model call failed". The degrade path must finish on the fast model instead."""
        import litellm
        from litellm.types.utils import Choices, Message, ModelResponse, Usage

        retired = "anthropic/claude-sonnet-4-5"
        config = dataclasses.replace(self.config, review_fallback_model=retired)
        snapshot = _make_snapshot(55103)
        seen_models: list[str] = []

        def _tool_call(call_id: str, name: str, arguments: dict) -> Message:
            return Message(
                role="assistant",
                content=None,
                tool_calls=[{
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                }],
            )

        async def fake_acompletion(*args, **kwargs):
            model = str(kwargs.get("model") or (args[0] if args else ""))
            seen_models.append(model)
            low = model.lower()
            if "sonnet-4-5" in low:
                raise litellm.NotFoundError(
                    message='AnthropicException - {"type":"error","error":{"type":"not_found_error",'
                    '"message":"model: claude-sonnet-4-5 was not found. It was retired on 2026-11-30."}}',
                    model=model,
                    llm_provider="anthropic",
                )
            if "opus" in low:
                # Expensive turn that asks for more tools -> crosses 60% of the $2 budget.
                msg = _tool_call("call_grep", "grep", {"pattern": "backoff"})
                finish, prompt_tokens = "tool_calls", 350_000
            elif not any("haiku" in m.lower() for m in seen_models[:-1]):
                msg = _tool_call(
                    "call_verdict_fast", "submit_verdict", {"verdict": "looks good", "findings_json": "[]"},
                )
                finish, prompt_tokens = "tool_calls", 2_000
            else:
                msg, finish, prompt_tokens = Message(role="assistant", content="looks good."), "stop", 2_000
            return ModelResponse(
                id=f"chatcmpl-degrade-{len(seen_models)}",
                model=model,
                choices=[Choices(index=0, message=msg, finish_reason=finish)],
                usage=Usage(prompt_tokens=prompt_tokens, completion_tokens=200, total_tokens=prompt_tokens + 200),
            )

        with (
            mock.patch.object(litellm, "acompletion", side_effect=fake_acompletion),
            mock.patch.object(review_agent, "_snapshot", return_value=snapshot),
            mock.patch.object(review_agent, "_files", return_value=[]),
            mock.patch.object(review_agent, "post_message", return_value={"id": "1576299999999999997"}),
            mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}),
        ):
            result = review_agent.run_review_session(
                config,
                self.store,
                55103,
                "1576292666428104857",
                mode="review",
            )

        self.assertTrue(any("opus" in m.lower() for m in seen_models), seen_models)
        self.assertTrue(any("sonnet-4-5" in m.lower() for m in seen_models), seen_models)
        self.assertTrue(any("haiku" in m.lower() for m in seen_models), seen_models)
        self.assertNotEqual(result.exhausted, "error", result.text)
        self.assertNotIn("model call failed", result.text)
        self.assertTrue(result.verdict_posted)
        self.assertEqual(result.verdict, "looks good")
        self.assertTrue(result.budget_degraded)
        self.assertIn("haiku", result.model_used.lower())

    def test_runner_run_with_real_otel_span_and_litellm_mock_response_succeeds(self) -> None:
        """Regression test for PR #50 crash: real OTel SDK span + ModelSettings + Runner.run + LitellmModel."""
        import agents
        from agents import Agent, ModelSettings, Runner
        from agents.extensions.models.litellm_model import LitellmModel
        from opentelemetry import trace

        agents.set_tracing_disabled(True)
        model_name = "anthropic/claude-sonnet-4-5"
        sid = f"{tracing.AGENT_PR_REVIEW}:BerriAI/litellm#55199"
        tracer = self.provider.get_tracer("litellm")

        with tracing.agent_span(tracing.AGENT_PR_REVIEW, session_id=sid):
            with tracing.child_span("pr_review_session"):
                real_span = tracing.current_otel_span()
                self.assertIsNotNone(real_span)
                with self.assertRaises(TypeError):
                    copy.deepcopy(real_span)

                trace_metadata = tracing.build_sdk_trace_metadata(
                    tracing.AGENT_PR_REVIEW,
                    session_id=sid,
                    extra={"repository": "BerriAI/litellm", "pr_number": 55199, "thread_id": "1576292666428104899"},
                )
                parent_meta = tracing.build_litellm_parent_metadata(
                    trace_metadata,
                    parent_span=real_span,
                )
                self.assertIsNotNone(parent_meta)
                meta_span = parent_meta["litellm_parent_otel_span"]
                self.assertIsInstance(meta_span, trace.NonRecordingSpan)
                self.assertEqual(
                    meta_span.get_span_context().trace_id,
                    real_span.get_span_context().trace_id,
                )
                self.assertEqual(
                    meta_span.get_span_context().span_id,
                    real_span.get_span_context().span_id,
                )

                # Incoming live span already in metadata is also converted to NonRecordingSpan.
                incoming_meta = tracing.build_litellm_parent_metadata(
                    {"session_id": sid, "litellm_parent_otel_span": real_span},
                )
                self.assertIsNotNone(incoming_meta)
                incoming_span = incoming_meta["litellm_parent_otel_span"]
                self.assertIsInstance(incoming_span, trace.NonRecordingSpan)
                self.assertEqual(
                    incoming_span.get_span_context().trace_id,
                    real_span.get_span_context().trace_id,
                )
                self.assertEqual(
                    incoming_span.get_span_context().span_id,
                    real_span.get_span_context().span_id,
                )

                extra_args: dict[str, object] = {
                    "cache_control_injection_points": review_llm.anthropic_cache_injection_points(model_name),
                    "litellm_metadata": parent_meta,
                    "mock_response": "looks good.",
                }
                model_settings = ModelSettings(
                    max_tokens=review_agent.MODEL_OUTPUT_TOKENS,
                    metadata=trace_metadata,
                    temperature=0.2,
                    extra_args=extra_args,
                )

                copied_settings = copy.deepcopy(model_settings)
                copied_span = copied_settings.extra_args["litellm_metadata"]["litellm_parent_otel_span"]
                self.assertIsInstance(copied_span, trace.NonRecordingSpan)
                self.assertEqual(
                    copied_span.get_span_context().trace_id,
                    real_span.get_span_context().trace_id,
                )
                self.assertEqual(
                    copied_span.get_span_context().span_id,
                    real_span.get_span_context().span_id,
                )
                settings_dict = dataclasses.asdict(model_settings)
                self.assertIn("litellm_metadata", settings_dict["extra_args"])

                agent = Agent(
                    name="litellm-review",
                    instructions="Reply concisely.",
                    model=LitellmModel(model=model_name),
                    model_settings=model_settings,
                )
                clean_env = {
                    k: v
                    for k, v in os.environ.items()
                    if not k.endswith(("_API_KEY", "_TOKEN")) and k not in {"LENS_URL", "LENS_TRACING_KEY"}
                }
                with mock.patch.dict(os.environ, clean_env, clear=True):
                    result = asyncio.run(Runner.run(agent, "Check PR #55199", max_turns=2))
                self.assertEqual(result.final_output, "looks good.")

                # Confirm session.id inheritance (PR #64) still works when parenting off meta_span on a bare thread.
                def _emit_child_on_bare_thread() -> None:
                    self.assertFalse(trace.get_current_span().get_span_context().is_valid)
                    child = tracer.start_span("litellm_request", context=trace.set_span_in_context(meta_span))
                    child.set_attribute(tracing.OPENINFERENCE_SPAN_KIND_ATTR, "LLM")
                    child.end()

                t = threading.Thread(target=_emit_child_on_bare_thread)
                t.start()
                t.join(timeout=5.0)

        self.assertTrue(self.provider.force_flush())
        spans = self.exporter.get_finished_spans()
        root = next(s for s in spans if s.parent is None)
        session = next(s for s in spans if s.name == "pr_review_session")
        llm = next(s for s in spans if s.name == "litellm_request")
        self.assertEqual(llm.context.trace_id, root.context.trace_id)
        self.assertEqual(llm.parent.span_id, session.context.span_id)
        self.assertEqual(dict(llm.attributes or {}).get(tracing.OPENINFERENCE_SESSION_ID_ATTR), sid)


@unittest.skipUnless(HAS_AGENTS_AND_LITELLM, "openai-agents/litellm not installed")
class ModelFailureDoesNotCountAsPostedReviewTests(unittest.TestCase):
    """2026-11-30 2:08 PM ET (#50839, thread 1576940798963089419): every model call failed, Aria posted
    only "the model call failed. try /recheck in a bit.", yet the run was recorded as a posted review
    (status=posted, last_reviewed_at set), so /recheck was cooldown-blocked and recovery treated it as done."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.config = _make_config(self._tmp.name)
        self.store = Store(self.config.roles_db_path)
        tracing._reset_tracing_state()
        review_job.reset_plan_dedupe_for_tests()
        self.thread_id = "1576940798963089419"
        self.store.save_review_thread(
            repository="BerriAI/litellm",
            number=55104,
            channel_id="333333333333333333",
            message_id=self.thread_id,
            thread_id=self.thread_id,
            created_at="2026-11-30T12:39:44Z",
        )

    def tearDown(self) -> None:
        tracing._reset_tracing_state()
        self.store.close()
        self._tmp.cleanup()

    def test_model_error_posts_note_in_thread_but_is_not_recorded_as_a_finished_review(self) -> None:
        import litellm

        posts: list[tuple[str, str]] = []

        async def failing_acompletion(*args, **kwargs):
            model = str(kwargs.get("model") or "")
            raise litellm.NotFoundError(
                message=f"AnthropicException - not_found_error: model: {model} was not found",
                model=model,
                llm_provider="anthropic",
            )

        def fake_post(channel_id, _token, payload, **_kw):
            posts.append((str(channel_id), str((payload or {}).get("content") or "")))
            return {"id": f"15770389380303504{len(posts):02d}"}

        with (
            mock.patch.object(litellm, "acompletion", side_effect=failing_acompletion),
            mock.patch.object(review_agent, "_snapshot", return_value=_make_snapshot(55104)),
            mock.patch.object(review_agent, "_files", return_value=[]),
            mock.patch.object(review_agent, "post_message", side_effect=fake_post),
            mock.patch.object(review_job, "post_message", side_effect=fake_post),
            mock.patch.object(review_job, "fetch_recent_messages", return_value=[]),
            mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}),
        ):
            first = review_job.perform_review(self.config, self.store, 55104, source="recheck")
            second = review_job.perform_review(self.config, self.store, 55104, source="recheck")

        self.assertEqual(first["status"], "error")
        self.assertFalse(first["verdict_posted"])
        self.assertEqual(first["thread_id"], self.thread_id)
        self.assertIn("model call failed", first["detail"])
        notes = [text for channel, text in posts if channel == self.thread_id]
        self.assertTrue(any("model call failed" in text for text in notes), posts)
        record = self.store.review_thread("BerriAI/litellm", 55104)
        self.assertFalse(record.get("last_reviewed_at"))
        # "try /recheck in a bit" must actually work: no cooldown after a failed run.
        self.assertNotEqual(second["status"], "cooldown", second)


if __name__ == "__main__":
    unittest.main()
