"""Real-SDK + offline tests for _TracedSDKModel, _SessionPropagationSpanProcessor, and cache_creation accounting.

Offline unit tests run under stdlib-only CI (`python3 -E -s -m unittest discover -v`).
Integration tests using the real `openai-agents` SDK `Agent()` and real `opentelemetry-sdk`
`TracerProvider` run automatically whenever those packages are installed.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from contributor_bot import (
    pr_review_agent,
    review_agent,
    review_job,
    review_llm,
    tracing,
)
from contributor_bot.config import Config
from contributor_bot.review_github import Snapshot
from contributor_bot.store import Store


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
        support_agent_enabled=False,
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

    def test_session_propagation_span_processor_exposes_all_required_hooks(self) -> None:
        proc = tracing._SessionPropagationSpanProcessor()
        for hook_name in ("on_start", "_on_ending", "on_end", "shutdown", "force_flush"):
            self.assertTrue(callable(getattr(proc, hook_name, None)), f"missing {hook_name}")
        proc.on_start(None)
        proc._on_ending(None)
        proc.on_end(None)
        self.assertTrue(proc.force_flush(1000))
        proc.shutdown()

    def test_wrap_sdk_model_subclasses_model_base_and_delegates_get_and_stream(self) -> None:
        class _DummyBaseModel:
            pass

        seen: dict[str, object] = {}

        class _FakeInner(_DummyBaseModel):
            def __init__(self, model: str) -> None:
                self.model = model

            async def get_response(self, *args, **kwargs):
                seen["get_sid"] = tracing.current_session_id()
                seen["get_model"] = tracing._ACTIVE_LLM_MODEL.get()
                seen["extra_args"] = dict(kwargs["model_settings"].extra_args)
                return {"ok": True}

            def stream_response(self, *args, **kwargs):
                async def _gen():
                    seen["stream_sid"] = tracing.current_session_id()
                    seen["stream_model"] = tracing._ACTIVE_LLM_MODEL.get()
                    yield "chunk-1"
                    yield "chunk-2"

                return _gen()

        wrapped = review_agent._wrap_sdk_model(
            _FakeInner("anthropic/claude-opus-4-6"),
            model_name="anthropic/claude-opus-4-6",
            otel_ctx=None,
            session_id="pr_review_agent:test-session",
            model_base=_DummyBaseModel,
        )
        self.assertIsInstance(wrapped, _DummyBaseModel)

        ms = types.SimpleNamespace(extra_args={})

        async def _run():
            res = await wrapped.get_response(model_settings=ms)
            chunks = [c async for c in wrapped.stream_response(model_settings=ms)]
            return res, chunks

        res, chunks = asyncio.run(_run())
        self.assertEqual(res, {"ok": True})
        self.assertEqual(chunks, ["chunk-1", "chunk-2"])
        self.assertEqual(seen["get_sid"], "pr_review_agent:test-session")
        self.assertEqual(seen["get_model"], "anthropic/claude-opus-4-6")
        self.assertEqual(seen["stream_sid"], "pr_review_agent:test-session")
        self.assertEqual(seen["stream_model"], "anthropic/claude-opus-4-6")
        self.assertIn("cache_control_injection_points", seen["extra_args"])


@unittest.skipUnless(HAS_OTEL, "opentelemetry-sdk not installed")
class RealOtelTracerProviderTests(unittest.TestCase):
    def setUp(self) -> None:
        tracing._reset_tracing_state()

    def tearDown(self) -> None:
        tracing._reset_tracing_state()

    def test_real_tracer_provider_lifecycle_with_session_processor(self) -> None:
        from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        tracing.install_tracer_provider(provider)

        # Verify the attached processor is a real SpanProcessor subclass.
        attached = getattr(provider._active_span_processor, "_span_processors", ())
        session_procs = [p for p in attached if isinstance(p, tracing._SessionPropagationSpanProcessor)]
        self.assertEqual(len(session_procs), 1)
        self.assertIsInstance(session_procs[0], SpanProcessor)

        sid = "pr_review_agent:real-otel-session"
        with tracing.agent_span(tracing.AGENT_PR_REVIEW, session_id=sid):
            with tracing.child_span("pr_review_session"):
                with tracing.tool_span("review_bundle"):
                    pass
                with tracing.llm_model_context("litellm/claude-opus-4-6-20260101"):
                    with provider.get_tracer("test").start_as_current_span("acompletion"):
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

    def test_direct_session_propagation_span_processor_works_on_real_tracer_provider(self) -> None:
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(tracing._SessionPropagationSpanProcessor())
        provider.add_span_processor(SimpleSpanProcessor(exporter))

        with tracing.using_session_context("pr_review_agent:direct-proc"):
            with provider.get_tracer("test").start_as_current_span("child_work"):
                pass

        self.assertTrue(provider.force_flush())
        spans = exporter.get_finished_spans()
        self.assertEqual(len(spans), 1)
        self.assertEqual(
            dict(spans[0].attributes or {}).get(tracing.OPENINFERENCE_SESSION_ID_ATTR),
            "pr_review_agent:direct-proc",
        )
        provider.shutdown()


@unittest.skipUnless(HAS_AGENTS_AND_LITELLM, "openai-agents/litellm not installed")
class RealAgentsSDKModelTests(unittest.TestCase):
    def test_traced_sdk_model_is_agents_model_for_opus_and_sonnet_fallback(self) -> None:
        from agents import Agent, Model, ModelSettings
        from agents.extensions.models.litellm_model import LitellmModel

        sdk = review_agent._load_sdk()
        tools = review_agent._sdk_tools(sdk)

        for model_name in ("anthropic/claude-opus-4-6", "anthropic/claude-sonnet-4-6"):
            wrapped = review_agent._wrap_sdk_model(
                LitellmModel(model=model_name),
                model_name=model_name,
                otel_ctx=None,
                session_id="pr_review_agent:build-check",
                model_base=sdk.Model,
            )
            self.assertIsInstance(wrapped, Model)
            agent = Agent(
                name="litellm-review",
                instructions="Review the PR.",
                tools=tools,
                model=wrapped,
                model_settings=ModelSettings(
                    max_tokens=512,
                    extra_args={
                        "cache_control_injection_points": review_llm.anthropic_cache_injection_points(model_name),
                    },
                ),
            )
            self.assertIs(agent.model, wrapped)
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
        for call_kwargs in acompletion_calls:
            self.assertIn("cache_control_injection_points", call_kwargs)

        spans = self.exporter.get_finished_spans()
        roots = [s for s in spans if s.parent is None]
        self.assertEqual([r.name for r in roots], [tracing.AGENT_PR_REVIEW])
        root_attrs = dict(roots[0].attributes or {})
        session_span = next(s for s in spans if s.name == "pr_review_session")
        session_attrs = dict(session_span.attributes or {})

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


if __name__ == "__main__":
    unittest.main()
