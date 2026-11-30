"""Review work runs only on review-capable models (Opus primary, Sonnet fallback), with prompt
caching, and a cost wrap-up that forces submit_verdict on the same model before the $1 cap."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from unittest import mock

from aria.core import routing, tracing
from aria.core.routing import (
    FALLBACK_REVIEW_MODEL,
    STRONG_REVIEW_MODEL,
    is_review_capable_model,
    select_review_model,
)
from aria.core.store import Store
from aria.pr_review import review_agent, review_job

from tests.test_review_sdk_otel_integration import HAS_AGENTS_AND_LITELLM, _make_config, _make_snapshot

REVIEW_TASKS = ("plan", "substep", "summarize", "triage", "review", "followup", "compose")


class ReviewCapableRoutingTests(unittest.TestCase):
    def test_capable_set_excludes_small_models(self):
        self.assertTrue(is_review_capable_model("anthropic/claude-opus-5-5"))
        self.assertTrue(is_review_capable_model("anthropic/claude-sonnet-5-5"))
        for weak in ("anthropic/claude-haiku-4-5", "openai/gpt-4o-mini", "gemini/gemini-2.5-flash", ""):
            self.assertFalse(is_review_capable_model(weak), weak)

    def test_every_review_step_routes_opus_then_sonnet_even_with_weak_env_models(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertLogs(level="WARNING"):
            config = _make_config(
                tmp,
                review_model="anthropic/claude-haiku-4-5",
                review_strong_model="anthropic/claude-haiku-4-5",
                review_standard_model="anthropic/claude-haiku-4-5",
                review_fallback_model="openai/gpt-4o-mini",
            )
            for task in REVIEW_TASKS:
                for diff_lines in (5, 900):
                    route = select_review_model(config, task, diff_lines=diff_lines)
                    self.assertEqual(route.primary, STRONG_REVIEW_MODEL, task)
                    self.assertEqual(route.fallback, FALLBACK_REVIEW_MODEL, task)

    def test_prod_env_sonnet_review_model_keeps_opus_primary(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = _make_config(tmp, review_model="anthropic/claude-sonnet-5-5")
            for task in REVIEW_TASKS:
                route = select_review_model(config, task)
                self.assertEqual((route.primary, route.fallback), (STRONG_REVIEW_MODEL, FALLBACK_REVIEW_MODEL))

    def test_planner_and_risk_map_calls_use_opus(self):
        from aria.pr_review import review_planner

        seen: list[str] = []

        def fake_complete(model, messages, **_kw):
            seen.append(model)
            return json.dumps({"intent": "review", "pr_numbers": [55203], "reason": "asked", "risk_areas": []})

        with tempfile.TemporaryDirectory() as tmp:
            config = _make_config(tmp, review_model="anthropic/claude-sonnet-5-5")
            review_planner.plan_review_request(
                config,
                {"id": "1", "channel_id": "2", "content": "please review https://github.com/BerriAI/litellm/pull/55203",
                 "author": {"id": "3"}},
                complete_fn=fake_complete,
            )
            review_planner.plan_pr_risk_map(
                config,
                title="Fix router cooldown",
                files=[{"filename": "litellm/router.py", "additions": 40, "deletions": 3, "status": "modified",
                        "patch": "@@ -1 +1 @@\n-a\n+b\n"}],
                pr_number=55203,
                complete_fn=fake_complete,
            )
        self.assertTrue(seen)
        self.assertTrue(all(m == STRONG_REVIEW_MODEL for m in seen), seen)

    def test_recheck_model_route_uses_review_capable_models(self):
        from aria.pr_review.review_recheck import _recheck_model_route

        with tempfile.TemporaryDirectory() as tmp:
            config = _make_config(tmp, review_model="anthropic/claude-sonnet-5-5")
            route = _recheck_model_route(config)
        self.assertEqual(route.primary, STRONG_REVIEW_MODEL)
        self.assertEqual(route.fallback, FALLBACK_REVIEW_MODEL)
        self.assertEqual(route.tier, "strong")

    def test_anthropic_cache_injection_points_targets_system_first_user_and_latest(self):
        from aria.pr_review.review_llm import anthropic_cache_injection_points

        points = anthropic_cache_injection_points(STRONG_REVIEW_MODEL)
        self.assertEqual(
            points,
            [
                {"location": "message", "role": "system"},
                {"location": "message", "index": 1},
                {"location": "message", "index": -1},
            ],
        )
        self.assertIsNone(anthropic_cache_injection_points("openai/gpt-4o-mini"))

    def test_prefetch_review_context_orders_largest_skips_lockfiles_and_caps_chars(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = _make_config(tmp)
            ctx = review_agent.ReviewContext(config=config, store=None, number=55204, thread_id="900")
            files = [
                {"filename": "poetry.lock", "changes": 9999, "patch": "+lock\n"},
                {"filename": "litellm/small.py", "changes": 10, "patch": "+small\n"},
                {"filename": "litellm/large.py", "changes": 200, "patch": "+large\n" * 20},
                {"filename": "litellm/overflow.py", "changes": 50, "patch": "+overflow\n"},
            ]

            def fake_exec(_ctx, name, args):
                ctx.seen_tool_calls.add((name, json.dumps(args, sort_keys=True)))
                if name == "review_bundle":
                    return '{"gate":"ok"}'
                if name == "read_file_diff":
                    path = args["path"]
                    if path == "litellm/large.py":
                        return "L" * 2200
                    if path == "litellm/overflow.py":
                        return "O" * 1000
                    return "S" * 100
                raise AssertionError(f"unexpected tool {name}")

            with (
                mock.patch.object(review_agent, "_files", return_value=files),
                mock.patch.object(review_agent, "execute_tool", side_effect=fake_exec),
            ):
                out = review_agent._prefetch_review_context(ctx, max_chars=2500)

        self.assertEqual(ctx.prefetched_diff_paths, ["litellm/large.py", "litellm/small.py"])
        self.assertIn("review_bundle (already called):", out)
        self.assertLess(out.index("read_file_diff litellm/large.py"), out.index("read_file_diff litellm/small.py"))
        self.assertNotIn("read_file_diff poetry.lock", out)
        self.assertIn("poetry.lock", out)
        self.assertIn("litellm/overflow.py", out)
        self.assertFalse(any(key[0] in {"review_bundle", "read_file_diff"} for key in ctx.seen_tool_calls))

    def test_only_submits_verdict_helper(self):
        self.assertTrue(review_agent._only_submits_verdict({
            "output": [{"type": "function_call", "name": "submit_verdict"}],
        }))
        self.assertFalse(review_agent._only_submits_verdict({
            "output": [
                {"type": "function_call", "name": "submit_verdict"},
                {"type": "function_call", "name": "grep"},
            ],
        }))
        self.assertFalse(review_agent._only_submits_verdict({"output": []}))


def _tool_call(call_id: str, name: str, arguments: dict):
    from litellm.types.utils import Message

    return Message(
        role="assistant",
        content=None,
        tool_calls=[{"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}],
    )


@unittest.skipUnless(HAS_AGENTS_AND_LITELLM, "openai-agents/litellm not installed")
class ReviewCapableEndToEndTests(unittest.TestCase):
    """Real Agents SDK Runner.run through run_review_session -> _run_sdk_session, LiteLLM mocked."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.config = _make_config(self._tmp.name, review_max_cost_usd=1.0, review_model="anthropic/claude-sonnet-5-5")
        self.store = Store(self.config.roles_db_path)
        tracing._reset_tracing_state()
        review_job.reset_plan_dedupe_for_tests()
        self.calls: list[dict] = []

    def tearDown(self) -> None:
        tracing._reset_tracing_state()
        self.store.close()
        self._tmp.cleanup()

    def _run(self, number: int, responder):
        import litellm
        from litellm.types.utils import Choices, ModelResponse, Usage

        async def fake_acompletion(*args, **kwargs):
            model = str(kwargs.get("model") or (args[0] if args else ""))
            self.calls.append({"model": model, **kwargs})
            msg, finish, prompt_tokens = responder(model, kwargs)
            return ModelResponse(
                id=f"chatcmpl-{len(self.calls)}",
                model=model,
                choices=[Choices(index=0, message=msg, finish_reason=finish)],
                usage=Usage(prompt_tokens=prompt_tokens, completion_tokens=200, total_tokens=prompt_tokens + 200),
            )

        def no_sync_completion(*_a, **_kw):
            raise RuntimeError("sync completion disabled in test")

        with (
            mock.patch.object(litellm, "acompletion", side_effect=fake_acompletion),
            mock.patch.object(litellm, "completion", side_effect=no_sync_completion),
            mock.patch.object(review_agent, "_snapshot", return_value=_make_snapshot(number)),
            mock.patch.object(review_agent, "_files", return_value=[]),
            mock.patch.object(review_agent, "post_message", return_value={"id": "1576299999999999996"}),
            mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}),
        ):
            return review_agent.run_review_session(self.config, self.store, number, "1576292666428104856", mode="review")

    def _assert_capable_and_cached(self):
        self.assertTrue(self.calls)
        for call in self.calls:
            self.assertTrue(routing.is_review_capable_model(call["model"]), call["model"])
            self.assertNotIn("haiku", call["model"].lower())
            self.assertTrue(call.get("cache_control_injection_points"), call["model"])

    def test_cost_cap_forces_submit_on_opus_under_one_dollar(self):
        def _saw_notice(kwargs) -> bool:
            return any(
                "COST NOTICE" in str(m.get("content") if isinstance(m, dict) else getattr(m, "content", ""))
                for m in kwargs.get("messages") or []
            )

        def responder(model, kwargs):
            forced = kwargs.get("tool_choice") not in (None, "auto") or len(kwargs.get("tools") or []) == 1
            if forced:
                return _tool_call("call_submit", "submit_verdict", {"verdict": "looks good", "findings_json": "[]"}), "tool_calls", 20_000
            # Ignores the first cost notice once, so the forced submit-only turn is exercised.
            return _tool_call(f"call_grep_{len(self.calls)}", "grep", {"pattern": "backoff"}), "tool_calls", 20_000

        result = self._run(55201, responder)
        self._assert_capable_and_cached()
        self.assertTrue(all("opus-5-5" in c["model"] for c in self.calls), [c["model"] for c in self.calls])
        self.assertTrue(result.verdict_posted, result.text)
        self.assertTrue(result.budget_degraded)
        self.assertLess(result.cost_usd, 1.0)
        self.assertTrue(any(_saw_notice(c) for c in self.calls))
        # Notice ignored once -> the last call is forced to submit_verdict on Opus.
        last = self.calls[-1]
        self.assertEqual([t["function"]["name"] for t in last["tools"]], ["submit_verdict"])
        self.assertIn("submit_verdict", json.dumps(last.get("tool_choice")))
        self.assertFalse(result.fallback_used)
        self.assertIn("opus-5-5", result.model_used)

    def test_opus_not_found_falls_back_to_sonnet_never_haiku(self):
        import litellm

        def responder(model, kwargs):
            if "opus" in model:
                raise litellm.NotFoundError(message="not_found_error: model retired", model=model, llm_provider="anthropic")
            return _tool_call("call_submit", "submit_verdict", {"verdict": "looks good", "findings_json": "[]"}), "tool_calls", 5_000

        result = self._run(55202, responder)
        self._assert_capable_and_cached()
        self.assertTrue(any("opus-5-5" in c["model"] for c in self.calls))
        self.assertTrue(any("sonnet-5-5" in c["model"] for c in self.calls))
        self.assertTrue(result.verdict_posted, result.text)
        self.assertTrue(result.fallback_used)
        self.assertIn("sonnet-5-5", result.model_used)


def _realistic_files() -> list[dict]:
    files = []
    for idx, path in enumerate([
        "litellm/router.py",
        "litellm/router_utils/cooldown_handlers.py",
        "litellm/proxy/proxy_server.py",
        "litellm/utils.py",
        "tests/test_litellm/test_router_cooldown.py",
        "docs/my-website/docs/routing.md",
        "poetry.lock",
    ]):
        lines = "\n".join(f"+    value_{idx}_{n} = compute_{n}(deployment, model_id)" for n in range(60))
        files.append({
            "filename": path,
            "status": "modified",
            "additions": 60,
            "deletions": 4,
            "changes": 64,
            "patch": f"@@ -10,4 +10,60 @@ def handler():\n-    old_{idx} = 1\n{lines}\n",
        })
    return files


@unittest.skipUnless(HAS_AGENTS_AND_LITELLM, "openai-agents/litellm not installed")
class RealisticMultiFileReviewCostTests(unittest.TestCase):
    """#51974 (2026-11-30 3:54 PM ET): 11 calls, 273k input tokens (148k cache writes, 125k reads,
    ~10-12k uncached per turn), $0.76, and the posted verdict said diffs were never read.
    The first prompt now carries the real diffs + review_bundle, the first user prompt is a cache
    breakpoint, and the run stays on Opus under $1."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.config = _make_config(self._tmp.name, review_max_cost_usd=1.0, review_model="anthropic/claude-sonnet-5-5")
        self.store = Store(self.config.roles_db_path)
        tracing._reset_tracing_state()
        review_job.reset_plan_dedupe_for_tests()

    def tearDown(self) -> None:
        tracing._reset_tracing_state()
        self.store.close()
        self._tmp.cleanup()

    def test_multi_file_pr_reads_all_diffs_before_submit_and_stays_under_one_dollar(self):
        import litellm
        from litellm.types.utils import Choices, Message, ModelResponse, Usage

        files = _realistic_files()
        calls: list[dict] = []
        previous: list[str] = []

        def _tok(text: str) -> int:
            return max(1, len(text) // 4)

        async def fake_acompletion(*args, **kwargs):
            model = str(kwargs.get("model") or "")
            msgs = [json.dumps(m, default=str, sort_keys=True) for m in kwargs.get("messages") or []]
            tools_tokens = _tok(json.dumps(kwargs.get("tools") or [], default=str))
            # Emulate Anthropic prompt caching: the longest message prefix shared with the
            # previous request (tools + system + first user prompt + history) is read from cache.
            common = 0
            for a, b in zip(previous, msgs, strict=False):
                if a != b:
                    break
                common += 1
            cached = (tools_tokens + sum(_tok(m) for m in msgs[:common])) if (calls and common) else 0
            total = tools_tokens + sum(_tok(m) for m in msgs)
            previous[:] = msgs
            calls.append({"model": model, **kwargs})
            turn = len(calls)
            if turn == 1:
                msg = _tool_call("c1", "grep", {"pattern": "model_id"})
            elif turn == 2:
                msg = _tool_call("c2", "symbol", {"name": "compute_1"})
            elif turn == 3:
                msg = _tool_call("c3", "submit_verdict", {"verdict": "looks good", "findings_json": "[]"})
            else:
                msg = Message(role="assistant", content="looks good.")
            finish = "tool_calls" if turn <= 3 else "stop"
            return ModelResponse(
                id=f"chatcmpl-{turn}",
                model=model,
                choices=[Choices(index=0, message=msg, finish_reason=finish)],
                usage=Usage(
                    prompt_tokens=total,
                    completion_tokens=400,
                    total_tokens=total + 400,
                    cache_read_input_tokens=cached,
                    cache_creation_input_tokens=total - cached,
                ),
            )

        sync_models: list[str] = []

        def fake_completion(*args, **kwargs):
            # Sync LiteLLM calls in the review path (risk map inside review_bundle).
            sync_models.append(str(kwargs.get("model") or (args[0] if args else "")))
            return ModelResponse(
                id="chatcmpl-risk",
                model=sync_models[-1],
                choices=[Choices(index=0, message=Message(role="assistant", content='{"risk_areas": []}'), finish_reason="stop")],
                usage=Usage(prompt_tokens=2000, completion_tokens=100, total_tokens=2100),
            )

        with (
            mock.patch.object(litellm, "acompletion", side_effect=fake_acompletion),
            mock.patch.object(litellm, "completion", side_effect=fake_completion),
            mock.patch.object(review_agent, "_snapshot", return_value=_make_snapshot(51974)),
            mock.patch.object(review_agent, "_files", return_value=files),
            mock.patch.object(review_agent, "post_message", return_value={"id": "1577065402721374260"}),
            mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}),
        ):
            result = review_agent.run_review_session(self.config, self.store, 51974, "1576292666428104855", mode="review")

        self.assertTrue(result.verdict_posted, result.text)
        for call in calls:
            self.assertTrue(routing.is_review_capable_model(call["model"]), call["model"])
            self.assertIn({"location": "message", "index": 1}, call["cache_control_injection_points"])
        self.assertTrue(all("opus-5-5" in c["model"] for c in calls))
        # Every non-lockfile diff is in the very first model request, i.e. read before submit.
        first_prompt = json.dumps(calls[0]["messages"], default=str)
        for entry in files:
            if entry["filename"] == "poetry.lock":
                continue
            self.assertIn(f"read_file_diff {entry['filename']}", first_prompt)
            self.assertIn("value_", first_prompt)
        self.assertIn("review_bundle (already called)", first_prompt)
        self.assertTrue(sync_models, "risk map should run inside the prefetched review_bundle")
        self.assertTrue(all(routing.is_review_capable_model(m) for m in sync_models), sync_models)
        self.assertLess(result.cost_usd, 1.0)
        self.assertGreater(result.cache_read_tokens, 0)
        print(f"\n[51974-like] calls={len(calls)} cost=${result.cost_usd:.4f} in={result.input_tokens} "
              f"cache_read={result.cache_read_tokens} cache_write={result.cache_creation_tokens}")


if __name__ == "__main__":
    unittest.main()
