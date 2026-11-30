"""A #51974-sized review must finish on Opus under $1 with prompt caching that actually hits.

#51974 (2026-11-30 3:54 PM ET) spent $0.70 of $1 on 8 Opus turns, $0.63 of it on cache
writes: every turn re-wrote the whole conversation because a per-call user message (the
reference examples) was appended after the history, so the rolling cache breakpoint sat on
a message that was gone by the next call. These tests emulate Anthropic's breakpoint cache.
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from aria.core import routing, tracing
from aria.core.store import Store
from aria.pr_review import review_agent, review_job
from aria.pr_review.citations import mentions_review_limits, render_verdict_reply

from tests.test_review_capable_models import _realistic_files, _tool_call
from tests.test_review_sdk_otel_integration import HAS_AGENTS_AND_LITELLM, _make_config, _make_snapshot

_LOOKBACK_BLOCKS = 20
EXAMPLES_BLOCK = "REFERENCE EXAMPLES FROM PAST MAINTAINER REVIEWS\n" + "- proxy code calling litellm.acompletion bypasses llm_router.\n" * 40


def _tok(text: str) -> int:
    return max(1, len(text) // 4)


class _BreakpointCache:
    """Anthropic-style cache: entries are written only at breakpoints (system, message 1, last
    message); a read is the longest stored prefix ending within the lookback window."""

    def __init__(self) -> None:
        self.entries: set[tuple[str, ...]] = set()

    def call(self, tools_tokens: int, msgs: list[str]) -> tuple[int, int, int]:
        total = tools_tokens + sum(_tok(m) for m in msgs)
        last = len(msgs)
        read_len = 0
        for end in range(last, max(0, last - _LOOKBACK_BLOCKS) - 1, -1):
            if end and tuple(msgs[:end]) in self.entries:
                read_len = end
                break
        if not read_len and tuple(msgs[:2]) in self.entries:
            read_len = 2
        if not read_len and tuple(msgs[:1]) in self.entries:
            read_len = 1
        read = (tools_tokens + sum(_tok(m) for m in msgs[:read_len])) if read_len else 0
        for bp in {1, min(2, last), last}:
            self.entries.add(tuple(msgs[:bp]))
        return total, read, total - read


@unittest.skipUnless(HAS_AGENTS_AND_LITELLM, "openai-agents/litellm not installed")
class BigPrCachePrefixTests(unittest.TestCase):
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

    def _run(self, investigate_turns: int, *, hunk_chars: int = 22_000):
        import litellm
        from litellm.types.utils import Choices, Message, ModelResponse, Usage

        files = _realistic_files()
        cache = _BreakpointCache()
        calls: list[dict] = []
        usage_log: list[tuple[int, int, int]] = []
        submitted: list[int] = []

        async def fake_acompletion(*args, **kwargs):
            model = str(kwargs.get("model") or "")
            raw = list(kwargs.get("messages") or [])
            msgs = [json.dumps(m, default=str, sort_keys=True) for m in raw]
            total, read, write = cache.call(_tok(json.dumps(kwargs.get("tools") or [], default=str)), msgs)
            usage_log.append((total, read, write))
            calls.append({"model": model, "raw": raw, **kwargs})
            turn = len(calls)
            tool_names = {str((t.get("function") or {}).get("name") or t.get("name")) for t in kwargs.get("tools") or [] if isinstance(t, dict)}
            choice = json.dumps(kwargs.get("tool_choice"), default=str)
            forced_submit = "submit_verdict" in choice or (tool_names and "pr_hunks" not in tool_names)
            if forced_submit and not submitted:
                submitted.append(turn)
                msg = _tool_call("cv", "submit_verdict", {"verdict": "looks good", "findings_json": "[]"})
            elif submitted:
                msg = Message(role="assistant", content="done.")
            elif turn <= investigate_turns:
                path = files[turn % 4]["filename"]
                msg = _tool_call(f"c{turn}", "pr_hunks", {"path": path, "context": turn})
            elif turn == investigate_turns + 1:
                submitted.append(turn)
                msg = _tool_call("cv", "submit_verdict", {"verdict": "looks good", "findings_json": "[]"})
            else:
                msg = Message(role="assistant", content="done.")
            return ModelResponse(
                id=f"chatcmpl-{turn}",
                model=model,
                choices=[Choices(index=0, message=msg, finish_reason="tool_calls" if msg.tool_calls else "stop")],
                usage=Usage(
                    prompt_tokens=total, completion_tokens=350, total_tokens=total + 350,
                    cache_read_input_tokens=read, cache_creation_input_tokens=write,
                ),
            )

        def fake_completion(*args, **kwargs):
            model = str(kwargs.get("model") or (args[0] if args else ""))
            return ModelResponse(
                id="chatcmpl-risk", model=model,
                choices=[Choices(index=0, message=Message(role="assistant", content='{"risk_areas": []}'), finish_reason="stop")],
                usage=Usage(prompt_tokens=2000, completion_tokens=100, total_tokens=2100),
            )

        def fake_hunks(_ctx, args):
            # ~5.5k tokens of fresh context per turn, like #51974's pr_hunks/grep/read_file calls.
            seed = f"{args.get('path')}:{args.get('context')}"
            return json.dumps({"path": args.get("path"), "hunks": (seed + " ") * (hunk_chars // (len(seed) + 1))})

        with (
            mock.patch.object(litellm, "acompletion", side_effect=fake_acompletion),
            mock.patch.object(litellm, "completion", side_effect=fake_completion),
            mock.patch.dict(review_agent._HANDLERS, {"pr_hunks": fake_hunks}),
            # Prod has Lens examples (#51974 matched some); without them the bug can't show.
            mock.patch.object(review_agent, "_build_session_examples_block", return_value=EXAMPLES_BLOCK),
            # Like prod: the first GitHub read caches snapshot/files on the context.
            mock.patch.object(review_agent, "gather_snapshot", return_value=_make_snapshot(51974)),
            mock.patch.object(review_agent, "github_get_json", return_value=files),
            mock.patch.object(review_agent, "post_message", return_value={"id": "1577065402721374260"}),
            mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}),
        ):
            result = review_agent.run_review_session(self.config, self.store, 51974, "1576292666428104855", mode="review")
        return result, calls, usage_log

    def test_history_is_append_only_so_each_turn_reads_the_previous_turn_from_cache(self):
        result, calls, usage = self._run(investigate_turns=8)
        self.assertTrue(result.verdict_posted, result.text)
        self.assertTrue(all("opus-5-5" in c["model"] for c in calls), [c["model"] for c in calls])
        for call in calls:
            self.assertTrue(routing.is_review_capable_model(call["model"]))
            self.assertIn({"location": "message", "index": -1}, call["cache_control_injection_points"])
        # Every request extends the previous one: nothing per-call is spliced in at the tail.
        for prev, cur in zip(calls, calls[1:], strict=False):
            self.assertEqual(cur["raw"][: len(prev["raw"])], prev["raw"])
        # From turn 2 on, the whole previous request is a cache read; only the new tail is written.
        for (prev_total, _, _), (_, read, write) in zip(usage, usage[1:], strict=False):
            self.assertGreaterEqual(read, prev_total)
            self.assertLess(write, 8_000)
        self.assertLess(result.cost_usd, 0.60)
        hit = result.cache_read_tokens / max(1, result.cache_read_tokens + result.cache_creation_tokens)
        self.assertGreater(hit, 0.75)
        # Reference examples (when any match) live in the first user message, not a later one.
        first_user = next(m for m in calls[0]["raw"] if m.get("role") == "user")
        self.assertIn(EXAMPLES_BLOCK, str(first_user["content"]))
        later_users = [
            m for c in calls for m in c["raw"]
            if m is not first_user and m.get("role") == "user" and "REFERENCE EXAMPLES" in str(m.get("content"))
            and m.get("content") != first_user.get("content")
        ]
        self.assertEqual(later_users, [])
        print(f"\n[51974-sized, 8 investigate turns] calls={len(calls)} cost=${result.cost_usd:.4f} "
              f"in={result.input_tokens} cache_read={result.cache_read_tokens} "
              f"cache_write={result.cache_creation_tokens} hit={hit:.0%}")

    def test_long_review_wraps_up_with_a_verdict_and_a_clean_reply(self):
        # Far more investigation than fits: the cost wrap-up must land a verdict on the same model.
        result, calls, _usage = self._run(investigate_turns=60, hunk_chars=40_000)
        self.assertTrue(result.verdict_posted, result.text)
        self.assertTrue(all("opus-5-5" in c["model"] for c in calls))
        self.assertLess(result.cost_usd, 1.0)
        for prev, cur in zip(calls, calls[1:], strict=False):
            self.assertEqual(cur["raw"][: len(prev["raw"])], prev["raw"])
        tool_outputs = [
            str(m.get("content")) for m in calls[-1]["raw"]
            if isinstance(m, dict) and m.get("role") == "tool"
        ]
        self.assertTrue(any("COST NOTICE" in out for out in tool_outputs))
        self.assertFalse(mentions_review_limits(result.text or ""))


class WrapUpNoticeDeliveryTests(unittest.TestCase):
    def _ctx(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cfg = _make_config(tmp.name)
        store = Store(cfg.roles_db_path)
        self.addCleanup(store.close)
        return review_agent.ReviewContext(config=cfg, store=store, number=51974, thread_id="1", post_to_discord=False)

    def test_step_wrap_up_rides_on_the_next_tool_result(self):
        ctx = self._ctx()
        sdk = SimpleNamespace(RunHooks=type("H", (), {}), ModelSettings=lambda **kw: SimpleNamespace(**kw))
        hooks = review_agent._usage_hooks(sdk, ctx, 0, max_turns=8)
        agent = SimpleNamespace(tools=[], model_settings=SimpleNamespace(tool_choice=None))
        items = [{"role": "user", "content": "review #51974"}]
        for _ in range(6):
            asyncio.run(hooks.on_llm_start(None, agent, "", items))
        self.assertEqual(items, [{"role": "user", "content": "review #51974"}])
        self.assertEqual(ctx.pending_tool_notice, review_agent._WRAP_UP_NOTICE)
        note = {"severity": "bug", "path": "litellm/router.py", "line": 12, "text": "Drops the retry when llm_router is None."}
        out = review_agent.execute_tool(ctx, "note_finding", note)
        self.assertTrue(out.endswith(review_agent._WRAP_UP_NOTICE))
        self.assertEqual(ctx.pending_tool_notice, "")
        self.assertNotIn(review_agent._WRAP_UP_NOTICE, review_agent.execute_tool(ctx, "note_finding", {**note, "line": 13}))

    def test_hard_stop_still_submits_on_what_was_read(self):
        ctx = self._ctx()
        ctx.mode = "review"
        ctx.read_diff_paths.update({"litellm/router.py"})
        seen: list[dict] = []

        def fake_submit(c, args):
            seen.append(args)
            c.verdict_posted = True
            return "{}"

        with mock.patch.object(review_agent, "tool_submit_verdict", side_effect=fake_submit):
            self.assertTrue(review_agent._submit_on_what_was_read(ctx))
        self.assertEqual(seen[0]["findings"], [])
        self.assertTrue(ctx.forced_final_turn)

        ctx2 = self._ctx()
        ctx2.mode = "review"
        ctx2.noted_findings = [{"path": "litellm/router.py", "line": 12, "severity": "bug", "text": "x"}]
        seen.clear()
        with mock.patch.object(review_agent, "tool_submit_verdict", side_effect=fake_submit):
            self.assertTrue(review_agent._submit_on_what_was_read(ctx2))
        self.assertEqual(seen[0]["verdict"], review_agent.VERDICT_NEEDS_WORK)

    def test_unfinished_text_never_mentions_budget(self):
        self.assertNotIn("budget", review_agent._UNFINISHED_REVIEW_TEXT)
        self.assertFalse(mentions_review_limits(review_agent._UNFINISHED_REVIEW_TEXT))
        self.assertFalse(mentions_review_limits(render_verdict_reply({"verdict": "needs work", "review_incomplete": True})))


if __name__ == "__main__":
    unittest.main()
