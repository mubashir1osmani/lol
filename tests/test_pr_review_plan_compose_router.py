"""Tests for PR review intent planning, multi-PR sequential execution,
consolidated senior-maintainer composition, dedupe, autorouter, and Lens nesting.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

from aria.core import tracing
from aria.pr_review import pr_review_agent, review_agent, review_job
from aria.core.config import Config, get_config
from aria.engagement.poller import extract_pr_numbers_ordered
from aria.pr_review.review_agent import AgentResult, ReviewContext, _run_sdk_session
from aria.pr_review.review_planner import (
    MAX_PRS_PER_PLAN,
    PRReviewOutcome,
    ReviewPlan,
    compose_consolidated_review,
    plan_review_request,
    scrub_ai_tells,
    split_review_chunks,
)
from aria.pr_review.reviews import VERDICT_LOOKS_GOOD, VERDICT_NEEDS_WORK, discord_length
from aria.core.routing import (
    FALLBACK_REVIEW_MODEL,
    FAST_MODEL,
    STRONG_REVIEW_MODEL,
    complete_with_fallback,
    is_complex_pr,
    select_review_model,
    supports_custom_temperature,
)
from aria.core.store import Store

try:
    from opentelemetry.sdk.trace import TracerProvider as SdkTracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    HAS_OTEL_SDK = True
except ImportError:
    HAS_OTEL_SDK = False


def _config(db_path: str, **overrides) -> Config:
    base = Config(
        discord_token="tok",
        contributions_channel_id="111111111111111111",
        announcements_channel_id="222222222222222222",
        github_repository="BerriAI/litellm",
        pr_review_enabled=True,
        review_channel_ids=("1391835163780186154",),
        review_classify=True,
        review_classifier_model=FAST_MODEL,
        review_model="anthropic/claude-sonnet-4-5",
        review_cooldown_seconds=600,
        review_daily_run_budget=0,
        review_max_steps=4,
        review_timeout_seconds=30,
        review_usage_cap=0,
        review_maintainer_role_id="555555555555555555",
        discord_guild_id="123456789012345678",
        discord_application_id="999999999999999999",
        roles_db_path=db_path,
    )
    return replace(base, **overrides)


def _span_attrs(span) -> dict:
    return dict(getattr(span, "attributes", None) or {})


def _span_id(span) -> int | None:
    ctx = getattr(span, "context", None)
    return getattr(ctx, "span_id", None)


def _parent_span_id(span) -> int | None:
    parent = getattr(span, "parent", None)
    return getattr(parent, "span_id", None)


def _trace_id(span) -> int | None:
    ctx = getattr(span, "context", None)
    return getattr(ctx, "trace_id", None)


XINGLAN_SIX_PR_MESSAGE = (
    "Hi team! Could someone please help review these bug-fix PRs when you have a chance? "
    "All checks passed, clean and mergeable with upstream, and local QA passed:\n"
    "pull/51752 (https://github.com/BerriAI/litellm/pull/51752)\n"
    "pull/51831\n"
    "pull/51818\n"
    "pull/51809\n"
    "pull/51732\n"
    "pull/51720\n"
    "Thanks!"
)
XINGLAN_SIX_PR_NUMBERS = [51752, 51831, 51818, 51809, 51732, 51720]


class UrlExtractionAndDedupeTests(unittest.TestCase):
    def test_extract_pr_numbers_ordered_handles_query_params_subpaths_punctuation_and_dedupe(self) -> None:
        msg = {
            "content": (
                "hey @Aria can you review "
                "https://github.com/BerriAI/litellm/pull/54852?overview=false, "
                "`https://github.com/BerriAI/litellm/pull/54805/files#diff-abc123`, "
                "(https://github.com/BerriAI/litellm/pull/54852/commits/deadbeef) "
                "and https://github.com/BerriAI/litellm/pull/54805?w=1."
            ),
            "author": {"bot": False},
        }
        nums = extract_pr_numbers_ordered(msg, "BerriAI/litellm", allow_hash=False)
        # First-seen order preserved, duplicates removed, query/fragment/subpath/punctuation handled!
        self.assertEqual(nums, [54852, 54805])

    def test_extract_pr_numbers_ordered_matches_pull_shorthand_in_order_and_rejects_paths(self) -> None:
        msg = {"content": XINGLAN_SIX_PR_MESSAGE, "author": {"bot": False}}
        self.assertEqual(
            extract_pr_numbers_ordered(msg, "BerriAI/litellm", allow_shorthand=True),
            XINGLAN_SIX_PR_NUMBERS,
        )
        # Strict URL-only mode stays unchanged for non-review callers (e.g. weekly discovery).
        self.assertEqual(
            extract_pr_numbers_ordered(msg, "BerriAI/litellm", allow_hash=False, allow_shorthand=False),
            [51752],
        )

        # Interleaved shorthand before full URL keeps exact text order.
        interleaved = {
            "content": "please review pull/51700, https://github.com/BerriAI/litellm/pull/51752, and pull/51831/files.",
            "author": {"bot": False},
        }
        self.assertEqual(
            extract_pr_numbers_ordered(interleaved, "BerriAI/litellm", allow_shorthand=True),
            [51700, 51752, 51831],
        )

        # File paths, other repos, lookalike hosts, issues, and channel mentions must never match.
        noise_cases = [
            "src/pull/51831/handler.py",
            "./pull/51831",
            "../pull/51831",
            "foo/bar/pull/51831",
            "pull/51831.py",
            "pull/51831.json",
            "pull/51831/handler.py",
            "pull/51831/files.py",
            "git fetch origin pull/51831/head",
            "pull/51831-draft",
            "pull/51831_backup",
            "my-pull/51831",
            "my_pull/51831",
            "a.pull/51831",
            "other/repo/pull/51831",
            "other/litellm/pull/51831",
            "https://github.com/other/repo/pull/51831",
            "https://github.com.evil.test/BerriAI/litellm/pull/51831",
            "https://evil.test/github.com/BerriAI/litellm/pull/51831",
            "https://github.com/BerriAI/litellm/issues/51831",
            "posted in <#1391835163780186154>",
            "pull/051831",
        ]
        for text in noise_cases:
            with self.subTest(text=text):
                self.assertEqual(
                    extract_pr_numbers_ordered({"content": text}, "BerriAI/litellm", allow_shorthand=True),
                    [],
                )
                self.assertEqual(
                    extract_pr_numbers_ordered({"content": text}, "BerriAI/litellm", allow_hash=True),
                    [],
                )


class AutorouterModelSelectionTests(unittest.TestCase):
    def test_default_routes_use_haiku_for_intent_opus55_for_review_and_compose_sonnet55_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _config(os.path.join(tmp, "bot.db"), review_model="")

        intent_route = select_review_model(cfg, "intent")
        self.assertEqual(intent_route.primary, FAST_MODEL)
        self.assertEqual(intent_route.primary, "anthropic/claude-haiku-4-5")
        self.assertEqual(intent_route.tier, "fast")

        review_route = select_review_model(cfg, "review")
        self.assertEqual(review_route.primary, STRONG_REVIEW_MODEL)
        self.assertEqual(review_route.primary, "anthropic/claude-opus-5-5")
        self.assertEqual(review_route.fallback, FALLBACK_REVIEW_MODEL)
        self.assertEqual(review_route.fallback, "anthropic/claude-sonnet-5-5")
        self.assertEqual(review_route.tier, "strong")

        compose_route = select_review_model(cfg, "compose", pr_count=2)
        self.assertEqual(compose_route.primary, STRONG_REVIEW_MODEL)
        self.assertEqual(compose_route.fallback, FALLBACK_REVIEW_MODEL)
        self.assertTrue(compose_route.escalated)

    def test_standard_override_is_ignored_review_always_starts_on_opus(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _config(
                os.path.join(tmp, "bot.db"),
                review_model="",
                review_standard_model="anthropic/claude-sonnet-5-5",
            )

        small = select_review_model(cfg, "review", diff_lines=40, changed_files=2, pr_count=1, file_paths=["tests/test_a.py"])
        self.assertEqual(small.primary, STRONG_REVIEW_MODEL)
        self.assertFalse(small.escalated)

        big_diff = select_review_model(cfg, "review", diff_lines=320, changed_files=2, pr_count=1)
        self.assertEqual(big_diff.primary, STRONG_REVIEW_MODEL)
        self.assertTrue(big_diff.escalated)
        self.assertIn("diff_lines=320", big_diff.reason)

        many_files = select_review_model(cfg, "review", diff_lines=50, changed_files=7, pr_count=1)
        self.assertEqual(many_files.primary, STRONG_REVIEW_MODEL)
        self.assertTrue(many_files.escalated)

        multi_pr = select_review_model(cfg, "review", diff_lines=20, changed_files=1, pr_count=2)
        self.assertEqual(multi_pr.primary, STRONG_REVIEW_MODEL)
        self.assertTrue(multi_pr.escalated)

        critical = select_review_model(cfg, "review", diff_lines=15, changed_files=1, file_paths=["litellm/proxy/proxy_server.py"])
        self.assertEqual(critical.primary, STRONG_REVIEW_MODEL)
        self.assertTrue(critical.escalated)
        self.assertIn("critical_path", critical.reason)

        self.assertTrue(is_complex_pr(diff_lines=250)[0])
        self.assertFalse(is_complex_pr(diff_lines=10, changed_files=1, pr_count=1)[0])

    def test_optional_env_overrides_work_and_no_new_env_vars_are_required(self) -> None:
        base_env = {
            "DISCORD_BOT_TOKEN": "tok",
            "OSS_CONTRIBUTIONS_CHANNEL_ID": "111",
            "ANNOUNCEMENTS_CHANNEL_ID": "222",
        }
        cfg = get_config(base_env)
        self.assertEqual(cfg.review_strong_model, "")
        self.assertEqual(cfg.review_standard_model, "")
        self.assertEqual(cfg.review_fallback_model, "")
        self.assertEqual(select_review_model(cfg, "review").primary, STRONG_REVIEW_MODEL)
        self.assertEqual(select_review_model(cfg, "review").fallback, FALLBACK_REVIEW_MODEL)

        custom = get_config(base_env | {
            "REVIEW_STRONG_MODEL": "anthropic/claude-opus-4-6",
            "REVIEW_STANDARD_MODEL": "anthropic/claude-sonnet-4-6",
            "REVIEW_FALLBACK_MODEL": "anthropic/claude-sonnet-5",
        })
        self.assertEqual(select_review_model(custom, "review", diff_lines=300).primary, "anthropic/claude-opus-4-6")
        self.assertEqual(select_review_model(custom, "review", diff_lines=300).fallback, "anthropic/claude-sonnet-5")
        self.assertEqual(select_review_model(custom, "review", diff_lines=10).primary, "anthropic/claude-opus-4-6")

    def test_complete_with_fallback_falls_back_from_opus_to_sonnet_on_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _config(os.path.join(tmp, "bot.db"), review_model="")
        route = select_review_model(cfg, "compose", pr_count=2)
        tried: list[str] = []

        def fake_complete(model: str, messages: list[dict], **_kwargs) -> str:
            tried.append(model)
            if model == STRONG_REVIEW_MODEL:
                raise RuntimeError("anthropic 529 overloaded")
            return "clean reply"

        text, used_model, fell_back = complete_with_fallback(
            cfg, route, [{"role": "user", "content": "hi"}], complete_fn=fake_complete,
        )
        self.assertEqual(tried, [STRONG_REVIEW_MODEL, FALLBACK_REVIEW_MODEL])
        self.assertEqual(text, "clean reply")
        self.assertEqual(used_model, FALLBACK_REVIEW_MODEL)
        self.assertTrue(fell_back)

    def test_sdk_session_falls_back_to_sonnet_when_opus_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _config(os.path.join(tmp, "bot.db"), review_model="")
        seen_models: list[str] = []

        class LitellmModel:
            def __init__(self, model):
                self.model = model

        class Agent:
            def __init__(self, **kwargs):
                self.model = kwargs["model"]

        class Runner:
            @staticmethod
            async def run(agent, incoming, context=None, max_turns=None, hooks=None):
                seen_models.append(agent.model.model)
                if agent.model.model == STRONG_REVIEW_MODEL:
                    raise RuntimeError("rate_limit_error on opus")
                context.verdict_posted = True
                context.verdict = VERDICT_LOOKS_GOOD
                context.verdict_ready = True
                return SimpleNamespace(final_output="looks good")

        sdk = SimpleNamespace(
            Agent=Agent,
            Runner=Runner,
            ModelSettings=lambda **kw: kw,
            LitellmModel=LitellmModel,
            function_tool=lambda **_kw: (lambda fn: fn),
            RunContextWrapper=object,
            RunHooks=type("RunHooks", (), {}),
            MaxTurnsExceeded=type("MaxTurnsExceeded", (Exception,), {}),
            set_tracing_disabled=lambda _d: None,
        )
        ctx = ReviewContext(config=cfg, store=None, number=54805, thread_id="900", post_to_discord=False)
        with mock.patch("aria.pr_review.review_agent._load_sdk", return_value=sdk), \
                mock.patch("aria.pr_review.review_agent._prefetch_review_context", return_value=""):
            result = _run_sdk_session(ctx, "review #54805", cfg)

        self.assertEqual(seen_models, [STRONG_REVIEW_MODEL, FALLBACK_REVIEW_MODEL])
        self.assertEqual(result.model_used, FALLBACK_REVIEW_MODEL)
        self.assertTrue(result.fallback_used)
        self.assertEqual(result.verdict, VERDICT_LOOKS_GOOD)

    def test_claude_5_5_omits_custom_temperature(self) -> None:
        self.assertFalse(supports_custom_temperature("anthropic/claude-opus-5-5"))
        self.assertFalse(supports_custom_temperature("anthropic/claude-sonnet-5-5"))
        self.assertTrue(supports_custom_temperature("openai/gpt-4o-mini"))
        self.assertTrue(supports_custom_temperature("anthropic/claude-haiku-4-5"))


class CompositionToneAndChunkingTests(unittest.TestCase):
    def test_scrub_ai_tells_removes_filler_headings_emojis_and_em_dashes(self) -> None:
        raw = (
            "Great question! Thanks for submitting these PRs 🎉\n\n"
            "## PR #54805\n"
            "needs work — timeout missing\n"
            "- litellm/router.py:42: missing timeout — pass `timeout=30` to `httpx.AsyncClient`.\n\n"
            "I hope this helps! Let me know if you have any questions."
        )
        cleaned = scrub_ai_tells(raw)
        self.assertNotIn("Great question", cleaned)
        self.assertNotIn("Thanks for submitting", cleaned)
        self.assertNotIn("I hope this helps", cleaned)
        self.assertNotIn("Let me know if you have any questions", cleaned)
        self.assertNotIn("🎉", cleaned)
        self.assertNotIn("## ", cleaned)
        self.assertNotIn("—", cleaned)
        self.assertIn("litellm/router.py:42", cleaned)

    def test_compose_self_check_reverts_when_llm_drops_a_pr(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _config(os.path.join(tmp, "bot.db"))
        plan = ReviewPlan(
            intent="review",
            pr_numbers=(54805, 54852),
            specific_asks=(),
            should_act=True,
            reason="explicit",
            model_id=FAST_MODEL,
            source="heuristic",
            user_id="222000000000000001",
        )
        outcomes = [
            PRReviewOutcome(
                number=54805,
                status="reviewed",
                verdict=VERDICT_NEEDS_WORK,
                ready=False,
                bullets=("- litellm/a.py:10: missing error handling. Catch httpx.TimeoutException and re-raise APITimeoutError.",),
            ),
            PRReviewOutcome(
                number=54852,
                status="reviewed",
                verdict=VERDICT_LOOKS_GOOD,
                ready=True,
                bullets=(),
            ),
        ]
        # LLM edit pass mistakenly drops #54852!
        composed = compose_consolidated_review(
            cfg,
            plan,
            outcomes,
            complete_fn=lambda _m, _msgs, **_kw: "<@222000000000000001>\n\n**#54805** - needs work\n- litellm/a.py:10: fix timeout.",
        )
        self.assertIn("#54805", composed.text)
        self.assertIn("#54852", composed.text)
        self.assertLess(composed.text.index("#54805"), composed.text.index("#54852"))
        self.assertFalse(composed.rewritten)
        # Self-check caught the missing PR in the LLM draft and reverted to the verified deterministic draft.
        self.assertFalse(composed.self_check_passed)
        self.assertEqual(composed.covered_prs, (54805, 54852))

    def test_split_review_chunks_splits_cleanly_per_pr_within_discord_limit(self) -> None:
        long_bullet = "- litellm/llms/provider/handler.py:120: " + ("concrete fix detail " * 18) + "."
        sec1 = "**#54805** - needs work\n" + "\n".join(long_bullet for _ in range(4))
        sec2 = "**#54852** - needs work\n" + "\n".join(long_bullet for _ in range(4))
        full = f"<@222000000000000001>\n\n{sec1}\n\n{sec2}"
        self.assertGreater(discord_length(full), 2000)

        chunks = split_review_chunks(full, limit=1900)
        self.assertGreaterEqual(len(chunks), 2)
        for chunk in chunks:
            self.assertLessEqual(discord_length(chunk), 1900)
            self.assertNotIn("...", chunk)
        # First chunk covers #54805, second chunk covers #54852 — split cleanly between PR sections.
        self.assertIn("#54805", chunks[0])
        self.assertIn("#54852", chunks[-1])
        self.assertNotIn("#54852", chunks[0])


class EndToEndMultiPrPlanExecuteComposeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp.name, "test.db")
        self.store = Store(self.db_path)
        self.config = _config(self.db_path)
        review_job.reset_plan_dedupe_for_tests()

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def test_two_pr_message_plans_reviews_both_in_order_posts_one_reply_and_nests_lens_spans(self) -> None:
        exporter = None
        provider = None
        if HAS_OTEL_SDK:
            tracing._reset_tracing_state()
            exporter = InMemorySpanExporter()
            provider = SdkTracerProvider()
            provider.add_span_processor(SimpleSpanProcessor(exporter))
            tracing.install_tracer_provider(provider)

        try:
            review_order: list[int] = []
            seen_asks: list[tuple[str, ...]] = []
            posted_messages: list[str] = []
            created_threads: list[str] = []
            plan_models: list[str] = []
            compose_models: list[str] = []

            def fake_plan_complete(model: str, messages: list[dict], **_kwargs) -> str:
                plan_models.append(model)
                return json.dumps({
                    "intent": "review",
                    "pr_numbers": [54805, 54852],
                    "specific_asks": ["check timeout handling"],
                    "reason": "user asked to review two PRs",
                })

            def fake_compose_complete(model: str, messages: list[dict], **_kwargs) -> str:
                compose_models.append(model)
                # Include subtle AI tells to prove the programmatic scrubber removes them!
                return (
                    "Great question!\n\n"
                    "<@222000000000000001>\n\n"
                    "**PR #54805**\n"
                    "Thanks for putting together the Gnani client changes! One timeout fix to land before merge:\n"
                    "- litellm/llms/gnani/client.py:42: root cause is missing request timeout in `GnaniClient.call` — "
                    "pass `timeout=timeout or DEFAULT_REQUEST_TIMEOUT` to `httpx.AsyncClient`.\n\n"
                    "**PR #54852**\n"
                    "Thanks for the retry update! Clean diff and tests cover the retry path, looks good to me.\n\n"
                    "I hope this helps! 🎉"
                )

            def fake_sdk_session(ctx: ReviewContext, prompt: str, config) -> AgentResult:
                review_order.append(ctx.number)
                seen_asks.append(ctx.specific_asks)
                self.assertFalse(ctx.post_to_discord)
                self.assertEqual(ctx.total_prs_in_plan, 2)
                self.assertIn("check timeout handling", prompt)
                if ctx.number == 54805:
                    ctx.verdict_posted = True
                    ctx.verdict = VERDICT_NEEDS_WORK
                    ctx.verdict_ready = False
                    ctx.verdict_bullets = [
                        "- litellm/llms/gnani/client.py:42: root cause is missing request timeout. "
                        "Pass `timeout=timeout or DEFAULT_REQUEST_TIMEOUT` to `httpx.AsyncClient`."
                    ]
                    ctx.verdict_findings = [
                        {
                            "path": "litellm/llms/gnani/client.py",
                            "line": 42,
                            "reason": "missing request timeout",
                            "suggestion": "pass `timeout=timeout or DEFAULT_REQUEST_TIMEOUT` to `httpx.AsyncClient`",
                        }
                    ]
                    return AgentResult("collected", verdict_posted=True, ready=False, verdict=VERDICT_NEEDS_WORK, head_sha="a" * 40)
                ctx.verdict_posted = True
                ctx.verdict = VERDICT_LOOKS_GOOD
                ctx.verdict_ready = True
                return AgentResult("collected", verdict_posted=True, ready=True, verdict=VERDICT_LOOKS_GOOD, head_sha="b" * 40)

            message = {
                "id": "1576292666428109001",
                "channel_id": "1391835163780186154",
                "guild_id": "123456789012345678",
                "author": {"id": "222000000000000001", "username": "alice", "bot": False},
                "content": (
                    "hey @Aria can you review "
                    "https://github.com/BerriAI/litellm/pull/54805?overview=false "
                    "and https://github.com/BerriAI/litellm/pull/54852 "
                    "(duplicate: https://github.com/BerriAI/litellm/pull/54805) "
                    "and focus on timeout handling?"
                ),
            }

            with (
                mock.patch.object(review_job, "acknowledge_message"),
                mock.patch.object(
                    review_job,
                    "start_public_thread",
                    side_effect=lambda _c, _m, _t, name: (created_threads.append(name), {"id": "1576292666428109001"})[1],
                ),
                mock.patch.object(review_job, "fetch_recent_messages", return_value=[]),
                mock.patch.object(
                    review_job,
                    "post_message",
                    side_effect=lambda _c, _t, payload, **_kw: (
                        posted_messages.append(str(payload.get("content") or "")),
                        {"id": f"88800000000000000{len(posted_messages)}"},
                    )[1],
                ),
                mock.patch.object(review_agent, "_run_sdk_session", side_effect=fake_sdk_session),
            ):
                pr_review_agent.handle_routed_message(
                    self.config,
                    self.store,
                    "1391835163780186154",
                    message,
                    route_info={"target": "pr_review_agent", "reason": "pr_review_request", "pr_numbers": [54805, 54852]},
                    plan_complete_fn=fake_plan_complete,
                    compose_complete_fn=fake_compose_complete,
                )
                import threading
                for t in list(threading.enumerate()):
                    if t.name == "pr-review":
                        t.join(timeout=5.0)

            # 1) Model routing verified: Opus 5.5 for both plan and compose.
            self.assertEqual(plan_models, [STRONG_REVIEW_MODEL])
            self.assertEqual(compose_models, [STRONG_REVIEW_MODEL])

            # 2) Both PRs reviewed in exact requested order, deduped, with specific_asks forwarded.
            self.assertEqual(review_order, [54805, 54852])
            self.assertEqual(seen_asks, [("check timeout handling",), ("check timeout handling",)])

            # 3) ONE thread created, ONE consolidated Discord reply posted covering both PRs in order.
            self.assertEqual(created_threads, ["pr 54805 + 54852 review"])
            self.assertEqual(len(posted_messages), 1)
            reply = posted_messages[0]
            self.assertIn("<@222000000000000001>", reply)
            self.assertIn("#54805", reply)
            self.assertIn("#54852", reply)
            self.assertLess(reply.index("#54805"), reply.index("#54852"))
            self.assertNotIn("needs work", reply.lower())
            self.assertIn("looks good", reply)
            self.assertIn("litellm/llms/gnani/client.py:42", reply)
            # Zero AI tells survived!
            self.assertNotIn("Great question", reply)
            self.assertNotIn("I hope this helps", reply)
            self.assertNotIn("🎉", reply)
            self.assertNotIn("—", reply)
            # Maintainer role pinged because #54852 is ready!
            self.assertIn("<@&555555555555555555>", reply)

            # 4) Both PRs marked done in SQLite under the shared thread.
            rec_1 = self.store.review_thread("BerriAI/litellm", 54805)
            rec_2 = self.store.review_thread("BerriAI/litellm", 54852)
            self.assertIsNotNone(rec_1["last_reviewed_at"])
            self.assertIsNotNone(rec_2["last_reviewed_at"])
            self.assertEqual(rec_1["thread_id"], rec_2["thread_id"])

            # 5) Lens OTel nesting verified: pr_review_agent -> (pr_review_plan, review_pr x2 -> pr_review_session, pr_review_compose)
            if HAS_OTEL_SDK and exporter is not None:
                spans = exporter.get_finished_spans()
                self.assertEqual(len({_trace_id(s) for s in spans}), 1)
                roots = [s for s in spans if _parent_span_id(s) is None]
                self.assertEqual([r.name for r in roots], ["pr_review_agent"])
                root_id = _span_id(roots[0])

                plan_spans = [s for s in spans if s.name == "pr_review_plan"]
                review_pr_spans = [s for s in spans if s.name == "review_pr"]
                session_spans = [s for s in spans if s.name == "pr_review_session"]
                compose_spans = [s for s in spans if s.name == "pr_review_compose"]

                self.assertEqual(len(plan_spans), 1)
                self.assertEqual(_parent_span_id(plan_spans[0]), root_id)
                plan_attrs = _span_attrs(plan_spans[0])
                self.assertEqual(plan_attrs["plan.intent"], "review")
                self.assertEqual(json.loads(plan_attrs["plan.pr_numbers"]), [54805, 54852])
                self.assertEqual(json.loads(plan_attrs["plan.specific_asks"]), ["check timeout handling"])

                self.assertEqual(len(review_pr_spans), 2)
                self.assertEqual([_span_attrs(s)["pr.number"] for s in review_pr_spans], [54805, 54852])
                for rspan in review_pr_spans:
                    self.assertEqual(_parent_span_id(rspan), root_id)

                self.assertEqual(len(session_spans), 2)
                review_pr_ids = {_span_id(s) for s in review_pr_spans}
                for sspan in session_spans:
                    self.assertIn(_parent_span_id(sspan), review_pr_ids)

                self.assertEqual(len(compose_spans), 1)
                self.assertEqual(_parent_span_id(compose_spans[0]), root_id)
        finally:
            if HAS_OTEL_SDK and provider is not None:
                tracing._reset_tracing_state()
                provider.shutdown()

    def test_one_pr_failure_path_still_reviews_other_pr_and_reports_failure_in_single_reply(self) -> None:
        posted_messages: list[str] = []

        def fake_sdk_session(ctx: ReviewContext, prompt: str, config) -> AgentResult:
            if ctx.number == 54805:
                raise RuntimeError("GitHub API 502 while fetching diff")
            ctx.verdict_posted = True
            ctx.verdict = VERDICT_NEEDS_WORK
            ctx.verdict_ready = False
            ctx.verdict_bullets = [
                "- litellm/router.py:88: cooldown key collides across deployments. Include `model_id` in the key tuple."
            ]
            return AgentResult("collected", verdict_posted=True, ready=False, verdict=VERDICT_NEEDS_WORK, head_sha="c" * 40)

        message = {
            "id": "1576292666428109002",
            "channel_id": "1391835163780186154",
            "author": {"id": "222000000000000002", "bot": False},
            "content": (
                "please review https://github.com/BerriAI/litellm/pull/54805 "
                "and https://github.com/BerriAI/litellm/pull/54852"
            ),
        }

        with (
            mock.patch.object(review_job, "acknowledge_message"),
            mock.patch.object(review_job, "start_public_thread", return_value={"id": "1576292666428109002"}),
            mock.patch.object(review_job, "fetch_recent_messages", return_value=[]),
            mock.patch.object(
                review_job,
                "post_message",
                side_effect=lambda _c, _t, payload, **_kw: (
                    posted_messages.append(str(payload.get("content") or "")),
                    {"id": "888000000000000010"},
                )[1],
            ),
            mock.patch.object(review_agent, "_run_sdk_session", side_effect=fake_sdk_session),
        ):
            pr_review_agent.handle_routed_message(
                replace(self.config, review_classify=False),
                self.store,
                "1391835163780186154",
                message,
                compose_complete_fn=None,
            )
            import threading
            for t in list(threading.enumerate()):
                if t.name == "pr-review":
                    t.join(timeout=5.0)

        self.assertEqual(len(posted_messages), 1)
        reply = posted_messages[0]
        self.assertIn("#54805", reply)
        self.assertIn("#54852", reply)
        self.assertLess(reply.index("#54805"), reply.index("#54852"))
        # Failure for #54805 is reported, while #54852 gets its full review!
        self.assertIn("couldn't complete", reply.lower())
        self.assertIn("litellm/router.py:88", reply)
        req_1 = self.store.get_review_request("BerriAI/litellm", 54805, "1576292666428109002")
        req_2 = self.store.get_review_request("BerriAI/litellm", 54852, "1576292666428109002")
        self.assertEqual(req_1["status"], "failed")
        self.assertEqual(req_2["status"], "done")

    def test_duplicate_message_delivery_never_posts_same_review_twice(self) -> None:
        posted_messages: list[str] = []
        plan = ReviewPlan(
            intent="review",
            pr_numbers=(54805, 54852),
            specific_asks=(),
            should_act=True,
            reason="explicit",
            model_id=FAST_MODEL,
            source="heuristic",
            user_id="222000000000000003",
        )

        with (
            mock.patch.object(review_job, "start_public_thread", return_value={"id": "1576292666428109003"}),
            mock.patch.object(
                review_job,
                "perform_review",
                side_effect=lambda _c, _s, num, **_kw: {
                    "status": "reviewed",
                    "pr_number": num,
                    "verdict": VERDICT_LOOKS_GOOD,
                    "verdict_posted": True,
                    "ready": True,
                    "bullets": [],
                    "findings": [],
                    "head_sha": "d" * 40,
                },
            ),
            mock.patch.object(
                review_job,
                "post_message",
                side_effect=lambda _c, _t, payload, **_kw: (
                    posted_messages.append(str(payload.get("content") or "")),
                    {"id": "888000000000000020"},
                )[1],
            ),
        ):
            first = review_job.execute_review_plan(
                self.config,
                self.store,
                plan,
                channel_id="1391835163780186154",
                message_id="1576292666428109003",
            )
            second = review_job.execute_review_plan(
                self.config,
                self.store,
                plan,
                channel_id="1391835163780186154",
                message_id="1576292666428109003",
            )

        self.assertEqual(first["status"], "posted")
        self.assertEqual(second["status"], "duplicate_skipped")
        self.assertEqual(len(posted_messages), 1)

    def test_thread_context_planning_distinguishes_question_vs_multi_pr_rereview(self) -> None:
        cfg = replace(self.config, review_classify=False)
        q_plan = plan_review_request(
            cfg,
            {
                "id": "1576292666428109010",
                "channel_id": "1576292666428109001",
                "author": {"id": "222000000000000001", "bot": False},
                "content": "why did you flag the timeout on #54805?",
            },
            thread_pr_numbers=[54805, 54852],
            thread_history="bot: #54805 needs work - missing timeout",
        )
        self.assertEqual(q_plan.intent, "question")
        self.assertEqual(q_plan.pr_numbers, (54805,))
        self.assertTrue(q_plan.should_act)
        self.assertTrue(q_plan.thread_context_used)

        re_plan = plan_review_request(
            cfg,
            {
                "id": "1576292666428109011",
                "channel_id": "1576292666428109001",
                "author": {"id": "222000000000000001", "bot": False},
                "content": "pushed fixes for both, please re-review",
            },
            thread_pr_numbers=[54805, 54852],
            thread_history="bot: #54805 needs work; #54852 needs work",
        )
        self.assertEqual(re_plan.intent, "re_review")
        self.assertEqual(re_plan.pr_numbers, (54805, 54852))
        self.assertTrue(re_plan.should_act)

    def test_mixed_url_and_pull_shorthand_list_plans_and_reviews_all_six_prs(self) -> None:
        """Regression: xinglan's 6-PR message (1 full URL + 5 pull/N shorthands) must review all 6."""
        from aria.core import message_router

        message_router.reset_router_state()
        msg = {
            "id": "1576292666428109777",
            "channel_id": "1391835163780186154",
            "guild_id": "123456789012345678",
            "author": {"id": "222000000000000777", "username": "xinglan", "bot": False},
            "content": XINGLAN_SIX_PR_MESSAGE,
        }

        # 1) Router classifies as PR review and preserves all 6 PR numbers (heuristic fallback, no API keys).
        route_dec = message_router.classify_route(
            replace(self.config, review_classify=False),
            "1391835163780186154",
            msg,
        )
        self.assertEqual(route_dec.target, message_router.ROUTE_PR_REVIEW)
        self.assertEqual(list(route_dec.pr_numbers), XINGLAN_SIX_PR_NUMBERS)

        # 2) Planner heuristic mode selects all 6 PRs in order.
        h_plan = plan_review_request(replace(self.config, review_classify=False), msg)
        self.assertEqual(h_plan.intent, "review")
        self.assertTrue(h_plan.should_act)
        self.assertEqual(list(h_plan.pr_numbers), XINGLAN_SIX_PR_NUMBERS)

        # 3) Planner fast LLM mode keeps all 6 PRs even if LLM only lists the URL PR and hallucinates another.
        llm_plan = plan_review_request(
            self.config,
            msg,
            complete_fn=lambda _m, _msgs, **_kw: json.dumps({
                "intent": "review",
                "pr_numbers": [51752, 999999],
                "specific_asks": [],
                "reason": "review request",
            }),
        )
        self.assertEqual(llm_plan.intent, "review")
        self.assertTrue(llm_plan.should_act)
        self.assertEqual(list(llm_plan.pr_numbers), XINGLAN_SIX_PR_NUMBERS)

        # 4) All-shorthand list with NO full GitHub URL and NO repo name also selects all 6 PRs.
        all_shorthand_msg = dict(
            msg,
            content=(
                "Hi team! Could someone please help review these bug-fix PRs?\n"
                + "\n".join(f"pull/{n}" for n in XINGLAN_SIX_PR_NUMBERS)
            ),
        )
        shorthand_plan = plan_review_request(replace(self.config, review_classify=False), all_shorthand_msg)
        self.assertEqual(shorthand_plan.intent, "review")
        self.assertTrue(shorthand_plan.should_act)
        self.assertEqual(list(shorthand_plan.pr_numbers), XINGLAN_SIX_PR_NUMBERS)

        # 5) Bare issue reference alongside explicit PRs is not forced in when LLM excludes the issue.
        issue_and_prs_msg = dict(
            msg,
            content="Fixes #12345. Please review https://github.com/BerriAI/litellm/pull/51752 and pull/51831",
        )
        issue_filtered_plan = plan_review_request(
            self.config,
            issue_and_prs_msg,
            complete_fn=lambda _m, _msgs, **_kw: json.dumps({
                "intent": "review",
                "pr_numbers": [51752, 51831],
                "specific_asks": [],
                "reason": "two PRs fixing issue 12345",
            }),
        )
        self.assertEqual(list(issue_filtered_plan.pr_numbers), [51752, 51831])

        # 6) Safety ceiling caps abusive oversized lists at MAX_PRS_PER_PLAN.
        oversized_nums = list(range(60001, 60001 + MAX_PRS_PER_PLAN + 5))
        oversized_msg = dict(
            msg,
            content="please review " + " ".join(f"pull/{n}" for n in oversized_nums),
        )
        capped_plan = plan_review_request(replace(self.config, review_classify=False), oversized_msg)
        self.assertEqual(list(capped_plan.pr_numbers), oversized_nums[:MAX_PRS_PER_PLAN])

        # 7) Full channel review path plans and executes all 6 PRs in order and covers all 6 in the reply.
        reviewed_order: list[int] = []
        posted_messages: list[str] = []
        created_threads: list[str] = []

        def fake_perform(_cfg, _store, number, **_kw):
            reviewed_order.append(int(number))
            return {
                "status": "reviewed",
                "pr_number": int(number),
                "verdict": VERDICT_LOOKS_GOOD,
                "verdict_posted": True,
                "ready": True,
                "bullets": [],
                "findings": [],
                "head_sha": "f" * 40,
            }

        with (
            mock.patch.object(review_job, "acknowledge_message"),
            mock.patch.object(
                review_job,
                "start_public_thread",
                side_effect=lambda _c, _m, _t, name: (created_threads.append(name), {"id": "1576292666428109777"})[1],
            ),
            mock.patch.object(review_job, "perform_review", side_effect=fake_perform),
            mock.patch.object(
                review_job,
                "post_message",
                side_effect=lambda _c, _t, payload, **_kw: (
                    posted_messages.append(str(payload.get("content") or "")),
                    {"id": f"88800000000000777{len(posted_messages)}"},
                )[1],
            ),
        ):
            pr_review_agent.handle_routed_message(
                replace(self.config, review_classify=False),
                self.store,
                "1391835163780186154",
                msg,
                route_info=route_dec.to_trace_dict(),
                compose_complete_fn=None,
            )
            import threading

            for t in list(threading.enumerate()):
                if t.name == "pr-review":
                    t.join(timeout=5.0)

        self.assertEqual(reviewed_order, XINGLAN_SIX_PR_NUMBERS)
        self.assertEqual(created_threads, ["pr 51752 + 5 more review"])
        combined_reply = "\n".join(posted_messages)
        for num in XINGLAN_SIX_PR_NUMBERS:
            self.assertIn(f"#{num}", combined_reply)

    def test_durable_sqlite_dedupe_prevents_reposting_same_message_across_restarts_while_allowing_new_request(self) -> None:
        """Even if in-process dedupe state is cleared (restart) and cooldown expires,
        re-delivering the exact same Discord message never re-runs or re-posts;
        a new user message (different message_id) still runs normally."""
        posted_messages: list[str] = []
        reviewed_calls: list[int] = []
        cfg = replace(self.config, review_classify=False, review_cooldown_seconds=0)
        msg_1 = {
            "id": "1576292666428109099",
            "channel_id": "1391835163780186154",
            "author": {"id": "222000000000000009", "bot": False},
            "content": (
                "please review https://github.com/BerriAI/litellm/pull/54805 "
                "and https://github.com/BerriAI/litellm/pull/54852"
            ),
        }

        def fake_perform(_cfg, _store, number, **_kw):
            reviewed_calls.append(int(number))
            return {
                "status": "reviewed",
                "pr_number": int(number),
                "verdict": VERDICT_LOOKS_GOOD,
                "verdict_posted": True,
                "ready": True,
                "bullets": [],
                "findings": [],
                "head_sha": "e" * 40,
            }

        with (
            mock.patch.object(review_job, "acknowledge_message"),
            mock.patch.object(review_job, "start_public_thread", return_value={"id": "1576292666428109099"}),
            mock.patch.object(review_job, "perform_review", side_effect=fake_perform),
            mock.patch.object(
                review_job,
                "post_message",
                side_effect=lambda _c, _t, payload, **_kw: (
                    posted_messages.append(str(payload.get("content") or "")),
                    {"id": f"88800000000000009{len(posted_messages)}"},
                )[1],
            ),
        ):
            import threading

            # 1) First live delivery: reviews both PRs and posts once.
            review_job.handle_review_channel_message(cfg, self.store, "1391835163780186154", msg_1)
            for t in list(threading.enumerate()):
                if t.name == "pr-review":
                    t.join(timeout=5.0)
            self.assertEqual(reviewed_calls, [54805, 54852])
            self.assertEqual(len(posted_messages), 1)

            # 2) Simulate restart by clearing in-process dedupe cache and re-delivering the SAME message_id!
            review_job.reset_plan_dedupe_for_tests()
            second = review_job.handle_review_channel_message(cfg, self.store, "1391835163780186154", msg_1)
            for t in list(threading.enumerate()):
                if t.name == "pr-review":
                    t.join(timeout=5.0)
            self.assertEqual(second["planned"], [])
            self.assertEqual(second["skip_reason"], "already_completed_message")
            self.assertEqual(reviewed_calls, [54805, 54852])
            self.assertEqual(len(posted_messages), 1)

            # 3) A NEW explicit user request (different message_id) DOES run!
            msg_2 = dict(msg_1, id="1576292666428109100")
            third = review_job.handle_review_channel_message(cfg, self.store, "1391835163780186154", msg_2)
            for t in list(threading.enumerate()):
                if t.name == "pr-review":
                    t.join(timeout=5.0)
            self.assertEqual(third["planned"], [54805, 54852])
            self.assertEqual(reviewed_calls, [54805, 54852, 54805, 54852])
            self.assertEqual(len(posted_messages), 2)

    def test_main_run_loop_does_not_retrigger_reviews_on_boot_or_gateway_disconnect(self) -> None:
        """Default config must NOT run boot recovery or REST polling when the gateway is configured
        (even while gateway.connected is False during boot or transient disconnects)."""
        import threading
        from aria import main as bot_main

        cfg = replace(self.config, pr_review_enabled=True, review_boot_recovery=False, announcements_enabled=False)
        fake_gateway = SimpleNamespace(connected=threading.Event())  # NOT connected!
        stop_event = threading.Event()
        ticks = {"n": 0}

        def stop_after_one(_seconds: float) -> bool:
            ticks["n"] += 1
            stop_event.set()
            return True

        with (
            mock.patch.object(bot_main, "recover_pending_reviews") as mock_recover,
            mock.patch.object(bot_main, "poll_review_channels") as mock_poll,
            mock.patch("aria.pr_review.pr_review_agent.poll_review_thread_lifecycle"),
            mock.patch.object(stop_event, "wait", side_effect=stop_after_one),
        ):
            bot_main._run_loop(cfg, stop_event, store=self.store, gateway=fake_gateway)

        self.assertGreaterEqual(ticks["n"], 1)
        mock_recover.assert_not_called()
        mock_poll.assert_not_called()

        # REST-only mode (gateway=None) polls channels, and opt-in review_boot_recovery=True runs boot recovery.
        stop_event_2 = threading.Event()
        with (
            mock.patch.object(bot_main, "recover_pending_reviews") as mock_recover_2,
            mock.patch.object(bot_main, "poll_review_channels") as mock_poll_2,
            mock.patch("aria.pr_review.pr_review_agent.poll_review_thread_lifecycle"),
            mock.patch.object(stop_event_2, "wait", side_effect=lambda _s: (stop_event_2.set(), True)[1]),
        ):
            bot_main._run_loop(
                replace(cfg, review_boot_recovery=True),
                stop_event_2,
                store=self.store,
                gateway=None,
            )
        mock_recover_2.assert_called_once()
        mock_poll_2.assert_called_once()


class FullRealOtelLensTraceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp.name, "lens.db")
        self.store = Store(self.db_path)
        self.config = _config(self.db_path)
        review_job.reset_plan_dedupe_for_tests()

    def tearDown(self) -> None:
        from aria.core import async_loop

        async_loop.shutdown_shared_loop()
        tracing._reset_tracing_state()
        self.store.close()
        self.tmp.cleanup()

    def test_two_pr_full_review_with_real_sdk_and_litellm_instrumentor_is_single_trace_with_real_review_bundle_io(self) -> None:
        """End-to-end with real openai-agents Runner + real OpenInference LiteLLMInstrumentor:
        plan, per-PR review_pr -> pr_review_session -> (review_bundle, submit_verdict, acompletion),
        and pr_review_compose -> completion MUST all share ONE trace_id rooted at pr_review_agent
        (ZERO orphan root traces, ZERO agent_names=[], and real non-empty review_bundle input/output)."""
        try:
            import agents  # noqa: F401
            import litellm
            from litellm.types.utils import Choices, Message, ModelResponse, Usage
            from openinference.instrumentation.litellm import LiteLLMInstrumentor
        except ImportError:
            self.skipTest("litellm / openai-agents / openinference not installed")
        if not HAS_OTEL_SDK:
            self.skipTest("opentelemetry-sdk not installed")

        from aria.pr_review.review_github import Snapshot
        from aria.core.tracing import (
            OPENINFERENCE_AGENT_NAME_ATTR,
            OPENINFERENCE_INPUT_VALUE_ATTR,
            OPENINFERENCE_OUTPUT_VALUE_ATTR,
            OPENINFERENCE_SPAN_KIND_AGENT,
            OPENINFERENCE_SPAN_KIND_ATTR,
            OPENINFERENCE_SPAN_KIND_TOOL,
            OPENINFERENCE_TOOL_NAME_ATTR,
        )

        exporter = InMemorySpanExporter()
        provider = SdkTracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        tracing.install_tracer_provider(provider)

        instrumentor = LiteLLMInstrumentor()
        if instrumentor.is_instrumented_by_opentelemetry:
            instrumentor.uninstrument()

        snapshots = {
            54805: Snapshot(
                number=54805,
                title="Add Gnani client",
                head_sha="a" * 40,
                draft=False,
                merged=False,
                state="open",
                mergeable=True,
                mergeable_state="clean",
                author_login="alice",
                author_id=101,
                base_sha="0" * 40,
                reviews=[],
                comments=[],
                threads=[],
                check_runs=[{"name": "pytest", "status": "completed", "conclusion": "success"}],
                combined_state="success",
            ),
            54852: Snapshot(
                number=54852,
                title="Fix router timeout",
                head_sha="b" * 40,
                draft=False,
                merged=False,
                state="open",
                mergeable=True,
                mergeable_state="clean",
                author_login="alice",
                author_id=101,
                base_sha="0" * 40,
                reviews=[],
                comments=[],
                threads=[],
                check_runs=[{"name": "pytest", "status": "completed", "conclusion": "success"}],
                combined_state="success",
            ),
        }

        per_pr_turns: dict[int, int] = {}

        async def fake_acompletion(*args, **kwargs):
            # Determine which PR is currently being reviewed from the prompt messages.
            msgs = kwargs.get("messages") or []
            joined = " ".join(str(m.get("content") or "") for m in msgs if isinstance(m, dict))
            pr_num = 54852 if "#54852" in joined else 54805
            per_pr_turns[pr_num] = per_pr_turns.get(pr_num, 0) + 1
            step = per_pr_turns[pr_num]
            if step == 1:
                msg = Message(
                    role="assistant",
                    content=None,
                    tool_calls=[{
                        "id": f"call_rb_{pr_num}",
                        "type": "function",
                        "function": {"name": "review_bundle", "arguments": "{}"},
                    }],
                )
                finish = "tool_calls"
            elif step == 2:
                msg = Message(
                    role="assistant",
                    content=None,
                    tool_calls=[{
                        "id": f"call_verdict_{pr_num}",
                        "type": "function",
                        "function": {
                            "name": "submit_verdict",
                            "arguments": json.dumps({"verdict": "looks good", "findings_json": "[]"}),
                        },
                    }],
                )
                finish = "tool_calls"
            else:
                msg = Message(role="assistant", content=f"done #{pr_num}")
                finish = "stop"
            return ModelResponse(
                id=f"chatcmpl-{pr_num}-{step}",
                model=str(kwargs.get("model") or STRONG_REVIEW_MODEL),
                choices=[Choices(index=0, message=msg, finish_reason=finish)],
                usage=Usage(prompt_tokens=20, completion_tokens=10, total_tokens=30),
            )

        def fake_completion(*args, **kwargs):
            model = str(kwargs.get("model") or "")
            if "haiku" in model:
                content = json.dumps({
                    "intent": "review",
                    "pr_numbers": [54805, 54852],
                    "specific_asks": ["verify error handling"],
                    "reason": "two PR review request",
                })
            else:
                content = (
                    "<@222000000000000001>\n\n"
                    "PR #54805: looks good\n\n"
                    "PR #54852: looks good"
                )
            return ModelResponse(
                id=f"chatcmpl-sync-{model}",
                model=model,
                choices=[Choices(index=0, message=Message(role="assistant", content=content), finish_reason="stop")],
                usage=Usage(prompt_tokens=15, completion_tokens=10, total_tokens=25),
            )

        posted_messages: list[str] = []
        message = {
            "id": "1576292666428199001",
            "channel_id": "1391835163780186154",
            "guild_id": "123456789012345678",
            "author": {"id": "222000000000000001", "bot": False},
            "content": (
                "please review https://github.com/BerriAI/litellm/pull/54805?overview=false "
                "and https://github.com/BerriAI/litellm/pull/54852"
            ),
        }

        try:
            with (
                mock.patch.object(litellm, "acompletion", side_effect=fake_acompletion),
                mock.patch.object(litellm, "completion", side_effect=fake_completion),
                mock.patch.object(review_job, "acknowledge_message"),
                mock.patch.object(review_job, "start_public_thread", return_value={"id": "1576292666428199001"}),
                mock.patch.object(review_job, "fetch_recent_messages", return_value=[]),
                mock.patch.object(
                    review_job,
                    "post_message",
                    side_effect=lambda _c, _t, payload, **_kw: (
                        posted_messages.append(str(payload.get("content") or "")),
                        {"id": "888000000000000901"},
                    )[1],
                ),
                mock.patch.object(review_agent, "_snapshot", side_effect=lambda ctx: snapshots[ctx.number]),
                mock.patch.object(review_agent, "_files", return_value=[]),
                mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}),
            ):
                instrumentor.instrument(tracer_provider=provider)
                try:
                    pr_review_agent.handle_routed_message(
                        self.config,
                        self.store,
                        "1391835163780186154",
                        message,
                        route_info={"target": "pr_review_agent", "reason": "pr_review_request", "pr_numbers": [54805, 54852]},
                    )
                finally:
                    if instrumentor.is_instrumented_by_opentelemetry:
                        instrumentor.uninstrument()

            spans = exporter.get_finished_spans()
            by_id = {_span_id(s): s for s in spans}

            # 1) EXACTLY ONE trace_id and EXACTLY ONE root span (pr_review_agent AGENT span) — ZERO orphan roots!
            self.assertEqual(
                len({_trace_id(s) for s in spans}),
                1,
                f"Expected 1 trace_id; got {[(s.name, _trace_id(s), _parent_span_id(s)) for s in spans]}",
            )
            roots = [s for s in spans if _parent_span_id(s) is None]
            self.assertEqual([r.name for r in roots], ["pr_review_agent"])
            root = roots[0]
            self.assertEqual(_span_attrs(root)[OPENINFERENCE_SPAN_KIND_ATTR], OPENINFERENCE_SPAN_KIND_AGENT)
            self.assertEqual(_span_attrs(root)[OPENINFERENCE_AGENT_NAME_ATTR], "pr_review_agent")

            # 2) All pipeline spans present and properly nested under pr_review_agent.
            plan_spans = [s for s in spans if s.name == "pr_review_plan"]
            review_pr_spans = [s for s in spans if s.name == "review_pr"]
            session_spans = [s for s in spans if s.name == "pr_review_session"]
            bundle_spans = [s for s in spans if s.name == "review_bundle"]
            compose_spans = [s for s in spans if s.name == "pr_review_compose"]
            llm_spans = [s for s in spans if _span_attrs(s).get(OPENINFERENCE_SPAN_KIND_ATTR) == "LLM"]

            self.assertEqual(len(plan_spans), 1)
            self.assertEqual(_parent_span_id(plan_spans[0]), _span_id(root))

            self.assertEqual(len(review_pr_spans), 2)
            self.assertEqual([_span_attrs(s)["pr.number"] for s in review_pr_spans], [54805, 54852])
            for rspan in review_pr_spans:
                self.assertEqual(_parent_span_id(rspan), _span_id(root))

            self.assertEqual(len(session_spans), 2)
            for sspan in session_spans:
                self.assertIn(_parent_span_id(sspan), {_span_id(r) for r in review_pr_spans})

            # 3) Every review_bundle TOOL span nests under its PR's pr_review_session with real JSON input/output!
            self.assertEqual(len(bundle_spans), 2)
            bundle_pr_nums: list[int] = []
            for bspan in bundle_spans:
                battrs = _span_attrs(bspan)
                self.assertEqual(battrs[OPENINFERENCE_SPAN_KIND_ATTR], OPENINFERENCE_SPAN_KIND_TOOL)
                self.assertEqual(battrs[OPENINFERENCE_TOOL_NAME_ATTR], "review_bundle")
                self.assertIn(_parent_span_id(bspan), {_span_id(ss) for ss in session_spans})
                raw_in = battrs[OPENINFERENCE_INPUT_VALUE_ATTR]
                self.assertNotEqual(raw_in, "{}")
                parsed_in = json.loads(raw_in)
                self.assertEqual(parsed_in["repository"], "BerriAI/litellm")
                bundle_pr_nums.append(parsed_in["pr_number"])
                parsed_out = json.loads(battrs[OPENINFERENCE_OUTPUT_VALUE_ATTR])
                self.assertEqual(parsed_out["number"], parsed_in["pr_number"])
                self.assertIn("ci", parsed_out)
                self.assertIn("bots", parsed_out)
            self.assertEqual(bundle_pr_nums, [54805, 54852])

            # 4) Compose span nests under pr_review_agent, and EVERY LLM span nests under plan/session/compose!
            self.assertEqual(len(compose_spans), 1)
            self.assertEqual(_parent_span_id(compose_spans[0]), _span_id(root))
            self.assertGreaterEqual(len(llm_spans), 6)  # 1 plan + 2x2+ SDK turns + 1 compose
            allowed_llm_parents = {"pr_review_plan", "pr_review_session", "pr_review_compose"}
            for lspan in llm_spans:
                parent_span = by_id.get(_parent_span_id(lspan))
                self.assertIsNotNone(parent_span, f"LLM span {lspan.name} has no parent in trace!")
                self.assertIn(parent_span.name, allowed_llm_parents)

            # 5) Single consolidated reply covering both PRs!
            self.assertEqual(len(posted_messages), 1)
            self.assertIn("#54805", posted_messages[0])
            self.assertIn("#54852", posted_messages[0])
        finally:
            provider.shutdown()


if __name__ == "__main__":
    unittest.main()
