"""Targeted offline regression tests for the 4 Aria PR review quality regressions:

1. Skeptic pass token starvation on always-thinking models (retry + warning, never silent fail-open).
2. ``plan_pr_risk_map`` JSON truncation on ``finish_reason="length"`` or invalid JSON (retry + warning).
3. Narrowed ``maintainer_request`` intent so contributor PR review asks still run full code review.
4. Silent recheck exit when a new PR link is posted inside an existing thread + structured ``review.skip_reason``.
"""

from __future__ import annotations

from datetime import UTC, datetime
import inspect
import json
import os
import tempfile
import types
import unittest
from unittest import mock

from aria.core.config import Config
from aria.core.store import Store
from aria.core import tracing
from aria.pr_review import (
    lesson_ab_job,
    review_agent,
    review_job,
    review_llm,
    review_planner,
    review_recheck,
    trace_judge,
)
from aria.pr_review.review_github import Snapshot
from aria.pr_review.review_planner import (
    _PLAN_MAX_TOKENS,
    _PLAN_RETRY_MAX_TOKENS,
    _RISK_MAP_MAX_TOKENS,
    _RISK_MAP_RETRY_MAX_TOKENS,
    plan_pr_risk_map,
    plan_review_request,
    should_override_maintainer_request_to_review,
)
from evals.convo_evals import load_convo_cases, run_convo_evals


def _make_config(db_path: str, **overrides) -> Config:
    base = dict(
        discord_token="test-discord-token",
        contributions_channel_id="111111111111111111",
        announcements_channel_id="111111111111111111",
        discord_application_id="999999999999999999",
        github_repository="BerriAI/litellm",
        pr_review_enabled=True,
        review_channel_ids=("111111111111111111",),
        review_classify=True,
        review_dry_run=False,
        review_cooldown_seconds=0,
        review_maintainer_role_id="555555555555555555",
        roles_db_path=db_path,
    )
    base.update(overrides)
    return Config(**base)


class _RecordingSpan:
    """Minimal span double recording ``set_attributes`` / ``set_output`` calls."""

    def __init__(self) -> None:
        self.attributes: dict[str, object] = {}
        self.output: object = None

    def set_attributes(self, attrs: dict[str, object]) -> None:
        self.attributes.update(attrs)

    def set_output(self, value: object) -> None:
        self.output = value


class SkepticPassTokenStarvationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.config = _make_config(os.path.join(self.tmp.name, "skeptic.db"))

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _ctx_and_files(self, *, skeptic_complete_fn=None):
        files = [
            {
                "filename": "src/budget.py",
                "status": "modified",
                "patch": (
                    "@@ -10,4 +10,5 @@ def clamp_remaining(budget, current):\n"
                    "     if budget <= 0:\n"
                    "         return 0\n"
                    "+    remaining = max(0, budget - current)\n"
                    "+    return remaining\n"
                ),
            }
        ]
        head_files = {
            "src/budget.py": (
                "def clamp_remaining(budget, current):\n"
                "    if budget <= 0:\n"
                "        return 0\n"
                "    remaining = max(0, budget - current)\n"
                "    return remaining\n"
            )
        }
        ctx = review_agent.ReviewContext(
            config=self.config,
            store=None,
            number=48213,
            thread_id="555555555555555555",
            snapshot=types.SimpleNamespace(title="Clamp remaining budget"),
            read_diff_paths={"src/budget.py"},
            skeptic_complete_fn=skeptic_complete_fn,
        )
        return ctx, files, head_files

    def test_skeptic_pass_retries_with_higher_max_tokens_and_warns_on_length_empty_text(self) -> None:
        seen_calls: list[dict] = []

        def fake_complete_litellm(model, messages, **kwargs):
            seen_calls.append({"model": model, **kwargs})
            meta_out = kwargs.get("meta_out")
            if len(seen_calls) == 1:
                if isinstance(meta_out, dict):
                    meta_out["finish_reason"] = "length"
                    meta_out["output_tokens"] = 450
                raise RuntimeError("litellm returned an empty review")
            if isinstance(meta_out, dict):
                meta_out["finish_reason"] = "stop"
                meta_out["output_tokens"] = 180
            return (
                "`src/budget.py:12`: when `current` is None, `budget - current` raises TypeError "
                "before `max(0, ...)` runs."
            )

        ctx, files, head_files = self._ctx_and_files(skeptic_complete_fn=None)
        with (
            mock.patch.object(review_planner, "_has_model_credentials", return_value=True),
            mock.patch.object(review_llm, "complete_litellm", side_effect=fake_complete_litellm),
            self.assertLogs(level="WARNING") as captured_logs,
        ):
            concern = review_agent._run_skeptic_pass(ctx, files, head_files)

        self.assertEqual(len(seen_calls), 2)
        self.assertEqual(seen_calls[0]["max_tokens"], review_agent._SKEPTIC_MAX_TOKENS)
        self.assertGreaterEqual(seen_calls[0]["max_tokens"], 4096)
        self.assertIsInstance(seen_calls[0]["meta_out"], dict)
        self.assertEqual(seen_calls[1]["max_tokens"], review_agent._SKEPTIC_RETRY_MAX_TOKENS)
        self.assertGreater(seen_calls[1]["max_tokens"], seen_calls[0]["max_tokens"])
        self.assertIsNotNone(concern)
        self.assertIn("src/budget.py:12", concern or "")
        self.assertTrue(
            any("finish_reason=length" in line and "retrying once" in line for line in captured_logs.output),
            f"Expected truncation retry warning, got: {captured_logs.output}",
        )

    def test_skeptic_pass_never_silently_fails_open_when_both_attempts_return_length_empty(self) -> None:
        seen_calls: list[dict] = []

        def fake_always_empty(_messages, *, max_tokens=0, meta_out=None):
            seen_calls.append({"max_tokens": max_tokens})
            if isinstance(meta_out, dict):
                meta_out["finish_reason"] = "length"
            return ""

        ctx, files, head_files = self._ctx_and_files(skeptic_complete_fn=fake_always_empty)
        with self.assertLogs(level="WARNING") as captured_logs:
            concern = review_agent._run_skeptic_pass(ctx, files, head_files)

        self.assertEqual(len(seen_calls), 2)
        self.assertEqual(seen_calls[0]["max_tokens"], review_agent._SKEPTIC_MAX_TOKENS)
        self.assertEqual(seen_calls[1]["max_tokens"], review_agent._SKEPTIC_RETRY_MAX_TOKENS)
        self.assertIsNone(concern)
        self.assertGreaterEqual(len(captured_logs.output), 2)
        self.assertTrue(
            any("retrying once" in line for line in captured_logs.output),
            f"Expected retry warning on first empty length output: {captured_logs.output}",
        )
        self.assertTrue(
            any("retry also failed/returned empty" in line for line in captured_logs.output),
            f"Expected warning when retry also returned empty: {captured_logs.output}",
        )

    def test_reasoning_model_max_token_defaults_raised_above_starvation_floor(self) -> None:
        self.assertGreaterEqual(review_agent._SKEPTIC_MAX_TOKENS, 4096)
        self.assertGreaterEqual(review_agent._SKEPTIC_RETRY_MAX_TOKENS, 8192)
        self.assertGreaterEqual(_PLAN_MAX_TOKENS, 1500)
        self.assertGreaterEqual(_PLAN_RETRY_MAX_TOKENS, 2048)
        self.assertGreaterEqual(_RISK_MAP_MAX_TOKENS, 2048)
        self.assertGreaterEqual(_RISK_MAP_RETRY_MAX_TOKENS, 4096)
        self.assertGreaterEqual(lesson_ab_job.DEFAULT_JUDGE_MAX_TOKENS, 1500)
        self.assertGreaterEqual(trace_judge.DEFAULT_TRACE_JUDGE_MAX_TOKENS, 1500)
        default_litellm_max = inspect.signature(review_llm.complete_litellm).parameters["max_tokens"].default
        self.assertGreaterEqual(default_litellm_max, 1500)


class RiskMapTruncationRetryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.config = _make_config(os.path.join(self.tmp.name, "risk_map.db"))

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_risk_map_retries_with_higher_max_tokens_and_warns_on_length_truncation(self) -> None:
        seen_calls: list[dict] = []

        def fake_complete(_model, _messages, **kwargs):
            seen_calls.append(dict(kwargs))
            meta_out = kwargs.get("meta_out")
            if len(seen_calls) == 1:
                if isinstance(meta_out, dict):
                    meta_out["finish_reason"] = "length"
                return '{"pr_type": ["shared_helper"], "checks_required": ["round_'
            if isinstance(meta_out, dict):
                meta_out["finish_reason"] = "stop"
            return json.dumps({
                "pr_type": ["shared_helper"],
                "changed_public_symbols": ["litellm.router.Router.acompletion"],
                "checks_required": ["shared_helper", "lifetime"],
                "sibling_dirs": [],
                "inverse_paths_hint": ["close"],
            })

        files = [
            {
                "filename": "litellm/router.py",
                "status": "modified",
                "patch": "@@ -100,3 +100,5 @@ def acompletion(self):\n+    return self._run()\n",
            }
        ]
        with self.assertLogs(level="WARNING") as captured_logs:
            result = plan_pr_risk_map(
                self.config,
                title="Fix router async routing",
                files=files,
                pr_number=55501,
                complete_fn=fake_complete,
            )

        self.assertEqual(len(seen_calls), 2)
        self.assertEqual(seen_calls[0]["max_tokens"], _RISK_MAP_MAX_TOKENS)
        self.assertGreaterEqual(seen_calls[0]["max_tokens"], 2048)
        self.assertEqual(seen_calls[1]["max_tokens"], _RISK_MAP_RETRY_MAX_TOKENS)
        self.assertGreater(seen_calls[1]["max_tokens"], seen_calls[0]["max_tokens"])
        self.assertEqual(result["source"], "haiku+deterministic")
        self.assertIn("lifetime", result["checks_required"])
        self.assertIn("close", result["inverse_paths_hint"])
        self.assertTrue(
            any("risk map output truncated or invalid" in line and "finish_reason=length" in line for line in captured_logs.output),
            f"Expected risk map truncation warning, got: {captured_logs.output}",
        )

    def test_risk_map_retries_on_invalid_json_and_falls_back_with_warning_if_still_invalid(self) -> None:
        seen_calls: list[dict] = []

        def fake_invalid(_model, _messages, **kwargs):
            seen_calls.append(dict(kwargs))
            meta_out = kwargs.get("meta_out")
            if isinstance(meta_out, dict):
                meta_out["finish_reason"] = "stop"
            return "not json at all"

        files = [
            {
                "filename": "litellm/router.py",
                "status": "modified",
                "patch": "@@ -10,2 +10,3 @@ def route():\n+    return True\n",
            }
        ]
        with self.assertLogs(level="WARNING") as captured_logs:
            result = plan_pr_risk_map(
                self.config,
                title="Fix router helper",
                files=files,
                pr_number=56632,
                complete_fn=fake_invalid,
            )

        self.assertEqual(len(seen_calls), 2)
        self.assertEqual(seen_calls[0]["max_tokens"], _RISK_MAP_MAX_TOKENS)
        self.assertEqual(seen_calls[1]["max_tokens"], _RISK_MAP_RETRY_MAX_TOKENS)
        self.assertEqual(result["source"], "deterministic")
        self.assertIn("shared_helper", result["checks_required"])
        self.assertTrue(
            any("falling back to deterministic map" in line for line in captured_logs.output),
            f"Expected fallback warning, got: {captured_logs.output}",
        )


class MaintainerRequestNarrowingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp.name, "narrow_maint.db")
        self.store = Store(self.db_path)
        self.config = _make_config(self.db_path)
        review_job.reset_plan_dedupe_for_tests()

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def test_contributor_team_review_request_routes_to_review_not_maintainer_request(self) -> None:
        review_ask_messages = [
            "Could someone from the team please review our LiteLLM integration? https://github.com/BerriAI/litellm/pull/57244",
            "Please take a look at https://github.com/BerriAI/litellm/pull/57244",
            "Needs a maintainer review on https://github.com/BerriAI/litellm/pull/57244",
        ]
        for text in review_ask_messages:
            with self.subTest(text=text):
                msg = {
                    "id": "800000000000000572",
                    "channel_id": "111111111111111111",
                    "author": {"id": "200000000000000001", "username": "contributor", "bot": False},
                    "content": text,
                }
                # 1) Heuristic path
                heuristic_plan = plan_review_request(
                    _make_config(self.db_path, review_classify=False),
                    msg,
                )
                self.assertEqual(heuristic_plan.intent, "review")
                self.assertEqual(list(heuristic_plan.pr_numbers), [57244])
                self.assertTrue(heuristic_plan.should_act)

                # 2) Even if an LLM erroneously emits maintainer_request, the post-LLM guard routes to review.
                def fake_overbroad_llm(_model, _messages, **_kwargs):
                    return json.dumps({
                        "intent": "maintainer_request",
                        "pr_numbers": [57244],
                        "reference_prs": [],
                        "specific_asks": ["review PR"],
                        "reason": "asks team to review PR",
                    })

                llm_plan = plan_review_request(self.config, msg, complete_fn=fake_overbroad_llm)
                self.assertEqual(llm_plan.intent, "review")
                self.assertEqual(list(llm_plan.pr_numbers), [57244])
                self.assertTrue(should_override_maintainer_request_to_review(text))

    def test_channel_message_for_pr_57244_runs_full_code_review_and_does_not_flag_maintainer_only(self) -> None:
        msg = {
            "id": "800000000000000573",
            "channel_id": "111111111111111111",
            "author": {"id": "200000000000000001", "username": "contributor", "bot": False},
            "content": (
                "Could someone from the team please review our LiteLLM integration? "
                "https://github.com/BerriAI/litellm/pull/57244"
            ),
        }

        def fake_overbroad_llm(_model, _messages, **_kwargs):
            return json.dumps({
                "intent": "maintainer_request",
                "pr_numbers": [57244],
                "reference_prs": [],
                "specific_asks": ["review integration"],
                "reason": "overbroad classification",
            })

        with (
            mock.patch.object(review_job, "handle_maintainer_request") as mock_maint,
            mock.patch.object(review_job, "_spawn_review", side_effect=lambda _num, fn, **_kw: fn()),
            mock.patch.object(review_job, "start_public_thread", return_value={"id": "900000000000057244"}),
            mock.patch.object(review_job, "_ack"),
            mock.patch.object(
                review_job,
                "perform_review",
                return_value={
                    "status": "reviewed",
                    "thread_id": "900000000000057244",
                    "pr_number": 57244,
                    "verdict": "looks good",
                    "ready": True,
                    "bullets": [],
                    "findings": [],
                    "reply": {"verdict": "looks good", "findings": [], "summary": "Looks good."},
                },
            ) as mock_review,
            mock.patch.object(review_job, "_post", return_value={"id": "910000000000057244"}),
        ):
            outcome = review_job.handle_review_channel_message(
                self.config,
                self.store,
                "111111111111111111",
                msg,
                plan_complete_fn=fake_overbroad_llm,
                compose_complete_fn=lambda *_a, **_kw: "Thanks for the PR, the integration looks good.",
            )

        mock_maint.assert_not_called()
        mock_review.assert_called_once()
        self.assertEqual(outcome["planned"], [57244])

    def test_non_review_maintainer_only_actions_still_route_to_maintainer_request(self) -> None:
        maintainer_only_messages = [
            "can someone approve CI? https://github.com/BerriAI/litellm/pull/57244",
            "ready to merge when you have a minute https://github.com/BerriAI/litellm/pull/57244",
            "can a maintainer approve CI / merge this? https://github.com/BerriAI/litellm/pull/57244",
        ]
        for text in maintainer_only_messages:
            with self.subTest(text=text):
                msg = {
                    "id": "800000000000000574",
                    "channel_id": "111111111111111111",
                    "author": {"id": "200000000000000001", "username": "contributor", "bot": False},
                    "content": text,
                }
                plan = plan_review_request(_make_config(self.db_path, review_classify=False), msg)
                self.assertEqual(plan.intent, "maintainer_request")
                self.assertEqual(list(plan.pr_numbers), [57244])
                self.assertFalse(should_override_maintainer_request_to_review(text))

    def test_existing_convo_evals_suite_still_passes(self) -> None:
        summary = run_convo_evals(load_convo_cases(), live=False)
        self.assertEqual(summary["passed"], summary["total"], json.dumps(summary, indent=2))


class RecheckNewPRInThreadAndEarlyExitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp.name, "recheck_thread.db")
        self.store = Store(self.db_path)
        self.config = _make_config(self.db_path, review_classify=False)
        review_job.reset_plan_dedupe_for_tests()

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def test_bare_new_pr_link_in_existing_thread_runs_review_session_and_posts_in_thread(self) -> None:
        """Regression for trace a21124410a79a5e74840f99b21edcf30: bare PR #59467 link in thread 1583132573263986688."""
        thread_id = "1583132573263986688"
        parent_channel_id = "111111111111111111"
        self.store.save_review_thread(
            repository="BerriAI/litellm",
            number=51231,
            channel_id=parent_channel_id,
            message_id="1583132573263986600",
            thread_id=thread_id,
            created_at=datetime.now(UTC).isoformat(),
        )

        msg = {
            "id": "1583132573263999999",
            "channel_id": thread_id,
            "author": {"id": "200000000000000001", "username": "contributor", "bot": False},
            "content": "https://github.com/BerriAI/litellm/pull/59467",
        }

        fake_session_result = types.SimpleNamespace(
            posted_message_ids=("920000000000059467",),
            findings=(),
            bullets=(),
            reply={"verdict": "looks good", "findings": []},
            exhausted="",
            verdict_posted=True,
            incomplete=False,
            verdict="looks good",
            ready=True,
            head_sha="b" * 40,
            posted_body="Looks good.",
            pr_title="feat: new PR 59467",
            files=[],
            model_used="anthropic/claude-opus-5-5",
            snapshot=Snapshot(
                number=59467,
                title="feat: new PR 59467",
                head_sha="b" * 40,
                draft=False,
                merged=False,
                state="open",
                mergeable=True,
                mergeable_state="clean",
                author_login="contributor",
                author_id="1",
            ),
            text="Looks good.",
        )

        with (
            mock.patch.object(review_job, "_ack"),
            mock.patch.object(review_job, "fetch_recent_messages", return_value=[]),
            mock.patch.object(review_job, "run_review_session", return_value=fake_session_result) as mock_session,
        ):
            review_job.handle_thread_message(self.config, self.store, msg)

        mock_session.assert_called_once()
        call_args = mock_session.call_args.args
        self.assertEqual(call_args[2], 59467)
        self.assertEqual(call_args[3], thread_id)
        saved_59467 = self.store.review_thread("BerriAI/litellm", 59467)
        self.assertIsNotNone(saved_59467)
        self.assertEqual(saved_59467["thread_id"], thread_id)
        self.assertIsNotNone(saved_59467["last_reviewed_at"])

    def test_perform_review_thread_resolution_error_logs_and_sets_skip_reason_on_span(self) -> None:
        span = _RecordingSpan()
        with (
            mock.patch.object(tracing, "current_agent_name", return_value=tracing.AGENT_PR_REVIEW),
            mock.patch.object(tracing, "current_span", return_value=span),
            self.assertLogs(level="INFO") as captured_logs,
        ):
            outcome = review_job.perform_review(self.config, self.store, 59467, source="recheck")

        self.assertEqual(outcome["status"], "error")
        self.assertEqual(outcome["skip_reason"], "thread_resolution_failed")
        self.assertEqual(span.attributes.get("review.skip_reason"), "thread_resolution_failed")
        self.assertEqual(span.attributes.get("review.status"), "error")
        self.assertTrue(
            any("could not resolve thread" in line for line in captured_logs.output),
            f"Expected structured thread resolution log, got: {captured_logs.output}",
        )

    def test_perform_review_session_exception_sets_skip_reason_on_span(self) -> None:
        span = _RecordingSpan()
        with (
            mock.patch.object(tracing, "current_agent_name", return_value=tracing.AGENT_PR_REVIEW),
            mock.patch.object(tracing, "current_span", return_value=span),
            mock.patch.object(review_job, "fetch_recent_messages", return_value=[]),
            mock.patch.object(review_job, "run_review_session", side_effect=RuntimeError("boom")),
        ):
            outcome = review_job.perform_review(
                self.config,
                self.store,
                59468,
                source="recheck",
                thread_id_override="1583132573263986688",
                channel_id="111111111111111111",
                message_id="1583132573263999998",
            )

        self.assertEqual(outcome["status"], "error")
        self.assertEqual(outcome["skip_reason"], "review_session_error")
        self.assertEqual(span.attributes.get("review.skip_reason"), "review_session_error")
        self.assertEqual(span.attributes.get("review.status"), "error")

    def test_already_rechecked_early_return_sets_skip_reason_on_span(self) -> None:
        thread_id = "1583132573263986689"
        self.store.save_review_thread(
            repository="BerriAI/litellm",
            number=59469,
            channel_id="111111111111111111",
            message_id="1583132573263986601",
            thread_id=thread_id,
            created_at=datetime.now(UTC).isoformat(),
        )
        self.store.mark_review_done(
            "BerriAI/litellm",
            59469,
            datetime.now(UTC).isoformat(),
            "c" * 40,
            raised_issues=[{"id": 1, "path": "a.py", "line": 10, "summary": "fix null check"}],
            verdict="needs work",
        )
        records = self.store.review_threads_by_discord(thread_id)
        span = _RecordingSpan()
        msg = {
            "id": "1583132573263999997",
            "channel_id": thread_id,
            "author": {"id": "200000000000000001", "username": "contributor", "bot": False},
            "content": "please recheck",
        }
        with (
            mock.patch.object(tracing, "current_span", return_value=span),
            mock.patch.object(review_job, "_ack"),
            mock.patch.object(
                review_recheck,
                "recheck_pr_issues",
                return_value={"ok": True, "posted": False, "skipped": "already_rechecked", "number": 59469},
            ),
            mock.patch.object(review_job, "perform_review") as mock_perform,
            self.assertLogs(level="INFO") as captured_logs,
        ):
            review_job._handle_thread_message_body(self.config, self.store, msg, thread_id, records, [59469])

        mock_perform.assert_not_called()
        self.assertEqual(span.attributes.get("review.skip_reason"), "already_rechecked")
        self.assertTrue(
            any("already rechecked at head SHA" in line for line in captured_logs.output),
            f"Expected already_rechecked skip log, got: {captured_logs.output}",
        )


if __name__ == "__main__":
    unittest.main()
