"""Offline, mock-only regression tests for post-deploy fixes and self-improvement loop closure.

Covers:
1. Lesson A/B judge robustness: max_tokens=1000, end-of-user-message JSON directive,
   finish_reason=length truncation detection, prose-truncated retry without guessing from
   prose sentiment, tolerant JSON fallback (fenced, truncated, unescaped quotes, scores),
   secret-redacted snippet logging, no partial A/B state on abort/truncation, daily failure cap.
2. Skeptic pass markdown/label stripping (`**NONE.**`, `**Verdict: NONE.**`, no-concrete-issue
   prose) while preserving real concerns and the changed-line gate.
3. Self-improvement loop closure: automatic production judge calibration (completed Lens runs
   + verified human maintainer PR comments, never merge status), default-on auto-promotion with
   LESSON_AUTO_PROMOTE=false kill switch, active lesson auto-retirement on regressions, and
   feedback signal collection pipeline fixes without lowering signal thresholds.
4. Per-review asynchronous trace judge: evaluates production PR reviews and rechecks, flags
   non-code CI/workflow-approval noise, attaches feedback natively to Lens traces via
   PUT /lens/feedback + local SQLite backup, feeds repeated findings into the lesson distiller
   as source="judge" signals, skips eval/A-B/dry/recursive runs, and never blocks or breaks reviews.
"""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import types
import unittest
import urllib.error
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock
from unittest.mock import patch

from aria.core.config import Config
from aria.core.schedule import UTC, iso
from aria.core.store import Store
from aria.pr_review import (
    lesson_ab_job,
    lesson_distiller,
    review_agent,
    review_feedback,
)

REPO = "example-org/example-repo"


def _cfg(**overrides) -> Config:
    base = dict(
        discord_token="discord-test-token",
        discord_application_id="111111111111111111",
        discord_public_key="",
        discord_guild_id="999999999999999999",
        contributions_channel_id="222222222222222222",
        announcements_channel_id="333333333333333333",
        github_repository=REPO,
        github_token="ghp_testtoken",
        pr_review_enabled=True,
        review_model="anthropic/claude-opus-5-5",
        review_fallback_model="anthropic/claude-sonnet-5-5",
        review_max_cost_usd=1.0,
        maintainer_logins=("maint-alpha", "maint-beta"),
    )
    base.update(overrides)
    return Config(**base)


class _FakeHTTPResponse:
    def __init__(self, payload: object, status: int = 200) -> None:
        self._body = json.dumps(payload).encode("utf-8")
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


class JudgeRobustnessTests(unittest.TestCase):
    """Item 1: Judge truncation, prose replies, tolerant parsing, and no partial state."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.cfg = _cfg(roles_db_path=str(Path(self._tmp.name) / "roles.db"))
        self.store = Store(self.cfg.roles_db_path)
        lesson_ab_job._release_ab_slot()
        lesson_ab_job.clear_ab_yield()

    def tearDown(self) -> None:
        lesson_ab_job._release_ab_slot()
        lesson_ab_job.clear_ab_yield()
        self._tmp.cleanup()

    def _sample_case(self, cid: str = "case-alpha") -> dict:
        return {
            "id": cid,
            "messages": [{"role": "user", "content": json.dumps({"repository": REPO, "pr_number": 91001})}],
            "expected": "Must: return looks good when diff is clean. Must-NOT: fabricate findings.",
            "included": True,
        }

    def _sample_result(self) -> dict:
        return {
            "verdict": "looks good",
            "code_verdict": "looks good",
            "reply": "looks good",
            "output": "looks good",
            "findings": [],
        }

    def test_prose_truncated_finish_reason_length_retries_and_succeeds(self) -> None:
        """Exact production shape: prose cut off at finish_reason='length' retries once and succeeds."""
        calls: list[dict] = []
        prose_truncated = (
            'The rubric targets an empty-review defect: a "needs work" verdict with no '
            'code-grounded findings. The agent gave "looks good" and verified the diff. '
            "Checking the remaining invariants: token sk-ant-secret12345678901234567890 "
            "must not leak and every Must requirement is"
        )

        def fake_completion(**kwargs):
            calls.append(dict(kwargs))
            if len(calls) == 1:
                return {
                    "choices": [{
                        "finish_reason": "length",
                        "message": {"content": prose_truncated},
                    }],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 300},
                }
            return {
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"content": '{"passed": true, "reason": "Clean verdict satisfies rubric."}'},
                }],
                "usage": {"prompt_tokens": 240, "completion_tokens": 25},
            }

        fake_litellm = types.SimpleNamespace(completion=fake_completion)
        with (
            mock.patch.dict(sys.modules, {"litellm": fake_litellm}),
            mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-ant-mock-only"}, clear=False),
            self.assertLogs("aria.pr_review.lesson_ab_job", level="WARNING") as logs,
        ):
            passed, reason, _cost = lesson_ab_job.judge_ab_result(
                self._sample_case(),
                self._sample_result(),
                config=self.cfg,
            )

        self.assertTrue(passed)
        self.assertIn("Clean verdict", reason)
        self.assertEqual(len(calls), 2)
        # Judge output limit raised well above 300 (default 1000)
        self.assertGreaterEqual(calls[0]["max_tokens"], 800)
        self.assertEqual(calls[0]["max_tokens"], lesson_ab_job.DEFAULT_JUDGE_MAX_TOKENS)
        # JSON-only instruction present at the end of user message too
        def _msg_text(content):
            if isinstance(content, list):
                return "".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
            return str(content or "")

        first_user_msg = _msg_text(calls[0]["messages"][1]["content"])
        self.assertIn("=== OUTPUT FORMAT ===", first_user_msg)
        self.assertIn('{"passed": true|false', first_user_msg)
        # Retry explicitly mentions truncation / finish_reason=length and raw JSON only
        retry_user_msg = _msg_text(calls[1]["messages"][1]["content"])
        self.assertIn("finish_reason=length", retry_user_msg)
        self.assertIn("ONLY", retry_user_msg)
        # Logs include finish_reason=length and sanitized snippet (secret redacted!)
        joined_logs = "\n".join(logs.output)
        self.assertIn("finish_reason=length", joined_logs)
        self.assertNotIn("sk-ant-secret12345678901234567890", joined_logs)

    def test_prose_only_both_attempts_does_not_guess_from_sentiment(self) -> None:
        """If both attempts return prose (even positive prose), abort instead of guessing."""
        prose_calls = 0

        def prose_judge(_sys: str, _user: str, _model: str):
            nonlocal prose_calls
            prose_calls += 1
            return {
                "content": (
                    "The agent's reply looks good and clearly passed every requirement. "
                    "No Must-NOT prohibitions were violated."
                ),
                "finish_reason": "length" if prose_calls == 1 else "stop",
            }

        with (
            self.assertLogs("aria.pr_review.lesson_ab_job", level="WARNING") as logs,
            self.assertRaises(lesson_ab_job.JudgeUnavailableError),
        ):
            lesson_ab_job.judge_ab_result(
                self._sample_case(),
                self._sample_result(),
                config=self.cfg,
                llm_complete=prose_judge,
            )

        self.assertEqual(prose_calls, 2)
        joined = "\n".join(logs.output)
        self.assertIn("finish_reason1=length", joined)
        self.assertIn("finish_reason2=stop", joined)

    def test_tolerant_parser_handles_fenced_truncated_and_unescaped_quotes(self) -> None:
        """Tolerant parser extracts passed + scores from fenced, truncated, and unescaped-quote JSON."""
        # 1. Clean fenced JSON (succeeds in 1 call without extra retry)
        fenced_calls = 0

        def fenced_judge(_s: str, _u: str, _m: str) -> str:
            nonlocal fenced_calls
            fenced_calls += 1
            return '```json\n{"passed": true, "score": 1.0, "reason": "all good"}\n```'

        passed, reason, _ = lesson_ab_job.judge_ab_result(
            self._sample_case("c-fence"),
            self._sample_result(),
            config=self.cfg,
            llm_complete=fenced_judge,
        )
        self.assertTrue(passed)
        self.assertEqual(fenced_calls, 1)
        self.assertIn("all good", reason)

        # 2. Unclosed fenced + truncated JSON must NOT be guessed (returns None so caller retries/aborts)
        unclosed_trunc = '```json\n{"passed": false, "score": 0.25, "scores": {"citation": 0.0, "tone": 1.0}, "reason": "missed null check in'
        parsed_trunc = lesson_ab_job.parse_judge_verdict_tolerant(unclosed_trunc)
        self.assertIsNone(parsed_trunc)

        # 3. Unescaped quotes inside reason
        unescaped = '{"passed": true, "scores": {"rubric": 1.0}, "reason": "Agent said "looks good" and met every Must"}'
        parsed_q = lesson_ab_job.parse_judge_verdict_tolerant(unescaped)
        self.assertIsNotNone(parsed_q)
        self.assertTrue(parsed_q["passed"])
        self.assertEqual(parsed_q["scores"]["rubric"], 1.0)
        self.assertIn("looks good", parsed_q["reason"])

        # 4. End-to-end judge_ab_result recovers unescaped-quote JSON after retry
        q_calls = 0

        def unescaped_judge(_s: str, _u: str, _m: str) -> str:
            nonlocal q_calls
            q_calls += 1
            return unescaped

        with self.assertLogs("aria.pr_review.lesson_ab_job", level="WARNING"):
            ok, rsn, _ = lesson_ab_job.judge_ab_result(
                self._sample_case("c-quotes"),
                self._sample_result(),
                config=self.cfg,
                llm_complete=unescaped_judge,
            )
        self.assertTrue(ok)
        self.assertEqual(q_calls, 2)
        self.assertIn("looks good", rsn)

        # 5. Truncated mid-"passed" token MUST NOT guess
        self.assertIsNone(lesson_ab_job.parse_judge_verdict_tolerant('{"passed": tr'))
        # 6. Prose + embedded fenced JSON must NOT be guessed (only pure optional-fence JSON object allowed)
        prose_fenced = 'Checking rubric:\n```json\n{"passed": false, "reason": "wrong verdict"}\n```'
        self.assertIsNone(lesson_ab_job.parse_judge_verdict_tolerant(prose_fenced))

    def test_abort_and_budget_truncation_leave_no_partial_state_and_hit_daily_failure_cap(self) -> None:
        """Aborted or incomplete A/B runs never save partial state and stop after daily failure limit."""
        seeded = lesson_distiller.seed_candidate_lessons(self.store)
        lesson_id = seeded[0]["id"]
        cases = [
            {
                "id": f"c-partial-{i}",
                "messages": [{"role": "user", "content": json.dumps({"repository": REPO, "pr_number": 91100 + i})}],
                "expected": "Must: verdict looks good.",
                "included": True,
            }
            for i in range(4)
        ]

        # Abort on case 2 after case 1 completed -> zero partial state on lesson row
        call_n = {"n": 0}

        def flaky_judge(_s: str, user_msg: str, _m: str) -> str:
            call_n["n"] += 1
            if "c-partial-0" in user_msg:
                return '{"passed": true, "reason": "ok"}'
            return "pure prose with no json verdict at all"

        t0 = datetime(2026, 12, 9, 8, 0, 0, tzinfo=UTC)
        with mock.patch.dict(os.environ, {"LESSON_AB_DAILY_MAX_COST_USD": "8.0"}, clear=False):
            r1 = lesson_ab_job.run_scheduled_lesson_ab(
                self.cfg,
                self.store,
                lesson_id=lesson_id,
                cases=cases,
                eval_fn=lambda _p: {**self._sample_result(), "cost_usd": 0.15},
                llm_judge=flaky_judge,
                eval_in_progress_fn=lambda: False,
                now=t0,
            )
            self.assertEqual(r1["reason"], "judge_unavailable")
            row_after_abort = self.store.get_lesson(lesson_id)
            self.assertFalse(row_after_abort["eval_baseline"])
            self.assertFalse(row_after_abort["eval_candidate"])

            # Fail 2 more times after backoff (3 failures total today) -> 4th blocked before spending!
            r2 = lesson_ab_job.run_scheduled_lesson_ab(
                self.cfg,
                self.store,
                lesson_id=lesson_id,
                cases=cases,
                eval_fn=lambda _p: {**self._sample_result(), "cost_usd": 0.15},
                llm_judge=flaky_judge,
                eval_in_progress_fn=lambda: False,
                now=t0 + timedelta(hours=1, minutes=5),
            )
            self.assertEqual(r2["reason"], "judge_unavailable")

            r3 = lesson_ab_job.run_scheduled_lesson_ab(
                self.cfg,
                self.store,
                lesson_id=lesson_id,
                cases=cases,
                eval_fn=lambda _p: {**self._sample_result(), "cost_usd": 0.15},
                llm_judge=flaky_judge,
                eval_in_progress_fn=lambda: False,
                now=t0 + timedelta(hours=3, minutes=10),
            )
            self.assertEqual(r3["reason"], "judge_unavailable")

            r4 = lesson_ab_job.run_scheduled_lesson_ab(
                self.cfg,
                self.store,
                lesson_id=lesson_id,
                cases=cases,
                eval_fn=lambda _p: {**self._sample_result(), "cost_usd": 0.15},
                llm_judge=flaky_judge,
                eval_in_progress_fn=lambda: False,
                now=t0 + timedelta(hours=8),
            )
            self.assertEqual(r4["reason"], "daily_failure_limit_reached")
            self.assertEqual(r4["cost_usd"], 0.0)
            # Still well under the $8 daily cap!
            self.assertLess(r4["daily_spend"]["total_usd"], 3.0)

        # Budget-truncated run completing only 1 of 4 cases also leaves NO partial state
        t_next_day = datetime(2026, 12, 10, 8, 0, 0, tzinfo=UTC)
        r_trunc = lesson_ab_job.run_scheduled_lesson_ab(
            self.cfg,
            self.store,
            lesson_id=lesson_id,
            cases=cases,
            eval_fn=lambda _p: {**self._sample_result(), "cost_usd": 0.30},
            grader=lambda _c, _r: True,
            max_total_cost_usd=1.25,
            eval_in_progress_fn=lambda: False,
            now=t_next_day,
        )
        self.assertEqual(r_trunc["reason"], "insufficient_completed_cases")
        row_after_trunc = self.store.get_lesson(lesson_id)
        self.assertFalse(row_after_trunc["eval_baseline"])
        self.assertFalse(row_after_trunc["eval_candidate"])


class SkepticPassNoneDetectionTests(unittest.TestCase):
    """Item 2: Skeptic pass strips markdown/labels and ignores no-concrete-issue replies."""

    def _ctx_and_files(self, reply_text: str):
        patch = (
            "@@ -10,3 +10,4 @@ def compute(budget, current):\n"
            "     if budget <= 0:\n"
            "         return 0\n"
            "+    remaining = max(0, budget - current)\n"
            "     return remaining\n"
        )
        files = [{"filename": "src/service.py", "status": "modified", "patch": patch}]
        head_files = {
            "src/service.py": "\n".join(
                [f"# line {i}" for i in range(1, 10)]
                + [
                    "def compute(budget, current):",
                    "    if budget <= 0:",
                    "        return 0",
                    "    remaining = max(0, budget - current)",
                    "    return remaining",
                ]
            )
        }
        ctx = review_agent.ReviewContext(
            config=_cfg(),
            store=None,
            number=91200,
            thread_id="555555555555555555",
            snapshot=types.SimpleNamespace(title="Clamp remaining budget"),
            read_diff_paths={"src/service.py"},
            skeptic_complete_fn=lambda _msgs: reply_text,
        )
        return ctx, files, head_files

    def test_markdown_and_labeled_none_replies_are_ignored_even_when_citing_changed_line(self) -> None:
        none_variants = [
            "**NONE.**",
            "**Verdict: NONE.**",
            "**Verdict: NONE.** Checked `src/service.py:13` (`remaining = max(0, budget - current)`) and every trace holds.",
            "### Final Verdict\n**NONE**",
            "`NONE`",
            "Answer: **NONE** — checked `src/service.py:13`.",
            "Checked `src/service.py:13` with budget=100, current=80 -> remaining=20.\n\n**Verdict: NONE.**",
            "Traced `src/service.py:13` (`remaining = max(0, budget - current)`): no concrete issue found, all invariants hold.",
        ]
        for variant in none_variants:
            with self.subTest(variant=variant[:45]):
                ctx, files, head_files = self._ctx_and_files(variant)
                concern = review_agent._run_skeptic_pass(ctx, files, head_files)
                self.assertIsNone(concern, f"Expected None for skeptic reply: {variant!r}")

    def test_real_concern_citing_changed_line_reopens_and_unchanged_line_still_blocked(self) -> None:
        # 1. Real concern citing changed '+' line 12 (even mentioning Python None!)
        real_concern = (
            "`src/service.py:12`: when `current` is None, `budget - current` raises TypeError "
            "before `max(0, ...)` runs."
        )
        ctx, files, head_files = self._ctx_and_files(real_concern)
        concern = review_agent._run_skeptic_pass(ctx, files, head_files)
        self.assertIsNotNone(concern)
        self.assertTrue(review_agent._skeptic_concern_targets_changed_line(concern, files))

        # 2. Pivot from "no issue" into concrete violation still reopens
        pivot_concern = (
            "No concrete issue for positive ints, however `src/service.py:12` fails when "
            "`current` is None and raises TypeError."
        )
        ctx2, files2, head_files2 = self._ctx_and_files(pivot_concern)
        concern2 = review_agent._run_skeptic_pass(ctx2, files2, head_files2)
        self.assertIsNotNone(concern2)
        self.assertTrue(review_agent._skeptic_concern_targets_changed_line(concern2, files2))

        # 3. Unchanged line (line 11 is context, not '+') remains blocked by changed-line gate
        unchanged_concern = "`src/service.py:11`: `budget <= 0` does not reject NaN."
        ctx3, files3, head_files3 = self._ctx_and_files(unchanged_concern)
        concern3 = review_agent._run_skeptic_pass(ctx3, files3, head_files3)
        self.assertIsNotNone(concern3)
        self.assertFalse(review_agent._skeptic_concern_targets_changed_line(concern3, files3))


class SelfImprovementLoopClosureTests(unittest.TestCase):
    """Item 3: Production calibration, default-on auto-promotion, auto-retirement, and signal pipeline."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.cfg = _cfg(roles_db_path=str(Path(self._tmp.name) / "roles.db"))
        self.store = Store(self.cfg.roles_db_path)
        lesson_ab_job._release_ab_slot()
        lesson_ab_job.clear_ab_yield()

    def tearDown(self) -> None:
        lesson_ab_job._release_ab_slot()
        lesson_ab_job.clear_ab_yield()
        self._tmp.cleanup()

    def test_auto_promote_default_on_with_kill_switch_and_never_when_uncalibrated(self) -> None:
        """Auto-promotion is ON by default once calibrated, OFF when LESSON_AUTO_PROMOTE=false, never when uncalibrated."""
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LESSON_AUTO_PROMOTE", None)
            self.assertTrue(lesson_ab_job.lesson_auto_promote_enabled())
        with mock.patch.dict(os.environ, {"LESSON_AUTO_PROMOTE": "false"}, clear=False):
            self.assertFalse(lesson_ab_job.lesson_auto_promote_enabled())
        with mock.patch.dict(os.environ, {"LESSON_AUTO_PROMOTE": "0"}, clear=False):
            self.assertFalse(lesson_ab_job.lesson_auto_promote_enabled())

        seeded = lesson_distiller.seed_candidate_lessons(self.store)
        lesson_id = seeded[0]["id"]
        cases = [{"id": f"ap-{i}", "input": {"pr_number": 92000 + i}} for i in range(4)]
        now = datetime(2026, 12, 9, 12, 0, 0, tzinfo=UTC)

        # Uncalibrated -> A/B passes but MUST NOT auto-promote even with LESSON_AUTO_PROMOTE unset!
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LESSON_AUTO_PROMOTE", None)
            ab_res = lesson_ab_job.run_scheduled_lesson_ab(
                self.cfg,
                self.store,
                lesson_id=lesson_id,
                cases=cases,
                eval_fn=lambda p: {"passed": (lesson_id in (p.get("active_lesson_ids") or [])) or p["pr_numbers"][0] != 92003},
                eval_in_progress_fn=lambda: False,
                now=now,
            )
        self.assertTrue(ab_res["eligible"])
        self.assertFalse(ab_res["auto_promoted"])
        self.assertEqual(self.store.get_lesson(lesson_id)["status"], "candidate")

        # Now run automatic production calibration from completed Lens eval runs -> promotes ready candidate!
        ds_cases = [
            {"id": f"eval-{i:02d}", "messages": [{"role": "user", "content": f"Review PR #{93000 + i}"}], "expected": "Must: looks good"}
            for i in range(20)
        ]
        run_results = [
            {
                "case_id": f"eval-{i:02d}",
                "passed": (i % 2 == 0),
                "trials": [{
                    "trial": 1,
                    "output": "looks good" if (i % 2 == 0) else "needs work\n- src/a.py:1 bug",
                }],
            }
            for i in range(20)
        ]
        by_cid = {r["case_id"]: r for r in run_results}

        def fake_opener(req, timeout=None):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            if "/lens/admin/datasets/" in url and "/runs" not in url:
                return _FakeHTTPResponse({"id": "ds-eval", "revision": 1, "cases": ds_cases})
            if "/lens/evals/runs?" in url:
                return _FakeHTTPResponse([{"id": "run-101", "status": "completed"}])
            if url.endswith("/lens/evals/runs/run-101/cases"):
                return _FakeHTTPResponse([{"case_id": r["case_id"], "passed": r["passed"]} for r in run_results])
            if "/lens/evals/runs/run-101/cases/" in url:
                cid = url.rsplit("/", 1)[-1]
                return _FakeHTTPResponse(by_cid[cid])
            return _FakeHTTPResponse({"id": "ds-train", "revision": 1, "cases": []})

        def mock_cal_judge(_sys: str, user_msg: str, _model: str) -> str:
            agent_part = user_msg.split("=== AGENT OUTPUT ===", 1)[-1]
            return json.dumps({"passed": "needs work" not in agent_part, "reason": "matches"})

        with (
            mock.patch.dict(os.environ, {"LENS_URL": "https://lens.mock", "LENS_ADMIN_TOKEN": "tok"}, clear=False),
            self.assertLogs("aria.pr_review.lesson_ab_job", level="INFO") as logs,
        ):
            os.environ.pop("LESSON_AUTO_PROMOTE", None)
            cal_res = lesson_ab_job.run_scheduled_judge_calibration(
                self.cfg,
                self.store,
                llm_judge=mock_cal_judge,
                opener=fake_opener,
                eval_in_progress_fn=lambda: False,
                now=now + timedelta(minutes=5),
            )

        self.assertTrue(cal_res["ok"])
        self.assertTrue(cal_res["calibrated"])
        self.assertEqual(cal_res["sample_size"], 20)
        self.assertGreaterEqual(cal_res["agreement_rate"], 0.80)
        self.assertIn(lesson_id, cal_res["promoted_ids"])
        self.assertEqual(self.store.get_lesson(lesson_id)["status"], "active")
        self.assertTrue(any("Lesson auto-promoted" in m for m in logs.output))

    def test_calibration_from_human_pr_comments_ignores_merge_status_and_strips_labels(self) -> None:
        """Human PR comment calibration uses human outcomes only, rejects merge status, and never leaks outcome tags."""
        now = datetime(2026, 12, 9, 13, 0, 0, tzinfo=UTC)
        # Enqueue 20 human maintainer PR comment outcomes + 6 merge-status-only rows (must be ignored!)
        for i in range(20):
            is_confirmed = (i % 2 == 0)
            outcome_tag = "human_confirmed" if is_confirmed else "human_disputed"
            aria_verdict = "looks good" if is_confirmed else "needs work"
            comment_body = (
                "human reviewer approved (maint-alpha)\n- maint-alpha: LGTM, clean fix"
                if is_confirmed
                else "- maint-beta: false positive, this path is safe and already guarded"
            )
            case = {
                "id": f"hum-cal-{i:02d}",
                "messages": [{"role": "user", "content": f"PR #{94000 + i} review"}],
                "expected": (
                    f"[source: outcome-auto outcome={outcome_tag} verdict={aria_verdict} pr_author=contrib-{i} "
                    f"maintainer={'maint-alpha' if is_confirmed else 'maint-beta'} assoc=MEMBER]\n"
                    f"Aria posted verdict: {aria_verdict}\n"
                    f"Observed outcome: {outcome_tag}\n"
                    f"{comment_body}"
                ),
            }
            self.store.enqueue_feedback_case(
                f"k-hum-{i}",
                pr_number=94000 + i,
                kind="pr_review",
                case_json=json.dumps(case),
                source="outcome-auto",
                maintainer="outcome-auto",
                created_at=iso(now),
            )

        # Merge-status-only outcomes MUST be rejected from calibration!
        for j in range(6):
            merge_case = {
                "id": f"merge-only-{j}",
                "messages": [{"role": "user", "content": f"PR #{94100 + j}"}],
                "expected": (
                    f"[source: outcome-auto outcome=merged_clean verdict=looks good pr_author=contrib-{j}]\n"
                    "Aria posted verdict: looks good\n"
                    "Observed outcome: merged_clean\n"
                    "PR merged cleanly"
                ),
            }
            self.store.enqueue_feedback_case(
                f"k-merge-{j}",
                pr_number=94100 + j,
                kind="pr_review",
                case_json=json.dumps(merge_case),
                source="outcome-auto",
                maintainer="outcome-auto",
                created_at=iso(now),
            )

        records = lesson_ab_job._build_calibration_records_from_human_outcomes(
            self.store,
            config=self.cfg,
            lens_url="",
            admin_token="",
        )
        self.assertEqual(len(records), 20)
        for rec in records:
            rubric = rec["case"]["expected"]
            # Ground-truth outcome labels MUST NOT leak into the rubric shown to the judge!
            self.assertNotIn("human_confirmed", rubric.lower())
            self.assertNotIn("human_disputed", rubric.lower())
            self.assertNotIn("outcome=", rubric.lower())

        def mock_judge(_sys: str, user_msg: str, _model: str) -> str:
            # Judge decides based on maintainer comment vs agent verdict (no leaked tags)
            is_fp = "false positive" in user_msg.lower()
            return json.dumps({"passed": not is_fp, "reason": "matches maintainer comment"})

        # Calibration respects eval_in_progress priority first
        skipped_eval = lesson_ab_job.run_scheduled_judge_calibration(
            self.cfg,
            self.store,
            records=records,
            source="human_pr_comments",
            llm_judge=mock_judge,
            eval_in_progress_fn=lambda: True,
            now=now,
        )
        self.assertTrue(skipped_eval["skipped"])
        self.assertEqual(skipped_eval["reason"], "eval_in_progress")

        # When idle, calibration runs and persists calibrated=True
        cal_res = lesson_ab_job.run_scheduled_judge_calibration(
            self.cfg,
            self.store,
            records=records,
            source="human_pr_comments",
            llm_judge=mock_judge,
            eval_in_progress_fn=lambda: False,
            now=now,
        )
        self.assertTrue(cal_res["calibrated"])
        self.assertEqual(cal_res["sample_size"], 20)
        self.assertEqual(cal_res["agreement_rate"], 1.0)
        persisted = lesson_ab_job.get_judge_calibration_status(self.store)
        self.assertTrue(persisted["calibrated"])
        self.assertEqual(persisted["source"], "human_pr_comments")

    def test_active_lesson_auto_retires_on_pr_regressions_and_eval_regressions(self) -> None:
        """Active lessons auto-retire cleanly on later PR outcome regressions or eval regressions."""
        now = datetime(2026, 12, 9, 14, 0, 0, tzinfo=UTC)
        # 1. Active lesson retired by >=2 post-promotion maintainer-verified PR regressions (NOT merge status)
        self.store.create_lesson(
            lesson_id="lsn-active-pr-reg",
            scope="review",
            path_glob="",
            rule="Always flag missing retries on external calls.",
            evidence=[{"author": "maint-alpha", "source": "slash_feedback", "ref": "PR #90001"}],
            status="active",
            created_at=iso(now - timedelta(days=1)),
        )
        lesson_distiller.record_injected_lessons_for_pr(self.store, REPO, 95001, ["lsn-active-pr-reg"], now=now)
        lesson_distiller.record_injected_lessons_for_pr(self.store, REPO, 95002, ["lsn-active-pr-reg"], now=now)

        # Merge-only outcome does NOT count as regression
        no_ret = lesson_distiller.record_active_lesson_regression_evidence(
            self.store,
            repository=REPO,
            pr_number=95001,
            outcome="merged_after_fix",
            label="false_positive",
            author="maint-alpha",
            now=now,
        )
        self.assertEqual(no_ret, [])

        # First human_disputed regression -> tracked, not retired yet
        r1 = lesson_distiller.record_active_lesson_regression_evidence(
            self.store,
            repository=REPO,
            pr_number=95001,
            outcome="human_disputed",
            label="false_positive",
            author="maint-alpha",
            feedback_text="not a bug here",
            now=now,
        )
        self.assertEqual(r1, [])
        self.assertEqual(self.store.get_lesson("lsn-active-pr-reg")["status"], "active")

        # Second distinct PR human_disputed regression -> auto-retired with clear log!
        with self.assertLogs("aria.pr_review.lesson_distiller", level="WARNING") as logs:
            r2 = lesson_distiller.record_active_lesson_regression_evidence(
                self.store,
                repository=REPO,
                pr_number=95002,
                outcome="human_disputed",
                label="false_positive",
                author="maint-beta",
                feedback_text="also fine without retries",
                now=now + timedelta(minutes=5),
            )
        self.assertEqual([r["id"] for r in r2], ["lsn-active-pr-reg"])
        retired_row = self.store.get_lesson("lsn-active-pr-reg")
        self.assertEqual(retired_row["status"], "retired")
        self.assertTrue(any("Lesson auto-retired" in m for m in logs.output))

        # 2. Eval-based regression auto-retires active lesson
        self.store.create_lesson(
            lesson_id="lsn-active-eval-reg",
            scope="review",
            path_glob="",
            rule="Strict check that later regresses held-out eval.",
            evidence=[{"author": "maint-alpha", "source": "slash_feedback", "ref": "PR #90002"}],
            status="active",
            created_at=iso(now),
        )
        with self.assertLogs("aria.pr_review.lesson_ab_job", level="WARNING") as eval_logs:
            ev_res = lesson_ab_job.evaluate_active_lesson_retirement(
                self.store,
                "lsn-active-eval-reg",
                with_lesson_results={"e1": True, "e2": False, "e3": True},
                without_lesson_results={"e1": True, "e2": True, "e3": True},
                now=now,
            )
        self.assertTrue(ev_res["retired"])
        self.assertEqual(ev_res["regressed_cases"], ["e2"])
        self.assertEqual(self.store.get_lesson("lsn-active-eval-reg")["status"], "retired")
        self.assertTrue(any("Lesson auto-retired (eval regression)" in m for m in eval_logs.output))

    def test_feedback_signal_collection_pipeline_fixes_preserve_thresholds(self) -> None:
        """Fixes for missing signals: config forwarded on flush, org OWNER/MEMBER, inline PR comments,
        uncached Discord replies, and automatic 24h backfill — while keeping >=3 signals / >=2 authors."""
        now = datetime(2026, 12, 9, 15, 0, 0, tzinfo=UTC)

        # 1. Org MEMBER maintainer in outcome-auto with "- login:" format (empty MAINTAINER_GITHUB_LOGINS!)
        cfg_empty_maint = _cfg(maintainer_logins=(), roles_db_path=self.cfg.roles_db_path)
        self.assertTrue(
            lesson_distiller.is_maintainer_login(
                "org-maintainer-1",
                config=cfg_empty_maint,
                pr_author="contributor-x",
                author_association="MEMBER",
            )
        )
        self.assertFalse(
            lesson_distiller.is_maintainer_login(
                "contributor-x",
                config=cfg_empty_maint,
                pr_author="contributor-x",
                author_association="MEMBER",
            )
        )
        outcome_case = {
            "id": "sig-outcome-1",
            "messages": [{"role": "user", "content": "Review PR #96001"}],
            "expected": (
                "[source: outcome-auto outcome=human_disputed verdict=needs work pr_author=contrib-1 "
                "maintainer=org-maint-1 assoc=MEMBER]\n"
                "Aria posted verdict: needs work\n"
                "- org-maint-1: This helper intentionally returns None on cache miss."
            ),
        }
        sig = lesson_distiller.signal_from_queue_row(
            {
                "dedupe_key": "k-out-1",
                "pr_number": 96001,
                "kind": "pr_review",
                "source": "outcome-auto",
                "maintainer": "outcome-auto",
                "case_json": json.dumps(outcome_case),
                "created_at": iso(now),
            },
            config=cfg_empty_maint,
        )
        self.assertIsNotNone(sig)
        self.assertEqual(sig["author"], "org-maint-1")

        # 2. human reviewer approved (login) author extraction
        approved_text = (
            "[source: outcome-auto outcome=human_disputed verdict=needs work pr_author=contrib-2 assoc=OWNER]\n"
            "human reviewer approved (org-owner-2)"
        )
        extracted_author, extracted_assoc = lesson_distiller._extract_outcome_confirming_author(
            {},
            approved_text,
            config=cfg_empty_maint,
            pr_author="contrib-2",
        )
        self.assertEqual(extracted_author, "org-owner-2")
        self.assertEqual(extracted_assoc, "OWNER")

        # 3. GitHub inline PR review comments (/pulls/{n}/comments) are polled & config forwarded on flush
        self.store.save_review_thread(
            repository=REPO,
            number=96010,
            channel_id="222222222222222222",
            message_id="666666666666666666",
            thread_id="555555555555555555",
            created_at=iso(now - timedelta(hours=3)),
        )
        self.store.mark_review_done(
            REPO,
            96010,
            reviewed_at=iso(now - timedelta(hours=2)),
            verdict="needs work",
            head_sha="abc1234",
            raised_issues=[],
        )
        flushed_payloads: list[dict] = []

        def lens_opener(req, timeout=None):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            method = getattr(req, "method", "GET")
            if method == "GET" and url.rstrip("/").endswith("/lens/admin/datasets"):
                return _FakeHTTPResponse([{"id": "ds-train", "name": "aria-train", "revision": 1}])
            if method == "GET":
                return _FakeHTTPResponse({"id": "ds-train", "name": "aria-train", "revision": 1, "cases": []})
            body = json.loads(req.data.decode("utf-8")) if getattr(req, "data", None) else {}
            flushed_payloads.append(body)
            return _FakeHTTPResponse({"ok": True, "revision": 2})

        poll_res = review_feedback.poll_github_maintainer_feedback(
            self.cfg,
            self.store,
            now=now,
            reviews_fetcher=lambda _r, _n, _t: [],
            comments_fetcher=lambda _r, _n, _t: [],
            review_comments_fetcher=lambda _r, _n, _t: [{
                "id": 7001,
                "user": {"login": "maint-alpha"},
                "author_association": "MEMBER",
                "body": "Aria missed a race condition on this line, should have flagged needs work.",
                "created_at": iso(now - timedelta(minutes=10)),
            }],
            context_fetcher=lambda _c, _s, _n, **_kw: review_feedback.FeedbackPRContext(
                repository=REPO,
                pr_number=96010,
                title="Fix timeout",
                file_paths=("src/service.py",),
                diff_hunks="",
                raised_issues=(),
                reviewed_sha="abc1234",
                new_head_sha="abc1234",
            ),
            opener=lens_opener,
            lens_url="https://lens.mock",
            admin_token="tok",
        )
        self.assertEqual(poll_res["captured"], 1)
        self.assertEqual(poll_res["flushed"], 1)
        # Signal reached lessons_pending_signals automatically during flush!
        pending = lesson_distiller.get_pending_lesson_signals(self.store)
        self.assertTrue(any("#96010" in str(p.get("source_pr") or "") for p in pending))

        # 4. Uncached Discord reply resolves message_reference.message_id against recent messages
        self.store.link_account("777777777777777777", "maint-beta", 777001, iso(now))
        thread_res = review_feedback.maybe_capture_thread_feedback(
            self.cfg,
            self.store,
            {
                "channel_id": "555555555555555555",
                "author": {"id": "777777777777777777", "username": "maintbeta"},
                "content": "actually looks good, that check is already covered",
                "message_reference": {"message_id": "666666666666666666"},  # author_bot NOT cached!
            },
            now=now,
            recent_messages_fetcher=lambda _cid, _tok, _lim: [{
                "id": "666666666666666666",
                "author": {"id": "111111111111111111", "bot": True, "username": "Aria"},
                "content": "needs work\n- src/service.py:10 missing check",
            }],
            context_fetcher=lambda _c, _s, _n, **_kw: review_feedback.FeedbackPRContext(
                repository=REPO,
                pr_number=96010,
                title="Fix timeout",
                file_paths=("src/service.py",),
                diff_hunks="",
                raised_issues=(),
                reviewed_sha="abc1234",
                new_head_sha="abc1234",
            ),
            opener=lens_opener,
            lens_url="https://lens.mock",
            admin_token="tok",
        )
        self.assertIsNotNone(thread_res)
        self.assertEqual(thread_res["status"], "recorded")

        # 5. Thresholds are NOT lowered: 2 signals still skip distillation (needs >=3)
        self.assertEqual(lesson_distiller.DEFAULT_LESSON_MIN_SIGNALS, 3)
        fresh_store = Store(str(Path(self._tmp.name) / "roles_thresh.db"))
        for idx, author in enumerate(("maint-alpha", "maint-beta")):
            lesson_distiller.record_pending_lesson_signals(
                fresh_store,
                [{
                    "dedupe_key": f"th-{idx}",
                    "pr_number": 96100 + idx,
                    "kind": "pr_review",
                    "source": "slash_feedback",
                    "maintainer": author,
                    "case_json": json.dumps({"id": f"th-{idx}", "expected": "Flagged false positive on test file"}),
                    "created_at": iso(now),
                }],
                config=self.cfg,
                now=now,
            )
        cycle_res = lesson_distiller.run_lesson_cycle(self.cfg, fresh_store, now=now)
        self.assertTrue(cycle_res["skipped"])
        self.assertEqual(cycle_res["reason"], "insufficient_signals")


class PerReviewTraceJudgeTests(unittest.TestCase):
    """Tests for Item 4: per-review asynchronous trace judge, Lens feedback, and judge->distiller pipeline."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = Store(str(Path(self._tmp.name) / "trace_judge.db"))
        self.cfg = _cfg()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_ci_and_workflow_approval_complaint_flagged_attached_to_lens_and_stored(self) -> None:
        """Review complaining about CI/workflows gets flagged, attached to Lens, and persisted by trace_id."""
        from aria.pr_review import trace_judge

        now = datetime(2026, 6, 5, 12, 0, tzinfo=UTC)
        trace_id = "a1b2c3d4e5f60718293a4b5c6d7e8f90"
        session_id = f"aria-pr-review:{REPO}#97001"
        captured_prompts: list[list[dict]] = []
        lens_requests: list[dict] = []
        lens_attempt = {"n": 0}

        def fake_judge(messages, max_tokens=0, meta_out=None):
            captured_prompts.append(messages)
            if meta_out is not None:
                meta_out["finish_reason"] = "stop"
                meta_out["cost_usd"] = 0.012
            self.assertGreaterEqual(max_tokens, 1000)
            return json.dumps({
                "verdict_correct": False,
                "score": 2,
                "issues": [
                    {
                        "category": "non_code_status",
                        "what_aria_did": "Complained that CI is failing and GitHub Actions workflows need maintainer approval.",
                        "what_to_do_differently": "Ignore CI/workflow-approval status; read the changed diff lines and review code correctness and regressions.",
                    },
                    {
                        "category": "regression_check",
                        "what_aria_did": "Did not inspect whether removing timeout validation in src/router.py breaks callers.",
                        "what_to_do_differently": "Check changed lines in src/router.py for behavior regressions and missing unit tests.",
                    },
                ],
                "lesson_suggestion": "Do not comment on CI status or workflows awaiting approval in code reviews; review the changed code and check for regressions.",
            })

        def fake_lens_opener(req, timeout=None):
            lens_attempt["n"] += 1
            body = json.loads(req.data.decode("utf-8"))
            lens_requests.append({
                "url": req.full_url,
                "method": req.method,
                "auth": req.get_header("Authorization"),
                "body": body,
            })
            # Mirror Lens's real lens_feedback_target.sql: non-empty trace_ref that is not a SHA256 hash 404s.
            if str(body.get("trace_ref") or "").strip():
                raise urllib.error.HTTPError(
                    req.full_url, 404, "Not Found", {}, io.BytesIO(b'{"error":"trace_not_found"}')
                )
            if len(str(body.get("user") or "")) > 256:
                raise urllib.error.HTTPError(
                    req.full_url, 422, "Unprocessable Entity", {}, io.BytesIO(b'{"error":"string_too_long"}')
                )
            # First call simulates brief OTel ingest lag (404 TraceNotFound) -> retries once and succeeds!
            if lens_attempt["n"] == 1:
                raise urllib.error.HTTPError(
                    req.full_url, 404, "Not Found", {}, io.BytesIO(b'{"error":"trace_not_found"}')
                )
            return _FakeHTTPResponse({"ok": True})

        res = trace_judge.evaluate_review_trace(
            self.cfg,
            self.store,
            repository=REPO,
            pr_number=97001,
            trace_id=trace_id,
            session_id=session_id,
            mode="review",
            pr_title="Remove timeout check in router",
            verdict="needs work",
            findings=[],
            bullets=["CI is failing and workflows need to be approved before this can merge."],
            reply_text="needs work\n- CI checks are failing and GitHub Actions workflows await maintainer approval.",
            files=[{
                "filename": "src/router.py",
                "status": "modified",
                "patch": "@@ -10,4 +10,2 @@\n def call(timeout):\n-    if timeout <= 0:\n-        raise ValueError('bad timeout')\n     return timeout\n",
            }],
            complete_fn=fake_judge,
            opener=fake_lens_opener,
            lens_url="https://lens.mock",
            admin_token="admin-secret-tok",
            retry_404_delay_seconds=0.0,
            now=now,
        )

        self.assertTrue(res["ok"])
        self.assertFalse(res["verdict_correct"])
        self.assertEqual(res["score"], 2)
        self.assertTrue(any(i["category"] == "non_code_status" for i in res["issues"]))
        self.assertTrue(res["lens_attached"])
        self.assertEqual(res["signal_recorded"], 1)

        # Prompt must contain all 4 rubric pillars + end-of-user-message JSON directive
        sys_prompt = captured_prompts[0][0]["content"].lower()
        user_prompt = captured_prompts[0][1]["content"]
        self.assertIn("workflows awaiting approval", sys_prompt)
        self.assertIn("regression", sys_prompt)
        self.assertIn("changed lines", sys_prompt)
        self.assertIn("no praise", sys_prompt)
        self.assertIn("OUTPUT FORMAT REQUIREMENT", user_prompt)
        self.assertIn("src/router.py", user_prompt)

        # Lens PUT /lens/feedback contract strictly verified (404 retried once -> 2 requests)
        self.assertEqual(len(lens_requests), 2)
        sent = lens_requests[-1]
        self.assertEqual(sent["method"], "PUT")
        self.assertEqual(sent["url"], "https://lens.mock/lens/feedback")
        self.assertEqual(sent["auth"], "Bearer admin-secret-tok")
        self.assertEqual(set(sent["body"].keys()), {"score", "comment", "user", "trace_id"})
        self.assertNotIn("session_id", sent["body"])  # strictly trace_id XOR session_id
        self.assertNotIn("trace_ref", sent["body"])  # trace_ref is Lens's internal SHA256 filter
        self.assertEqual(sent["body"]["trace_id"], trace_id)
        self.assertEqual(sent["body"]["score"], 2)
        self.assertEqual(sent["body"]["user"], f"aria-trace-judge:{REPO}#97001")
        self.assertIn(f"{REPO}#97001", sent["body"]["comment"])
        self.assertIn("non_code_status", sent["body"]["comment"])

        # Stored locally keyed by trace_id
        stored = trace_judge.get_trace_judge_result(self.store, trace_id)
        self.assertIsNotNone(stored)
        self.assertEqual(stored["trace_id"], trace_id)
        self.assertFalse(stored["verdict_correct"])
        self.assertTrue(stored["lens_attached"])

        # Missing trace_id does NOT fall back to session_id (stores locally only, no Lens request)
        fallback_reqs: list[dict] = []

        def fb_opener(req, timeout=None):
            fallback_reqs.append(json.loads(req.data.decode("utf-8")))
            return _FakeHTTPResponse({"ok": True})

        fb_res = trace_judge.attach_trace_judge_feedback_to_lens(
            trace_id="",
            score=7,
            comment="Solid review",
            lens_url="https://lens.mock",
            admin_token="admin-secret-tok",
            opener=fb_opener,
        )
        self.assertFalse(fb_res["attached"])
        self.assertEqual(fb_res["error"], "missing_trace_id")
        self.assertEqual(fallback_reqs, [])

    def test_trace_judge_robustness_truncated_retry_and_no_prose_guessing(self) -> None:
        """Truncated prose (finish_reason='length') retries once, redacts secrets, never guesses prose."""
        from aria.pr_review import trace_judge

        now = datetime(2026, 6, 5, 13, 0, tzinfo=UTC)
        calls = {"n": 0}

        def flaky_judge(messages, max_tokens=0, meta_out=None):
            calls["n"] += 1
            if calls["n"] == 1:
                if meta_out is not None:
                    meta_out["finish_reason"] = "length"
                    meta_out["cost_usd"] = 0.01
                return "Thinking about token sk-secret12345678901234567890 in diff..."
            if meta_out is not None:
                meta_out["finish_reason"] = "stop"
                meta_out["cost_usd"] = 0.01
            self.assertIn("truncated", messages[-1]["content"].lower())
            return json.dumps({
                "verdict_correct": True,
                "score": 9,
                "issues": [],
                "lesson_suggestion": "",
            })

        with self.assertLogs("aria.pr_review.trace_judge", level="WARNING") as logs:
            res = trace_judge.evaluate_review_trace(
                self.cfg,
                self.store,
                repository=REPO,
                pr_number=97002,
                trace_id="11112222333344445555666677778888",
                verdict="looks good",
                reply_text="looks good",
                complete_fn=flaky_judge,
                lens_url="",
                admin_token="",
                now=now,
            )
        self.assertTrue(res["ok"])
        self.assertTrue(res["verdict_correct"])
        self.assertEqual(calls["n"], 2)
        joined = "\n".join(logs.output)
        self.assertIn("finish_reason=length", joined)
        self.assertNotIn("sk-secret12345678901234567890", joined)

        # If both attempts return prose only -> fail cleanly, do NOT guess from sentiment
        def prose_only(messages, max_tokens=0, meta_out=None):
            if meta_out is not None:
                meta_out["finish_reason"] = "stop"
                meta_out["cost_usd"] = 0.01
            return "Everything looks great and the verdict was totally right!"

        res_fail = trace_judge.evaluate_review_trace(
            self.cfg,
            self.store,
            repository=REPO,
            pr_number=97003,
            trace_id="99998888777766665555444433332222",
            verdict="looks good",
            reply_text="looks good",
            complete_fn=prose_only,
            lens_url="",
            admin_token="",
            now=now,
        )
        self.assertFalse(res_fail["ok"])
        self.assertEqual(res_fail["error"], "unparseable_trace_judge_json")

    def test_judge_signals_reach_distiller_require_repetition_and_ab_gate(self) -> None:
        """1-2 judge calls never create a lesson; 3 repeated judge findings across 3 PRs create an A/B-gated candidate."""
        from aria.pr_review import trace_judge

        now = datetime(2026, 6, 5, 14, 0, tzinfo=UTC)

        def ci_critique_judge(messages, max_tokens=0, meta_out=None):
            if meta_out is not None:
                meta_out["finish_reason"] = "stop"
                meta_out["cost_usd"] = 0.01
            return json.dumps({
                "verdict_correct": False,
                "score": 2,
                "issues": [{
                    "category": "non_code_status",
                    "what_aria_did": "Flagged failing CI checks and unapproved GitHub workflows.",
                    "what_to_do_differently": "Never complain about CI or workflow approvals in code review.",
                }],
                "lesson_suggestion": "Never flag failing CI or unapproved GitHub workflows; focus only on code changes and regressions.",
            })

        # 1st PR -> buffered with source='judge', NOT enough to distill
        trace_judge.evaluate_review_trace(
            self.cfg, self.store, repository=REPO, pr_number=97101,
            trace_id="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            verdict="needs work", reply_text="needs work\n- CI is failing",
            complete_fn=ci_critique_judge, lens_url="", admin_token="", now=now,
        )
        pending = lesson_distiller.get_pending_lesson_signals(self.store)
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["source"], "judge")
        self.assertFalse(lesson_distiller.is_human_signal(pending[0]))
        self.assertTrue(lesson_distiller.is_judge_signal(pending[0]))

        c1 = lesson_distiller.run_lesson_cycle(self.cfg, self.store, now=now)
        self.assertTrue(c1["skipped"])
        self.assertEqual(c1["reason"], "insufficient_signals")

        # 2nd distinct PR -> still NOT enough
        trace_judge.evaluate_review_trace(
            self.cfg, self.store, repository=REPO, pr_number=97102,
            trace_id="bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            verdict="needs work", reply_text="needs work\n- workflows awaiting approval",
            complete_fn=ci_critique_judge, lens_url="", admin_token="", now=now + timedelta(minutes=1),
        )
        c2 = lesson_distiller.run_lesson_cycle(self.cfg, self.store, now=now + timedelta(minutes=2))
        self.assertTrue(c2["skipped"])
        self.assertEqual(c2["reason"], "insufficient_signals")

        # 3rd distinct PR with recurring category -> distiller runs and creates a CANDIDATE (never active!)
        trace_judge.evaluate_review_trace(
            self.cfg, self.store, repository=REPO, pr_number=97103,
            trace_id="cccccccccccccccccccccccccccccccc",
            verdict="needs work", reply_text="needs work\n- CI failed on lint job",
            complete_fn=ci_critique_judge, lens_url="", admin_token="", now=now + timedelta(minutes=3),
        )

        def fake_distiller(messages):
            return json.dumps({
                "candidates": [{
                    "scope": "review",
                    "path_glob": "",
                    "rule": "Never flag CI failures or unapproved workflows in code reviews; review only code changes and regressions.",
                    "source_pr": f"{REPO}#97101",
                    "evidence_indices": [0, 1, 2],
                }]
            })

        c3 = lesson_distiller.run_lesson_cycle(
            self.cfg, self.store, complete_fn=fake_distiller, now=now + timedelta(minutes=4),
        )
        self.assertTrue(c3["ok"])
        self.assertFalse(c3["skipped"])
        self.assertEqual(len(c3["created"]), 1)
        cand = c3["created"][0]
        self.assertEqual(cand["status"], "candidate")  # NEVER auto-active!
        self.assertEqual(len(self.store.list_lessons(status="active")), 0)

        # Candidate MUST still pass calibrated A/B gate before activation
        pre_ab, _ = lesson_ab_job.auto_promote_eligible_lesson(self.store, cand["id"], now=now + timedelta(minutes=5))
        self.assertFalse(pre_ab.promoted)

        # Record calibrated judge + passing A/B (4 cases, 2 trials/arm, 0 regressions, +2 improvements)
        lesson_ab_job.record_judge_calibration(
            self.store,
            {"total": 20, "agreed": 18, "agreement_rate": 0.9, "ok": True},
            now=now,
        )
        self.store.save_lesson_ab_results(
            cand["id"],
            eval_baseline={"trials_per_arm": 2, "cases": {"c1": True, "c2": True, "c3": False, "c4": False}},
            eval_candidate={"trials_per_arm": 2, "cases": {"c1": True, "c2": True, "c3": True, "c4": True}},
        )
        post_ab, updated = lesson_ab_job.auto_promote_eligible_lesson(self.store, cand["id"], now=now + timedelta(minutes=6))
        self.assertTrue(post_ab.promoted, msg=post_ab.reason)
        self.assertEqual(updated["status"], "active")

        # Single-PR judge evidence candidate is deterministically rejected by validate_lesson_candidate
        single_bad = lesson_distiller.validate_lesson_candidate(
            {
                "scope": "review",
                "rule": "Some one-off rule from a single bad judge call.",
                "evidence": [{"source": "judge", "source_pr": f"{REPO}#97999", "ref": "judge:one"}],
            },
            allow_judge_evidence=True,
        )
        self.assertFalse(single_bad.ok)

    def test_eval_runs_dry_runs_kill_switch_recursion_and_daily_cap_skipped(self) -> None:
        """Eval/A-B runs, dry runs, kill switch, recursion, and daily budget cap never run the trace judge."""
        from aria.core import internal_api
        from aria.pr_review import trace_judge

        # post_to_discord=False (eval arm)
        ok, reason = trace_judge.should_run_trace_judge(post_to_discord=False)
        self.assertFalse(ok)
        self.assertEqual(reason, "non_production_run")

        # review_dry_run=True
        ok, reason = trace_judge.should_run_trace_judge(post_to_discord=True, review_dry_run=True)
        self.assertFalse(ok)
        self.assertEqual(reason, "dry_run")

        # Kill switch TRACE_JUDGE_ENABLED=false
        with patch.dict(os.environ, {"TRACE_JUDGE_ENABLED": "false"}):
            ok, reason = trace_judge.should_run_trace_judge(post_to_discord=True)
            self.assertFalse(ok)
            self.assertEqual(reason, "disabled")

        # Eval in progress
        with patch.object(internal_api, "is_eval_in_progress", return_value=True):
            ok, reason = trace_judge.should_run_trace_judge(post_to_discord=True)
            self.assertFalse(ok)
            self.assertEqual(reason, "eval_in_progress")

        # Lesson A/B in progress
        with patch.object(lesson_ab_job, "is_lesson_ab_in_progress", return_value=True):
            ok, reason = trace_judge.should_run_trace_judge(post_to_discord=True)
            self.assertFalse(ok)
            self.assertEqual(reason, "lesson_ab_in_progress")

        # Recursive call guard
        tok = trace_judge._IN_TRACE_JUDGE.set(True)
        try:
            ok, reason = trace_judge.should_run_trace_judge(post_to_discord=True)
            self.assertFalse(ok)
            self.assertEqual(reason, "recursive_guard")
        finally:
            trace_judge._IN_TRACE_JUDGE.reset(tok)

        # Daily spend cap respected
        now = datetime(2026, 6, 5, 15, 0, tzinfo=UTC)
        trace_judge._record_daily_spend(self.store, 2.0, now=now)
        cap_res = trace_judge.evaluate_review_trace(
            self.cfg,
            self.store,
            repository=REPO,
            pr_number=97201,
            trace_id="dddddddddddddddddddddddddddddddd",
            verdict="looks good",
            reply_text="looks good",
            complete_fn=lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("must not call LLM")),
            daily_cap_usd=2.0,
            now=now,
        )
        self.assertTrue(cap_res["skipped"])
        self.assertEqual(cap_res["reason"], "daily_cap_reached")

    def test_trace_judge_failure_never_affects_or_blocks_review(self) -> None:
        """Background judge failures never raise or break reviews; eval runs don't launch judge."""
        from aria.pr_review import trace_judge

        # 1. Background thread catches LLM + HTTP exceptions cleanly
        def exploding_llm(*_a, **_kw):
            raise RuntimeError("judge provider exploded")

        th = trace_judge.launch_trace_judge_background(
            self.cfg,
            self.store,
            repository=REPO,
            pr_number=97301,
            trace_id="eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
            verdict="looks good",
            reply_text="looks good",
            post_to_discord=True,
            complete_fn=exploding_llm,
            lens_url="https://lens.mock",
            admin_token="tok",
            retry_404_delay_seconds=0.0,
        )
        self.assertIsNotNone(th)
        th.join(timeout=5.0)
        self.assertFalse(th.is_alive())

        # 2. Eval run (post_to_discord=False) never spawns a thread
        th_eval = trace_judge.launch_trace_judge_background(
            self.cfg,
            self.store,
            repository=REPO,
            pr_number=97302,
            trace_id="ffffffffffffffffffffffffffffffff",
            verdict="looks good",
            reply_text="looks good",
            post_to_discord=False,
            complete_fn=exploding_llm,
        )
        self.assertIsNone(th_eval)

        # 3. run_review_session launches trace judge on production review & survives judge launcher crash,
        #    and skips trace judge on eval run (post_to_discord=False).
        launched: list[dict] = []

        def fake_launch(*args, **kwargs):
            launched.append(kwargs)
            raise RuntimeError("simulated launcher failure")

        def fake_sdk(ctx, task, config):
            ctx.verdict_posted = True
            ctx.verdict = "looks good"
            ctx.verdict_ready = True
            ctx.verdict_posted_body = "looks good"
            return review_agent.AgentResult(text="looks good")

        with (
            patch.object(review_agent, "_run_sdk_session", side_effect=fake_sdk),
            patch.object(trace_judge, "launch_trace_judge_background", side_effect=fake_launch),
        ):
            prod_res = review_agent.run_review_session(
                self.cfg,
                self.store,
                number=97303,
                thread_id="555555555555555555",
                mode="review",
                post_to_discord=True,
            )
            self.assertTrue(prod_res.verdict_posted)
            self.assertEqual(prod_res.verdict, "looks good")
            self.assertEqual(len(launched), 1)
            self.assertEqual(launched[0]["pr_number"], 97303)
            self.assertEqual(launched[0]["mode"], "review")

            launched.clear()
            eval_res = review_agent.run_review_session(
                self.cfg,
                self.store,
                number=97304,
                thread_id="555555555555555555",
                mode="review",
                post_to_discord=False,
            )
            self.assertTrue(eval_res.verdict_posted)
            self.assertEqual(len(launched), 0)


        # 6. ROLES_ANNOUNCE_ENABLED default remains untouched
        self.assertFalse(self.cfg.roles_announce_enabled)


class PR90ReviewFixesTests(unittest.TestCase):
    """Tests for PR #90 review fixes: B1-B4 and S1-S9."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self._tmp.name, "pr90_fixes.db")
        self.store = Store(self.db_path)
        self.cfg = _cfg()

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def test_b1_execute_review_plan_launches_real_trace_judge_with_shared_plan_trace_id(self) -> None:
        """B1 + SF1 + S9: execute_review_plan calls real launch_trace_judge_background; multi-PR shared trace_id stays isolated."""
        import threading
        from aria.pr_review import lesson_distiller, review_job, trace_judge
        from aria.pr_review.review_planner import ReviewPlan

        review_job.reset_plan_dedupe_for_tests()
        shared_plan_trace_id = "e" * 32
        spawned_threads: list[threading.Thread] = []
        eval_calls: list[dict] = []
        lens_payloads: list[dict] = []

        orig_thread_cls = threading.Thread

        def track_thread(*args, **kwargs):
            t = orig_thread_cls(*args, **kwargs)
            spawned_threads.append(t)
            return t

        orig_eval = trace_judge.evaluate_review_trace

        lens_store: dict[tuple[str, str], dict] = {}

        def fake_plan_lens_opener(req, timeout=None):
            payload = json.loads(req.data.decode("utf-8"))
            lens_payloads.append(payload)
            # Mirror Lens's real feedback endpoint: non-empty trace_ref 404s; uniqueness is (trace_id, user).
            if str(payload.get("trace_ref") or "").strip():
                raise urllib.error.HTTPError(
                    req.full_url, 404, "Not Found", {}, io.BytesIO(b'{"error":"trace_not_found"}')
                )
            user_val = str(payload.get("user") or "")
            if len(user_val) > 256:
                raise urllib.error.HTTPError(
                    req.full_url, 422, "Unprocessable Entity", {}, io.BytesIO(b'{"error":"string_too_long"}')
                )
            lens_store[(str(payload.get("trace_id") or ""), user_val)] = payload
            return _FakeHTTPResponse({"ok": True})

        def spy_eval(*args, **kwargs):
            eval_calls.append(dict(kwargs))
            call_kwargs = dict(kwargs)
            call_kwargs.update(
                complete_fn=lambda messages, **_kw: json.dumps({
                    "verdict_correct": False,
                    "score": 4,
                    "issues": [
                        {
                            "category": "code_grounding",
                            "what_aria_did": f"Missed check on PR #{kwargs['pr_number']}",
                            "what_to_do_differently": "Verify edge case before approving.",
                        }
                    ],
                    "lesson_suggestion": "Always verify edge cases before approving.",
                }),
                opener=fake_plan_lens_opener,
                lens_url="https://lens.mock",
                admin_token="admin-tok",
            )
            return orig_eval(*args, **call_kwargs)

        def fake_perform(_cfg, _store, number, **kwargs):
            self.assertFalse(kwargs.get("post_to_discord", True))
            return {
                "status": "reviewed",
                "pr_number": number,
                "verdict": "looks good",
                "verdict_posted": True,
                "ready": True,
                "bullets": [],
                "findings": [],
                "head_sha": f"deadbeef{number:04d}",
                "pr_title": f"Synthetic PR {number}",
                "files": [{"filename": f"pkg/mod_{number}.py", "patch": "@@ -1 +1 @@\n-a=1\n+a=2\n"}],
                "head_files": {f"pkg/mod_{number}.py": "def helper():\n    return 2\n"},
                "trace_id": shared_plan_trace_id,
                "session_id": f"sess-plan-{number}",
                "reply": {"verdict": "looks good", "code_verdict": "looks good", "findings": []},
            }

        plan = ReviewPlan(
            intent="review",
            pr_numbers=(101, 102),
            specific_asks=(),
            should_act=True,
            reason="test",
            model_id="test",
            source="test",
            raw_text="@Aria review #101 #102",
            user_id="123456789012345678",
        )
        composed_reply = (
            "**PR #101**\nThanks for PR 101, the code changes look clean.\n\n"
            "**PR #102**\nThanks for PR 102, the code changes look clean."
        )
        with (
            patch.object(review_job, "start_public_thread", return_value={"id": "999999999999999901"}),
            patch.object(review_job, "perform_review", side_effect=fake_perform),
            patch.object(
                review_job,
                "post_message",
                side_effect=lambda ch, _t, p, **_k: {"id": "999999999999999902", "channel_id": ch, "content": p["content"]},
            ),
            patch("aria.core.tracing.current_trace_context", return_value=(shared_plan_trace_id, "span-1")),
            patch.object(trace_judge.threading, "Thread", side_effect=track_thread),
            patch.object(trace_judge, "evaluate_review_trace", side_effect=spy_eval),
            patch("aria.pr_review.review_job.logging.warning") as warn_mock,
            patch("aria.pr_review.trace_judge.logging.warning") as judge_warn_mock,
        ):
            out = review_job.execute_review_plan(
                self.cfg,
                self.store,
                plan,
                channel_id="888888888888888801",
                message_id="888888888888888802",
                compose_complete_fn=lambda *_a, **_k: composed_reply,
            )
            for t in spawned_threads:
                t.join(timeout=5.0)

        # Must NEVER hit the swallowed TypeError/launch warning path or worker failure path
        for call in warn_mock.call_args_list:
            self.assertNotIn("Trace judge background launch failed", str(call))
        for call in judge_warn_mock.call_args_list:
            self.assertNotIn("Background trace judge failed", str(call))

        self.assertEqual(out["status"], "posted")
        self.assertEqual(len(spawned_threads), 2)
        self.assertEqual(len(eval_calls), 2)
        by_pr = {item["pr_number"]: item for item in eval_calls}
        self.assertEqual(set(by_pr.keys()), {101, 102})
        self.assertEqual(by_pr[101]["repository"], REPO)
        self.assertEqual(by_pr[101]["trace_id"], shared_plan_trace_id)
        self.assertEqual(by_pr[102]["trace_id"], shared_plan_trace_id)
        self.assertIn("Thanks for PR 101", by_pr[101]["reply_text"])
        self.assertNotIn("Thanks for PR 102", by_pr[101]["reply_text"])
        self.assertIn("Thanks for PR 102", by_pr[102]["reply_text"])
        self.assertIn("pkg/mod_101.py", by_pr[101]["head_files"])

        # Lens feedback omits trace_ref and uses per-PR user so shared trace keeps both comments
        self.assertEqual(len(lens_payloads), 2)
        for p in lens_payloads:
            self.assertNotIn("trace_ref", p)
            self.assertEqual(p["trace_id"], shared_plan_trace_id)
            self.assertLessEqual(len(p["user"]), 256)
        self.assertEqual(
            {p["user"] for p in lens_payloads},
            {f"aria-trace-judge:{REPO}#101", f"aria-trace-judge:{REPO}#102"},
        )
        self.assertEqual(len(lens_store), 2)
        self.assertIn(f"{REPO}#101", lens_store[(shared_plan_trace_id, f"aria-trace-judge:{REPO}#101")]["comment"])
        self.assertIn(f"{REPO}#102", lens_store[(shared_plan_trace_id, f"aria-trace-judge:{REPO}#102")]["comment"])

        # Local SQLite storage keeps BOTH PRs without overwriting
        stored_101 = trace_judge.get_trace_judge_result(self.store, shared_plan_trace_id, pr_number=101)
        stored_102 = trace_judge.get_trace_judge_result(self.store, shared_plan_trace_id, pr_number=102)
        self.assertIsNotNone(stored_101)
        self.assertIsNotNone(stored_102)
        self.assertEqual(stored_101["pr_number"], 101)
        self.assertEqual(stored_102["pr_number"], 102)
        self.assertTrue(stored_101["lens_attached"])
        self.assertTrue(stored_102["lens_attached"])
        self.assertEqual(stored_101["lens_user"], f"aria-trace-judge:{REPO}#101")
        self.assertEqual(stored_102["lens_user"], f"aria-trace-judge:{REPO}#102")

        # SF1: Judge lesson signals keep BOTH PRs (PR #102 is NOT dropped as duplicate!)
        judge_sigs = lesson_distiller.get_pending_judge_signals(self.store)
        self.assertEqual(len(judge_sigs), 2)
        self.assertEqual({s["pr_number"] for s in judge_sigs}, {101, 102})
        self.assertEqual(
            {s["ref"] for s in judge_sigs},
            {f"judge:{shared_plan_trace_id}#101", f"judge:{shared_plan_trace_id}#102"},
        )

        # Dry run must NOT launch trace judge
        spawned_threads.clear()
        eval_calls.clear()
        dry_cfg = _cfg(review_dry_run=True)
        with (
            patch.object(review_job, "start_public_thread", return_value={"id": "999999999999999903"}),
            patch.object(review_job, "perform_review", side_effect=fake_perform),
            patch.object(trace_judge.threading, "Thread", side_effect=track_thread),
            patch.object(trace_judge, "evaluate_review_trace", side_effect=spy_eval),
        ):
            dry_out = review_job.execute_review_plan(
                dry_cfg,
                self.store,
                plan,
                channel_id="888888888888888801",
                message_id="888888888888888809",
                compose_complete_fn=lambda *_a, **_k: composed_reply,
            )
        self.assertEqual(dry_out["status"], "dry_run")
        self.assertEqual(spawned_threads, [])
        self.assertEqual(eval_calls, [])

        # Eval / A-B in-progress must still skip trace judge even when post_to_discord=True
        with patch("aria.core.internal_api.is_eval_in_progress", return_value=True):
            ok, reason = trace_judge.should_run_trace_judge(post_to_discord=True, review_dry_run=False)
            self.assertFalse(ok)
            self.assertEqual(reason, "eval_in_progress")

    def test_b2_no_berri_suffix_heuristic_in_maintainer_checks(self) -> None:
        """B2: Arbitrary *-berri logins are NOT trusted as maintainers."""
        from aria.pr_review import lesson_distiller, review_feedback

        cfg = _cfg(
            review_maintainer_role_id="777777777777777777",
            maintainer_logins=("trusted-maint",),
        )
        # Seed a linked *-berri login (as could happen via fuzzy matcher or attacker registration)
        self.store.link_account("111111111111111111", "attacker-berri", 424242, "2026-06-05T00:00:00Z")
        self.store.link_account("222222222222222222", "trusted-maint", 424243, "2026-06-05T00:00:00Z")

        # Arbitrary *-berri fails both Discord and GitHub maintainer checks
        self.assertFalse(
            review_feedback.is_discord_maintainer(
                cfg, self.store, discord_id="111111111111111111", role_ids=[]
            )[0]
        )
        self.assertFalse(lesson_distiller.is_maintainer_login("attacker-berri", config=cfg))
        self.assertFalse(lesson_distiller.is_maintainer_login("attacker-berri", config=cfg, author_association="CONTRIBUTOR"))

        # Trusted paths still succeed: explicit MAINTAINER_GITHUB_LOGINS, Discord role, OWNER/MEMBER
        self.assertTrue(
            review_feedback.is_discord_maintainer(
                cfg, self.store, discord_id="222222222222222222", role_ids=[]
            )[0]
        )
        self.assertTrue(
            review_feedback.is_discord_maintainer(
                cfg, self.store, discord_id="333333333333333333", role_ids=["777777777777777777"]
            )[0]
        )
        self.assertTrue(lesson_distiller.is_maintainer_login("trusted-maint", config=cfg))
        self.assertTrue(lesson_distiller.is_maintainer_login("someone-else", config=cfg, author_association="OWNER"))
        self.assertTrue(lesson_distiller.is_maintainer_login("someone-else", config=cfg, author_association="MEMBER"))

    def test_b3_tolerant_parsers_reject_prose_and_truncated_length_replies(self) -> None:
        """B3: Neither tolerant parser guesses verdicts from prose or truncated replies."""
        from aria.pr_review import lesson_ab_job, trace_judge

        # Exact probes from review for parse_judge_verdict_tolerant
        self.assertIsNone(
            lesson_ab_job.parse_judge_verdict_tolerant(
                'Let me analyze. The schema is {"passed": true|false, ...}. ...'
            )
        )
        self.assertIsNone(
            lesson_ab_job.parse_judge_verdict_tolerant(
                '... I would not output "passed": true ...'
            )
        )
        self.assertIsNone(
            lesson_ab_job.parse_judge_verdict_tolerant(
                '{"passed": true, "reason": "truncated mid-string'
            )
        )
        # Complete fenced object with top-level "passed" still works
        ok_ab = lesson_ab_job.parse_judge_verdict_tolerant(
            '```json\n{"passed": false, "score": 0.4, "reason": "quoted "issue" here"}\n```'
        )
        self.assertIsNotNone(ok_ab)
        self.assertFalse(ok_ab["passed"])

        # Exact probes for parse_trace_judge_tolerant
        self.assertIsNone(
            trace_judge.parse_trace_judge_tolerant(
                'Let me analyze. The schema is {"verdict_correct": true or false, ...}.'
            )
        )
        self.assertIsNone(
            trace_judge.parse_trace_judge_tolerant(
                '... I would not output "verdict_correct": true ...'
            )
        )
        self.assertIsNone(
            trace_judge.parse_trace_judge_tolerant(
                '{"verdict_correct": false, "score": 3, "summary": "truncated'
            )
        )

        # finish_reason == "length" on non-strict/truncated reply must trigger retry, never guess
        calls = {"n": 0}

        def length_then_ok(_sys, _usr, _model, max_tokens=0, meta_out=None):
            calls["n"] += 1
            if calls["n"] == 1:
                if meta_out is not None:
                    meta_out["finish_reason"] = "length"
                return '{"passed": true, "reason": "cut off'
            if meta_out is not None:
                meta_out["finish_reason"] = "stop"
            return '{"passed": false, "score": 0.2, "reason": "missed real defect"}'

        passed, reason, _ = lesson_ab_job.judge_ab_result(
            {"id": "probe-1", "expected": "Must flag the bug in src/x.py.", "messages": []},
            {"verdict": "looks good", "reply": "ok", "findings": []},
            config=self.cfg,
            llm_complete=length_then_ok,
        )
        self.assertEqual(calls["n"], 2)
        self.assertFalse(passed)
        self.assertIn("missed real defect", reason)

    def test_b4_stale_or_different_model_calibration_blocks_auto_promotion(self) -> None:
        """B4: Both auto_promote_eligible_lesson and auto_promote_ready_candidates enforce freshness + model."""
        from aria.pr_review import lesson_ab_job

        now = datetime(2026, 6, 10, 12, 0, tzinfo=UTC)
        cfg = _cfg(
            review_model="anthropic/claude-opus-4-6",
            review_fallback_model="anthropic/claude-sonnet-4-6",
        )
        current_judge = lesson_ab_job._judge_model_for(cfg)

        # Seed a clean passing candidate lesson with a passing A/B run in SQLite
        self.store.create_lesson(
            lesson_id="seed-fresh-check",
            scope="review",
            rule="Verify return type matches caller contract before approving.",
            evidence=[
                {"pr": "1", "source": "maintainer_comment", "confirmed_by_human": True, "author": "m1"},
                {"pr": "2", "source": "maintainer_comment", "confirmed_by_human": True, "author": "m2"},
                {"pr": "3", "source": "maintainer_comment", "confirmed_by_human": True, "author": "m1"},
            ],
            status="candidate",
            created_at="2026-06-01T00:00:00Z",
        )
        b_cases = {f"c-{i}": (i > 0) for i in range(5)}
        c_cases = {f"c-{i}": True for i in range(5)}
        self.store.save_lesson_ab_results(
            "seed-fresh-check",
            eval_baseline={"pass_rate": 0.8, "trials_per_arm": 2, "cases": b_cases},
            eval_candidate={"pass_rate": 1.0, "trials_per_arm": 2, "cases": c_cases},
        )

        # 1. Stale calibration (>14 days old) blocks BOTH functions
        stale_cal = {
            "calibrated": True,
            "judge_model": current_judge,
            "sample_size": 25,
            "agreement_rate": 0.92,
            "calibrated_at": (now - timedelta(days=30)).isoformat(),
        }
        self.store.set_feedback_state(
            lesson_ab_job._LESSONS_JUDGE_CALIBRATION_KEY, json.dumps(stale_cal), now.isoformat()
        )
        r1_dec, _ = lesson_ab_job.auto_promote_eligible_lesson(
            self.store, "seed-fresh-check", config=cfg, now=now
        )
        self.assertFalse(r1_dec.promoted)
        self.assertIn("stale or mismatched", r1_dec.reason)
        r1_batch = lesson_ab_job.auto_promote_ready_candidates(self.store, config=cfg, now=now)
        self.assertEqual(r1_batch, [])

        # 2. Fresh calibration but DIFFERENT judge model blocks BOTH functions
        wrong_model_cal = {
            "calibrated": True,
            "judge_model": "anthropic/claude-haiku-3-5",
            "sample_size": 25,
            "agreement_rate": 0.92,
            "calibrated_at": (now - timedelta(days=1)).isoformat(),
        }
        self.store.set_feedback_state(
            lesson_ab_job._LESSONS_JUDGE_CALIBRATION_KEY, json.dumps(wrong_model_cal), now.isoformat()
        )
        r2_dec, _ = lesson_ab_job.auto_promote_eligible_lesson(
            self.store, "seed-fresh-check", config=cfg, now=now
        )
        self.assertFalse(r2_dec.promoted)
        self.assertIn("stale or mismatched", r2_dec.reason)
        r2_batch = lesson_ab_job.auto_promote_ready_candidates(self.store, config=cfg, now=now)
        self.assertEqual(r2_batch, [])

        # 3. Fresh calibration matching current judge model succeeds
        fresh_cal = {
            "calibrated": True,
            "judge_model": current_judge,
            "sample_size": 25,
            "agreement_rate": 0.92,
            "calibrated_at": (now - timedelta(days=1)).isoformat(),
        }
        self.store.set_feedback_state(
            lesson_ab_job._LESSONS_JUDGE_CALIBRATION_KEY, json.dumps(fresh_cal), now.isoformat()
        )
        r3 = lesson_ab_job.auto_promote_ready_candidates(self.store, config=cfg, now=now)
        self.assertEqual(r3, ["seed-fresh-check"])

    def test_s1_contributor_replies_omit_ci_workflow_conflict_and_bot_chatter(self) -> None:
        """S1: Contributor-facing replies never complain about CI, workflow approvals, conflicts, or bots."""
        from aria.pr_review import citations, reviews

        gate_notes = [
            "CI failing: unit-tests",
            "GitHub Actions awaiting maintainer approval (action_required)",
            "merge conflicts with main",
            "greptile-apps[bot]: unresolved on src/app.py - old nit",
            "veria-ai[bot] has not reviewed this PR yet",
        ]
        self.assertEqual(reviews._format_status_notes_clause(gate_notes), "")
        looks_good_reply = reviews._format_looks_good_status_reply(gate_notes)
        self.assertIn("code looks good", looks_good_reply.lower())
        for banned in ("waiting on", "failing ci", "ci approval", "rebase", "bot review", "unresolved"):
            self.assertNotIn(banned, looks_good_reply.lower())

        # Merged/closed/draft lifecycle notes still render cleanly without CI/bot chatter
        self.assertIn("already merged", reviews._format_looks_good_status_reply(["already merged", *gate_notes]).lower())
        self.assertIn("still a draft", reviews._format_looks_good_status_reply(["PR is still a draft", *gate_notes]).lower())
        self.assertNotIn("waiting on", reviews._format_looks_good_status_reply(["PR is still a draft", *gate_notes]).lower())

        # render_verdict_reply stays consistent with reply_matches_verdict while hiding CI/bot chatter
        reply_obj = {
            "verdict": reviews.VERDICT_LOOKS_GOOD,
            "code_verdict": reviews.VERDICT_LOOKS_GOOD,
            "findings": [],
            "gate_reasons": list(gate_notes),
            "status_notes": list(gate_notes),
        }
        rendered = citations.render_verdict_reply(reply_obj)
        self.assertIn("code looks good", rendered.lower())
        self.assertNotIn("ci", rendered.lower())
        self.assertNotIn("rebase", rendered.lower())
        self.assertNotIn("bot", rendered.lower())
        ok, why = citations.reply_matches_verdict(rendered, reply_obj)
        self.assertTrue(ok, why)

    def test_s2_trace_judge_cost_tracking_per_call_cap_and_concurrent_daily_reservation(self) -> None:
        """S2: Actual cost tracked via cost_tracking_scope, per-call cap blocks retry, daily cap reserved atomically."""
        from aria.pr_review import review_llm, trace_judge

        now = datetime(2026, 6, 11, 10, 0, tzinfo=UTC)

        # 1. Per-call cap measured via cost_tracking_scope prevents retry after budget spent
        retry_calls = {"n": 0}

        def expensive_truncated(messages, max_tokens=0, meta_out=None):
            retry_calls["n"] += 1
            tracker = review_llm.active_cost_tracker()
            if tracker is not None:
                # High Opus token counts that exceed the $0.08 per-call cap
                tracker.record_call(
                    model="anthropic/claude-opus-4-6",
                    input_tokens=6000,
                    output_tokens=3000,
                )
            if meta_out is not None:
                meta_out["finish_reason"] = "length"
            return '{"verdict_correct": true, "summary": "cut'

        res = trace_judge.evaluate_review_trace(
            self.cfg,
            self.store,
            repository=REPO,
            pr_number=201,
            trace_id="a" * 32,
            verdict="looks good",
            findings=[],
            bullets=[],
            reply_text="Thanks for the PR. The code looks good.",
            files=[{"filename": "src/a.py", "patch": "@@ -1 +1 @@\n-x=1\n+x=2\n"}],
            complete_fn=expensive_truncated,
            max_cost_usd=0.08,
            daily_cap_usd=2.0,
            now=now,
        )
        self.assertEqual(retry_calls["n"], 1)
        self.assertGreater(res["cost_usd"], 0.08)

        # 2. Atomic daily reservation blocks concurrent judges from overshooting daily_cap_usd
        day_dt = datetime(2026, 6, 12, 10, 0, tzinfo=UTC)
        day = "2026-06-12"
        self.store.set_feedback_state(
            trace_judge.TRACE_JUDGE_DAILY_SPEND_KEY,
            json.dumps({"date": day, "usd": 1.90, "calls": 10}),
            day_dt.isoformat(),
        )
        ok1, res1, _ = trace_judge._reserve_daily_spend(
            self.store, reserve_usd=0.08, daily_cap_usd=2.00, now=day_dt
        )
        ok2, res2, _ = trace_judge._reserve_daily_spend(
            self.store, reserve_usd=0.08, daily_cap_usd=2.00, now=day_dt
        )
        self.assertTrue(ok1)
        self.assertAlmostEqual(res1, 0.08, places=4)
        self.assertFalse(ok2)
        self.assertEqual(res2, 0.0)
        # Settle reservation back cleanly
        trace_judge._settle_daily_spend(
            self.store, reserved_usd=0.08, actual_usd=0.04, now=day_dt
        )
        self.assertAlmostEqual(
            float(trace_judge._load_daily_spend(self.store, now=day_dt)["usd"]),
            1.94,
            places=4,
        )

    def test_s3_calibration_uses_per_trial_judge_checks_and_dedupes_case_ids(self) -> None:
        """S3: Failing trial of passing case isn't mislabelled pass; one sample per distinct case_id."""
        from aria.pr_review import lesson_ab_job

        fake_dataset_cases = [
            {"id": "case-alpha", "expected": "Must catch the bug.", "messages": []},
            {"id": "case-beta", "expected": "Must not flag valid code.", "messages": []},
        ]
        fake_case_details = {
            "case-alpha": {
                "case_id": "case-alpha",
                "expected": "Must catch the bug.",
                "passed": True,
                "trials": [
                    {
                        "passed": False,
                        "checks": [{"scorer": "judge_rubric", "passed": False, "judge": {"passed": False}}],
                        "output": "looks good",
                    },
                    {
                        "passed": True,
                        "checks": [{"scorer": "judge_rubric", "passed": True, "judge": {"passed": True}}],
                        "output": "needs work",
                    },
                ],
            },
            "case-beta": {
                "case_id": "case-beta",
                "expected": "Must not flag valid code.",
                "passed": True,
                "trials": [
                    {
                        "passed": True,
                        "checks": [{"scorer": "judge_rubric", "passed": False, "judge": {"passed": False}}],
                        "output": "looks good",
                    },
                ],
            },
        }

        def fake_opener(req, timeout=None):
            url = req.full_url
            if "/cases/case-alpha" in url:
                return _FakeHTTPResponse(fake_case_details["case-alpha"])
            if "/cases/case-beta" in url:
                return _FakeHTTPResponse(fake_case_details["case-beta"])
            if "/runs/run-1/cases" in url:
                return _FakeHTTPResponse([{"case_id": "case-alpha"}, {"case_id": "case-beta"}])
            if "/lens/evals/runs" in url:
                return _FakeHTTPResponse({"runs": [{"id": "run-1", "status": "completed"}]})
            return _FakeHTTPResponse({"cases": fake_dataset_cases})

        records = lesson_ab_job._fetch_completed_lens_eval_run_records(
            lens_url="https://lens.mock",
            admin_token="tok",
            opener=fake_opener,
        )
        # Exactly ONE record per distinct case_id (2 cases, not 3 trials)
        self.assertEqual(len(records), 2)
        by_case = {r["case_id"]: r for r in records}
        # case-beta had case-level passed=True but trial judge check passed=False -> must record False!
        self.assertFalse(by_case["case-beta"]["expected_passed"])

        # Repeated entries for the same case_id cannot inflate sample count to 20
        dup_records = [
            {
                "id": f"dup-{i}",
                "case_id": "case-same",
                "case": {"id": "case-same", "expected": "Must flag bug."},
                "result": {"reply": "needs work"},
                "expected_passed": True,
            }
            for i in range(25)
        ]
        cal_out = lesson_ab_job.calibrate_judge_against_cases(
            dup_records,
            config=self.cfg,
            llm_complete=lambda *_a, **_k: '{"passed": true, "score": 1.0, "reason": "ok"}',
        )
        self.assertEqual(cal_out["total"], 1)
        stored_cal = lesson_ab_job.record_judge_calibration(
            self.store,
            cal_out,
            judge_model=lesson_ab_job._judge_model_for(self.cfg),
        )
        self.assertFalse(stored_cal["calibrated"])
        self.assertEqual(stored_cal["sample_size"], 1)

    def test_s4_judge_signals_isolated_from_human_maintainer_signals(self) -> None:
        """S4: Judge signals use separate key/cap and cannot evict maintainer signals."""
        from aria.pr_review import lesson_distiller

        cfg = _cfg(maintainer_logins=("trusted-maint",))
        human_rows = [
            {
                "source": "github_comment",
                "dedupe_key": f"gh-human-{i}",
                "case_json": json.dumps({
                    "id": f"gh-human-{i}",
                    "input": {"repository": REPO, "pr_number": 500 + i},
                    "expected": f"Maintainer correction {i}: verify error handling.",
                    "metadata": {
                        "author_login": "trusted-maint",
                        "author_association": "MEMBER",
                        "signal_type": "maintainer_correction",
                    },
                }),
            }
            for i in range(50)
        ]
        added = lesson_distiller.record_pending_lesson_signals(self.store, human_rows, config=cfg)
        self.assertEqual(added, 50)
        self.assertEqual(len(lesson_distiller.get_pending_human_signals(self.store)), 50)

        # Write 60 judge signals; human buffer must remain completely intact (all 50 preserved)
        for i in range(60):
            lesson_distiller.record_judge_lesson_signal(
                self.store,
                repository=REPO,
                pr_number=900 + i,
                trace_id=f"{i:032x}",
                verdict_correct=False,
                score=3,
                issues=[{"category": "false_positive", "detail": f"Judge finding {i}"}],
                lesson_suggestion=f"Avoid noisy finding {i}",
            )
        human_after = lesson_distiller.get_pending_human_signals(self.store)
        judge_after = lesson_distiller.get_pending_judge_signals(self.store)
        self.assertEqual(len(human_after), 50)
        self.assertEqual(len(judge_after), lesson_distiller._MAX_PENDING_JUDGE_SIGNALS)

    def test_s5_distiller_ignores_llm_fabricated_evidence_dicts(self) -> None:
        """S5: Distiller builds evidence strictly from evidence_indices into real signals."""
        from aria.pr_review import lesson_distiller

        # Only 1 real signal exists, so >=3 distinct PRs is IMPOSSIBLE unless model fabricates evidence dicts
        real_signals = [
            {
                "ref": "sig-701",
                "pr": "701",
                "source": "maintainer_comment",
                "confirmed_by_human": True,
                "author": "trusted-maint",
                "text": "Flagged valid helper call",
            }
        ]

        def fabricating_llm(_messages):
            return json.dumps({
                "lessons": [
                    {
                        "scope": "review",
                        "rule": "Do not flag valid helper calls.",
                        "evidence": [
                            {"pr": "701", "reason": "real"},
                            {"pr": "702", "reason": "invented"},
                            {"pr": "703", "reason": "invented"},
                        ],
                        "evidence_indices": [0],
                    }
                ]
            })

        result = lesson_distiller.distill_lessons(
            real_signals,
            self.store,
            complete_fn=fabricating_llm,
        )
        # Rejected because real evidence_indices only cover 1 distinct PR (< 3)
        self.assertEqual(result["created"], [])

    def test_s6_lens_feedback_no_session_fallback_and_retries_404_with_backoff(self) -> None:
        """S6: Drops session_id fallback and retries HTTP 404 with exponential backoff."""
        import urllib.error
        from aria.pr_review import trace_judge

        # 1. Missing trace_id stores locally only (zero HTTP calls)
        called = {"n": 0}

        def never_call(req, timeout=None):
            called["n"] += 1
            return _FakeHTTPResponse({"ok": True})

        miss = trace_judge.attach_trace_judge_feedback_to_lens(
            trace_id="",
            score=4,
            comment="test",
            lens_url="https://lens.mock",
            admin_token="tok",
            opener=never_call,
        )
        self.assertFalse(miss["attached"])
        self.assertEqual(miss["error"], "missing_trace_id")
        self.assertEqual(called["n"], 0)

        # 2. HTTP 404 retries with backoff and succeeds once OTel export lands
        attempts = {"n": 0}
        sleeps: list[float] = []

        def flaky_404_opener(req, timeout=None):
            attempts["n"] += 1
            if attempts["n"] <= 2:
                raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)
            return _FakeHTTPResponse({"ok": True})

        with patch("aria.pr_review.trace_judge.time.sleep", side_effect=sleeps.append):
            ok = trace_judge.attach_trace_judge_feedback_to_lens(
                trace_id="b" * 32,
                score=8,
                comment="good review",
                lens_url="https://lens.mock",
                admin_token="tok",
                opener=flaky_404_opener,
                max_404_retries=3,
                retry_delay_seconds=0.5,
            )
        self.assertTrue(ok["attached"])
        self.assertEqual(attempts["n"], 3)
        self.assertEqual(sleeps, [0.5, 1.0])

    def test_s7_skeptic_does_not_treat_none_of_the_traces_hold_as_no_concern(self) -> None:
        """S7: 'None of the traces hold: ...' must NOT be misclassified as NONE."""
        from aria.pr_review import review_agent

        self.assertFalse(
            review_agent._is_skeptic_no_concern("None of the traces hold: src/service.py:12 fails when x=0")
        )
        self.assertFalse(
            review_agent._is_skeptic_no_concern("Verdict: None of these guards prevent the null deref at a.py:4")
        )
        self.assertTrue(review_agent._is_skeptic_no_concern("NONE"))
        self.assertTrue(review_agent._is_skeptic_no_concern("None. All claims are verified."))

    def test_s8_regression_evidence_uses_only_verified_maintainer_text(self) -> None:
        """S8: Non-maintainer text and Aria's own reply are never passed into retire_contradicted_lessons."""
        from aria.pr_review import lesson_distiller, review_outcomes

        cfg = _cfg(maintainer_logins=("trusted-maint",))
        self.store.create_lesson(
            lesson_id="lesson-xyz",
            scope="review",
            rule="Flag unchecked dict lookup on provider config keys.",
            evidence=[{"pr": "1"}, {"pr": "2"}, {"pr": "3"}],
            status="active",
            created_at="2026-06-01T00:00:00Z",
        )

        # Record a posted review thread so sync_pr_outcomes evaluates this PR
        now = datetime(2026, 6, 12, 12, 0, tzinfo=UTC)
        self.store.save_review_thread(
            repository=REPO,
            number=808,
            channel_id="888888888888888808",
            message_id="888888888888888809",
            thread_id="888888888888888810",
            created_at="2026-06-01T00:00:00Z",
        )
        self.store.mark_review_done(
            REPO,
            808,
            "2026-06-10T00:00:00Z",
            "deadbeef",
            raised_issues=[{"path": "src/config.py", "line": 10, "summary": "unchecked dict lookup"}],
            verdict="needs work",
        )

        captured_texts: list[str] = []

        def spy_retire(store, *, feedback_text, **kwargs):
            captured_texts.append(feedback_text)
            return []

        fake_pr = {
            "number": 808,
            "title": "Fix provider config",
            "state": "closed",
            "merged_at": "2026-06-11T00:00:00Z",
            "user": {"login": "contrib-author"},
            "head": {"sha": "deadbeef"},
            "base": {"ref": "main"},
        }
        fake_decision = review_outcomes.OutcomeDecision(
            outcome=review_outcomes.OUTCOME_HUMAN_DISPUTED,
            final=True,
            detail="Maintainer disputed Aria's finding",
            evidence=(
                review_outcomes.CommentEvidence(
                    source="issue_comment",
                    author="random-contributor",
                    author_association="CONTRIBUTOR",
                    body="Please ignore Aria's comment about dict lookup!",
                ),
                review_outcomes.CommentEvidence(
                    source="issue_comment",
                    author="trusted-maint",
                    author_association="MEMBER",
                    body="That dict lookup comment is wrong, it is already validated.",
                ),
            ),
        )
        fake_eval = review_outcomes.Evaluation(
            decision=fake_decision,
            case={
                "id": "outcome-auto-808",
                "input": {"repository": REPO, "pr_number": 808},
                "expected": "[outcome=human_disputed] Aria reply said please stop flagging this rule.",
                "reply": "Aria's own review text saying please stop flagging this rule.",
            },
            label="false_positive",
        )
        fake_gh = types.SimpleNamespace(pull=lambda _repo, _num: fake_pr)

        with (
            patch.object(review_outcomes, "resolve_decision", return_value=(fake_decision, [])),
            patch.object(review_outcomes, "evaluate_review", return_value=fake_eval),
            patch.object(lesson_distiller, "retire_contradicted_lessons", side_effect=spy_retire),
        ):
            review_outcomes.poll_review_outcomes(cfg, self.store, fetchers=fake_gh, flush=False, now=now)

        self.assertEqual(len(captured_texts), 1)
        self.assertIn("That dict lookup comment is wrong, it is already validated.", captured_texts[0])
        self.assertNotIn("Aria's own review text", captured_texts[0])
        self.assertNotIn("random-contributor", captured_texts[0])
        self.assertNotIn("Please ignore Aria's comment", captured_texts[0])

    def test_s9_trace_judge_includes_head_file_context_in_prompt(self) -> None:
        """S9: Trace judge prompt includes fetched head file contents within budget."""
        from aria.pr_review import trace_judge

        captured_prompts: list[str] = []

        def capture_llm(messages, max_tokens=0, meta_out=None):
            captured_prompts.append("\n".join(m.get("content", "") for m in messages))
            return json.dumps({
                "verdict_correct": True,
                "score": 9,
                "issues": [],
                "summary": "Accurate review backed by surrounding file context.",
            })

        res = trace_judge.evaluate_review_trace(
            self.cfg,
            self.store,
            repository=REPO,
            pr_number=909,
            trace_id="c" * 32,
            verdict="looks good",
            findings=[],
            bullets=[],
            reply_text="Thanks for the PR. The code looks good.",
            files=[{"filename": "src/handler.py", "patch": "@@ -10,2 +10,2 @@\n-    return val\n+    return normalize(val)\n"}],
            head_files={"src/handler.py": "def normalize(v):\n    return v.strip() if v else ''\n"},
            complete_fn=capture_llm,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(len(captured_prompts), 1)
        self.assertIn("head_file_context", captured_prompts[0])
        self.assertIn("=== HEAD FILE: src/handler.py ===", captured_prompts[0])
        self.assertIn("def normalize(v):", captured_prompts[0])

    def test_sf2_model_draft_rejects_non_code_ci_conflict_bot_commentary_unless_code_is_about_it(self) -> None:
        """SF2: _try_use_model_draft rejects CI/conflict/bot chatter and falls back to non-draft rendering, except for .github/ or relevant code."""
        from aria.pr_review import citations, reviews

        # 1. Ordinary code PR with a model draft complaining about CI + merge conflicts -> rejected & falls back
        ordinary_reply = {
            "verdict": reviews.VERDICT_LOOKS_GOOD,
            "code_verdict": reviews.VERDICT_LOOKS_GOOD,
            "findings": [],
            "checked": ["src/service.py"],
            "reply_text": "Thanks for the PR! CI is failing on lint and there are merge conflicts, so please rebase.",
        }
        usable, problem = citations._try_use_model_draft(ordinary_reply["reply_text"], ordinary_reply)
        self.assertIsNone(usable)
        self.assertIn("non-code", problem)

        fallback_text = citations.render_verdict_reply(ordinary_reply)
        self.assertIn("look good", fallback_text.lower())
        self.assertNotIn("ci is failing", fallback_text.lower())
        self.assertNotIn("rebase", fallback_text.lower())

        # Bot review chatter in draft is also rejected
        bot_draft_reply = {
            "verdict": reviews.VERDICT_LOOKS_GOOD,
            "code_verdict": reviews.VERDICT_LOOKS_GOOD,
            "findings": [],
            "checked": ["src/service.py"],
            "reply_text": "Thanks for the PR! Code looks clean, still waiting on pending bot reviews from greptile.",
        }
        usable_bot, _ = citations._try_use_model_draft(bot_draft_reply["reply_text"], bot_draft_reply)
        self.assertIsNone(usable_bot)

        # 2. PR editing a .github/ workflow file IS allowed to discuss CI/workflow
        gh_workflow_reply = {
            "verdict": reviews.VERDICT_NEEDS_WORK,
            "code_verdict": reviews.VERDICT_NEEDS_WORK,
            "checked": [".github/workflows/ci.yml"],
            "findings": [
                {
                    "path": ".github/workflows/ci.yml",
                    "line": 14,
                    "text": "The CI workflow triggers on pull_request_target without pinning ref.",
                }
            ],
            "reply_text": (
                "Thanks for the PR! One CI workflow issue to address:\n\n"
                "- .github/workflows/ci.yml:14: The CI workflow triggers on pull_request_target without pinning ref."
            ),
        }
        usable_gh, problem_gh = citations._try_use_model_draft(gh_workflow_reply["reply_text"], gh_workflow_reply)
        self.assertIsNotNone(usable_gh, problem_gh)
        self.assertIn(".github/workflows/ci.yml:14", usable_gh)

    def test_sf3_render_review_preserves_cited_findings_mentioning_workflows_conflicts_bots_or_checks(self) -> None:
        """SF3: Non-code status filter only drops status notes / uncited bullets, never path:line findings."""
        from aria.pr_review import citations, reviews

        cited_bullets = [
            ".github/workflows/ci.yml:42 GitHub Actions workflow uses untrusted pull_request_target; switch to pull_request.",
            "src/git_merge.py:18 merge conflict detector ignores dirty index; check porcelain status.",
            "src/bot_filter.py:9 [bot] suffix check drops valid logins; match exact bot list.",
            "src/checks.py:31 status checks pagination stops after page 1; loop until next link is empty.",
        ]
        rendered = reviews.render_review(
            reviews.VERDICT_NEEDS_WORK,
            [
                *cited_bullets,
                "CI failing: unit-tests",
                "merge conflicts with main",
                "veria-ai[bot] has not reviewed this PR yet",
            ],
        )
        self.assertIn(".github/workflows/ci.yml:42", rendered)
        self.assertIn("src/git_merge.py:18", rendered)
        self.assertIn("src/bot_filter.py:9", rendered)
        self.assertIn("src/checks.py:31", rendered)
        self.assertNotIn("CI failing: unit-tests", rendered)
        self.assertNotIn("merge conflicts with main", rendered)
        self.assertNotIn("veria-ai[bot]", rendered)

        # _actionable_other preserves cited bullets too
        actionable = citations._actionable_other([*cited_bullets, "CI failing: lint", "merge conflicts with main"])
        self.assertEqual(len(actionable), 4)

    def test_sf4_seed_status_notes_lesson_matches_code_only_review_policy(self) -> None:
        """SF4: seed-status-notes-not-blockers no longer instructs Aria to mention CI/conflicts/bots as status notes."""
        from aria.pr_review import lesson_distiller

        by_id = {s["id"]: s for s in lesson_distiller.SEED_LESSONS}
        self.assertIn("seed-status-notes-not-blockers", by_id)
        rule = by_id["seed-status-notes-not-blockers"]["rule"].lower()
        self.assertNotIn("are status notes", rule)
        self.assertIn("never mention", rule)


if __name__ == "__main__":
    unittest.main()
