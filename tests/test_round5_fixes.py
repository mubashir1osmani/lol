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

        # 2. Unclosed fenced + truncated JSON with score
        unclosed_trunc = '```json\n{"passed": false, "score": 0.25, "scores": {"citation": 0.0, "tone": 1.0}, "reason": "missed null check in'
        parsed_trunc = lesson_ab_job.parse_judge_verdict_tolerant(unclosed_trunc)
        self.assertIsNotNone(parsed_trunc)
        self.assertFalse(parsed_trunc["passed"])
        self.assertAlmostEqual(parsed_trunc["score"], 0.25)
        self.assertEqual(parsed_trunc["scores"]["citation"], 0.0)
        self.assertIn("missed null check", parsed_trunc["reason"])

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
        # 6. Prose + embedded fenced JSON
        prose_fenced = 'Checking rubric:\n```json\n{"passed": false, "reason": "wrong verdict"}\n```'
        pf = lesson_ab_job.parse_judge_verdict_tolerant(prose_fenced)
        self.assertIsNotNone(pf)
        self.assertFalse(pf["passed"])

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
        self.assertEqual(sent["body"]["trace_id"], trace_id)
        self.assertEqual(sent["body"]["score"], 2)
        self.assertEqual(sent["body"]["user"], "aria-trace-judge")
        self.assertIn("non_code_status", sent["body"]["comment"])

        # Stored locally keyed by trace_id
        stored = trace_judge.get_trace_judge_result(self.store, trace_id)
        self.assertIsNotNone(stored)
        self.assertEqual(stored["trace_id"], trace_id)
        self.assertFalse(stored["verdict_correct"])
        self.assertTrue(stored["lens_attached"])

        # Fallback to session_id (and NOT trace_id) when trace_id is empty
        fallback_reqs: list[dict] = []

        def fb_opener(req, timeout=None):
            fallback_reqs.append(json.loads(req.data.decode("utf-8")))
            return _FakeHTTPResponse({"ok": True})

        fb_res = trace_judge.attach_trace_judge_feedback_to_lens(
            trace_id="",
            session_id=session_id,
            score=7,
            comment="Solid review",
            lens_url="https://lens.mock",
            admin_token="admin-secret-tok",
            opener=fb_opener,
        )
        self.assertTrue(fb_res["attached"])
        self.assertEqual(set(fallback_reqs[0].keys()), {"score", "comment", "user", "session_id"})
        self.assertNotIn("trace_id", fallback_reqs[0])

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


if __name__ == "__main__":
    unittest.main()
