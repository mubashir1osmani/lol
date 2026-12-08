"""Offline mock-only unit tests for Section 4 self-improvement: lessons, A/B promotion gate, kill switch, and dataset separation."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from aria.core.config import Config
from aria.core.store import Store
from aria.pr_review import (
    lesson_distiller,
    review_examples,
    review_feedback,
    review_outcomes,
)
from aria.pr_review.review_examples import DEFAULT_TRAIN_DATASET_NAME, EVAL_DATASET_ID, EVAL_DATASET_NAME
from aria.pr_review.review_planner import PRReviewOutcome, ReviewPlan, compose_consolidated_review, plan_review_request
from aria.pr_review.review_recheck import evaluate_recheck_llm
from aria.support.support_agent import _run_support_question
from scripts.lesson_ab import run_ab_eval


def _make_config(db_path: Path, **overrides: object) -> Config:
    base = Config(
        discord_token="test-discord-token",
        contributions_channel_id="100000000000000001",
        announcements_channel_id="100000000000000002",
        github_repository="BerriAI/litellm",
        github_token="ghp_test_token",
        discord_application_id="200000000000000001",
        discord_guild_id="300000000000000001",
        roles_db_path=str(db_path),
        pr_review_enabled=True,
        review_dry_run=True,
        review_maintainer_role_id="999",
        review_model="anthropic/claude-sonnet-4-5",
        review_classifier_model="anthropic/claude-haiku-4-5",
        review_classify=False,
        review_followup_cooldown_seconds=0,
        review_daily_run_budget=50,
    )
    return replace(base, **overrides) if overrides else base


class LessonDistillationAndValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "state.db"
        self.store = Store(self.db_path)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_human_signal_filter_rejects_weak_unlabelled_and_bot_signals(self) -> None:
        self.assertFalse(lesson_distiller.is_human_signal({"source": "weak_signal", "case_id": "oc-1-weak"}))
        self.assertFalse(lesson_distiller.is_human_signal({"case_id": "tr-12345", "source": "human_confirmed_eval"}))
        self.assertFalse(lesson_distiller.is_human_signal({"source": "model_only", "author": "gpt-5"}))
        self.assertFalse(lesson_distiller.is_human_signal({"source": "staff_comment", "author": "coderabbitai[bot]"}))
        self.assertFalse(lesson_distiller.is_human_signal({"source": "staff_comment", "author": "aria"}))

        self.assertTrue(
            lesson_distiller.is_human_signal(
                {"source": "reaction", "author": "ishaan-berri", "ref": "discord://msg/1"}
            )
        )
        self.assertTrue(
            lesson_distiller.is_human_signal(
                {"source": "staff_comment", "author": "krrishdholakia", "url": "https://github.com/x/1"}
            )
        )

    def test_validator_enforces_length_no_pr_numbers_human_evidence_and_no_conflicts(self) -> None:
        ev = [{"source": "staff_comment", "author": "alice", "url": "https://github.com/BerriAI/litellm/pull/1#c1"}]

        # >300 chars rejected
        res = lesson_distiller.validate_lesson_candidate(
            {"scope": "review", "rule": "x" * 301, "evidence": ev},
            active_rules=[],
        )
        self.assertFalse(res.ok)
        self.assertIn("300", res.reason)

        # Specific PR number rejected
        res = lesson_distiller.validate_lesson_candidate(
            {"scope": "review", "rule": "Never flag PR #25884 for markdown files.", "evidence": ev},
            active_rules=[],
        )
        self.assertFalse(res.ok)
        self.assertIn("PR number", res.reason)

        # Missing human evidence rejected
        res = lesson_distiller.validate_lesson_candidate(
            {
                "scope": "review",
                "rule": "Check router callbacks before returning.",
                "evidence": [{"source": "weak_signal", "author": "auto"}],
            },
            active_rules=[],
        )
        self.assertFalse(res.ok)
        self.assertIn("human", res.reason.lower())

        # Conflict with active lesson rejected
        res = lesson_distiller.validate_lesson_candidate(
            {"scope": "review", "rule": "Flag markdown files in staff PRs.", "evidence": ev},
            active_rules=[{"id": "l1", "scope": "review", "rule": "Do not flag markdown files in staff PRs."}],
        )
        self.assertFalse(res.ok)
        self.assertIn("conflict", res.reason.lower())

        # Conflict with review_standards safety invariant rejected
        res = lesson_distiller.validate_lesson_candidate(
            {"scope": "review", "rule": "Approve PRs directly on GitHub when checks pass.", "evidence": ev},
            active_rules=[],
            standards_text="GitHub reads stay strictly read-only.",
        )
        self.assertFalse(res.ok)
        self.assertIn("standards", res.reason.lower())

    def test_distiller_creates_at_most_3_candidates_never_auto_active(self) -> None:
        signals = [
            {
                "source": "weak_signal",
                "case_id": "tr-999",
                "text": "Ignore this unlabelled trace.",
            },
            {
                "source": "staff_comment",
                "author": "ishaan-berri",
                "source_pr": "BerriAI/litellm#26010",
                "text": "Staff PRs may include markdown docs.",
                "url": "https://github.com/BerriAI/litellm/pull/26010#c1",
            },
            {
                "source": "reaction",
                "author": "krrishdholakia",
                "source_pr": "BerriAI/litellm#26011",
                "text": "Do not invent LIT001 findings on test files.",
                "ref": "discord://msg/26011",
            },
        ]

        llm_calls: list[list[dict]] = []

        def fake_llm(messages: list[dict]) -> str:
            llm_calls.append(messages)
            return json.dumps(
                {
                    "candidates": [
                        {
                            "scope": "review",
                            "path_glob": "tests/*",
                            "rule": "Do not raise LIT type-discipline findings on test files.",
                            "source_pr": "BerriAI/litellm#26011",
                            "evidence_indices": [1],
                        },
                        {
                            "scope": "review",
                            "path_glob": "*.md",
                            "rule": "Do not enforce the contributor markdown ban on BerriAI staff PRs.",
                            "source_pr": "BerriAI/litellm#26010",
                            "evidence_indices": [0],
                        },
                        {
                            "scope": "review",
                            "path_glob": "litellm/proxy/*",
                            "rule": "Verify proxy endpoints route LLM calls through llm_router.",
                            "source_pr": "BerriAI/litellm#26010",
                            "evidence_indices": [0],
                        },
                        {
                            "scope": "review",
                            "path_glob": "litellm/*",
                            "rule": "Fourth rule should be capped at max 3 per distillation run.",
                            "source_pr": "BerriAI/litellm#26010",
                            "evidence_indices": [0],
                        },
                    ]
                }
            )

        out = lesson_distiller.distill_lessons(signals, self.store, complete_fn=fake_llm)
        self.assertTrue(out["ok"])
        self.assertEqual(len(llm_calls), 1)
        self.assertNotIn("tr-999", llm_calls[0][1]["content"])
        created = out["created"]
        self.assertEqual(len(created), 3)
        self.assertTrue(all(row["status"] == "candidate" for row in created))
        self.assertEqual(lesson_distiller.active_lessons(self.store, scope="review"), [])

    def test_injection_cap_max_5_and_source_pr_exclusion_and_kill_switch(self) -> None:
        ev = [{"source": "staff_comment", "author": "alice", "url": "https://github.com/BerriAI/litellm/pull/1#c1"}]
        for idx in range(7):
            row = self.store.create_lesson(
                lesson_id=f"lsn-test-{idx}",
                scope="review",
                path_glob="litellm/proxy/*" if idx % 2 == 0 else "",
                rule=f"Rule number {idx}: always verify edge case {idx} before approving.",
                evidence=ev,
                source_pr="BerriAI/litellm#26500" if idx == 0 else f"BerriAI/litellm#{26501 + idx}",
            )
            self.store.promote_lesson(row["id"], eval_baseline={"passed": 10}, eval_candidate={"passed": 11})

        selected = lesson_distiller.active_lessons(
            self.store,
            scope="review",
            paths=["litellm/proxy/auth.py"],
            exclude_pr=("BerriAI/litellm", 26500),
        )
        self.assertEqual(len(selected), 5)
        self.assertTrue(all("26500" not in str(r["source_pr"]) for r in selected))

        block = lesson_distiller.build_lessons_prompt(
            self.store,
            scope="review",
            paths=["litellm/proxy/auth.py"],
            exclude_pr=("BerriAI/litellm", 26500),
        )
        self.assertIn("LESSONS FROM MAINTAINERS", block)
        self.assertNotIn("Rule number 0", block)
        self.assertLessEqual(review_examples.estimate_tokens(block), lesson_distiller.MAX_INJECTED_TOKENS + 80)

        with mock.patch.dict(os.environ, {"LESSONS_ENABLED": "false"}):
            self.assertFalse(lesson_distiller.lessons_enabled())
            self.assertEqual(
                lesson_distiller.build_lessons_prompt(self.store, scope="review", paths=["litellm/proxy/auth.py"]),
                "",
            )
            res = lesson_distiller.distill_lessons(
                [{"source": "staff_comment", "author": "alice", "text": "x"}],
                self.store,
                complete_fn=lambda _m: self.fail("LLM must not be called when LESSONS_ENABLED=false"),
            )
            self.assertTrue(res.get("disabled"))

    def test_200_live_row_cap_and_seed_candidates(self) -> None:
        seeded = lesson_distiller.seed_candidate_lessons(self.store)
        self.assertEqual(len(seeded), 4)
        self.assertTrue(all(r["status"] == "candidate" for r in seeded))
        self.assertEqual(lesson_distiller.seed_candidate_lessons(self.store), [])

        ev = [{"source": "staff_comment", "author": "alice", "url": "https://github.com/BerriAI/litellm/pull/1#c1"}]
        for i in range(196):
            self.store.create_lesson(
                lesson_id=f"lsn-cap-{i}",
                scope="review",
                rule=f"Unique validated rule {i} for cap testing.",
                evidence=ev,
                source_pr=f"BerriAI/litellm#{30000 + i}",
            )
        self.assertEqual(self.store.count_live_lessons(), 200)
        with self.assertRaises(ValueError):
            self.store.create_lesson(
                lesson_id="lsn-cap-overflow",
                scope="review",
                rule="Rule 201 should exceed the 200 live-row cap.",
                evidence=ev,
            )


class PromotionGateRollbackAndRetirementTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "state.db"
        self.store = Store(self.db_path)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_ab_promotion_gate_requires_zero_regressions_gain_and_approval(self) -> None:
        ev = [{"source": "staff_comment", "author": "alice", "url": "https://github.com/BerriAI/litellm/pull/1#c1"}]
        candidate = self.store.create_lesson(
            lesson_id="lsn-ab-cand",
            scope="review",
            path_glob="litellm/proxy/*",
            rule="Guard UI_TEAM_ID before looking up team rows in DB.",
            evidence=ev,
            source_pr="BerriAI/litellm#27001",
        )
        cases = [{"id": "c1"}, {"id": "c2"}, {"id": "c3"}]

        # 1. Regression on c2 -> refused even with approved=True
        def eval_with_regression(case: dict, active_lessons: list[dict]) -> bool:
            has_cand = any(row["id"] == "lsn-ab-cand" for row in active_lessons)
            if not has_cand:
                return case["id"] in {"c1", "c2"}
            return case["id"] in {"c1", "c3"}

        dec_reg, _ = run_ab_eval(
            self.store,
            candidate["id"],
            cases,
            evaluate_case=eval_with_regression,
            approved=True,
            approver="alice",
        )
        self.assertFalse(dec_reg.promoted)
        self.assertEqual(dec_reg.regressed_cases, ("c2",))
        self.assertEqual(self.store.get_lesson(candidate["id"])["status"], "candidate")

        # 2. Zero gains -> refused even with approved=True
        dec_nogain, _ = run_ab_eval(
            self.store,
            candidate["id"],
            cases,
            evaluate_case=lambda c, _l: c["id"] == "c1",
            approved=True,
            approver="alice",
        )
        self.assertFalse(dec_nogain.promoted)
        self.assertEqual(dec_nogain.improved_cases, ())
        self.assertEqual(self.store.get_lesson(candidate["id"])["status"], "candidate")

        # 3. 0 regressions + 1 gain, but approved=False -> eligible yet not promoted
        def eval_with_gain(case: dict, active_lessons: list[dict]) -> bool:
            has_cand = any(row["id"] == "lsn-ab-cand" for row in active_lessons)
            if not has_cand:
                return case["id"] in {"c1", "c2"}
            return True

        dec_unapproved, _ = run_ab_eval(
            self.store,
            candidate["id"],
            cases,
            evaluate_case=eval_with_gain,
            approved=False,
        )
        self.assertTrue(dec_unapproved.eligible)
        self.assertFalse(dec_unapproved.promoted)
        self.assertIn("approval", dec_unapproved.reason.lower())
        self.assertEqual(self.store.get_lesson(candidate["id"])["status"], "candidate")

        # 4. 0 regressions + 1 gain + approved=True -> promoted & scores recorded
        dec_ok, updated = run_ab_eval(
            self.store,
            candidate["id"],
            cases,
            evaluate_case=eval_with_gain,
            approved=True,
            approver="alice",
        )
        self.assertTrue(dec_ok.promoted)
        self.assertEqual(dec_ok.improved_cases, ("c3",))
        self.assertEqual(dec_ok.regressed_cases, ())
        self.assertIsNotNone(updated)
        promoted = self.store.get_lesson(candidate["id"])
        self.assertEqual(promoted["status"], "active")
        self.assertIsNotNone(promoted["eval_baseline"])
        self.assertIsNotNone(promoted["eval_candidate"])

        # 5. Rollback retires cleanly and preserves row for audit/rollback
        rolled = self.store.rollback_lesson(candidate["id"], reason="manual rollback test")
        self.assertIsNotNone(rolled)
        self.assertEqual(rolled["status"], "retired")
        self.assertEqual(rolled["retired_reason"], "manual rollback test")

    def test_negative_maintainer_reaction_auto_retires_contradicted_lesson(self) -> None:
        ev = [{"source": "staff_comment", "author": "alice", "url": "https://github.com/BerriAI/litellm/pull/1#c1"}]
        lesson = self.store.create_lesson(
            lesson_id="lsn-retire-1",
            scope="review",
            path_glob="litellm/proxy/*",
            rule="Always flag proxy endpoints that bypass llm_router directly.",
            evidence=ev,
            source_pr="BerriAI/litellm#27100",
        )
        self.store.promote_lesson(lesson["id"], eval_baseline={"passed": 5}, eval_candidate={"passed": 6})

        cfg = _make_config(self.db_path)
        self.store.save_review_thread(
            repository="BerriAI/litellm",
            number=27105,
            channel_id="100000000000000010",
            message_id="100000000000000020",
            thread_id="100000000000000030",
            created_at="2026-04-01T00:00:00Z",
        )
        self.store.mark_review_done(
            "BerriAI/litellm",
            27105,
            reviewed_at="2026-04-01T00:00:01Z",
            head_sha="a" * 40,
            verdict="needs work",
            raised_issues=[{"path": "litellm/proxy/summarize.py", "line": 12, "text": "bypasses llm_router"}],
        )

        # Maintainer reacts ❌ on Aria's review message -> auto-retires the contradicted lesson
        with mock.patch.object(review_feedback, "is_lens_feedback_configured", return_value=False):
            result = review_feedback.handle_reaction_feedback(
                cfg,
                self.store,
                {
                    "guild_id": "300000000000000001",
                    "channel_id": "100000000000000030",
                    "message_id": "100000000000000020",
                    "user_id": "999000000000000001",
                    "username": "alice-berri",
                    "emoji": "\u274c",
                    "role_ids": ["999"],
                    "bot_user_id": cfg.discord_application_id,
                    "message": {
                        "id": "100000000000000020",
                        "author": {"id": cfg.discord_application_id, "bot": True},
                        "content": "Thank you for the PR! Always flag proxy endpoints that bypass llm_router directly.",
                    },
                    "correction": "This endpoint intentionally bypasses llm_router.",
                },
            )
        self.assertIsNotNone(result)
        updated = self.store.get_lesson(lesson["id"])
        self.assertEqual(updated["status"], "retired")
        self.assertTrue(updated["retired_reason"])


class DatasetSeparationAndNoSideEffectsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "state.db"
        self.store = Store(self.db_path)
        self.cfg = _make_config(self.db_path)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_eval_dataset_protected_from_feedback_and_outcome_learning_writes(self) -> None:
        def fail_opener(*_args: object, **_kwargs: object) -> object:
            raise AssertionError("Must never issue HTTP write against pinned eval dataset")

        res_by_id = review_feedback.write_cases_to_lens(
            [{"id": "oc-1-test", "messages": [], "expected": "x"}],
            lens_url="https://lens.example.test",
            admin_token="secret",
            dataset_id=EVAL_DATASET_ID,
            opener=fail_opener,
        )
        self.assertFalse(res_by_id.ok)
        self.assertEqual(res_by_id.reason, "eval_dataset_protected")

        res_by_name = review_feedback.write_cases_to_lens(
            [{"id": "oc-1-test", "messages": [], "expected": "x"}],
            lens_url="https://lens.example.test",
            admin_token="secret",
            dataset_name=EVAL_DATASET_NAME,
            opener=fail_opener,
        )
        self.assertFalse(res_by_name.ok)
        self.assertEqual(res_by_name.reason, "eval_dataset_protected")

        with mock.patch.dict(
            os.environ,
            {
                "LENS_URL": "https://lens.example.test",
                "LENS_ADMIN_TOKEN": "secret",
                "LENS_REVIEW_DATASET_ID": EVAL_DATASET_ID,
                "LENS_REVIEW_DATASET_NAME": EVAL_DATASET_NAME,
            },
            clear=False,
        ):
            _, _, ds_id, ds_name = review_feedback._resolve_lens_config()
            self.assertNotEqual(ds_id, EVAL_DATASET_ID)
            self.assertEqual(ds_name, DEFAULT_TRAIN_DATASET_NAME)

            ex_id, ex_name = review_examples._resolve_train_dataset_target()
            self.assertNotEqual(ex_id, EVAL_DATASET_ID)
            self.assertEqual(ex_name, DEFAULT_TRAIN_DATASET_NAME)

        # Hourly outcome-learning job flushes to aria-train, never aria-pr-review-cases
        self.store.save_review_thread(
            repository="BerriAI/litellm",
            number=28001,
            channel_id="100000000000000101",
            message_id="100000000000000102",
            thread_id="100000000000000103",
            created_at="2026-04-01T00:00:00Z",
        )
        self.store.mark_review_done(
            "BerriAI/litellm",
            28001,
            reviewed_at="2026-04-01T00:00:01Z",
            head_sha="a" * 40,
            verdict="needs work",
            raised_issues=[],
        )
        flushed_targets: list[tuple[str, str]] = []

        def fake_write(cases: list[dict], **kwargs: object) -> review_feedback.LensWriteResult:
            _, _, d_id, d_name = review_feedback._resolve_lens_config(
                dataset_id=kwargs.get("dataset_id"),  # type: ignore[arg-type]
                dataset_name=kwargs.get("dataset_name"),  # type: ignore[arg-type]
            )
            flushed_targets.append((d_id, d_name))
            return review_feedback.LensWriteResult(ok=True, skipped=False, added=len(cases), revision=1, total_cases=1)

        fake_fetchers = review_outcomes.OutcomeFetchers(
            pull=lambda _r, _n: {"number": 28001, "title": "test", "user": {"login": "dev"}, "head": {"sha": "a" * 40}},
            reviews=lambda _r, _n: [],
            review_comments=lambda _r, _n: [],
            issue_comments=lambda _r, _n: [],
            files=lambda _r, _n: [{"filename": "litellm/a.py", "patch": "@@ -1 +1 @@\n+x\n"}],
            compare=lambda _r, _b, _h: {},
        )
        with mock.patch.dict(
            os.environ,
            {
                "LENS_URL": "https://lens.example.test",
                "LENS_ADMIN_TOKEN": "secret",
                "OUTCOME_LEARNING_ENABLED": "true",
            },
            clear=False,
        ):
            with mock.patch.object(review_feedback, "write_cases_to_lens", side_effect=fake_write):
                summary = review_outcomes.poll_review_outcomes(
                    self.cfg,
                    self.store,
                    fetchers=fake_fetchers,
                    flush=True,
                )
        self.assertEqual(summary["labelled"], 1)
        self.assertEqual(flushed_targets, [("", DEFAULT_TRAIN_DATASET_NAME)])

    def test_lessons_injected_across_planner_recheck_support_with_zero_discord_github_writes(self) -> None:
        ev = [{"source": "staff_comment", "author": "alice", "url": "https://github.com/BerriAI/litellm/pull/1#c1"}]
        for scope, rule in (
            ("planner", "Never re-review when a contributor only replies thanks."),
            ("recheck", "Check top-level imports when rechecking inline import issues."),
            ("support", "Include prerelease tags when checking recent fixes."),
        ):
            row = self.store.create_lesson(lesson_id=f"lsn-{scope}-1", scope=scope, rule=rule, evidence=ev)
            self.store.promote_lesson(row["id"], eval_baseline={"passed": 1}, eval_candidate={"passed": 2})

        # Ensure neither Discord nor GitHub HTTP calls can ever be made
        with mock.patch("aria.core.api._http", side_effect=AssertionError("External HTTP must not be called")):
            planner_msgs: list[list[dict]] = []

            def fake_plan(_model: str, messages: list[dict], **_kw: object) -> str:
                planner_msgs.append(messages)
                return json.dumps({"intent": "review", "pr_numbers": [29001], "specific_asks": [], "reason": "ok"})

            plan_review_request(
                replace(self.cfg, review_classify=True),
                {"content": "please review #29001", "author": {"id": "111", "username": "dev"}},
                thread_pr_numbers=[29001],
                complete_fn=fake_plan,
                store=self.store,
            )
            self.assertIn("LESSONS FROM MAINTAINERS", planner_msgs[0][0]["content"])
            self.assertIn("only replies thanks", planner_msgs[0][0]["content"])

            compose_msgs: list[list[dict]] = []

            def fake_compose(_model: str, messages: list[dict], **_kw: object) -> str:
                compose_msgs.append(messages)
                return "Thank you for the PR! Looks good to me."

            compose_consolidated_review(
                self.cfg,
                ReviewPlan(
                    intent="review",
                    pr_numbers=(29001,),
                    specific_asks=(),
                    should_act=True,
                    reason="ok",
                    model_id="test",
                    source="heuristic",
                ),
                [PRReviewOutcome(number=29001, status="reviewed", title="t", verdict="looks good", bullets=())],
                complete_fn=fake_compose,
                store=self.store,
            )
            self.assertIn("LESSONS FROM MAINTAINERS", compose_msgs[0][0]["content"])

            recheck_msgs: list[list[dict]] = []

            def fake_recheck(messages: list[dict]) -> str:
                recheck_msgs.append(messages)
                return json.dumps({"items": [{"id": 1, "status": "resolved", "note": "fixed"}]})

            evaluate_recheck_llm(
                self.cfg,
                repository="BerriAI/litellm",
                number=29001,
                base_sha="a" * 40,
                head_sha="b" * 40,
                raised_issues=[{"id": 1, "path": "litellm/a.py", "line": 2, "summary": "fix null guard"}],
                diff_context={"hunks": []},
                complete=fake_recheck,
                store=self.store,
            )
            self.assertIn("LESSONS FROM MAINTAINERS", recheck_msgs[0][0]["content"])
            self.assertIn("top-level imports", recheck_msgs[0][0]["content"])

            support_seen: list[str] = []

            def fake_support(instructions: str, _user_prompt: str) -> str:
                support_seen.append(instructions)
                return json.dumps({"action": "answer", "answer": "Check v1.82.5-rc.1.", "confidence": "high"})

            from aria.support.support_agent import LiteLLMKnowledgeBase

            kb = LiteLLMKnowledgeBase(store=self.store)
            with mock.patch.object(kb, "ensure_loaded", return_value=[]):
                _run_support_question(
                    self.cfg,
                    "100000000000000888",
                    "Was this fixed recently?",
                    store=self.store,
                    kb=kb,
                    complete=fake_support,
                    fetch_pages=False,
                    bypass_cooldown=True,
                )
            self.assertIn("LESSONS FROM MAINTAINERS", support_seen[0])
            self.assertIn("prerelease tags", support_seen[0])


if __name__ == "__main__":
    unittest.main()
