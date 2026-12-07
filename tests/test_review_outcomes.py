"""Offline tests for comment-based outcome learning (merge/close state ignored, mocks only)."""

from __future__ import annotations

import inspect
import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

from aria.core.schedule import UTC, iso
from aria.core.store import Store
from aria.pr_review.review_examples import (
    ExampleQuery,
    LABEL_EMPTY_REVIEW,
    OUTCOME_CASE_ID_RE,
    build_few_shot_prompt,
    parse_dataset_cases,
    select_similar_examples,
)
from aria.pr_review.review_feedback import (
    case_dedupe_key,
    extract_case_pr_number,
    flush_feedback_queue,
    is_feedback_case,
    merge_dataset_cases,
)
from aria.pr_review.review_outcomes import (
    OUTCOME_EMPTY_REVIEW,
    OUTCOME_HUMAN_CONFIRMED,
    OUTCOME_HUMAN_DISPUTED,
    OUTCOME_HUMAN_MISSED_ISSUE,
    OutcomeFetchers,
    ReviewRecord,
    assess_outcome,
    assign_label,
    default_fetchers,
    evaluate_review,
    has_code_grounded_findings,
    is_bot_comment,
    is_bot_user,
    issues_addressed,
    poll_review_outcomes,
    resolve_decision,
    select_review_record,
)
from tests.test_review_feedback import LENS_TOKEN, LENS_URL, _FakeLensServer, _make_config

REPO = "BerriAI/litellm"
NOW = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
REVIEWED_AT = iso(NOW - timedelta(hours=12))
AFTER_REVIEW = iso(NOW - timedelta(hours=2))
BEFORE_REVIEW = iso(NOW - timedelta(hours=24))
SHA_REVIEWED = "a" * 40
SHA_UPDATED = "b" * 40
CHANNEL = "1391835163780186154"


def _pull(
    number: int,
    *,
    state: str = "open",
    merged: bool = False,
    head: str = SHA_REVIEWED,
    author: str = "contributor",
    title: str = "feat(proxy): scheduled budgets",
) -> dict:
    return {
        "number": number,
        "title": title,
        "state": state,
        "merged": merged,
        "merged_at": iso(NOW - timedelta(days=10)) if merged else None,
        "closed_at": iso(NOW - timedelta(days=10)) if state == "closed" else None,
        "head": {"sha": head},
        "user": {"login": author, "type": "User"},
    }


def _review(login: str, state: str, body: str = "", *, user_type: str = "User", submitted_at: str = AFTER_REVIEW) -> dict:
    return {
        "id": 1,
        "user": {"login": login, "type": user_type},
        "state": state,
        "body": body,
        "submitted_at": submitted_at,
    }


def _inline(
    login: str,
    body: str,
    *,
    path: str = "litellm/proxy/budget.py",
    line: int = 12,
    user_type: str = "User",
    created_at: str = AFTER_REVIEW,
) -> dict:
    return {
        "id": 10,
        "user": {"login": login, "type": user_type},
        "body": body,
        "path": path,
        "line": line,
        "created_at": created_at,
    }


def _comment(
    login: str,
    body: str,
    *,
    user_type: str = "User",
    created_at: str = AFTER_REVIEW,
    app_slug: str = "",
) -> dict:
    item: dict = {
        "id": 20,
        "user": {"login": login, "type": user_type},
        "body": body,
        "created_at": created_at,
    }
    if app_slug:
        item["performed_via_github_app"] = {"slug": app_slug}
    return item


def _fetchers(
    *,
    pull: dict,
    reviews: list[dict] | None = None,
    review_comments: list[dict] | None = None,
    issue_comments: list[dict] | None = None,
    files: list[dict] | None = None,
    compare_files: list[dict] | None = None,
) -> OutcomeFetchers:
    default_files = [
        {
            "filename": "litellm/proxy/budget.py",
            "patch": "@@ -10,3 +10,5 @@\n+bad = scan(payload)\n",
            "additions": 2,
            "deletions": 0,
        },
        {
            "filename": "tests/test_budget.py",
            "patch": "@@ -1,1 +1,2 @@\n+assert True\n",
            "additions": 1,
            "deletions": 0,
        },
    ]
    pr_files = files if files is not None else default_files

    return OutcomeFetchers(
        pull=lambda _r, _n: pull,
        files=lambda _r, _n: list(pr_files),
        compare=lambda _r, _b, _h: {"files": list(compare_files or [])},
        reviews=lambda _r, _n: list(reviews or []),
        review_comments=lambda _r, _n: list(review_comments or []),
        issue_comments=lambda _r, _n: list(issue_comments or []),
    )


class MergeStateIgnoredAndBotFilteringTests(unittest.TestCase):
    def test_merged_and_closed_pr_without_human_comments_stays_pending(self) -> None:
        issue = {"path": "litellm/proxy/budget.py", "line": 12, "summary": "missing null guard on budget"}
        for rec in (
            ReviewRecord("looks good", (), head_sha=SHA_REVIEWED, reviewed_at=REVIEWED_AT),
            ReviewRecord("needs work", (issue,), head_sha=SHA_REVIEWED, reviewed_at=REVIEWED_AT),
        ):
            for pr in (
                _pull(101, state="closed", merged=True),
                _pull(102, state="closed", merged=False),
                _pull(103, state="open", merged=False),
            ):
                decision = assess_outcome(rec, pull=pr, now=NOW)
                self.assertEqual(decision.outcome, "", f"merge/close state must not label PR #{pr['number']}")
                self.assertFalse(decision.final)
                self.assertIsNotNone(decision.next_check)

    def test_bot_comments_are_completely_ignored(self) -> None:
        self.assertTrue(is_bot_user({"login": "greptile-apps[bot]", "type": "Bot"}))
        self.assertTrue(is_bot_user({"login": "coderabbitai[bot]", "type": "User"}))
        self.assertTrue(is_bot_user({"login": "aria-bot", "type": "User"}))
        self.assertTrue(is_bot_user({"login": "veria", "type": "User"}))
        self.assertTrue(is_bot_comment(_comment("human-alias", "looks broken", app_slug="greptile-apps")))
        self.assertFalse(is_bot_user({"login": "krrishdholakia", "type": "User"}))

        rec = ReviewRecord("looks good", (), head_sha=SHA_REVIEWED, reviewed_at=REVIEWED_AT)
        decision = assess_outcome(
            rec,
            pull=_pull(200, state="open", merged=False),
            reviews=[
                _review("greptile-apps[bot]", "CHANGES_REQUESTED", "This will crash on None.", user_type="Bot"),
                _review("coderabbitai[bot]", "APPROVED", "LGTM", user_type="Bot"),
            ],
            review_comments=[
                _inline("copilot-pull-request-reviewer", "Bug: unhandled exception here", user_type="Bot"),
                _inline("aria", "I found a bug in budget.py", user_type="User"),
            ],
            issue_comments=[
                _comment("github-actions[bot]", "CI failed: smoke test broken", user_type="Bot"),
                _comment("litellm-bot", "Good catch, please fix", user_type="User"),
            ],
            now=NOW,
        )
        self.assertEqual(decision.outcome, "")
        self.assertIn("no human comments", decision.detail)


class CommentBasedLabelingTests(unittest.TestCase):
    def test_human_raises_issue_aria_missed_labels_missed_issue(self) -> None:
        rec = ReviewRecord("looks good", (), head_sha=SHA_REVIEWED, reviewed_at=REVIEWED_AT)
        # Open PR, human leaves CHANGES_REQUESTED review
        d1 = assess_outcome(
            rec,
            pull=_pull(301, state="open"),
            reviews=[_review("maintainer1", "CHANGES_REQUESTED", "This bypasses auth when header is blank.")],
            now=NOW,
        )
        self.assertEqual(d1.outcome, OUTCOME_HUMAN_MISSED_ISSUE)
        self.assertEqual(assign_label(rec, d1.outcome)[0], "missed_issue")

        # Open PR, human leaves inline comment on a bug Aria missed
        d2 = assess_outcome(
            rec,
            pull=_pull(302, state="open"),
            review_comments=[_inline("reviewer2", "Race condition here when two requests update cache simultaneously.")],
            now=NOW,
        )
        self.assertEqual(d2.outcome, OUTCOME_HUMAN_MISSED_ISSUE)
        self.assertEqual(assign_label(rec, d2.outcome)[0], "missed_issue")

        # Aria flagged file A, but human raised an unrelated bug on file B (and nobody agreed/fixed file A)
        rec_a = ReviewRecord(
            "needs work",
            ({"path": "litellm/proxy/a.py", "line": 10, "summary": "nit on helper name"},),
            head_sha=SHA_REVIEWED,
            reviewed_at=REVIEWED_AT,
        )
        d3 = assess_outcome(
            rec_a,
            pull=_pull(303, state="open"),
            review_comments=[_inline("maintainer1", "SQL injection vulnerability here!", path="litellm/proxy/b.py", line=99)],
            now=NOW,
        )
        self.assertEqual(d3.outcome, OUTCOME_HUMAN_MISSED_ISSUE)
        self.assertEqual(assign_label(rec_a, d3.outcome)[0], "missed_issue")

    def test_human_agrees_or_repeats_finding_labels_correct_catch(self) -> None:
        issue = {"path": "litellm/proxy/budget.py", "line": 12, "summary": "scan(payload) blocks the hot path"}
        rec = ReviewRecord("needs work", (issue,), head_sha=SHA_REVIEWED, reviewed_at=REVIEWED_AT)

        # Inline review thread on same file/lines Aria flagged
        d_inline = assess_outcome(
            rec,
            pull=_pull(310, state="open"),
            review_comments=[_inline("maintainer1", "Please move this off the request hot path.", path="litellm/proxy/budget.py", line=13)],
            now=NOW,
        )
        self.assertEqual(d_inline.outcome, OUTCOME_HUMAN_CONFIRMED)
        self.assertEqual(assign_label(rec, d_inline.outcome)[0], "correct_catch")

        # General PR comment agreeing with Aria
        d_agree = assess_outcome(
            rec,
            pull=_pull(311, state="open"),
            issue_comments=[_comment("maintainer2", "Good catch by Aria on budget.py, this needs to be fixed.")],
            now=NOW,
        )
        self.assertEqual(d_agree.outcome, OUTCOME_HUMAN_CONFIRMED)
        self.assertEqual(assign_label(rec, d_agree.outcome)[0], "correct_catch")

    def test_contributor_fixes_flagged_lines_via_comment_or_commit_labels_correct_catch(self) -> None:
        issue = {"path": "litellm/proxy/budget.py", "line": 12, "summary": "missing null guard"}
        rec = ReviewRecord("needs work", (issue,), head_sha=SHA_REVIEWED, reviewed_at=REVIEWED_AT)

        # Contributor replies "Fixed!" on open PR
        d_comment = assess_outcome(
            rec,
            pull=_pull(320, state="open", author="alice"),
            issue_comments=[_comment("alice", "Good catch, fixed in the latest commit!")],
            now=NOW,
        )
        self.assertEqual(d_comment.outcome, OUTCOME_HUMAN_CONFIRMED)
        self.assertEqual(assign_label(rec, d_comment.outcome)[0], "correct_catch")

        # Contributor pushes a commit touching the flagged lines on an OPEN PR (even without commenting)
        pull_open_updated = _pull(321, state="open", merged=False, head=SHA_UPDATED, author="alice")
        gh = _fetchers(
            pull=pull_open_updated,
            compare_files=[{
                "filename": "litellm/proxy/budget.py",
                "status": "modified",
                "patch": "@@ -10,5 +10,6 @@\n-bad = scan(payload)\n+safe = guarded_scan(payload)\n",
            }],
        )
        decision, addressed = resolve_decision(pull_open_updated, rec, gh, repository=REPO, now=NOW)
        self.assertEqual(addressed, (True,))
        self.assertEqual(decision.outcome, OUTCOME_HUMAN_CONFIRMED)
        self.assertEqual(assign_label(rec, decision.outcome, addressed)[0], "correct_catch")

    def test_maintainer_or_contributor_dispute_with_no_fix_labels_false_positive(self) -> None:
        issue = {"path": "litellm/proxy/budget.py", "line": 12, "summary": "possible None dereference"}
        rec = ReviewRecord("needs work", (issue,), head_sha=SHA_REVIEWED, reviewed_at=REVIEWED_AT)

        # Maintainer disputes with no fix
        d_maint = assess_outcome(
            rec,
            pull=_pull(330, state="open"),
            issue_comments=[_comment("maintainer1", "This is a false positive, payload is already validated upstream.")],
            addressed=(False,),
            now=NOW,
        )
        self.assertEqual(d_maint.outcome, OUTCOME_HUMAN_DISPUTED)
        self.assertEqual(assign_label(rec, d_maint.outcome, (False,))[0], "false_positive")

        # Contributor pushes back / disagrees with no fix
        d_contrib = assess_outcome(
            rec,
            pull=_pull(331, state="open", author="bob"),
            review_comments=[_inline("bob", "Disagree — this is intentional and already handled by caller.")],
            addressed=(False,),
            now=NOW,
        )
        self.assertEqual(d_contrib.outcome, OUTCOME_HUMAN_DISPUTED)
        self.assertEqual(assign_label(rec, d_contrib.outcome, (False,))[0], "false_positive")

        # Maintainer approves PR outright without any fix to Aria's flagged lines
        d_approved = assess_outcome(
            rec,
            pull=_pull(332, state="open"),
            reviews=[_review("maintainer1", "APPROVED", "LGTM")],
            addressed=(False,),
            now=NOW,
        )
        self.assertEqual(d_approved.outcome, OUTCOME_HUMAN_DISPUTED)
        self.assertEqual(assign_label(rec, d_approved.outcome, (False,))[0], "false_positive")

    def test_human_approval_confirms_aria_looks_good(self) -> None:
        rec = ReviewRecord("looks good", (), head_sha=SHA_REVIEWED, reviewed_at=REVIEWED_AT)
        decision = assess_outcome(
            rec,
            pull=_pull(340, state="open"),
            reviews=[_review("maintainer1", "APPROVED", "Looks good to me!")],
            now=NOW,
        )
        self.assertEqual(decision.outcome, OUTCOME_HUMAN_CONFIRMED)
        self.assertEqual(assign_label(rec, decision.outcome)[0], "correct_approval")


class EmptyReviewDefectLabelTests(unittest.TestCase):
    def test_empty_or_gate_only_needs_work_is_flagged_as_defect_regardless_of_comments(self) -> None:
        self.assertFalse(has_code_grounded_findings(()))
        self.assertFalse(has_code_grounded_findings(({"path": "", "summary": "ci failing: smoke"},)))
        self.assertFalse(has_code_grounded_findings(({"path": "", "summary": "waiting on bot reviews"},)))
        self.assertTrue(has_code_grounded_findings(({"path": "litellm/proxy/budget.py", "line": 12, "summary": "bug"},)))

        # Zero findings on an OPEN PR with ZERO comments -> still flagged immediately as empty_review!
        empty_rec = ReviewRecord("needs work", (), head_sha=SHA_REVIEWED, reviewed_at=REVIEWED_AT)
        d_empty = assess_outcome(empty_rec, pull=_pull(401, state="open"), now=NOW)
        self.assertEqual(d_empty.outcome, OUTCOME_EMPTY_REVIEW)
        self.assertTrue(d_empty.final)
        self.assertEqual(assign_label(empty_rec, d_empty.outcome)[0], LABEL_EMPTY_REVIEW)

        # Gate-only bullets on a closed/merged PR even if a human later commented -> still empty_review defect!
        gate_only_rec = ReviewRecord(
            "doesn't meet our standards",
            ({"path": "", "summary": "ci failing: OSV Scan, smoke"},),
            head_sha=SHA_REVIEWED,
            reviewed_at=REVIEWED_AT,
        )
        d_gate = assess_outcome(
            gate_only_rec,
            pull=_pull(402, state="open"),
            reviews=[_review("maintainer1", "APPROVED", "LGTM")],
            now=NOW,
        )
        self.assertEqual(d_gate.outcome, OUTCOME_EMPTY_REVIEW)
        self.assertTrue(d_gate.final)
        self.assertEqual(assign_label(gate_only_rec, d_gate.outcome)[0], LABEL_EMPTY_REVIEW)


class IssuesAddressedAndRecordSelectionTests(unittest.TestCase):
    def test_issues_addressed_matches_changed_hunks(self) -> None:
        issues = [
            {"path": "litellm/proxy/budget.py", "line": 12, "summary": "bug"},
            {"path": "litellm/proxy/other.py", "line": 90, "summary": "untouched"},
        ]
        compare = [
            {"filename": "litellm/proxy/budget.py", "status": "modified", "patch": "@@ -10,4 +10,5 @@\n-old\n+new\n"},
            {"filename": "litellm/proxy/other.py", "status": "modified", "patch": "@@ -200,2 +200,2 @@\n-x\n+y\n"},
        ]
        self.assertEqual(issues_addressed(issues, compare), (True, False))

    def test_select_review_record_prefers_first_substantive_review_or_legacy_fallback(self) -> None:
        history = [
            {"verdict": "needs work", "issues_json": json.dumps([{"path": "a.py", "line": 5, "summary": "bug"}]), "head_sha": SHA_REVIEWED, "reviewed_at": REVIEWED_AT},
            {"verdict": "looks good", "issues_json": "[]", "head_sha": SHA_UPDATED, "reviewed_at": AFTER_REVIEW},
        ]
        rec = select_review_record(history, None)
        assert rec is not None
        self.assertEqual(rec.verdict, "needs work")
        self.assertEqual(len(rec.issues), 1)
        self.assertFalse(rec.legacy)

        legacy = select_review_record([], {"last_verdict": "looks good", "raised_issues_json": "[]", "head_sha": SHA_REVIEWED})
        assert legacy is not None
        self.assertTrue(legacy.legacy)


class DatasetCompatibilityAndRetrievalTests(unittest.TestCase):
    def _eval_case(self, number: int, record: ReviewRecord, *, reviews=(), review_comments=(), issue_comments=()) -> dict:
        pr = _pull(number, state="open")
        gh = _fetchers(
            pull=pr,
            reviews=list(reviews),
            review_comments=list(review_comments),
            issue_comments=list(issue_comments),
        )
        ev = evaluate_review(REPO, number, record, gh, now=NOW)
        assert ev.case is not None
        return ev.case

    def test_existing_legacy_and_new_case_ids_remain_compatible(self) -> None:
        for cid in (
            "oc-100-merged_clean",
            "oc-101-reverted",
            "oc-102-fixed_after_review",
            "oc-103-closed_unmerged",
            "oc-200-human_missed_issue",
            "oc-201-human_confirmed",
            "oc-202-human_disputed",
            "oc-203-empty_review",
        ):
            self.assertIsNotNone(OUTCOME_CASE_ID_RE.match(cid), cid)
            stub = {"id": cid, "expected": f"[source: outcome-auto 2026-12-20 label=correct_catch outcome={cid.split('-', 2)[2]}]\n\nLesson"}
            self.assertTrue(is_feedback_case(stub))
            self.assertEqual(extract_case_pr_number(stub), int(cid.split("-")[1]))
            self.assertTrue(case_dedupe_key(stub).startswith(f"pr{cid.split('-')[1]}:outcome:"))

    def test_merge_replaces_older_outcome_for_same_pr_including_legacy_ids(self) -> None:
        seed = {"id": "seed-1", "messages": [{"role": "user", "content": "PR #1"}], "expected": "seed"}
        legacy = {
            "id": "oc-54147-merged_clean",
            "messages": [{"role": "user", "content": "PR #54147"}],
            "expected": "[source: outcome-auto 2026-12-01 label=correct_approval outcome=merged_clean]\n\nOld.",
        }
        rec = ReviewRecord("looks good", (), head_sha=SHA_REVIEWED, reviewed_at=REVIEWED_AT)
        newer = self._eval_case(
            54147,
            rec,
            reviews=[_review("maintainer1", "CHANGES_REQUESTED", "This crashes when team is None.")],
        )
        self.assertEqual(newer["id"], "oc-54147-human_missed_issue")

        merged, added = merge_dataset_cases([seed, legacy], [newer], max_cases=10)
        self.assertEqual(added, 1)
        self.assertEqual([c["id"] for c in merged], ["seed-1", "oc-54147-human_missed_issue"])

    def test_mistake_and_empty_review_lessons_weight_higher_in_retrieval(self) -> None:
        issue = {"path": "litellm/proxy/budget.py", "line": 12, "summary": "missing check"}
        c_missed = self._eval_case(
            1,
            ReviewRecord("looks good", (), head_sha=SHA_REVIEWED, reviewed_at=REVIEWED_AT),
            reviews=[_review("m1", "CHANGES_REQUESTED", "This breaks budget limits on team keys.")],
        )
        c_empty = self._eval_case(
            2,
            ReviewRecord("needs work", (), head_sha=SHA_REVIEWED, reviewed_at=REVIEWED_AT),
        )
        c_fp = self._eval_case(
            3,
            ReviewRecord("needs work", (issue,), head_sha=SHA_REVIEWED, reviewed_at=REVIEWED_AT),
            issue_comments=[_comment("m1", "False positive, already handled.")],
        )
        c_catch = self._eval_case(
            4,
            ReviewRecord("needs work", (issue,), head_sha=SHA_REVIEWED, reviewed_at=REVIEWED_AT),
            issue_comments=[_comment("m1", "Good catch, please fix this.")],
        )
        examples = parse_dataset_cases({"cases": [c_catch, c_fp, c_empty, c_missed]})
        weights = {ex.case_id: ex.weight for ex in examples}
        self.assertGreater(weights["oc-1-human_missed_issue"], weights["oc-2-empty_review"])
        self.assertGreater(weights["oc-2-empty_review"], weights["oc-3-human_disputed"])
        self.assertGreater(weights["oc-3-human_disputed"], weights["oc-4-human_confirmed"])

        query = ExampleQuery(kind="pr_review", title="budget", file_paths=("litellm/proxy/budget.py",))
        selected = select_similar_examples(examples, query, max_examples=2)
        self.assertEqual([ex.case_id for ex in selected], ["oc-1-human_missed_issue", "oc-2-empty_review"])
        prompt = build_few_shot_prompt(query, examples=selected)
        self.assertIn("Missed issue", prompt)
        self.assertIn("Empty review defect", prompt)


class PollLoopIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.tmp.name) / "state.db")
        self.config = _make_config(self.tmp.name)
        self.lens = _FakeLensServer()

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def _record_review(self, number: int, verdict: str, issues: list[dict], *, sha: str = SHA_REVIEWED) -> None:
        self.store.save_review_thread(
            repository=REPO,
            number=number,
            channel_id=CHANNEL,
            message_id=str(1500000000000000000 + number),
            thread_id=str(1600000000000000000 + number),
            created_at=REVIEWED_AT,
        )
        self.store.mark_review_done(REPO, number, REVIEWED_AT, sha, raised_issues=issues, verdict=verdict)

    def test_poll_labels_from_comments_and_empty_defect_ignores_merge_and_flushes_to_lens(self) -> None:
        issue = {"path": "litellm/proxy/budget.py", "line": 12, "summary": "hot-path scan"}
        # #10: open PR, Aria approved, human requests changes -> missed_issue
        self._record_review(10, "looks good", [])
        # #11: open PR, Aria flagged budget.py:12, human agrees -> correct_catch
        self._record_review(11, "needs work", [issue])
        # #12: merged PR with NO human comments -> pending (merge status ignored!)
        self._record_review(12, "looks good", [])
        # #13: open PR, Aria said needs work with NO code findings -> empty_review defect immediately
        self._record_review(13, "needs work", [])

        pulls = {
            10: _pull(10, state="open", merged=False),
            11: _pull(11, state="open", merged=False),
            12: _pull(12, state="closed", merged=True),
            13: _pull(13, state="open", merged=False),
        }
        reviews_by_pr = {
            10: [_review("maintainer1", "CHANGES_REQUESTED", "This breaks streaming retries.")],
            11: [],
            12: [],
            13: [],
        }
        comments_by_pr = {
            10: [],
            11: [_comment("maintainer2", "Good catch, please fix budget.py.")],
            12: [_comment("greptile-apps[bot]", "LGTM", user_type="Bot")],
            13: [],
        }
        gh = OutcomeFetchers(
            pull=lambda _r, n: pulls[n],
            files=lambda _r, _n: [{"filename": "litellm/proxy/budget.py", "patch": "@@ -1,1 +1,2 @@\n+x\n"}],
            compare=lambda _r, _b, _h: {"files": []},
            reviews=lambda _r, n: reviews_by_pr[n],
            review_comments=lambda _r, _n: [],
            issue_comments=lambda _r, n: comments_by_pr[n],
        )

        with mock.patch.dict(os.environ, {"LENS_URL": LENS_URL, "LENS_ADMIN_TOKEN": LENS_TOKEN}):
            summary = poll_review_outcomes(self.config, self.store, now=NOW, fetchers=gh, flush=False)
            flush_res = flush_feedback_queue(self.store, opener=self.lens.opener)

        self.assertEqual(summary["checked"], 4)
        self.assertEqual(summary["labelled"], 3)
        self.assertEqual(summary["pending"], 1)
        self.assertEqual(summary["errors"], 0)
        self.assertTrue(flush_res["ok"])
        self.assertEqual(flush_res["added"], 3)
        ids = {c["id"] for c in self.lens.cases if str(c.get("id") or "").startswith("oc-")}
        self.assertEqual(ids, {"oc-10-human_missed_issue", "oc-11-human_confirmed", "oc-13-empty_review"})
        # #13 (empty review) is final immediately; #12 (merged, no human comments) stays watching/pending.
        tracked = self.store.review_outcomes_map(REPO)
        self.assertEqual(tracked[13]["state"], "final")
        self.assertEqual(tracked[12]["outcome"], "")
        self.assertEqual(tracked[12]["state"], "watching")

        # Re-polling immediately respects next_check_at and makes no extra work.
        again = poll_review_outcomes(self.config, self.store, now=NOW + timedelta(minutes=5), fetchers=gh, flush=False)
        self.assertEqual(again["checked"], 0)

    def test_rate_limit_stops_poll_early_and_env_toggle_disables(self) -> None:
        for num in (30, 31, 32):
            self._record_review(num, "looks good", [])

        def failing_pull(_r: str, _n: int) -> dict:
            raise RuntimeError("api.github.com returned HTTP 403 rate limit")

        gh = OutcomeFetchers(
            pull=failing_pull,
            files=lambda _r, _n: [],
            compare=lambda _r, _b, _h: {"files": []},
        )
        summary = poll_review_outcomes(self.config, self.store, now=NOW, fetchers=gh, flush=False)
        self.assertEqual(summary["checked"], 1)
        self.assertEqual(summary["errors"], 1)

        with mock.patch.dict(os.environ, {"OUTCOME_LEARNING_ENABLED": "false"}):
            self.assertTrue(poll_review_outcomes(self.config, self.store, now=NOW, fetchers=gh, flush=False).get("disabled"))

    def test_default_fetchers_and_module_strictly_read_only(self) -> None:
        from aria.pr_review import review_outcomes

        fetchers = default_fetchers("ghp_dummy")
        self.assertTrue(callable(fetchers.pull))
        self.assertTrue(callable(fetchers.reviews))
        self.assertTrue(callable(fetchers.review_comments))
        self.assertTrue(callable(fetchers.issue_comments))

        source = inspect.getsource(review_outcomes)
        for forbidden in ("post_issue_comment", "POST ", "PUT ", "PATCH ", "DELETE "):
            self.assertNotIn(forbidden, source)


if __name__ == "__main__":
    unittest.main()
