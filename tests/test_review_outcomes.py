"""Offline tests for outcome-based self-improvement (labels from real PR outcomes, no maintainer gating)."""

from __future__ import annotations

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
    build_few_shot_prompt,
    parse_dataset_cases,
    select_similar_examples,
)
from aria.pr_review.review_feedback import (
    case_dedupe_key,
    flush_feedback_queue,
    is_feedback_case,
    merge_dataset_cases,
)
from aria.pr_review.review_outcomes import (
    OUTCOME_CLOSED_UNMERGED,
    OUTCOME_FIXED_AFTER_REVIEW,
    OUTCOME_MERGED_CLEAN,
    OUTCOME_REVERTED,
    OutcomeFetchers,
    ReviewRecord,
    assess_outcome,
    assign_label,
    evaluate_review,
    is_followup_fix_of,
    is_revert_of,
    issues_addressed,
    default_fetchers,
    is_landing_of,
    poll_review_outcomes,
    resolve_decision,
    select_review_record,
)
from tests.test_review_feedback import LENS_TOKEN, LENS_URL, _FakeLensServer, _make_config

REPO = "BerriAI/litellm"
NOW = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
SHA_REVIEWED = "a" * 40
SHA_MERGED = "b" * 40
CHANNEL = "1391835163780186154"


def _pull(number: int, *, merged: bool = True, days_ago: float = 10, state: str = "closed", head: str = SHA_MERGED, title: str = "feat(proxy): scheduled budgets") -> dict:
    return {
        "number": number,
        "title": title,
        "state": state,
        "merged": merged,
        "merged_at": iso(NOW - timedelta(days=days_ago)) if merged else None,
        "closed_at": iso(NOW - timedelta(days=days_ago)),
        "merge_commit_sha": "c" * 40,
        "head": {"sha": head},
        "user": {"login": "contributor"},
    }


def _xref(number: int, title: str, body: str, *, merged_days_ago: float | None = 1, repo: str = REPO) -> dict:
    return {
        "event": "cross-referenced",
        "source": {
            "type": "issue",
            "issue": {
                "number": number,
                "title": title,
                "body": body,
                "html_url": f"https://github.com/{repo}/pull/{number}",
                "repository_url": f"https://api.github.com/repos/{repo}",
                "pull_request": {"merged_at": iso(NOW - timedelta(days=merged_days_ago)) if merged_days_ago is not None else None},
            },
        },
    }


def _fetchers(*, pull: dict, timeline: list[dict] | None = None, files: list[dict] | None = None, compare_files: list[dict] | None = None, fix_files: list[dict] | None = None) -> OutcomeFetchers:
    default_files = [
        {"filename": "litellm/proxy/budget.py", "patch": "@@ -10,3 +10,5 @@\n+bad = scan(payload)\n", "additions": 2, "deletions": 0},
        {"filename": "tests/test_budget.py", "patch": "@@ -1,1 +1,2 @@\n+assert True\n", "additions": 1, "deletions": 0},
    ]

    pr_files = files if files is not None else default_files

    def files_for(_repo: str, number: int) -> list[dict]:
        if number != pull["number"]:
            return list(fix_files or [])
        return list(pr_files)

    def compare(_repo: str, _base: str, _head: str) -> dict:
        return {"files": list(compare_files or [])}

    return OutcomeFetchers(
        pull=lambda _r, _n: pull,
        timeline=lambda _r, _n: list(timeline or []),
        files=files_for,
        compare=compare,
    )


class OutcomeDetectionTests(unittest.TestCase):
    def test_github_revert_button_pr_is_detected_as_revert(self) -> None:
        self.assertTrue(is_revert_of('Revert "feat(proxy): scheduled budgets (#54147)"', "Reverts BerriAI/litellm#54147", 54147))
        self.assertTrue(is_revert_of("Revert scheduled budgets", "This reverts commit " + "c" * 40, 54147, "c" * 40))
        self.assertTrue(is_revert_of("Revert: budget windows", "Reverts #54147 because it broke teams", 54147))

    def test_revert_of_another_pr_that_only_mentions_this_one_is_not_a_revert_of_it(self) -> None:
        self.assertFalse(is_revert_of('Revert "feat: other thing (#111)"', "Re-applies the idea from #54147 later", 54147))
        self.assertFalse(is_revert_of("fix: budget", "Reverts #54147", 54147))

    def test_followup_fix_needs_fix_wording_and_a_relation_to_the_pr(self) -> None:
        self.assertTrue(is_followup_fix_of("fix(proxy): hotfix for budget windows", "Follow-up to #54147: crash on empty team", 54147))
        self.assertTrue(is_followup_fix_of("fix(auth): regression", "Regression introduced in #54147", 54147))
        self.assertFalse(is_followup_fix_of("feat: new provider", "See also #54147", 54147))
        self.assertFalse(is_followup_fix_of("fix(auth): unrelated typo", "Mentions #54147 in passing", 54147))
        self.assertFalse(is_followup_fix_of('Revert "x"', "Fixes regression from #54147", 54147))

    def test_assess_outcome_covers_clean_pending_revert_fix_and_closed(self) -> None:
        clean = assess_outcome(_pull(1, days_ago=10), [], repository=REPO, now=NOW)
        self.assertEqual(clean.outcome, OUTCOME_MERGED_CLEAN)
        self.assertFalse(clean.final)
        self.assertIsNotNone(clean.next_check)

        settled = assess_outcome(_pull(1, days_ago=40), [], repository=REPO, now=NOW)
        self.assertTrue(settled.final)

        pending = assess_outcome(_pull(1, days_ago=2), [], repository=REPO, now=NOW)
        self.assertEqual(pending.outcome, "")
        self.assertGreater(pending.next_check, NOW)

        open_pr = assess_outcome(_pull(1, merged=False, state="open"), [], repository=REPO, now=NOW)
        self.assertEqual(open_pr.outcome, "")

        closed = assess_outcome(_pull(1, merged=False, days_ago=3), [], repository=REPO, now=NOW)
        self.assertEqual(closed.outcome, OUTCOME_CLOSED_UNMERGED)
        self.assertTrue(closed.final)

        reverted = assess_outcome(
            _pull(54147, days_ago=3),
            [_xref(60000, 'Revert "feat(proxy): scheduled budgets (#54147)"', "Reverts BerriAI/litellm#54147", merged_days_ago=1)],
            repository=REPO, now=NOW,
        )
        self.assertEqual(reverted.outcome, OUTCOME_REVERTED)
        self.assertEqual(reverted.related.number, 60000)
        self.assertTrue(reverted.final)

        fixed = assess_outcome(
            _pull(54147, days_ago=5),
            [_xref(60001, "fix(proxy): hotfix empty team crash", "Follow-up to #54147", merged_days_ago=2)],
            repository=REPO, now=NOW,
        )
        self.assertEqual(fixed.outcome, OUTCOME_FIXED_AFTER_REVIEW)

    def test_references_that_are_unmerged_other_repos_or_before_the_merge_are_ignored(self) -> None:
        timeline = [
            _xref(60002, 'Revert "x (#54147)"', "Reverts #54147", merged_days_ago=None),
            _xref(60003, 'Revert "x (#54147)"', "Reverts #54147", merged_days_ago=1, repo="someone/else"),
            _xref(60004, 'Revert "x (#54147)"', "Reverts #54147", merged_days_ago=20),
        ]
        decision = assess_outcome(_pull(54147, days_ago=10), timeline, repository=REPO, now=NOW)
        self.assertEqual(decision.outcome, OUTCOME_MERGED_CLEAN)


class RequestAllowlistTests(unittest.TestCase):
    def test_every_request_the_default_fetchers_make_passes_the_api_allowlist_and_is_read_only(self) -> None:
        from urllib.request import Request

        from aria.core import api

        base = f"https://api.github.com/repos/{REPO}"
        for path in (
            "/pulls/5",
            "/issues/5/timeline?per_page=100&page=1",
            "/pulls/5/files?per_page=100&page=1",
            f"/compare/{SHA_REVIEWED}...{SHA_MERGED}",
        ):
            api._validate_request(Request(base + path))
        with self.assertRaises(ValueError):
            api._validate_request(Request(base + "/issues/5/timeline", data=b"{}", method="POST"))

    def test_default_fetchers_only_issue_get_requests(self) -> None:
        from aria.core import api

        seen: list[tuple[str, str]] = []

        def fake_http(request, **_kwargs):
            api._validate_request(request)
            seen.append((request.get_method(), request.full_url))
            return []

        gh = default_fetchers(None)
        with mock.patch.object(api, "_http", side_effect=fake_http), mock.patch.object(api, "wait_for_github_budget", create=True):
            try:
                gh.timeline(REPO, 5)
            except Exception:
                pass
        self.assertTrue(seen)
        self.assertTrue(all(method == "GET" for method, _url in seen))


class LandedViaAnotherPRTests(unittest.TestCase):
    """Maintainers close a contributor PR and merge a staff PR that supersedes it."""

    def _gh(self, *, landing_days_ago: float, landing_timeline: list[dict] | None = None) -> OutcomeFetchers:
        pulls = {
            5: _pull(5, merged=False, days_ago=20, state="closed", title="feat(gnani): timbre tts"),
            9: _pull(9, merged=True, days_ago=landing_days_ago, title="feat(gnani): add timbre tts"),
        }
        timelines = {
            5: [_xref(9, "feat(gnani): add timbre tts", "Part of #1. Supersedes #5", merged_days_ago=landing_days_ago)],
            9: list(landing_timeline or []),
        }
        return OutcomeFetchers(
            pull=lambda _r, n: pulls[n],
            timeline=lambda _r, n: list(timelines[n]),
            files=lambda *_a: [{"filename": "litellm/llms/gnani/speech.py", "patch": "@@ -1,1 +1,2 @@\n+x\n"}],
            compare=lambda *_a: {"files": []},
        )

    def test_landing_words_need_a_relation_to_this_pr(self) -> None:
        self.assertTrue(is_landing_of("feat: x", "Supersedes #5", 5))
        self.assertTrue(is_landing_of("feat: x", "This builds on @someone's work in #5, credited there", 5))
        self.assertFalse(is_landing_of("feat: x", "Depends on #5. Merge first.", 5))
        self.assertFalse(is_landing_of('Revert "x"', "Supersedes #5", 5))

    def test_closed_pr_resolves_to_the_outcome_of_the_pr_that_landed_it(self) -> None:
        decision = resolve_decision(_pull(5, merged=False, days_ago=20, state="closed"), self._gh(landing_days_ago=10), repository=REPO, now=NOW)
        self.assertEqual(decision.outcome, OUTCOME_MERGED_CLEAN)
        self.assertEqual(decision.landed_via.number, 9)
        self.assertIn("landed via #9", decision.detail)

    def test_landing_that_is_too_recent_stays_pending_and_one_that_was_reverted_is_final(self) -> None:
        recent = resolve_decision(_pull(5, merged=False, days_ago=20, state="closed"), self._gh(landing_days_ago=2), repository=REPO, now=NOW)
        self.assertEqual(recent.outcome, "")
        self.assertIsNotNone(recent.next_check)
        revert = [_xref(12, 'Revert "feat (#9)"', "Reverts #9", merged_days_ago=1)]
        reverted = resolve_decision(_pull(5, merged=False, days_ago=20, state="closed"), self._gh(landing_days_ago=5, landing_timeline=revert), repository=REPO, now=NOW)
        self.assertEqual(reverted.outcome, OUTCOME_REVERTED)
        self.assertEqual(reverted.landed_via.number, 9)

    def test_labels_follow_the_landed_outcome_but_findings_are_not_judged_against_the_wrong_code(self) -> None:
        approve = ReviewRecord("looks good", (), head_sha=SHA_REVIEWED)
        result = evaluate_review(REPO, 5, approve, self._gh(landing_days_ago=10), now=NOW)
        self.assertEqual(result.label, "correct_approval")
        self.assertIn("re-landed as #9", result.case["expected"])
        reject = ReviewRecord("needs work", ({"id": 1, "summary": "bug", "path": "litellm/llms/gnani/speech.py", "line": 1},), head_sha=SHA_REVIEWED)
        skipped = evaluate_review(REPO, 5, reject, self._gh(landing_days_ago=10), now=NOW)
        self.assertEqual(skipped.label, "")
        self.assertIsNone(skipped.case)

    def test_closed_without_any_landing_is_still_a_final_weak_signal(self) -> None:
        gh = OutcomeFetchers(pull=lambda *_a: {}, timeline=lambda *_a: [], files=lambda *_a: [], compare=lambda *_a: {})
        decision = resolve_decision(_pull(5, merged=False, days_ago=20, state="closed"), gh, repository=REPO, now=NOW)
        self.assertEqual(decision.outcome, OUTCOME_CLOSED_UNMERGED)
        self.assertTrue(decision.final)


class AddressedAndLabelTests(unittest.TestCase):
    def test_issues_addressed_uses_old_side_hunk_ranges_with_slack(self) -> None:
        compare_files = [
            {"filename": "litellm/proxy/budget.py", "status": "modified", "patch": "@@ -48,4 +48,6 @@\n+x\n"},
            {"filename": "litellm/other.py", "status": "modified", "patch": "@@ -200,2 +200,2 @@\n-a\n+b\n"},
        ]
        issues = [
            {"path": "litellm/proxy/budget.py", "line": 50, "summary": "touched"},
            {"path": "litellm/proxy/budget.py", "line": 400, "summary": "far away"},
            {"path": "litellm/missing.py", "line": 5, "summary": "file untouched"},
            {"path": "proxy/budget.py", "summary": "path only"},
        ]
        self.assertEqual(issues_addressed(issues, compare_files), (True, False, False, True))

    def test_label_matrix(self) -> None:
        good = ReviewRecord("looks good", ())
        flagged = ReviewRecord("needs work", ({"id": 1, "summary": "bug", "path": "a.py", "line": 3},))
        gate = ReviewRecord("needs work", ())
        legacy = ReviewRecord("needs work", flagged.issues, legacy=True)
        cases = [
            (good, OUTCOME_MERGED_CLEAN, None, "correct_approval"),
            (good, OUTCOME_REVERTED, None, "missed_issue"),
            (good, OUTCOME_FIXED_AFTER_REVIEW, None, "missed_issue"),
            (gate, OUTCOME_REVERTED, None, "missed_issue"),
            (flagged, OUTCOME_REVERTED, None, "correct_catch"),
            (flagged, OUTCOME_FIXED_AFTER_REVIEW, None, "correct_catch"),
            (flagged, OUTCOME_MERGED_CLEAN, (True,), "correct_catch"),
            (flagged, OUTCOME_MERGED_CLEAN, (False,), "false_positive"),
            (flagged, OUTCOME_MERGED_CLEAN, None, ""),
            (gate, OUTCOME_MERGED_CLEAN, None, ""),
            (legacy, OUTCOME_MERGED_CLEAN, (False,), ""),
            (flagged, OUTCOME_CLOSED_UNMERGED, None, "weak_signal"),
            (good, OUTCOME_CLOSED_UNMERGED, None, ""),
            (ReviewRecord("who knows", ()), OUTCOME_MERGED_CLEAN, None, ""),
        ]
        for record, outcome, addressed, expected in cases:
            with self.subTest(verdict=record.verdict, issues=len(record.issues), outcome=outcome, addressed=addressed):
                self.assertEqual(assign_label(record, outcome, addressed)[0], expected)

    def test_select_review_record_prefers_first_review_with_findings_over_later_clean_rereview(self) -> None:
        history = [
            {"verdict": "needs work", "issues_json": "[]", "head_sha": "1" * 40, "reviewed_at": "2026-12-01T00:00:00+00:00"},
            {"verdict": "needs work", "issues_json": json.dumps([{"id": 1, "summary": "bug", "path": "a.py", "line": 4}]), "head_sha": SHA_REVIEWED, "reviewed_at": "2026-12-01T01:00:00+00:00"},
            {"verdict": "looks good", "issues_json": "[]", "head_sha": SHA_MERGED, "reviewed_at": "2026-12-02T00:00:00+00:00"},
        ]
        record = select_review_record(history, None)
        self.assertEqual(record.head_sha, SHA_REVIEWED)
        self.assertEqual(record.issues[0]["path"], "a.py")
        legacy = select_review_record([], {"last_verdict": "looks good", "raised_issues_json": None, "head_sha": SHA_MERGED, "last_reviewed_at": "x"})
        self.assertTrue(legacy.legacy)
        self.assertIsNone(select_review_record([], None))


class EvaluateReviewTests(unittest.TestCase):
    def test_false_positive_when_author_merged_without_touching_cited_lines(self) -> None:
        record = ReviewRecord("needs work", ({"id": 1, "summary": "scan is O(n^2) on large payloads", "path": "litellm/proxy/budget.py", "line": 12},), head_sha=SHA_REVIEWED)
        gh = _fetchers(pull=_pull(54147), compare_files=[{"filename": "docs/readme.txt", "status": "modified", "patch": "@@ -1,1 +1,1 @@\n-a\n+b\n"}])
        result = evaluate_review(REPO, 54147, record, gh, now=NOW)
        self.assertEqual(result.label, "false_positive")
        self.assertEqual(result.case["id"], "oc-54147-merged_clean")
        self.assertIn("label=false_positive outcome=merged_clean", result.case["expected"])
        self.assertIn("False positive", result.case["expected"])
        self.assertIn("litellm/proxy/budget.py:12", result.case["expected"])
        self.assertTrue(result.case["included"])

    def test_correct_catch_when_author_changed_cited_lines(self) -> None:
        record = ReviewRecord("needs work", ({"id": 1, "summary": "scan is O(n^2) on large payloads", "path": "litellm/proxy/budget.py", "line": 12},), head_sha=SHA_REVIEWED)
        gh = _fetchers(pull=_pull(54147), compare_files=[{"filename": "litellm/proxy/budget.py", "status": "modified", "patch": "@@ -10,3 +10,4 @@\n+fix\n"}])
        result = evaluate_review(REPO, 54147, record, gh, now=NOW)
        self.assertEqual(result.label, "correct_catch")
        self.assertIn("changed the cited code", result.case["expected"])

    def test_same_head_means_nothing_was_addressed_and_failed_compare_is_not_guessed(self) -> None:
        record = ReviewRecord("needs work", ({"id": 1, "summary": "bug", "path": "a.py", "line": 3},), head_sha=SHA_MERGED)
        self.assertEqual(evaluate_review(REPO, 1, record, _fetchers(pull=_pull(1)), now=NOW).label, "false_positive")

        def boom(*_args):
            raise RuntimeError("compare 404: reviewed commit was force-pushed away")

        gh = _fetchers(pull=_pull(1))
        gh.compare = boom
        unverifiable = evaluate_review(REPO, 1, ReviewRecord("needs work", record.issues, head_sha=SHA_REVIEWED), gh, now=NOW)
        self.assertEqual(unverifiable.label, "")
        self.assertIn("could not compare", unverifiable.skip_reason)
        self.assertIsNone(unverifiable.case)

    def test_missed_issue_after_hotfix_captures_the_fix_diff_as_the_expected_finding(self) -> None:
        record = ReviewRecord("looks good", (), head_sha=SHA_REVIEWED)
        fix_files = [{"filename": "litellm/proxy/auth/team_check.py", "additions": 3, "deletions": 1, "patch": "@@ -5,2 +5,4 @@\n-if team:\n+if team and team != UI_TEAM_ID:\n"}]
        gh = _fetchers(
            pull=_pull(54147, days_ago=5),
            timeline=[_xref(60001, "fix(proxy): hotfix sentinel team 404", "Follow-up to #54147", merged_days_ago=2)],
            fix_files=fix_files,
        )
        result = evaluate_review(REPO, 54147, record, gh, now=NOW)
        self.assertEqual(result.label, "missed_issue")
        self.assertEqual(result.case["id"], "oc-54147-fixed_after_review")
        expected = result.case["expected"]
        self.assertIn("Missed issue", expected)
        self.assertIn("#60001", expected)
        self.assertIn("litellm/proxy/auth/team_check.py", expected)
        self.assertIn("team != UI_TEAM_ID", expected)
        self.assertLessEqual(len(expected), 1500)

    def test_missed_issue_after_revert_and_correct_approval(self) -> None:
        record = ReviewRecord("looks good", (), head_sha=SHA_REVIEWED)
        reverted = evaluate_review(
            REPO, 54147, record,
            _fetchers(pull=_pull(54147, days_ago=3), timeline=[_xref(60000, 'Revert "feat (#54147)"', "Reverts #54147", merged_days_ago=1)]),
            now=NOW,
        )
        self.assertEqual(reverted.label, "missed_issue")
        self.assertIn("reverted by #60000", reverted.case["expected"])
        approved = evaluate_review(REPO, 54147, record, _fetchers(pull=_pull(54147)), now=NOW)
        self.assertEqual(approved.label, "correct_approval")
        self.assertIn("Correct approval", approved.case["expected"])

    def test_pending_outcome_builds_no_case(self) -> None:
        result = evaluate_review(REPO, 1, ReviewRecord("looks good", ()), _fetchers(pull=_pull(1, days_ago=1)), now=NOW)
        self.assertIsNone(result.case)
        self.assertEqual(result.decision.outcome, "")

    def test_untrusted_pr_text_is_sanitized_and_mentions_are_neutralized(self) -> None:
        record = ReviewRecord("needs work", ({"id": 1, "summary": "leaks sk-ant-api03-" + "x" * 40 + " @everyone", "path": "a.py", "line": 1},), head_sha=SHA_MERGED)
        result = evaluate_review(REPO, 1, record, _fetchers(pull=_pull(1, title="feat @everyone <@123456789012345678>")), now=NOW)
        blob = json.dumps(result.case)
        self.assertNotIn("sk-ant-api03", blob)
        self.assertNotIn("@everyone", blob)
        self.assertNotIn("<@123456789012345678>", blob)


class DatasetAndRetrievalTests(unittest.TestCase):
    def _case(self, number: int, outcome: str, label: str, *, title: str = "scheduled budget windows") -> dict:
        record = ReviewRecord("looks good" if label in ("correct_approval", "missed_issue") else "needs work",
                              () if label in ("correct_approval", "missed_issue") else ({"id": 1, "summary": "bug", "path": "litellm/proxy/budget.py", "line": 12},),
                              head_sha=SHA_REVIEWED)
        timeline = {
            "reverted": [_xref(60000 + number, f'Revert "x (#{number})"', f"Reverts #{number}", merged_days_ago=1)],
        }.get(outcome, [])
        pull = _pull(number, days_ago=3 if timeline else 10, title=title)
        compare_files = [{"filename": "litellm/proxy/budget.py", "status": "modified", "patch": "@@ -10,3 +10,4 @@\n+fix\n"}] if label == "correct_catch" else []
        result = evaluate_review(REPO, number, record, _fetchers(pull=pull, timeline=timeline, compare_files=compare_files), now=NOW)
        assert result.case and result.label == label, (result.label, result.skip_reason)
        return result.case

    def test_outcome_cases_are_lens_native_eligible_examples_of_kind_pr_review(self) -> None:
        case = self._case(1, OUTCOME_MERGED_CLEAN, "correct_approval")
        self.assertEqual(set(case), {"id", "messages", "reply", "tool_calls", "expected", "included", "source", "agent_version"})
        examples = parse_dataset_cases({"cases": [case]})
        self.assertEqual(len(examples), 1)
        self.assertEqual(examples[0].kind, "pr_review")
        self.assertEqual(examples[0].label, "correct_approval")
        self.assertIn("litellm/proxy/budget.py", examples[0].input_summary + " ".join(examples[0].file_paths))
        self.assertNotIn("[source:", examples[0].expected)

    def test_weak_signal_cases_are_stored_but_never_used_as_examples(self) -> None:
        record = ReviewRecord("needs work", ({"id": 1, "summary": "bug", "path": "a.py", "line": 3},), head_sha=SHA_REVIEWED)
        result = evaluate_review(REPO, 9, record, _fetchers(pull=_pull(9, merged=False, days_ago=3)), now=NOW)
        self.assertEqual(result.label, "weak_signal")
        self.assertFalse(result.case["included"])
        self.assertEqual(parse_dataset_cases({"cases": [result.case]}), ())

    def test_missed_issue_and_false_positive_lessons_outrank_approvals_at_equal_similarity(self) -> None:
        approval = self._case(1, OUTCOME_MERGED_CLEAN, "correct_approval")
        missed = self._case(2, OUTCOME_REVERTED, "missed_issue")
        false_pos = self._case(3, OUTCOME_MERGED_CLEAN, "false_positive")
        catch = self._case(4, OUTCOME_MERGED_CLEAN, "correct_catch")
        examples = parse_dataset_cases({"cases": [approval, catch, false_pos, missed]})
        query = ExampleQuery(kind="pr_review", title="scheduled budget windows", file_paths=("litellm/proxy/budget.py",), diff_hunks="+bad = scan(payload)")
        ranked = [ex.label for ex in select_similar_examples(examples, query, max_examples=4)]
        self.assertEqual(ranked, ["missed_issue", "false_positive", "correct_catch", "correct_approval"])

    def test_examples_prompt_includes_outcome_lessons_for_similar_prs(self) -> None:
        missed = self._case(2, OUTCOME_REVERTED, "missed_issue")
        block = build_few_shot_prompt(
            ExampleQuery(kind="pr_review", title="scheduled budget windows", file_paths=("litellm/proxy/budget.py",)),
            examples=parse_dataset_cases({"cases": [missed]}),
        )
        self.assertIn("REFERENCE EXAMPLES FROM PAST MAINTAINER REVIEWS", block)
        self.assertIn("Missed issue", block)
        self.assertIn("reverted by #60002", block)

    def test_session_examples_block_for_a_similar_pr_carries_the_outcome_lesson(self) -> None:
        from types import SimpleNamespace

        from aria.pr_review import review_agent, review_examples

        missed = self._case(2, OUTCOME_REVERTED, "missed_issue")
        examples = parse_dataset_cases({"cases": [missed]})
        ctx = SimpleNamespace(
            snapshot=None,
            pr_title="scheduled budget windows",
            files=[{"filename": "litellm/proxy/budget.py", "patch": "@@ -10,3 +10,4 @@\n+bad = scan(payload)\n"}],
            thread_history="",
            specific_asks=(),
        )
        with mock.patch.object(review_examples._DEFAULT_CACHE, "get", return_value=examples):
            block = review_agent._build_session_examples_block(ctx, mode="review")
        self.assertIn("Missed issue", block)
        self.assertIn("reverted by #60002", block)

    def test_saving_an_outcome_case_logs_each_saved_case(self) -> None:
        from aria.pr_review.review_feedback import write_cases_to_lens

        lens = _FakeLensServer()
        case = self._case(77, OUTCOME_MERGED_CLEAN, "correct_approval")
        with self.assertLogs("aria.pr_review.review_feedback", level="INFO") as logs:
            result = write_cases_to_lens([case], lens_url=LENS_URL, admin_token=LENS_TOKEN, opener=lens.opener)
        self.assertTrue(result.ok)
        self.assertTrue(any("Outcome learning: saved case oc-77-merged_clean" in line for line in logs.output))

    def test_merge_dedupes_per_pr_and_outcome_supersedes_and_keeps_seed_cases(self) -> None:
        seed = {"id": "seed-1", "included": True, "input": "PR #1: seed", "expected": "[source: seed]\n\nneeds work"}
        clean = self._case(54147, OUTCOME_MERGED_CLEAN, "correct_approval")
        reverted = self._case(54147, OUTCOME_REVERTED, "missed_issue")
        merged, added = merge_dataset_cases([seed], [clean])
        self.assertEqual((len(merged), added), (2, 1))
        again, added_again = merge_dataset_cases(merged, [clean])
        self.assertEqual((len(again), added_again), (2, 0))
        later, added_later = merge_dataset_cases(again, [reverted])
        self.assertEqual(added_later, 1)
        self.assertEqual([c["id"] for c in later], ["seed-1", "oc-54147-reverted"])
        self.assertEqual(case_dedupe_key(clean), "pr54147:outcome:merged_clean")
        self.assertTrue(is_feedback_case(clean))
        self.assertFalse(is_feedback_case(seed))

    def test_cap_evicts_oldest_outcome_cases_before_seed_cases(self) -> None:
        seeds = [{"id": f"seed-{i}", "included": True, "input": f"PR #{i}: seed", "expected": "[source: seed]\n\nx"} for i in range(1, 4)]
        outcomes = [self._case(100 + i, OUTCOME_MERGED_CLEAN, "correct_approval") for i in range(5)]
        merged, _ = merge_dataset_cases(seeds, outcomes, max_cases=5)
        self.assertEqual([c["id"] for c in merged[:3]], ["seed-1", "seed-2", "seed-3"])
        self.assertEqual([c["id"] for c in merged[3:]], ["oc-103-merged_clean", "oc-104-merged_clean"])


class PollOutcomesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = Path(self.tmp.name) / "roles.db"
        self.store = Store(str(self.db))
        # No review_maintainer_role_id and no maintainer logins: nothing here may depend on them.
        self.config = _make_config(self.db, review_maintainer_role_id=None, maintainer_logins=(), github_discord_map={})
        env = {"LENS_URL": LENS_URL, "LENS_ADMIN_TOKEN": LENS_TOKEN}
        patcher = mock.patch.dict(os.environ, env)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.lens = _FakeLensServer()

    def _seed_review(self, number: int, verdict: str, issues: list[dict], *, head: str = SHA_REVIEWED, at: datetime | None = None) -> None:
        self.store.save_review_thread(
            repository=REPO, number=number, channel_id=CHANNEL, message_id=f"{number}0000000000000001",
            thread_id=f"{number}0000000000000002", created_at=iso(at or NOW - timedelta(days=12)),
        )
        self.store.mark_review_done(REPO, number, iso(at or NOW - timedelta(days=12)), head, raised_issues=issues, verdict=verdict)

    def _flush(self) -> dict:
        return flush_feedback_queue(self.store, opener=self.lens.opener)

    def test_mark_review_done_keeps_the_first_verdict_even_after_the_thread_row_is_overwritten(self) -> None:
        self._seed_review(1, "needs work", [{"id": 1, "summary": "bug", "path": "a.py", "line": 3}])
        self.store.mark_review_done(REPO, 1, iso(NOW - timedelta(days=11)), SHA_MERGED, raised_issues=[], verdict="looks good")
        history = self.store.review_findings_history(REPO, 1)
        self.assertEqual([h["verdict"] for h in history], ["needs work", "looks good"])
        self.assertEqual(self.store.review_thread(REPO, 1)["last_verdict"], "looks good")

    def test_poll_labels_real_outcomes_queues_cases_and_is_idempotent(self) -> None:
        self._seed_review(10, "looks good", [])
        self._seed_review(11, "looks good", [])
        self._seed_review(12, "needs work", [{"id": 1, "summary": "scan is O(n^2) on large payloads", "path": "litellm/proxy/budget.py", "line": 12}])
        self._seed_review(13, "looks good", [], at=NOW - timedelta(days=1))
        pulls = {10: _pull(10, days_ago=10), 11: _pull(11, days_ago=4), 12: _pull(12, days_ago=10), 13: _pull(13, days_ago=1)}
        timelines = {11: [_xref(70011, 'Revert "feat (#11)"', "Reverts BerriAI/litellm#11", merged_days_ago=1)]}
        requests: list[str] = []

        def pull(_repo: str, number: int) -> dict:
            requests.append(f"pull {number}")
            return pulls[number]

        gh = OutcomeFetchers(
            pull=pull,
            timeline=lambda _r, n: list(timelines.get(n, [])),
            files=lambda _r, _n: [{"filename": "litellm/proxy/budget.py", "patch": "@@ -10,3 +10,4 @@\n+x\n", "additions": 1, "deletions": 0}],
            compare=lambda _r, _b, _h: {"files": [{"filename": "docs/x.txt", "status": "modified", "patch": "@@ -1,1 +1,1 @@\n-a\n+b\n"}]},
        )
        summary = poll_review_outcomes(self.config, self.store, now=NOW, fetchers=gh, flush=False)
        self.assertEqual((summary["checked"], summary["labelled"], summary["pending"]), (4, 3, 1))
        labels = {c["pr"]: c["label"] for c in summary["cases"]}
        self.assertEqual(labels, {10: "correct_approval", 11: "missed_issue", 12: "false_positive"})
        queued = {row["pr_number"]: json.loads(row["case_json"]) for row in self.store.pending_feedback_cases()}
        self.assertEqual(set(queued), {10, 11, 12})
        self.assertEqual(queued[11]["id"], "oc-11-reverted")
        self.assertEqual(self.store.review_outcome_counts(REPO), {"correct_approval": 1, "missed_issue": 1, "false_positive": 1, "pending": 1})

        # Nothing is due again right away: no GitHub calls, no duplicate cases.
        requests.clear()
        again = poll_review_outcomes(self.config, self.store, now=NOW + timedelta(minutes=5), fetchers=gh, flush=False)
        self.assertEqual((again["checked"], again["labelled"]), (0, 0))
        self.assertEqual(requests, [])
        self.assertEqual(len(self.store.pending_feedback_cases()), 3)

        result = self._flush()
        self.assertTrue(result["ok"])
        self.assertEqual(result["added"], 3)
        self.assertEqual({c["id"] for c in self.lens.cases}, {f"seed-{i}" for i in range(1, 14)} | {"oc-10-merged_clean", "oc-11-reverted", "oc-12-merged_clean"})
        self.assertEqual(self.store.pending_feedback_cases(), [])

    def test_later_revert_supersedes_a_merged_clean_case_without_duplicating_it(self) -> None:
        self._seed_review(20, "looks good", [])
        pulls = {20: _pull(20, days_ago=10)}
        timeline: list[dict] = []
        gh = OutcomeFetchers(
            pull=lambda _r, n: pulls[n], timeline=lambda _r, _n: list(timeline),
            files=lambda _r, _n: [{"filename": "a.py", "patch": "@@ -1,1 +1,1 @@\n+x\n"}], compare=lambda *_a: {"files": []},
        )
        poll_review_outcomes(self.config, self.store, now=NOW, fetchers=gh, flush=False)
        self.assertTrue(self._flush()["ok"])
        self.assertIn("oc-20-merged_clean", {c["id"] for c in self.lens.cases})
        row = self.store.review_outcomes_map(REPO)[20]
        self.assertEqual((row["outcome"], row["state"]), (OUTCOME_MERGED_CLEAN, "watching"))

        # Still clean a day later: re-checked, but no new case and no new Lens write.
        calls_before = len(self.lens.requests)
        poll_review_outcomes(self.config, self.store, now=NOW + timedelta(days=1, minutes=1), fetchers=gh, flush=True)
        self.assertEqual(len([r for r in self.lens.requests[calls_before:] if r[0] == "POST"]), 0)

        # Reverted later: the clean case is replaced by the missed-issue case.
        timeline.append(_xref(70020, 'Revert "feat (#20)"', "Reverts BerriAI/litellm#20", merged_days_ago=0.2))
        poll_review_outcomes(self.config, self.store, now=NOW + timedelta(days=2, minutes=2), fetchers=gh, flush=False)
        self.assertTrue(self._flush()["ok"])
        ids = {c["id"] for c in self.lens.cases}
        self.assertIn("oc-20-reverted", ids)
        self.assertNotIn("oc-20-merged_clean", ids)
        self.assertEqual(self.store.review_outcomes_map(REPO)[20]["state"], "final")

    def test_rate_limit_stops_the_poll_and_retries_later_without_losing_state(self) -> None:
        self._seed_review(30, "looks good", [])
        self._seed_review(31, "looks good", [])

        def limited(_repo: str, _number: int) -> dict:
            raise RuntimeError("api.github.com returned HTTP 403")

        gh = OutcomeFetchers(pull=limited, timeline=lambda *_a: [], files=lambda *_a: [], compare=lambda *_a: {})
        summary = poll_review_outcomes(self.config, self.store, now=NOW, fetchers=gh, flush=False)
        self.assertEqual((summary["checked"], summary["errors"]), (1, 1))
        row = self.store.review_outcomes_map(REPO)[30]
        self.assertEqual(row["attempts"], 1)
        self.assertGreater(row["next_check_at"], iso(NOW))

    def test_only_the_configured_repository_and_reviewed_threads_with_verdicts_are_considered(self) -> None:
        self.store.save_review_thread(
            repository=REPO, number=40, channel_id=CHANNEL, message_id="400000000000001", thread_id="400000000000002", created_at=iso(NOW),
        )
        gh = OutcomeFetchers(pull=mock.Mock(side_effect=AssertionError("no review was recorded")), timeline=lambda *_a: [], files=lambda *_a: [], compare=lambda *_a: {})
        summary = poll_review_outcomes(self.config, self.store, now=NOW, fetchers=gh, flush=False)
        self.assertEqual(summary["checked"], 0)

    def test_kill_switch_and_per_poll_cap(self) -> None:
        for n in range(50, 56):
            self._seed_review(n, "looks good", [])
        gh = OutcomeFetchers(
            pull=lambda _r, n: _pull(n, days_ago=10), timeline=lambda *_a: [],
            files=lambda *_a: [{"filename": "a.py", "patch": "@@ -1,1 +1,1 @@\n+x\n"}], compare=lambda *_a: {"files": []},
        )
        with mock.patch.dict(os.environ, {"OUTCOME_LEARNING_ENABLED": "false"}):
            self.assertTrue(poll_review_outcomes(self.config, self.store, now=NOW, fetchers=gh, flush=False).get("disabled"))
        capped = poll_review_outcomes(self.config, self.store, now=NOW, fetchers=gh, flush=False, max_prs=2)
        self.assertEqual(capped["checked"], 2)

    def test_github_access_is_read_only(self) -> None:
        import inspect

        from aria.pr_review import review_outcomes

        source = inspect.getsource(review_outcomes)
        for forbidden in ('method="POST"', 'method="PUT"', 'method="PATCH"', 'method="DELETE"', "post_issue_comment", "post_message"):
            self.assertNotIn(forbidden, source)


if __name__ == "__main__":
    unittest.main()
