"""Offline mock-only tests for model-drafted contributor PR review replies."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from aria.core.config import Config
from aria.core.store import Store
from aria.pr_review import citations, review_agent, review_planner
from aria.pr_review.citations import (
    append_missing_findings,
    ensure_finding_links,
    pr_diff_link,
    render_minimal_neutral_reply,
    render_verdict_reply,
    reply_matches_verdict,
)
from aria.pr_review.review_agent import ReviewContext, tool_submit_verdict
from aria.pr_review.review_planner import (
    PRReviewOutcome,
    ReviewPlan,
    compose_consolidated_review,
)
from aria.pr_review.reviews import (
    VERDICT_BELOW_STANDARDS,
    VERDICT_LOOKS_GOOD,
    VERDICT_NEEDS_WORK,
    check_contributor_prose_rules,
    contains_banned_stock_phrase,
    has_genuine_thank_you,
    render_review,
    sanitize_contributor_reply,
)

REPO = "BerriAI/litellm"
NO_KEYS = {"ANTHROPIC_API_KEY": "", "OPENAI_API_KEY": ""}


def _cfg(db_path: str) -> Config:
    return replace(
        Config("tok", "111111111111111111", "222222222222222222", github_token="gh"),
        github_repository=REPO,
        pr_review_enabled=True,
        review_maintainer_role_id="555",
        roles_db_path=db_path,
    )


def _snapshot(
    *,
    number: int = 42001,
    title: str = "Fix streaming timeout handling",
    state: str = "open",
    merged: bool = False,
    draft: bool = False,
    check_runs: list | None = None,
    reviews: list | None = None,
    author_login: str = "contrib-alice",
    author_association: str = "CONTRIBUTOR",
):
    head = "b" * 40
    if reviews is None:
        reviews = [
            {"user": {"login": "cursor[bot]"}, "state": "COMMENTED", "commit_id": head, "submitted_at": "2026-12-08T00:00:00Z"},
            {"user": {"login": "greptile-apps[bot]"}, "state": "COMMENTED", "commit_id": head, "submitted_at": "2026-12-08T00:00:00Z"},
            {"user": {"login": "veria-ai[bot]"}, "state": "COMMENTED", "commit_id": head, "submitted_at": "2026-12-08T00:00:00Z"},
        ]
    return SimpleNamespace(
        repository=REPO,
        number=number,
        title=title,
        url=f"https://github.com/{REPO}/pull/{number}",
        state=state,
        draft=draft,
        merged=merged,
        mergeable=True,
        mergeable_state="clean",
        head_sha=head,
        base_sha="a" * 40,
        equivalent_head_shas=(),
        author_id="99999",
        author_login=author_login,
        author_association=author_association,
        body="Fixes timeout propagation on streaming calls.",
        commits=1,
        changed_files=1,
        additions=12,
        deletions=3,
        reviews=reviews,
        comments=[],
        threads=[],
        issue_comments=[],
        check_runs=check_runs if check_runs is not None else [
            {"name": "unit-tests", "status": "completed", "conclusion": "success"},
        ],
        combined_state="success",
        commit_status={"state": "success", "statuses": []},
        workflow_runs=None,
        review_threads_unavailable=False,
        diff="",
        pr_template_kept_lines=(),
    )


def _single_plan(number: int = 42001) -> ReviewPlan:
    return ReviewPlan(
        intent="review",
        pr_numbers=(number,),
        specific_asks=(),
        should_act=True,
        reason="review requested",
        model_id="test",
        source="test",
        raw_text=f"please review #{number}",
        user_id="12345",
    )


class ModelDraftedScenariosTests(unittest.TestCase):
    """Covers all 8 required contributor-facing scenarios with model-written drafts."""

    def test_all_eight_scenarios_preserve_model_draft_verbatim_and_pass_validation(self) -> None:
        link_retry = pr_diff_link(REPO, 42003, "litellm/llms/openai/chat/gpt_transformation.py", 88)
        link_guard = pr_diff_link(REPO, 42004, "litellm/proxy/auth/user_api_key_auth.py", 142)
        link_test = pr_diff_link(REPO, 42004, "tests/litellm/proxy/auth/test_auth.py", 35)
        link_md_code = pr_diff_link(REPO, 42005, "litellm/router.py", 512)
        link_merged = pr_diff_link(REPO, 42006, "litellm/cost_calculator.py", 210)

        cases: list[tuple[str, int, dict, str]] = [
            (
                "looks_good",
                42001,
                {
                    "repository": REPO,
                    "number": 42001,
                    "title": "Fix streaming timeout propagation",
                    "verdict": VERDICT_LOOKS_GOOD,
                    "code_verdict": VERDICT_LOOKS_GOOD,
                    "findings": [],
                    "other_bullets": [],
                    "gate_reasons": [],
                    "status_notes": [],
                },
                "Appreciate you tracking down the streaming timeout bug — the propagation fix and unit test both look clean, passing this over to a maintainer.",
            ),
            (
                "looks_good_pending_ci",
                42002,
                {
                    "repository": REPO,
                    "number": 42002,
                    "title": "Support custom retry headers on Bedrock",
                    "verdict": VERDICT_NEEDS_WORK,
                    "code_verdict": VERDICT_LOOKS_GOOD,
                    "findings": [],
                    "other_bullets": [],
                    "gate_reasons": ["github actions awaiting maintainer approval (3 workflow runs action_required: Tests)"],
                    "status_notes": [],
                },
                "Thanks for adding the Bedrock retry header support! The implementation and tests look solid to me — it's just waiting on CI approval from a maintainer before it can move forward.",
            ),
            (
                "one_finding",
                42003,
                {
                    "repository": REPO,
                    "number": 42003,
                    "title": "Map reasoning_effort on GPT chat calls",
                    "verdict": VERDICT_NEEDS_WORK,
                    "code_verdict": VERDICT_NEEDS_WORK,
                    "findings": [
                        {
                            "path": "litellm/llms/openai/chat/gpt_transformation.py",
                            "line": 88,
                            "text": "`reasoning_effort` is forwarded even when `None`, which makes strict OpenAI-compatible endpoints return 400. Guard it with `if value is not None:` before setting it on the payload.",
                            "link": link_retry,
                        }
                    ],
                    "other_bullets": [],
                    "gate_reasons": [],
                    "status_notes": [],
                },
                (
                    "Thanks for wiring up `reasoning_effort` on GPT chat calls! One small snag to fix before merge:\n\n"
                    f"- [litellm/llms/openai/chat/gpt_transformation.py:88]({link_retry}) `reasoning_effort` is sent even when `None`, which triggers a 400 on strict endpoints; guard it with `if value is not None:` before writing it into the payload.\n\n"
                    "Ping me once you push that guard and I'll re-check."
                ),
            ),
            (
                "two_findings",
                42004,
                {
                    "repository": REPO,
                    "number": 42004,
                    "title": "Cache team spend lookups during key auth",
                    "verdict": VERDICT_NEEDS_WORK,
                    "code_verdict": VERDICT_NEEDS_WORK,
                    "findings": [
                        {
                            "path": "litellm/proxy/auth/user_api_key_auth.py",
                            "line": 142,
                            "text": "The cache key omits `team_id`, so two keys sharing a user alias collide and read each other's budget. Include `team_id` in the cache key tuple.",
                            "link": link_guard,
                        },
                        {
                            "path": "tests/litellm/proxy/auth/test_auth.py",
                            "line": 35,
                            "text": "The test only asserts a cache hit for one team. Add a second team under the same user to lock down isolation.",
                            "link": link_test,
                        },
                    ],
                    "other_bullets": [],
                    "gate_reasons": [],
                    "status_notes": [],
                },
                (
                    "Big thanks for tackling the auth spend caching — caching here will cut a lot of repeat DB hits. Two things stood out in the diff:\n\n"
                    f"- [litellm/proxy/auth/user_api_key_auth.py:142]({link_guard}) The cache key leaves out `team_id`, so two keys under the same user alias collide on budget lookups; include `team_id` in the key tuple.\n"
                    f"- [tests/litellm/proxy/auth/test_auth.py:35]({link_test}) Right now the test only exercises one team; add a second team for the same user so isolation is covered.\n\n"
                    "Let me know when those two updates land!"
                ),
            ),
            (
                "md_case",
                42005,
                {
                    "repository": REPO,
                    "number": 42005,
                    "title": "Fix router fallback cooldown ordering",
                    "verdict": VERDICT_NEEDS_WORK,
                    "code_verdict": VERDICT_NEEDS_WORK,
                    "findings": [
                        {
                            "path": "litellm/router.py",
                            "line": 512,
                            "text": "Sorting in place mutates the shared fallback list across concurrent requests. Copy the list first with `sorted(fallbacks, ...)`.",
                            "link": link_md_code,
                        }
                    ],
                    "other_bullets": [
                        "ROUTER_NOTES.md: contributors should not add or modify .md files in PRs; remove or revert this file."
                    ],
                    "gate_reasons": [],
                    "status_notes": [],
                },
                (
                    "Thanks for fixing the fallback cooldown ordering! Could you also drop `ROUTER_NOTES.md` from the PR? We try to keep markdown notes out of contributor PRs. On the code side:\n\n"
                    f"- [litellm/router.py:512]({link_md_code}) Calling `.sort()` mutates the shared fallback list under concurrent requests; use `sorted(fallbacks, ...)` so each call gets its own ordering.\n\n"
                    "Once `ROUTER_NOTES.md` is removed and the sort is non-mutating, this will be in great shape."
                ),
            ),
            (
                "merged_with_findings",
                42006,
                {
                    "repository": REPO,
                    "number": 42006,
                    "title": "Add token cost entry for new audio model",
                    "verdict": VERDICT_NEEDS_WORK,
                    "code_verdict": VERDICT_NEEDS_WORK,
                    "findings": [
                        {
                            "path": "litellm/cost_calculator.py",
                            "line": 210,
                            "text": "`audio_tokens` defaults to `None` when omitted by the provider and raises `TypeError` in the multiplication. Coalesce with `audio_tokens or 0`.",
                            "link": link_merged,
                        }
                    ],
                    "other_bullets": [],
                    "gate_reasons": [],
                    "status_notes": ["already merged"],
                },
                (
                    "Thanks for getting the new audio model pricing in! Since this PR is already merged, one quick follow-up worth opening a small PR for:\n\n"
                    f"- [litellm/cost_calculator.py:210]({link_merged}) `audio_tokens` can come back as `None` when a provider omits it, causing a `TypeError` during cost calculation; coalesce it with `audio_tokens or 0`."
                ),
            ),
            (
                "closed_pr",
                42007,
                {
                    "repository": REPO,
                    "number": 42007,
                    "title": "Prototype v2 batch endpoint",
                    "verdict": VERDICT_LOOKS_GOOD,
                    "code_verdict": VERDICT_LOOKS_GOOD,
                    "findings": [],
                    "other_bullets": [],
                    "gate_reasons": [],
                    "status_notes": ["pr is closed"],
                },
                "Thanks for sharing the batch endpoint prototype! Looks like this PR is closed now, so nothing further needed on my side — feel free to tag me if you reopen it or spin up a fresh PR.",
            ),
            (
                "draft_pr",
                42008,
                {
                    "repository": REPO,
                    "number": 42008,
                    "title": "WIP: add Vertex batch polling helper",
                    "verdict": VERDICT_NEEDS_WORK,
                    "code_verdict": VERDICT_LOOKS_GOOD,
                    "findings": [],
                    "other_bullets": [],
                    "gate_reasons": ["still a draft"],
                    "status_notes": ["still a draft"],
                },
                "Thanks for starting work on the Vertex batch polling helper! The structure so far looks clean — since the PR is still marked as a draft, just mark it ready and ping me whenever you'd like a final pass.",
            ),
        ]

        for label, number, reply_dict, model_draft in cases:
            with self.subTest(scenario=label):
                # Path A: direct render_verdict_reply using model's reply_text
                reply_with_draft = dict(reply_dict, reply_text=model_draft)
                rendered = render_verdict_reply(reply_with_draft)
                self.assertTrue(has_genuine_thank_you(rendered), f"{label}: {rendered}")
                self.assertFalse(contains_banned_stock_phrase(rendered), f"{label}: {rendered}")
                self.assertNotIn("**", rendered, f"{label}: {rendered}")
                self.assertNotIn("—", rendered, f"{label}: {rendered}")
                # Model's distinctive phrasing survives (not replaced by a canned template).
                self.assertEqual(rendered, sanitize_contributor_reply(model_draft, multi_pr=False))

                # Path B: compose_consolidated_review with mock model returning model_draft
                outcome = PRReviewOutcome(
                    number=number,
                    status="reviewed",
                    verdict=reply_dict["verdict"],
                    ready=(reply_dict["verdict"] == VERDICT_LOOKS_GOOD and not reply_dict["gate_reasons"] and not reply_dict["status_notes"]),
                    title=reply_dict["title"],
                    findings=list(reply_dict["findings"]),
                    bullets=tuple(reply_dict["other_bullets"]),
                    reply=dict(reply_dict),
                )
                with mock.patch.dict(os.environ, NO_KEYS):
                    composed = compose_consolidated_review(
                        SimpleNamespace(github_repository=REPO),
                        _single_plan(number),
                        [outcome],
                        complete_fn=lambda *_a, _d=model_draft, **_k: _d,
                    )
                self.assertTrue(composed.self_check_passed, f"{label}: {composed.text}")
                self.assertTrue(composed.rewritten, f"{label}: {composed.text}")
                self.assertFalse(contains_banned_stock_phrase(composed.text), f"{label}: {composed.text}")
                self.assertEqual(composed.text, sanitize_contributor_reply(model_draft, multi_pr=False))


class ValidationAndSanitizationTests(unittest.TestCase):
    def test_genuine_thank_you_allows_varied_wording_and_rejects_missing(self) -> None:
        for good in (
            "Thanks for fixing the timeout race!",
            "Thank you for digging into this edge case.",
            "Appreciate you putting this Bedrock retry patch together.",
            "Big thanks for cleaning up the router cooldown logic.",
            "Much appreciated — this looks clean.",
        ):
            self.assertTrue(has_genuine_thank_you(good), good)
        for missing in (
            "The timeout fix looks clean and ready.",
            "Please fix litellm/router.py:12 before merge.",
            "Everything checks out here.",
        ):
            self.assertFalse(has_genuine_thank_you(missing), missing)
            ok, problem = check_contributor_prose_rules(missing)
            self.assertFalse(ok)
            self.assertIn("thank-you", problem)

    def test_banned_stock_phrases_all_rejected(self) -> None:
        banned_samples = [
            "Thank you for the PR! Here are a couple things I'd want this PR to do better:\n\n- litellm/a.py:1: fix it",
            "Thank you for the PR! Here's one thing I'd want this PR to do better:\n\n- litellm/a.py:1: fix it",
            "Thanks for the patch! Happy to take another look once these are in!",
            "Thanks for the patch! Happy to take another look once this is updated!",
            "Thank you for the PR! Everything looks good on my end, happy to pass this along to a maintainer.",
            "Thanks! I noticed NOTES.md, which seem unnecessary, since we generally keep markdown changes out of contributor PRs.",
            "Thanks for the PR! This one's already merged, so these would need a follow-up PR:",
            "Thank you for the PR! This still needs another look before a maintainer can take it.",
            "Thank you for the PR! It's still a draft, so let me know when it's ready for a full review.",
        ]
        for sample in banned_samples:
            self.assertTrue(contains_banned_stock_phrase(sample), sample)
            ok, problem = check_contributor_prose_rules(sample)
            self.assertFalse(ok, sample)
            self.assertIn("banned stock", problem)

    def test_verdict_labels_internal_status_and_bot_speak_rejected_or_sanitized(self) -> None:
        # Verdict labels rejected
        for bad in (
            "Thanks for the PR! Verdict: needs work on litellm/a.py:4.",
            "Thanks for the PR! This doesn't meet our standards right now.",
            "Thanks for the PR! - [blocker] litellm/a.py:4: guard None.",
            "Thanks for the PR! This PR is rejected.",
        ):
            ok, problem = check_contributor_prose_rules(bad)
            self.assertFalse(ok, bad)
            self.assertIn("verdict label", problem)

        # Internal status / tool failure lines rejected
        for bad in (
            "Thanks for the PR! I couldn't run search_code to check callers.",
            "Thanks for the PR! Note: couldn't read review-thread resolution from GitHub.",
            "Thanks for the PR! Workflows are currently action_required on GitHub.",
            "Thanks for the PR!\n\n- already merged",
        ):
            ok, problem = check_contributor_prose_rules(bad)
            self.assertFalse(ok, bad)
            self.assertIn("internal status", problem)

        # Light sanitization strips bold on single-PR, bot filler, mentions, secrets, and em-dashes
        raw = (
            "Great question!\n\n"
            "Thanks for the **auth fix** @everyone <@&999> with token sk-ant-secret1234567890123456 — clean patch.\n\n"
            "I hope this helps!"
        )
        cleaned = sanitize_contributor_reply(raw, multi_pr=False)
        self.assertNotIn("**", cleaned)
        self.assertNotIn("Great question", cleaned)
        self.assertNotIn("I hope this helps", cleaned)
        self.assertNotIn("@everyone", cleaned)
        self.assertNotIn("<@&999>", cleaned)
        self.assertNotIn("sk-ant-secret1234567890123456", cleaned)
        self.assertNotIn("—", cleaned)
        self.assertTrue(has_genuine_thank_you(cleaned))
        ok, _ = check_contributor_prose_rules(cleaned, multi_pr=False)
        self.assertTrue(ok)

    def test_harsh_md_wording_is_rejected(self) -> None:
        reply = {
            "verdict": VERDICT_NEEDS_WORK,
            "findings": [],
            "other_bullets": ["NOTES.md: contributors should not add or modify .md files in PRs; remove or revert this file."],
        }
        harsh = "Thanks for the PR! Adding NOTES.md is strictly forbidden and a policy VIOLATION."
        ok, problem = reply_matches_verdict(harsh, reply)
        self.assertFalse(ok)
        self.assertIn("harsh", problem)


class DroppedFindingAppendTests(unittest.TestCase):
    def test_dropped_finding_is_appended_preserving_model_prose(self) -> None:
        link1 = pr_diff_link(REPO, 42010, "litellm/router.py", 91)
        link2 = pr_diff_link(REPO, 42010, "litellm/router.py", 145)
        reply = {
            "repository": REPO,
            "number": 42010,
            "verdict": VERDICT_NEEDS_WORK,
            "code_verdict": VERDICT_NEEDS_WORK,
            "findings": [
                {
                    "path": "litellm/router.py",
                    "line": 91,
                    "text": "Missing guard when deployment list is empty; return early before indexing.",
                    "link": link1,
                },
                {
                    "path": "litellm/router.py",
                    "line": 145,
                    "text": "Cooldown timestamp uses local time instead of UTC; switch to time.time() or UTC.",
                    "link": link2,
                },
            ],
            "reply_text": (
                "Appreciate the cleanup to router failover! One edge case caught my eye:\n\n"
                f"- [litellm/router.py:91]({link1}) Guard against an empty deployment list before indexing into it.\n\n"
                "Tag me once that's patched and I'll take another pass."
            ),
        }
        rendered = render_verdict_reply(reply)
        # Model's custom opening, first bullet, and custom closing all survive intact!
        self.assertIn("Appreciate the cleanup to router failover!", rendered)
        self.assertIn("Tag me once that's patched and I'll take another pass.", rendered)
        self.assertIn(link1, rendered)
        # Dropped second finding was appended with its verified diff link and concrete fix!
        self.assertIn(link2, rendered)
        self.assertIn("Cooldown timestamp uses local time instead of UTC", rendered)
        self.assertFalse(contains_banned_stock_phrase(rendered))

    def test_plain_path_line_is_upgraded_to_verified_diff_link_in_place(self) -> None:
        link = pr_diff_link(REPO, 42011, "litellm/proxy/proxy_server.py", 77)
        findings = [
            {
                "path": "litellm/proxy/proxy_server.py",
                "line": 77,
                "text": "Validate the header before parsing JSON.",
                "link": link,
            }
        ]
        draft = "Thanks for adding header parsing! Fix `litellm/proxy/proxy_server.py:77` by validating the header before calling `json.loads`."
        upgraded = ensure_finding_links(draft, findings)
        self.assertIn(f"[litellm/proxy/proxy_server.py:77]({link})", upgraded)
        self.assertIn("Thanks for adding header parsing!", upgraded)

    def test_dropped_md_finding_is_appended_onto_model_draft(self) -> None:
        link = pr_diff_link(REPO, 42012, "litellm/utils.py", 22)
        reply = {
            "verdict": VERDICT_NEEDS_WORK,
            "code_verdict": VERDICT_NEEDS_WORK,
            "findings": [
                {
                    "path": "litellm/utils.py",
                    "line": 22,
                    "text": "Handle None response cleanly before reading `.usage`.",
                    "link": link,
                }
            ],
            "other_bullets": [
                "SUMMARY.md: contributors should not add or modify .md files in PRs; remove or revert this file."
            ],
        }
        draft = (
            "Thanks for fixing the usage parser!\n\n"
            f"- [litellm/utils.py:22]({link}) Guard against a `None` response before accessing `.usage`."
        )
        repaired = append_missing_findings(draft, reply)
        self.assertIn("Thanks for fixing the usage parser!", repaired)
        self.assertIn("SUMMARY.md", repaired)
        ok, reason = reply_matches_verdict(repaired, reply)
        self.assertTrue(ok, reason)

    def test_render_review_appends_dropped_bullet_instead_of_replacing_model_draft(self) -> None:
        rendered = render_review(
            VERDICT_NEEDS_WORK,
            [
                "litellm/router.py:12: guard empty model list before indexing.",
                "litellm/router.py:45: close the fallback iterator on cancel.",
            ],
            draft=(
                "Thanks for improving router retries!\n\n"
                "- litellm/router.py:12: return early when the model list is empty."
            ),
        )
        self.assertIn("Thanks for improving router retries!", rendered)
        self.assertIn("litellm/router.py:12:", rendered)
        self.assertIn("litellm/router.py:45:", rendered)
        self.assertFalse(contains_banned_stock_phrase(rendered))


class RetryOnceAndMinimalFallbackTests(unittest.TestCase):
    def test_render_verdict_reply_retries_once_then_uses_valid_second_draft(self) -> None:
        reply = {
            "verdict": VERDICT_LOOKS_GOOD,
            "code_verdict": VERDICT_LOOKS_GOOD,
            "findings": [],
        }
        calls: list[str] = []

        def fake_draft(_reply: dict, problem: str) -> str:
            calls.append(problem)
            if len(calls) == 1:
                return "Thank you for the PR! Everything looks good on my end, happy to pass this along to a maintainer."
            return "Thanks for tightening up the timeout retry logic — everything checks out cleanly, sending this to a maintainer."

        rendered = render_verdict_reply(reply, draft_fn=fake_draft)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], "")
        self.assertIn("banned stock", calls[1])
        self.assertIn("tightening up the timeout retry logic", rendered)
        self.assertFalse(contains_banned_stock_phrase(rendered))

    def test_render_verdict_reply_falls_back_to_minimal_neutral_after_retry_fails(self) -> None:
        link = pr_diff_link(REPO, 42020, "litellm/router.py", 50)
        reply = {
            "verdict": VERDICT_NEEDS_WORK,
            "code_verdict": VERDICT_NEEDS_WORK,
            "findings": [
                {
                    "path": "litellm/router.py",
                    "line": 50,
                    "text": "Guard `deployment` against None before reading `.model_info`.",
                    "link": link,
                }
            ],
            "reply_text": "Thank you for the PR! Here's one thing I'd want this PR to do better:\n\n- bad",
        }
        retry_calls = 0

        def always_bad(_reply: dict, _problem: str) -> str:
            nonlocal retry_calls
            retry_calls += 1
            return "No thank you and needs work."

        rendered = render_verdict_reply(reply, draft_fn=always_bad)
        # Because an initial draft was already supplied and rejected, draft_fn is called ONCE (one retry).
        self.assertEqual(retry_calls, 1)
        self.assertEqual(rendered, render_minimal_neutral_reply(reply))
        self.assertTrue(has_genuine_thank_you(rendered))
        self.assertFalse(contains_banned_stock_phrase(rendered))
        self.assertIn(link, rendered)

    def test_compose_retries_once_on_banned_phrase_and_uses_minimal_fallback_if_both_fail(self) -> None:
        link = pr_diff_link(REPO, 42021, "litellm/proxy/auth.py", 19)
        reply = {
            "verdict": VERDICT_NEEDS_WORK,
            "code_verdict": VERDICT_NEEDS_WORK,
            "findings": [
                {
                    "path": "litellm/proxy/auth.py",
                    "line": 19,
                    "text": "Reject empty API keys before hitting the DB.",
                    "link": link,
                }
            ],
        }
        outcome = PRReviewOutcome(
            number=42021,
            status="reviewed",
            verdict=VERDICT_NEEDS_WORK,
            ready=False,
            findings=list(reply["findings"]),
            reply=reply,
        )

        # Case 1: first draft fails (banned stock phrase), retry succeeds
        attempts = {"n": 0}

        def recover_on_retry(*_a, **_k) -> str:
            attempts["n"] += 1
            if attempts["n"] == 1:
                return (
                    "Thank you for the PR! Here's one thing I'd want this PR to do better:\n\n"
                    f"- [litellm/proxy/auth.py:19]({link}) Reject empty API keys before hitting the DB.\n\n"
                    "Happy to take another look once this is updated!"
                )
            return (
                "Thanks for hardening the auth path! One small guard to add before merge:\n\n"
                f"- [litellm/proxy/auth.py:19]({link}) Reject empty API keys before hitting the DB.\n\n"
                "Let me know once that's pushed."
            )

        with mock.patch.dict(os.environ, NO_KEYS):
            composed = compose_consolidated_review(
                SimpleNamespace(github_repository=REPO),
                _single_plan(42021),
                [outcome],
                complete_fn=recover_on_retry,
            )
        self.assertEqual(attempts["n"], 2)
        self.assertTrue(composed.self_check_passed)
        self.assertTrue(composed.rewritten)
        self.assertIn("Thanks for hardening the auth path!", composed.text)
        self.assertFalse(contains_banned_stock_phrase(composed.text))

        # Case 2: both attempts fail -> minimal neutral fallback, never old canned wording
        fail_attempts = {"n": 0}

        def always_canned(*_a, **_k) -> str:
            fail_attempts["n"] += 1
            return "Thank you for the PR! Here's one thing I'd want this PR to do better: needs work."

        with mock.patch.dict(os.environ, NO_KEYS):
            fallback = compose_consolidated_review(
                SimpleNamespace(github_repository=REPO),
                _single_plan(42021),
                [outcome],
                complete_fn=always_canned,
            )
        self.assertEqual(fail_attempts["n"], 2)
        self.assertFalse(fallback.self_check_passed)
        self.assertFalse(fallback.rewritten)
        self.assertFalse(contains_banned_stock_phrase(fallback.text))
        self.assertIn(link, fallback.text)
        self.assertTrue(has_genuine_thank_you(fallback.text))

    def test_submit_verdict_bounces_unusable_reply_text_once_and_preserves_verdict_logic(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = Store(Path(tmpdir) / "state.db")
            self.addCleanup(store.close)
            cfg = _cfg(os.path.join(tmpdir, "state.db"))
            ctx = ReviewContext(
                config=cfg,
                store=store,
                number=42030,
                thread_id="900",
                post_to_discord=True,
                strict_rubric_verifier=False,
            )
            ctx.snapshot = _snapshot(number=42030)
            ctx.files = []

            posted: list[str] = []
            with mock.patch(
                "aria.pr_review.review_agent.post_message",
                side_effect=lambda _c, _t, payload, **_kw: (posted.append(payload["content"]), {"id": "1"})[1],
            ):
                first = json.loads(tool_submit_verdict(ctx, {
                    "verdict": VERDICT_LOOKS_GOOD,
                    "findings": [],
                    "reply_text": "Thank you for the PR! Everything looks good on my end, happy to pass this along to a maintainer.",
                }))
                self.assertTrue(first.get("resubmit_required"))
                self.assertIn("banned stock", first.get("draft_problem", ""))
                self.assertEqual(posted, [])
                self.assertFalse(ctx.verdict_posted)

                second = json.loads(tool_submit_verdict(ctx, {
                    "verdict": VERDICT_LOOKS_GOOD,
                    "findings": [],
                    "reply_text": "Thanks for fixing the streaming timeout bug — clean diff and green checks, handing this off to a maintainer.",
                }))
                self.assertFalse(second.get("resubmit_required", False))
                self.assertEqual(second["verdict"], VERDICT_LOOKS_GOOD)
                self.assertTrue(second["ready"])
                self.assertTrue(ctx.verdict_posted)
                self.assertIn("Thanks for fixing the streaming timeout bug", posted[0])
                self.assertFalse(contains_banned_stock_phrase(posted[0]))

    def test_single_pr_with_valid_review_model_reply_text_skips_extra_compose_call(self) -> None:
        reply = {
            "verdict": VERDICT_LOOKS_GOOD,
            "code_verdict": VERDICT_LOOKS_GOOD,
            "findings": [],
            "reply_text": "Thanks for fixing the timeout propagation — clean patch and tests cover it well, passing along to a maintainer.",
        }
        outcome = PRReviewOutcome(
            number=42040,
            status="reviewed",
            verdict=VERDICT_LOOKS_GOOD,
            ready=True,
            reply=reply,
        )
        with (
            mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "fake-key"}),
            mock.patch.object(review_planner, "complete_with_fallback") as mock_llm,
        ):
            composed = compose_consolidated_review(
                SimpleNamespace(github_repository=REPO),
                _single_plan(42040),
                [outcome],
            )
        mock_llm.assert_not_called()
        self.assertIn("Thanks for fixing the timeout propagation", composed.text)
        self.assertTrue(composed.self_check_passed)


class PromptAndRemovalRegressionTests(unittest.TestCase):
    def test_old_template_constants_and_lead_in_normalizer_are_removed(self) -> None:
        self.assertFalse(hasattr(citations, "APPROVAL_TEXT"))
        self.assertFalse(hasattr(citations, "REVIEW_LEAD_IN"))
        self.assertFalse(hasattr(review_planner, "normalize_lead_in_count"))

    def test_prompts_require_model_drafted_replies_and_list_banned_stock_phrases(self) -> None:
        for prompt in (review_agent.SYSTEM_PROMPT, review_planner._COMPOSE_SYSTEM_PROMPT):
            self.assertIn("Here are a couple things I'd want this PR to do better:", prompt)
            self.assertIn("Happy to take another look once these are in!", prompt)
            self.assertIn("Everything looks good on my end, happy to pass this along to a maintainer.", prompt)
            self.assertIn("natural", prompt.lower())


if __name__ == "__main__":
    unittest.main()
