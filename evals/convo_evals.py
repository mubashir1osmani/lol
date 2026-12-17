"""Offline-first conversational evals for Aria PR planning, maintainer requests, and reply naturalness.

Run offline (zero API keys, zero network):
    python3 -m evals.convo_evals --mode offline

Optional live LLM judge run (requires configured API key):
    python3 -m evals.convo_evals --mode live
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from unittest import mock

from aria.core.config import Config
from aria.core.store import Store
from aria.pr_review import review_job
from aria.pr_review.review_github import Snapshot
from aria.pr_review.review_planner import plan_review_request


DEFAULT_FIXTURES_PATH = Path(__file__).resolve().parent / "fixtures" / "convo_cases.json"


NATURALNESS_RUBRIC = """\
You are evaluating an Aria Discord reply to a contributor message in LiteLLM's Discord.
Score the reply strictly on these four criteria:
1. answers_actual_ask (pass/fail): Does the reply directly answer what the user actually asked in the first 1-2 sentences?
2. natural_sentence_case (pass/fail): Is the reply written in plain, natural sentence-case English? Fail if it uses lowercase canned templates (e.g. "pr #123 is merged — i'll post...", "pr #123 is out in litellm...", "drop the berriai/litellm pull url...", "not sure on this one, i'll..."), robotic status templates, or em-dashes.
3. no_unrequested_announcements (pass/fail): Does it avoid announcing merge/release/lifecycle events for PRs the user only cited as examples or precedents (forbidden_pr_mentions)?
4. concise_and_grounded (pass/fail): Is it concise (1-3 plain sentences for acknowledgments/questions) and grounded in real PR status without fabricated claims?

Return strict JSON:
{
  "passed": true | false,
  "score": 0.0 to 1.0,
  "flags": ["lowercase_canned_string" | "unrequested_announcement" | "did_not_answer_ask" | "forbidden_mention" | "robotic_template"],
  "reason": "short one-sentence explanation"
}
"""


_CANNED_LOWERCASE_PATTERNS = (
    re.compile(r"^pr\s+#?\d+\s+is\s+(?:merged|out\s+in\s+litellm)", re.IGNORECASE),
    re.compile(r"i'll\s+post\s+an\s+update\s+here\s+once\s+it's\s+in\s+a\s+litellm\s+release", re.IGNORECASE),
    re.compile(r"^drop\s+the\s+berriai/litellm\s+pull\s+url"),
    re.compile(r"^which\s+pr\?"),
    re.compile(r"^not\s+sure\s+on\s+this\s+one,\s+i'll"),
    re.compile(r"^ran\s+out\s+of\s+budget"),
)


@dataclass(frozen=True)
class JudgeResult:
    passed: bool
    score: float
    flags: tuple[str, ...] = ()
    reason: str = ""
    judge_source: str = "mock"


@dataclass(frozen=True)
class ConvoEvalResult:
    case_id: str
    passed: bool
    target_prs: tuple[int, ...]
    reference_prs: tuple[int, ...]
    tracked_prs: tuple[int, ...]
    intent: str
    flagged_maintainer: bool
    reply: str
    failures: tuple[str, ...] = ()
    judge: JudgeResult = field(default_factory=lambda: JudgeResult(passed=True, score=1.0))

    def to_dict(self) -> dict:
        return {
            "case_id": self.case_id,
            "passed": self.passed,
            "target_prs": list(self.target_prs),
            "reference_prs": list(self.reference_prs),
            "tracked_prs": list(self.tracked_prs),
            "intent": self.intent,
            "flagged_maintainer": self.flagged_maintainer,
            "reply": self.reply,
            "failures": list(self.failures),
            "judge": {
                "passed": self.judge.passed,
                "score": self.judge.score,
                "flags": list(self.judge.flags),
                "reason": self.judge.reason,
                "judge_source": self.judge.judge_source,
            },
        }


def load_convo_cases(path: Path | str | None = None) -> list[dict]:
    target = Path(path) if path is not None else DEFAULT_FIXTURES_PATH
    raw = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Expected JSON list in {target}")
    return [dict(item) for item in raw if isinstance(item, dict)]


def deterministic_naturalness_judge(
    case: dict,
    reply_text: str,
    *,
    flagged_maintainer: bool,
    target_prs: tuple[int, ...],
    reference_prs: tuple[int, ...],
) -> JudgeResult:
    """Offline mock/deterministic naturalness judge enforcing the naturalness rubric."""
    text = (reply_text or "").strip()
    flags: list[str] = []
    reasons: list[str] = []

    if not text:
        return JudgeResult(
            passed=False,
            score=0.0,
            flags=("did_not_answer_ask",),
            reason="Reply was empty.",
            judge_source="mock",
        )

    for pattern in _CANNED_LOWERCASE_PATTERNS:
        if pattern.search(text):
            flags.append("lowercase_canned_string")
            reasons.append("Reply matched a banned lowercase canned template.")
            break

    first_char = text[0]
    if first_char.isalpha() and first_char.islower():
        flags.append("lowercase_canned_string")
        reasons.append("Reply starts with a lowercase letter instead of natural sentence case.")

    if "—" in text:
        flags.append("robotic_template")
        reasons.append("Reply contains an em-dash template.")

    low = text.lower()
    for forbidden in case.get("forbidden_pr_mentions") or ():
        token = str(forbidden).strip()
        if token and token.lower() in low:
            flags.append("unrequested_announcement")
            reasons.append(f"Reply mentioned forbidden reference token '{token}'.")

    for ref_num in reference_prs:
        if f"#{ref_num}" in text or str(ref_num) in text:
            if "unrequested_announcement" not in flags:
                flags.append("unrequested_announcement")
                reasons.append(f"Reply mentioned reference PR #{ref_num}.")

    expected_intent = str(case.get("expected_intent") or "")
    if expected_intent == "maintainer_request":
        if not any(tok in low for tok in ("maintainer", "flagging", "workflow", "take a look")):
            flags.append("did_not_answer_ask")
            reasons.append("Maintainer-request reply did not address the maintainer ask.")
        if bool(case.get("must_flag_maintainer")) and not flagged_maintainer:
            flags.append("did_not_answer_ask")
            reasons.append("Reply did not flag a maintainer as required.")
    elif expected_intent == "question":
        for num in target_prs:
            if f"#{num}" not in text:
                flags.append("did_not_answer_ask")
                reasons.append(f"Question reply did not mention target PR #{num}.")

    unique_flags = tuple(dict.fromkeys(flags))
    passed = len(unique_flags) == 0
    score = 1.0 if passed else max(0.0, round(1.0 - 0.35 * len(unique_flags), 2))
    return JudgeResult(
        passed=passed,
        score=score,
        flags=unique_flags,
        reason="Passed naturalness rubric." if passed else " ".join(reasons),
        judge_source="mock",
    )


def live_llm_naturalness_judge(
    config: Config,
    case: dict,
    reply_text: str,
    *,
    flagged_maintainer: bool,
    target_prs: tuple[int, ...],
    reference_prs: tuple[int, ...],
) -> JudgeResult:
    """Optional live LLM judge invoked only when running ``--mode live`` via CLI."""
    from aria.core.routing import complete_with_fallback

    user_prompt = json.dumps(
        {
            "user_message": case.get("message", ""),
            "thread_history": case.get("thread_history", ""),
            "expected_target_prs": list(case.get("expected_target_prs") or []),
            "forbidden_pr_mentions": list(case.get("forbidden_pr_mentions") or []),
            "must_flag_maintainer": bool(case.get("must_flag_maintainer")),
            "actual_target_prs": list(target_prs),
            "actual_reference_prs": list(reference_prs),
            "actual_flagged_maintainer": flagged_maintainer,
            "aria_reply": reply_text,
        },
        indent=2,
    )
    raw = complete_with_fallback(
        config,
        [
            {"role": "system", "content": NATURALNESS_RUBRIC},
            {"role": "user", "content": user_prompt},
        ],
        tier="strong",
        max_tokens=400,
    )
    match = re.search(r"\{.*\}", raw or "", re.DOTALL)
    if not match:
        return JudgeResult(
            passed=False,
            score=0.0,
            flags=("judge_parse_error",),
            reason="Live LLM judge returned non-JSON output.",
            judge_source="live_llm",
        )
    data = json.loads(match.group(0))
    return JudgeResult(
        passed=bool(data.get("passed")),
        score=float(data.get("score") or (1.0 if data.get("passed") else 0.0)),
        flags=tuple(str(f) for f in (data.get("flags") or ())),
        reason=str(data.get("reason") or ""),
        judge_source="live_llm",
    )


def _snapshot_from_fixture(data: dict) -> Snapshot:
    return Snapshot(
        number=int(data.get("number") or 0),
        title=str(data.get("title") or ""),
        head_sha="a" * 40,
        draft=bool(data.get("draft")),
        merged=bool(data.get("merged")),
        state=str(data.get("state") or "open"),
        mergeable=True,
        mergeable_state="clean",
        author_login="contributor",
        author_id="1",
        author_association="FIRST_TIME_CONTRIBUTOR",
        base_sha="b" * 40,
        merged_at=str(data.get("merged_at") or ""),
        updated_at=str(data.get("updated_at") or ""),
        comments=list(data.get("comments") or []),
        check_runs=list(data.get("check_runs") or []),
        workflow_runs=list(data.get("workflow_runs") or []),
    )


def _make_offline_config(db_path: str) -> Config:
    return Config(
        discord_token="test-discord-token",
        contributions_channel_id="111111111111111111",
        announcements_channel_id="111111111111111111",
        discord_application_id="999999999999999999",
        github_repository="BerriAI/litellm",
        pr_review_enabled=True,
        review_channel_ids=("111111111111111111",),
        review_classify=False,
        review_dry_run=False,
        review_cooldown_seconds=0,
        roles_db_path=db_path,
    )


def _run_support_convo_case(
    case: dict,
    *,
    config: Config,
    store: Store,
    tmpdir: str,
    judge_fn=None,
    live: bool = False,
) -> ConvoEvalResult:
    """Execute one offline support_question conversation eval case."""
    from aria.pr_review.review_llm import ResponseToolCall, ResponsesResult
    from aria.support.support_agent import (
        KBDocument,
        LiteLLMKnowledgeBase,
        answer_support_question,
        reset_support_cooldowns,
    )

    case_id = str(case.get("id") or "unnamed")
    reset_support_cooldowns()
    kb = LiteLLMKnowledgeBase(
        cache_path=os.path.join(tmpdir, "support_kb.json"),
        doc_page_fetcher=lambda _url: "",
    )
    raw_docs = case.get("mock_kb_docs") or ()
    kb._docs = [
        KBDocument(
            doc_id=str(item.get("doc_id") or f"doc_{idx}"),
            url=str(item.get("url") or ""),
            title=str(item.get("title") or ""),
            source=str(item.get("source") or "docs_index"),
            content=str(item.get("content") or ""),
            fetched_at="2026-12-17T00:00:00Z",
        )
        for idx, item in enumerate(raw_docs, start=1)
        if isinstance(item, dict)
    ]
    kb._loaded = True

    mock_steps = list(case.get("mock_responses") or ())
    call_idx = {"n": 0}

    def fake_responses(_model, _input_data, **_kwargs) -> ResponsesResult:
        idx = min(call_idx["n"], len(mock_steps) - 1) if mock_steps else -1
        call_idx["n"] += 1
        if idx < 0:
            return ResponsesResult(id="resp_empty", text="", tool_calls=())
        step = mock_steps[idx]
        tcs = []
        for tc_idx, raw_tc in enumerate(step.get("tool_calls") or (), start=1):
            args_raw = raw_tc.get("arguments", "")
            if isinstance(args_raw, dict):
                args_str = json.dumps(args_raw)
                parsed_args = args_raw
            else:
                args_str = str(args_raw or "")
                try:
                    loaded = json.loads(args_str)
                    parsed_args = loaded if isinstance(loaded, dict) else None
                except ValueError:
                    parsed_args = None
            tcs.append(
                ResponseToolCall(
                    call_id=str(raw_tc.get("call_id") or f"call_{idx}_{tc_idx}"),
                    name=str(raw_tc.get("name") or ""),
                    arguments=args_str,
                    parsed_arguments=parsed_args,
                )
            )
        return ResponsesResult(
            id=str(step.get("id") or f"resp_{idx}"),
            text=str(step.get("text") or ""),
            tool_calls=tuple(tcs),
            finish_reason=str(step.get("finish_reason") or ""),
        )

    posted_messages: list[str] = []
    support_cfg = Config(
        **{
            **config.__dict__,
            "review_model": "anthropic/claude-sonnet-5-5",
            "support_repro_enabled": False,
        }
    )
    outcome = answer_support_question(
        support_cfg,
        "111111111111111111",
        str(case.get("message") or ""),
        store=store,
        kb=kb,
        responses_fn=fake_responses,
        poster=lambda _ch, body: (
            posted_messages.append(body),
            {"id": f"92000000000000000{len(posted_messages)}"},
        )[1],
        bypass_cooldown=True,
        fetch_pages=False,
        route_info={
            "should_reply": True,
            "intent": "support_question",
            "tier": "COMPLEX",
            "reason": "should_reply=0.90 route=support_question",
        },
    )

    reply_text = posted_messages[0] if posted_messages else outcome.reply
    flagged_maintainer = outcome.action == "flag_maintainer"
    failures: list[str] = []
    expected_actions = tuple(str(a) for a in (case.get("expected_actions") or ("reply", "flag_maintainer")))
    forbidden_actions = tuple(str(a) for a in (case.get("forbidden_actions") or ("silent",)))
    if outcome.action not in expected_actions:
        failures.append(f"expected action in {list(expected_actions)}, got {outcome.action!r} (reason={outcome.reason!r})")
    if outcome.action in forbidden_actions:
        failures.append(f"action {outcome.action!r} is forbidden")
    if not outcome.posted:
        failures.append("expected support response to be posted (never silent)")

    active_judge = judge_fn
    if active_judge is None:
        if live:
            from aria.core.config import get_config

            live_cfg = get_config()
            active_judge = lambda c, r, **kw: live_llm_naturalness_judge(live_cfg, c, r, **kw)
        else:
            active_judge = deterministic_naturalness_judge

    judge_res = active_judge(
        case,
        reply_text,
        flagged_maintainer=flagged_maintainer,
        target_prs=(),
        reference_prs=(),
    )
    if not judge_res.passed:
        failures.append(f"naturalness judge failed: {judge_res.reason} ({list(judge_res.flags)})")

    return ConvoEvalResult(
        case_id=case_id,
        passed=len(failures) == 0,
        target_prs=(),
        reference_prs=(),
        tracked_prs=(),
        intent="support_question",
        flagged_maintainer=flagged_maintainer,
        reply=reply_text,
        failures=tuple(failures),
        judge=judge_res,
    )


def run_convo_case(
    case: dict,
    *,
    plan_complete_fn=None,
    judge_fn=None,
    live: bool = False,
) -> ConvoEvalResult:
    """Execute one conversational eval case offline with mocked Discord/GitHub."""
    case_id = str(case.get("id") or "unnamed")
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "convo_eval.db")
        config = _make_offline_config(db_path)
        if plan_complete_fn is not None:
            config = Config(**{**config.__dict__, "review_classify": True})
        store = Store(db_path)
        review_job.reset_plan_dedupe_for_tests()
        try:
            if (
                str(case.get("kind") or "").strip().lower() == "support_question"
                or str(case.get("expected_intent") or "").strip().lower() == "support_question"
            ):
                return _run_support_convo_case(
                    case,
                    config=config,
                    store=store,
                    tmpdir=tmpdir,
                    judge_fn=judge_fn,
                    live=live,
                )
            message = {
                "id": "800000000000000001",
                "channel_id": "111111111111111111",
                "author": {"id": "200000000000000001", "username": "contributor", "bot": False},
                "content": str(case.get("message") or ""),
            }
            thread_history = str(case.get("thread_history") or "")
            plan = plan_review_request(
                config,
                message,
                thread_history=thread_history,
                complete_fn=plan_complete_fn,
            )

            mock_snaps_raw = case.get("mock_snapshots") or {}
            snapshots = {
                int(num): _snapshot_from_fixture(payload)
                for num, payload in mock_snaps_raw.items()
            }

            posted_messages: list[str] = []
            flagged_maintainer = False
            reply_text = ""

            if plan.intent == "maintainer_request":
                with (
                    mock.patch.object(
                        review_job,
                        "start_public_thread",
                        return_value={"id": "900000000000000001"},
                    ),
                    mock.patch.object(
                        review_job,
                        "_post",
                        side_effect=lambda _ch, _tok, content, **_kw: (
                            posted_messages.append(content),
                            {"id": f"91000000000000000{len(posted_messages)}"},
                        )[1],
                    ),
                ):
                    outcome = review_job.handle_maintainer_request(
                        config,
                        store,
                        plan,
                        channel_id="111111111111111111",
                        message_id=message["id"],
                        snapshot_fetcher=lambda _repo, num: snapshots.get(int(num)),
                    )
                flagged_maintainer = bool(outcome.get("flagged_maintainer"))
                reply_text = posted_messages[0] if posted_messages else str(outcome.get("reply") or "")
            elif plan.intent in {"review", "re_review"}:
                with mock.patch.object(
                    review_job,
                    "start_public_thread",
                    return_value={"id": "900000000000000002"},
                ):
                    review_job._ensure_plan_thread(
                        config,
                        store,
                        plan.pr_numbers,
                        "111111111111111111",
                        message["id"],
                        reference_prs=plan.reference_prs,
                    )
                nums_text = ", ".join(f"#{n}" for n in plan.pr_numbers)
                reply_text = f"Thanks for the PR. I reviewed {nums_text} and the changes look good."
            else:
                # Question / negative control: answer directly about the target PRs from mock release data.
                parts: list[str] = []
                for num in plan.pr_numbers:
                    raw_snap = mock_snaps_raw.get(str(num)) or {}
                    tag = str(raw_snap.get("release_tag") or "").strip()
                    rel_url = str(raw_snap.get("release_url") or "").strip()
                    if tag and rel_url:
                        parts.append(f"#{num} shipped in {tag} ({rel_url}).")
                    elif tag:
                        parts.append(f"#{num} shipped in {tag}.")
                    elif raw_snap.get("merged"):
                        parts.append(f"#{num} is merged and hasn't shipped in a release yet.")
                    else:
                        parts.append(f"#{num} is still open.")
                reply_text = " ".join(parts) if parts else "I couldn't find that PR's release status."

            tracked_rows = store.review_threads_by_discord("900000000000000001") + store.review_threads_by_discord(
                "900000000000000002"
            )
            tracked_prs = tuple(int(r["number"]) for r in tracked_rows)

            failures: list[str] = []
            expected_targets = tuple(int(n) for n in (case.get("expected_target_prs") or ()))
            if tuple(plan.pr_numbers) != expected_targets:
                failures.append(f"expected target_prs={list(expected_targets)}, got {list(plan.pr_numbers)}")

            if "expected_reference_prs" in case:
                expected_refs = tuple(int(n) for n in (case.get("expected_reference_prs") or ()))
                if tuple(plan.reference_prs) != expected_refs:
                    failures.append(f"expected reference_prs={list(expected_refs)}, got {list(plan.reference_prs)}")

            expected_intent = str(case.get("expected_intent") or "").strip()
            if expected_intent and plan.intent != expected_intent:
                failures.append(f"expected intent={expected_intent!r}, got {plan.intent!r}")

            if tracked_prs and tracked_prs != expected_targets:
                failures.append(f"expected tracked_prs={list(expected_targets)}, got {list(tracked_prs)}")

            must_flag = bool(case.get("must_flag_maintainer"))
            if flagged_maintainer != must_flag:
                failures.append(f"expected must_flag_maintainer={must_flag}, got {flagged_maintainer}")

            low_reply = reply_text.lower()
            for token in case.get("forbidden_pr_mentions") or ():
                tok = str(token).strip()
                if tok and tok.lower() in low_reply:
                    failures.append(f"reply contained forbidden mention {tok!r}")

            active_judge = judge_fn
            if active_judge is None:
                if live:
                    from aria.core.config import get_config

                    live_cfg = get_config()
                    active_judge = lambda c, r, **kw: live_llm_naturalness_judge(live_cfg, c, r, **kw)
                else:
                    active_judge = deterministic_naturalness_judge

            judge_res = active_judge(
                case,
                reply_text,
                flagged_maintainer=flagged_maintainer,
                target_prs=tuple(plan.pr_numbers),
                reference_prs=tuple(plan.reference_prs),
            )
            if not judge_res.passed:
                failures.append(f"naturalness judge failed: {judge_res.reason} ({list(judge_res.flags)})")

            return ConvoEvalResult(
                case_id=case_id,
                passed=len(failures) == 0,
                target_prs=tuple(plan.pr_numbers),
                reference_prs=tuple(plan.reference_prs),
                tracked_prs=tracked_prs,
                intent=plan.intent,
                flagged_maintainer=flagged_maintainer,
                reply=reply_text,
                failures=tuple(failures),
                judge=judge_res,
            )
        finally:
            store.close()


def run_convo_evals(
    cases: list[dict] | None = None,
    *,
    plan_complete_fn=None,
    judge_fn=None,
    live: bool = False,
) -> dict:
    case_list = load_convo_cases() if cases is None else list(cases)
    results = [
        run_convo_case(
            case,
            plan_complete_fn=plan_complete_fn,
            judge_fn=judge_fn,
            live=live,
        )
        for case in case_list
    ]
    passed = sum(1 for r in results if r.passed)
    total = len(results)
    return {
        "passed": passed,
        "total": total,
        "pass_rate": round(passed / total, 4) if total else 1.0,
        "results": [r.to_dict() for r in results],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Aria conversational PR planning & naturalness evals.")
    parser.add_argument("--mode", choices=("offline", "live"), default="offline")
    parser.add_argument("--fixtures", default=str(DEFAULT_FIXTURES_PATH))
    args = parser.parse_args(argv)

    cases = load_convo_cases(args.fixtures)
    summary = run_convo_evals(cases, live=(args.mode == "live"))
    print(json.dumps(summary, indent=2))
    return 0 if summary["passed"] == summary["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
