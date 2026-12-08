"""Worker-side A/B evaluation and explicit maintainer approval for Aria lessons.

Runs pinned eval subsets through ``aria.core.internal_api.run_eval_request`` twice
(baseline vs baseline + candidate lesson via ``active_lesson_ids``), persists the
A/B scores on the candidate row with ``approved=False``, and promotes ONLY after
an explicit maintainer approval step (``/lesson approve <id>`` or operator call).

Pure stdlib only. Never posts to Discord channels or GitHub.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from typing import Any

from aria.core.schedule import UTC, iso
from aria.pr_review.lesson_distiller import (
    PromotionDecision,
    lessons_enabled,
    promote_candidate_lesson,
)
from aria.pr_review.reviews import discord_safe, redact_secrets

log = logging.getLogger(__name__)

_EPHEMERAL = 64

LESSON_SLASH_COMMANDS = [
    {
        "name": "lesson",
        "description": "List, approve, or retire Aria self-improvement lessons (maintainers only)",
        "type": 1,
        "dm_permission": False,
        "options": [
            {
                "type": 3,
                "name": "action",
                "description": "Action to perform: approve, list, or retire",
                "required": True,
                "choices": [
                    {"name": "approve", "value": "approve"},
                    {"name": "list", "value": "list"},
                    {"name": "retire", "value": "retire"},
                ],
            },
            {
                "type": 3,
                "name": "id",
                "description": "Lesson ID (required for approve or retire)",
                "required": False,
            },
        ],
    },
]


def _ephemeral(content: str) -> dict[str, Any]:
    safe = discord_safe(redact_secrets(content)).strip()[:1900]
    return {
        "type": 4,
        "data": {"content": safe, "flags": _EPHEMERAL, "allowed_mentions": {"parse": []}},
    }


def _default_grader(case: Mapping[str, Any], result: Mapping[str, Any]) -> bool:
    """Offline fallback grader when callers pass simple expected-verdict/substring cases."""
    expected_verdict = str(case.get("expected_verdict") or "").strip().lower()
    if expected_verdict:
        actual = str(result.get("verdict") or "").strip().lower()
        return actual == expected_verdict
    expected_contains = str(case.get("expected_contains") or "").strip().lower()
    if expected_contains:
        haystack = f"{result.get('output', '')}\n{result.get('reply', '')}".lower()
        return expected_contains in haystack
    return bool(result.get("passed"))


def run_ab(
    store,
    lesson_id: str,
    *,
    cases: Sequence[Mapping[str, Any]],
    grader: Callable[[Mapping[str, Any], Mapping[str, Any]], bool] | None = None,
    config=None,
    eval_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    default_repository: str = "BerriAI/litellm",
    now: datetime | None = None,
) -> tuple[PromotionDecision, dict[str, Any]]:
    """Run a pinned eval subset twice (baseline vs candidate) and record A/B evidence without auto-promoting."""
    from aria.core.internal_api import parse_eval_input, run_eval_request

    if not lessons_enabled():
        decision = PromotionDecision(False, False, "lessons_disabled", 0, 0, 0, 0)
        return decision, {"lesson_id": lesson_id, "eligible": False, "promoted": False, "reason": decision.reason}

    if store is None:
        decision = PromotionDecision(False, False, "missing_store", 0, 0, 0, 0)
        return decision, {"lesson_id": lesson_id, "eligible": False, "promoted": False, "reason": decision.reason}

    candidate = store.get_lesson(lesson_id)
    if candidate is None:
        decision = PromotionDecision(False, False, f"lesson not found: {lesson_id}", 0, 0, 0, 0)
        return decision, {"lesson_id": lesson_id, "eligible": False, "promoted": False, "reason": decision.reason}
    if candidate["status"] != "candidate":
        decision = PromotionDecision(
            False,
            False,
            f"lesson status is {candidate['status']!r}, expected 'candidate'",
            0,
            0,
            0,
            0,
        )
        return decision, {"lesson_id": lesson_id, "eligible": False, "promoted": False, "reason": decision.reason}

    active_rows = store.list_lessons(status="active", scope=candidate["scope"], limit=200)
    baseline_ids = [str(r["id"]) for r in active_rows if isinstance(r, dict) and r.get("id")]
    candidate_ids = [*baseline_ids, lesson_id]
    grade_fn = grader or _default_grader

    def _run_one(case_input: object, active_ids: list[str]) -> dict[str, Any]:
        parsed = parse_eval_input(case_input, default_repository=default_repository)
        parsed = dict(parsed)
        parsed["active_lesson_ids"] = list(active_ids)
        if eval_fn is not None:
            return eval_fn(parsed)
        return run_eval_request(
            parsed,
            config=config,
            store=store,
            default_repository=default_repository,
        )

    baseline_results: dict[str, bool] = {}
    candidate_results: dict[str, bool] = {}
    for idx, case in enumerate(cases or ()):
        if not isinstance(case, Mapping):
            continue
        cid = str(case.get("id") or f"case-{idx}")
        raw_input = case.get("input") if "input" in case else case
        base_out = _run_one(raw_input, baseline_ids)
        cand_out = _run_one(raw_input, candidate_ids)
        baseline_results[cid] = bool(grade_fn(case, base_out))
        candidate_results[cid] = bool(grade_fn(case, cand_out))

    decision, _row = promote_candidate_lesson(
        store,
        lesson_id,
        baseline_results,
        candidate_results,
        approved=False,
        now=now,
    )

    ts = iso(now or datetime.now(UTC))
    store.save_lesson_ab_results(
        lesson_id,
        eval_baseline={
            "passed": decision.baseline_passed,
            "total": decision.baseline_total,
            "cases": dict(baseline_results),
            "evaluated_at": ts,
        },
        eval_candidate={
            "passed": decision.candidate_passed,
            "total": decision.candidate_total,
            "improved": list(decision.improved_cases),
            "regressed": list(decision.regressed_cases),
            "eligible": bool(decision.eligible),
            "cases": dict(candidate_results),
            "evaluated_at": ts,
        },
    )

    report: dict[str, Any] = {
        "lesson_id": lesson_id,
        "eligible": bool(decision.eligible),
        "promoted": False,
        "reason": decision.reason,
        "baseline_passed": decision.baseline_passed,
        "baseline_total": decision.baseline_total,
        "candidate_passed": decision.candidate_passed,
        "candidate_total": decision.candidate_total,
        "improved_cases": list(decision.improved_cases),
        "regressed_cases": list(decision.regressed_cases),
        "baseline_results": baseline_results,
        "candidate_results": candidate_results,
    }
    return decision, report


def _extract_ab_cases(raw_blob: object) -> dict[str, bool]:
    parsed: object = raw_blob
    if isinstance(raw_blob, str) and raw_blob.strip():
        try:
            parsed = json.loads(raw_blob)
        except ValueError:
            return {}
    if not isinstance(parsed, dict):
        return {}
    cases = parsed.get("cases")
    if not isinstance(cases, dict):
        return {}
    return {str(k): bool(v) for k, v in cases.items() if str(k).strip()}


def approve_lesson_promotion(
    store,
    lesson_id: str,
    *,
    approver: str,
    now: datetime | None = None,
) -> tuple[PromotionDecision, dict[str, Any] | None]:
    """Explicit maintainer approval step: promotes only if recorded A/B results pass all gates."""
    if not lessons_enabled():
        return PromotionDecision(False, False, "lessons_disabled", 0, 0, 0, 0), None
    clean_id = (lesson_id or "").strip()
    clean_approver = (approver or "").strip()
    if not clean_id:
        return PromotionDecision(False, False, "lesson_id is required", 0, 0, 0, 0), None
    if not clean_approver:
        return PromotionDecision(False, False, "approver is required", 0, 0, 0, 0), None

    row = store.get_lesson(clean_id)
    if row is None:
        return PromotionDecision(False, False, f"lesson not found: {clean_id}", 0, 0, 0, 0), None
    if row["status"] != "candidate":
        return (
            PromotionDecision(False, False, f"lesson status is {row['status']!r}, expected 'candidate'", 0, 0, 0, 0),
            row,
        )

    baseline_cases = _extract_ab_cases(row.get("eval_baseline"))
    candidate_cases = _extract_ab_cases(row.get("eval_candidate"))
    if not baseline_cases or not candidate_cases:
        return (
            PromotionDecision(
                False,
                False,
                "no A/B eval results recorded yet; run A/B evaluation before approving",
                0,
                0,
                0,
                0,
            ),
            row,
        )

    return promote_candidate_lesson(
        store,
        clean_id,
        baseline_cases,
        candidate_cases,
        approved=True,
        approver=clean_approver,
        now=now,
    )


def _parse_lesson_options(payload: Mapping[str, Any]) -> tuple[str, str]:
    options = (payload.get("data") or {}).get("options") or []
    action = ""
    lesson_id = ""
    for opt in options:
        if not isinstance(opt, Mapping):
            continue
        # Support Discord subcommand payload: /lesson approve id:<...>
        if opt.get("type") == 1 and str(opt.get("name") or "").strip().lower() in {"approve", "list", "retire"}:
            action = str(opt.get("name") or "").strip().lower()
            for sub in opt.get("options") or ():
                if isinstance(sub, Mapping) and str(sub.get("name") or "").strip().lower() in {"id", "lesson_id"}:
                    lesson_id = str(sub.get("value") or "").strip()
            break
        opt_name = str(opt.get("name") or "").strip().lower()
        if opt_name == "action" and isinstance(opt.get("value"), str):
            action = opt["value"].strip().lower()
        elif opt_name in {"id", "lesson_id"} and isinstance(opt.get("value"), str):
            lesson_id = opt["value"].strip()
    return action, lesson_id


def _is_lesson_approver(config, store, payload: Mapping[str, Any]) -> tuple[bool, str]:
    from aria.core.interactions import is_server_moderator

    user = (payload.get("member") or {}).get("user") or {}
    discord_id = str(user.get("id") or "").strip()
    username = str(user.get("username") or "").strip()

    linked = store.link_for_discord(discord_id) if (store is not None and discord_id) else None
    github_login = str((linked or {}).get("github_login") or "").strip()
    approver_label = github_login or username or discord_id

    if is_server_moderator(dict(payload)):
        return True, approver_label

    maintainers = {
        str(m).strip().lower()
        for m in (
            getattr(config, "maintainer_logins", ())
            or getattr(config, "maintainer_github_logins", ())
            or ()
        )
        if str(m).strip()
    }
    if github_login and github_login.lower() in maintainers:
        return True, github_login
    return False, approver_label


def handle_lesson_command(config, store, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Handle Discord ``/lesson`` slash command (ephemeral maintainer-only management)."""
    if not lessons_enabled():
        return _ephemeral("lessons are currently disabled (LESSONS_ENABLED=false).")

    allowed, approver = _is_lesson_approver(config, store, payload)
    if not allowed:
        return _ephemeral("only maintainers or moderators can manage lessons.")

    action, lesson_id = _parse_lesson_options(payload)
    if action == "list":
        candidates = store.list_lessons(status="candidate", limit=20)
        actives = store.list_lessons(status="active", limit=20)
        lines: list[str] = [f"active lessons: {len(actives)}, candidates: {len(candidates)}"]
        for row in actives[:10]:
            lines.append(f"- [active] `{row['id']}` ({row['scope']}): {row['rule'][:100]}")
        for row in candidates[:10]:
            cand_eval = row.get("eval_candidate")
            ab_tag = "ab-ready" if _extract_ab_cases(cand_eval) else "needs-ab"
            lines.append(f"- [candidate/{ab_tag}] `{row['id']}` ({row['scope']}): {row['rule'][:100]}")
        return _ephemeral("\n".join(lines))

    if action == "approve":
        if not lesson_id:
            return _ephemeral("provide a lesson `id` to approve (run `/lesson list` to see candidates).")
        decision, _updated = approve_lesson_promotion(store, lesson_id, approver=approver)
        if decision.promoted:
            return _ephemeral(
                f"promoted `{lesson_id}` to active ({decision.candidate_passed}/{decision.candidate_total} vs "
                f"{decision.baseline_passed}/{decision.baseline_total} baseline; {decision.reason})."
            )
        return _ephemeral(f"did not promote `{lesson_id}`: {decision.reason}.")

    if action == "retire":
        if not lesson_id:
            return _ephemeral("provide a lesson `id` to retire.")
        updated = store.retire_lesson(lesson_id, reason=f"retired via /lesson by {approver}")
        if updated is None:
            return _ephemeral(f"lesson `{lesson_id}` not found.")
        return _ephemeral(f"retired `{lesson_id}`.")

    return _ephemeral("usage: `/lesson action:list`, `/lesson action:approve id:<lesson_id>`, or `/lesson action:retire id:<lesson_id>`.")
