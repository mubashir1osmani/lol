#!/usr/bin/env python3
"""A/B promotion gate for Aria self-improvement candidate lessons.

Runs a pinned eval subset twice via the internal eval path (baseline vs
baseline + candidate lesson), checks zero regressions and >=1 improvement,
and promotes the candidate to ``active`` ONLY with explicit human approval
(``--approve`` or an approved Lens annotation).

Never posts to Discord or GitHub, and never runs automatically.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from aria.core.store import Store
from aria.pr_review.lesson_distiller import (
    PromotionDecision,
    lessons_enabled,
    promote_candidate_lesson,
)


def run_ab_eval(
    store: Store,
    lesson_id: str,
    cases: Sequence[dict],
    *,
    evaluate_case: Callable[[dict, list[dict]], bool],
    approved: bool = False,
    approver: str = "",
) -> tuple[PromotionDecision, dict | None]:
    """Run baseline vs baseline+candidate over ``cases`` and gate promotion."""
    if not lessons_enabled():
        return PromotionDecision(False, False, "lessons_disabled", 0, 0, 0, 0), None

    candidate = store.get_lesson(lesson_id)
    if candidate is None:
        return PromotionDecision(False, False, f"lesson not found: {lesson_id}", 0, 0, 0, 0), None
    if candidate["status"] != "candidate":
        return (
            PromotionDecision(False, False, f"lesson status is {candidate['status']!r}, expected 'candidate'", 0, 0, 0, 0),
            candidate,
        )

    active = store.list_lessons(status="active", scope=candidate["scope"])
    baseline_results: dict[str, bool] = {}
    candidate_results: dict[str, bool] = {}

    for idx, case in enumerate(cases):
        cid = str(case.get("id") or f"case-{idx}")
        baseline_results[cid] = bool(evaluate_case(case, list(active)))
        candidate_results[cid] = bool(evaluate_case(case, [*active, candidate]))

    return promote_candidate_lesson(
        store,
        lesson_id,
        baseline_results,
        candidate_results,
        approved=approved,
        approver=approver,
    )


def _default_invoke_evaluator(
    *,
    eval_endpoint: str,
    eval_token: str,
    grader: Callable[[dict, dict], bool],
) -> Callable[[dict, list[dict]], bool]:
    from urllib.request import Request, urlopen

    def _run(case: dict, active_lessons: list[dict]) -> bool:
        body = json.dumps(
            {
                "input": case.get("input"),
                "active_lesson_ids": [row["id"] for row in active_lessons],
            },
            ensure_ascii=False,
        ).encode("utf-8")
        req = Request(
            eval_endpoint,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {eval_token}",
            },
        )
        with urlopen(req, timeout=120.0) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return bool(grader(case, payload))

    return _run


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run A/B eval gate for a candidate Aria lesson.")
    parser.add_argument("--db", required=True, help="Path to Aria SQLite database.")
    parser.add_argument("--lesson-id", required=True, help="Candidate lesson ID to test.")
    parser.add_argument("--subset", required=True, help="Path to JSON file containing pinned eval cases.")
    parser.add_argument("--approve", action="store_true", help="Human approval flag required to promote.")
    parser.add_argument("--approver", default="", help="Human approver identifier (e.g. GitHub login).")
    parser.add_argument(
        "--results-json",
        default="",
        help="Optional pre-computed A/B JSON ({baseline: {id: bool}, candidate: {id: bool}}) for offline gating.",
    )
    args = parser.parse_args(argv)

    store = Store(args.db)
    try:
        if args.results_json:
            precomputed = json.loads(Path(args.results_json).read_text(encoding="utf-8"))
            decision, updated = promote_candidate_lesson(
                store,
                args.lesson_id,
                dict(precomputed.get("baseline") or {}),
                dict(precomputed.get("candidate") or {}),
                approved=bool(args.approve),
                approver=str(args.approver or ""),
            )
        else:
            cases = json.loads(Path(args.subset).read_text(encoding="utf-8"))
            if not isinstance(cases, list):
                raise ValueError("--subset JSON must be a list of eval cases")
            # Live invocation requires explicit operator wiring; refuse silent unconfigured runs.
            raise RuntimeError(
                "Pass --results-json for offline gating or wire an explicit --eval-endpoint runner."
            )
    finally:
        store.close()

    report = {
        "lesson_id": args.lesson_id,
        "eligible": decision.eligible,
        "promoted": decision.promoted,
        "reason": decision.reason,
        "baseline": f"{decision.baseline_passed}/{decision.baseline_total}",
        "candidate": f"{decision.candidate_passed}/{decision.candidate_total}",
        "improved_cases": list(decision.improved_cases),
        "regressed_cases": list(decision.regressed_cases),
        "status": (updated or {}).get("status", ""),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if decision.eligible else 1


if __name__ == "__main__":
    sys.exit(main())
