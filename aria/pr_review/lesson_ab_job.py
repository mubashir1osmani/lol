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
import os
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from aria.core.schedule import UTC, iso, parse_time
from aria.pr_review.lesson_distiller import (
    _LESSONS_LAST_AB_KEY,
    _LOOP_COUNTERS,
    PromotionDecision,
    is_human_evidence,
    lesson_loop_status,
    lessons_enabled,
    promote_candidate_lesson,
)
from aria.pr_review.reviews import discord_safe, redact_secrets

log = logging.getLogger(__name__)

_EPHEMERAL = 64
_LESSONS_LAST_AB_RUN_KEY = "lessons_last_ab_run"
DEFAULT_LESSON_AB_INTERVAL_HOURS = 24.0
DEFAULT_LESSON_AB_MAX_CASES = 6
DEFAULT_LESSON_AB_MAX_COST_USD = 2.0
DEFAULT_AUTO_PROMOTE_MIN_CASES = 4
_LOCAL_EVAL_SPEC_PATH = Path(__file__).resolve().parents[2] / "evals" / "lens_eval_spec.json"

LESSON_SLASH_COMMANDS = [
    {
        "name": "lesson",
        "description": "List, A/B test, approve, or retire Aria self-improvement lessons (maintainers only)",
        "type": 1,
        "dm_permission": False,
        "options": [
            {
                "type": 3,
                "name": "action",
                "description": "Action to perform: ab, approve, list, or retire",
                "required": True,
                "choices": [
                    {"name": "ab", "value": "ab"},
                    {"name": "approve", "value": "approve"},
                    {"name": "list", "value": "list"},
                    {"name": "retire", "value": "retire"},
                ],
            },
            {
                "type": 3,
                "name": "id",
                "description": "Lesson ID (required for ab, approve, or retire)",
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


def lesson_auto_promote_enabled() -> bool:
    """True when ``LESSON_AUTO_PROMOTE=true`` enables safe zero-regression auto-promotion after A/B."""
    raw = os.environ.get("LESSON_AUTO_PROMOTE", "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def lesson_ab_max_cost_usd() -> float:
    raw = os.environ.get("LESSON_AB_MAX_COST_USD", "").strip()
    if raw:
        try:
            val = float(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return DEFAULT_LESSON_AB_MAX_COST_USD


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


def format_ab_table(
    *,
    lesson_id: str,
    baseline_cases: Mapping[str, bool],
    candidate_cases: Mapping[str, bool],
) -> str:
    """Format a compact Discord-safe A/B comparison table for maintainer review."""
    overlap = sorted(set(baseline_cases) & set(candidate_cases))
    b_pass = sum(1 for cid in overlap if baseline_cases[cid])
    c_pass = sum(1 for cid in overlap if candidate_cases[cid])
    improved = [cid for cid in overlap if not baseline_cases[cid] and candidate_cases[cid]]
    regressed = [cid for cid in overlap if baseline_cases[cid] and not candidate_cases[cid]]
    lines = [
        f"A/B results for `{lesson_id}` ({len(overlap)} case(s)):",
        f"- baseline: {b_pass}/{len(overlap)} | candidate: {c_pass}/{len(overlap)}",
        f"- improved ({len(improved)}): {', '.join(improved[:6]) if improved else 'none'}",
        f"- regressed ({len(regressed)}): {', '.join(regressed[:6]) if regressed else 'none'}",
    ]
    return "\n".join(lines)


def auto_promote_eligible_lesson(
    store,
    lesson_id: str,
    *,
    min_cases: int = DEFAULT_AUTO_PROMOTE_MIN_CASES,
    now: datetime | None = None,
) -> tuple[PromotionDecision, dict[str, Any] | None]:
    """Promote a candidate automatically ONLY under a strict safe gate:

    - ``lessons_enabled()`` is True
    - recorded A/B has >= ``min_cases`` overlapping cases, 0 regressions, >= 1 improvement
    - all evidence items are verified human sources
    - either a vetted ``seed-*`` lesson OR backed by >= 2 distinct human authors
    """
    if not lessons_enabled():
        return PromotionDecision(False, False, "lessons_disabled", 0, 0, 0, 0), None
    row = store.get_lesson(lesson_id) if store is not None else None
    if row is None:
        return PromotionDecision(False, False, f"lesson not found: {lesson_id}", 0, 0, 0, 0), None
    if row["status"] != "candidate":
        return PromotionDecision(False, False, f"lesson status is {row['status']!r}", 0, 0, 0, 0), row

    baseline_cases = _extract_ab_cases(row.get("eval_baseline"))
    candidate_cases = _extract_ab_cases(row.get("eval_candidate"))
    overlap = set(baseline_cases) & set(candidate_cases)
    if len(overlap) < max(1, int(min_cases)):
        return (
            PromotionDecision(
                False,
                False,
                f"insufficient A/B sample ({len(overlap)} < {min_cases}) for auto-promotion",
                sum(1 for k in overlap if baseline_cases[k]),
                len(overlap),
                sum(1 for k in overlap if candidate_cases[k]),
                len(overlap),
            ),
            row,
        )

    evidence = row.get("evidence") or []
    if not evidence or not all(is_human_evidence(e) for e in evidence):
        return PromotionDecision(False, False, "auto-promote requires verified human evidence", 0, 0, 0, 0), row
    is_seed = str(row.get("id") or "").startswith("seed-")
    authors = {
        str(e.get("author") or "").strip().lower()
        for e in evidence
        if isinstance(e, Mapping) and str(e.get("author") or "").strip()
    }
    if not is_seed and len(authors) < 2:
        return (
            PromotionDecision(
                False,
                False,
                "auto-promote requires >=2 distinct human authors (or explicit maintainer /lesson approve)",
                0,
                0,
                0,
                0,
            ),
            row,
        )

    decision, updated = promote_candidate_lesson(
        store,
        lesson_id,
        baseline_cases,
        candidate_cases,
        approved=True,
        approver="auto-promote-gate",
        now=now,
    )
    if decision.promoted:
        _LOOP_COUNTERS["auto_promotions"] += 1
        log.info(
            "Lesson auto-promoted: id=%s baseline=%d/%d candidate=%d/%d improved=%s",
            lesson_id,
            decision.baseline_passed,
            decision.baseline_total,
            decision.candidate_passed,
            decision.candidate_total,
            list(decision.improved_cases),
        )
    return decision, updated


def fetch_pinned_ab_subset(
    config=None,
    *,
    scope: str = "review",
    path_glob: str = "",
    max_cases: int = DEFAULT_LESSON_AB_MAX_CASES,
    lens_url: str | None = None,
    admin_token: str | None = None,
    opener: Callable[..., object] | None = None,
) -> list[dict[str, Any]]:
    """Fetch a bounded, read-only subset of pinned eval cases for candidate A/B evaluation.

    Reads the eval dataset via GET only (never mutates it); falls back to local fixture cases
    in ``evals/lens_eval_spec.json`` when Lens credentials are unavailable.
    """
    from aria.pr_review import review_feedback

    limit = max(1, min(int(max_cases), 12))
    eval_ds_id = (
        os.environ.get("EVAL_DATASET_ID", "").strip()
        or os.environ.get("LENS_EVAL_DATASET_ID", "").strip()
        or "3cf7148e-1b3c-4bb5-8e76-3c1d1addbacc"
    )
    resolved_url, resolved_token, eval_ds_id, eval_ds_name = review_feedback._resolve_lens_config(
        lens_url=lens_url,
        admin_token=admin_token,
        dataset_id=eval_ds_id,
        dataset_name="aria-pr-review-cases",
    )
    cases: list[dict[str, Any]] = []
    if resolved_url and resolved_token:
        try:
            _ds_id, _rev, raw_cases = review_feedback._fetch_latest_dataset_raw(
                resolved_url,
                resolved_token,
                eval_ds_id,
                eval_ds_name,
                timeout=review_feedback.DEFAULT_HTTP_TIMEOUT_SECONDS,
                opener=opener,
            )
            cases = [dict(c) for c in (raw_cases or ()) if isinstance(c, Mapping)]
        except Exception as err:
            log.warning("Lesson A/B could not fetch Lens eval subset (falling back to local spec): %s", err)

    if not cases and _LOCAL_EVAL_SPEC_PATH.is_file():
        try:
            spec = json.loads(_LOCAL_EVAL_SPEC_PATH.read_text(encoding="utf-8"))
            if isinstance(spec, dict) and isinstance(spec.get("cases"), list):
                cases = [dict(c) for c in spec["cases"] if isinstance(c, Mapping)]
        except (OSError, ValueError):
            cases = []

    if not cases:
        return []

    scope_low = (scope or "review").strip().lower()
    glob_low = (path_glob or "").strip().lower()

    def _case_score(case: Mapping[str, Any]) -> tuple[int, str]:
        raw_text = json.dumps(case, ensure_ascii=False).lower()
        score = 0
        if scope_low == "recheck" and "recheck" in raw_text:
            score += 2
        elif scope_low == "support" and ("support" in raw_text or "release" in raw_text):
            score += 2
        elif scope_low == "review" and "recheck" not in str(case.get("kind") or "").lower():
            score += 1
        if glob_low:
            token = glob_low.replace("*", "").strip("/")
            if token and token in raw_text:
                score += 3
        return (score, str(case.get("id") or ""))

    ranked = sorted(cases, key=_case_score, reverse=True)
    return ranked[:limit]


def _record_ab_status(store, payload: dict[str, Any], moment: datetime) -> None:
    if store is None:
        return
    try:
        ts = iso(moment)
        store.set_feedback_state(_LESSONS_LAST_AB_KEY, json.dumps({**payload, "at": ts}, ensure_ascii=False), ts)
    except Exception:
        pass


def run_scheduled_lesson_ab(
    config,
    store,
    *,
    now: datetime | None = None,
    min_interval_hours: float = DEFAULT_LESSON_AB_INTERVAL_HOURS,
    max_cases: int = DEFAULT_LESSON_AB_MAX_CASES,
    cases: Sequence[Mapping[str, Any]] | None = None,
    eval_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    grader: Callable[[Mapping[str, Any], Mapping[str, Any]], bool] | None = None,
    auto_promote: bool | None = None,
    eval_in_progress_fn: Callable[[], bool] | None = None,
    opener: Callable[..., object] | None = None,
) -> dict[str, Any]:
    """Scheduled worker job: A/B-evaluate at most 1 unevaluated candidate lesson per day.

    Skips when lessons are disabled, when an external /internal/eval run is active, or
    during the 24h cooldown. Persists A/B evidence on the candidate so maintainers can
    approve via ``/lesson approve <id>`` (or auto-promotes under the strict safe gate when
    ``LESSON_AUTO_PROMOTE=true``).
    """
    moment = now or datetime.now(UTC)
    if not lessons_enabled():
        _LOOP_COUNTERS["ab_skips"] += 1
        log.info("Lesson A/B job skipped: reason=lessons_disabled")
        return {"ok": True, "skipped": True, "reason": "lessons_disabled"}
    if store is None:
        _LOOP_COUNTERS["ab_skips"] += 1
        log.info("Lesson A/B job skipped: reason=no_store")
        return {"ok": False, "skipped": True, "reason": "no_store"}

    in_flight_check = eval_in_progress_fn
    if in_flight_check is None:
        from aria.core.internal_api import is_eval_in_progress

        in_flight_check = is_eval_in_progress
    if in_flight_check():
        _LOOP_COUNTERS["ab_skips"] += 1
        log.info("Lesson A/B job skipped: reason=eval_in_progress")
        out = {"ok": True, "skipped": True, "reason": "eval_in_progress"}
        _record_ab_status(store, out, moment)
        return out

    last_ab_raw = store.get_feedback_state(_LESSONS_LAST_AB_RUN_KEY)
    if last_ab_raw and min_interval_hours > 0:
        try:
            next_eligible = parse_time(last_ab_raw) + timedelta(hours=float(min_interval_hours))
            if moment < next_eligible:
                _LOOP_COUNTERS["ab_skips"] += 1
                next_iso = iso(next_eligible)
                log.info("Lesson A/B job skipped: reason=cooldown next_eligible_at=%s", next_iso)
                out = {"ok": True, "skipped": True, "reason": "cooldown", "next_eligible_at": next_iso}
                _record_ab_status(store, out, moment)
                return out
        except ValueError:
            pass

    candidates = store.list_lessons(status="candidate", limit=50)
    pending_candidates = [
        row for row in candidates
        if not _extract_ab_cases(row.get("eval_candidate"))
    ]
    if not pending_candidates:
        _LOOP_COUNTERS["ab_skips"] += 1
        log.info("Lesson A/B job skipped: reason=no_unevaluated_candidates total_candidates=%d", len(candidates))
        out = {"ok": True, "skipped": True, "reason": "no_unevaluated_candidates", "total_candidates": len(candidates)}
        _record_ab_status(store, out, moment)
        return out

    # Pick oldest unevaluated candidate first (FIFO, so seed lessons get evaluated first).
    pending_candidates.sort(key=lambda r: (str(r.get("created_at") or ""), str(r.get("id") or "")))
    target = pending_candidates[0]
    lesson_id = str(target["id"])

    subset = list(cases) if cases is not None else fetch_pinned_ab_subset(
        config,
        scope=str(target.get("scope") or "review"),
        path_glob=str(target.get("path_glob") or ""),
        max_cases=max_cases,
        opener=opener,
    )
    if not subset:
        _LOOP_COUNTERS["ab_skips"] += 1
        log.info("Lesson A/B job skipped: reason=no_eval_cases lesson_id=%s", lesson_id)
        out = {"ok": True, "skipped": True, "reason": "no_eval_cases", "lesson_id": lesson_id}
        _record_ab_status(store, out, moment)
        return out

    from aria.pr_review.review_llm import cost_tracking_scope

    ab_budget = lesson_ab_max_cost_usd()
    with cost_tracking_scope(ab_budget) as tracker:
        decision, report = run_ab(
            store,
            lesson_id,
            cases=subset,
            grader=grader,
            config=config,
            eval_fn=eval_fn,
            now=moment,
        )
        spent_usd = round(float(tracker.cost_usd), 4)

    _LOOP_COUNTERS["ab_runs"] += 1
    ts = iso(moment)
    store.set_feedback_state(_LESSONS_LAST_AB_RUN_KEY, ts, ts)

    auto_promoted = False
    should_auto = lesson_auto_promote_enabled() if auto_promote is None else bool(auto_promote)
    if should_auto and decision.eligible:
        auto_dec, _updated = auto_promote_eligible_lesson(store, lesson_id, now=moment)
        auto_promoted = bool(auto_dec.promoted)

    log.info(
        "Lesson A/B job ran: lesson_id=%s cases=%d baseline=%d/%d candidate=%d/%d improved=%d regressed=%d eligible=%s auto_promoted=%s cost_usd=%.4f",
        lesson_id,
        len(subset),
        decision.baseline_passed,
        decision.baseline_total,
        decision.candidate_passed,
        decision.candidate_total,
        len(decision.improved_cases),
        len(decision.regressed_cases),
        bool(decision.eligible),
        auto_promoted,
        spent_usd,
    )
    out = {
        "ok": True,
        "skipped": False,
        "lesson_id": lesson_id,
        "eligible": bool(decision.eligible),
        "auto_promoted": auto_promoted,
        "baseline_passed": decision.baseline_passed,
        "baseline_total": decision.baseline_total,
        "candidate_passed": decision.candidate_passed,
        "candidate_total": decision.candidate_total,
        "improved_cases": list(decision.improved_cases),
        "regressed_cases": list(decision.regressed_cases),
        "cost_usd": spent_usd,
        "report": report,
    }
    _record_ab_status(
        store,
        {k: v for k, v in out.items() if k != "report"},
        moment,
    )
    return out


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
        if opt.get("type") == 1 and str(opt.get("name") or "").strip().lower() in {"ab", "approve", "list", "retire"}:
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


def handle_lesson_command(
    config,
    store,
    payload: Mapping[str, Any],
    *,
    ab_cases: Sequence[Mapping[str, Any]] | None = None,
    ab_eval_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ab_grader: Callable[[Mapping[str, Any], Mapping[str, Any]], bool] | None = None,
) -> dict[str, Any]:
    """Handle Discord ``/lesson`` slash command (ephemeral maintainer-only management)."""
    if not lessons_enabled():
        return _ephemeral("lessons are currently disabled (LESSONS_ENABLED=false).")

    allowed, approver = _is_lesson_approver(config, store, payload)
    if not allowed:
        return _ephemeral("only maintainers or moderators can manage lessons.")

    action, lesson_id = _parse_lesson_options(payload)
    if action == "list":
        status_snap = lesson_loop_status(store)
        counts = status_snap["counts"]
        candidates = store.list_lessons(status="candidate", limit=20)
        actives = store.list_lessons(status="active", limit=20)
        lines: list[str] = [
            f"active lessons: {counts['active']}, candidates: {counts['candidate']} "
            f"(ab-ready: {counts['candidate_ab_ready']}, needs-ab: {counts['candidate_needs_ab']}), "
            f"pending signals: {counts['pending_signals']}"
        ]
        for row in actives[:10]:
            lines.append(f"- [active] `{row['id']}` ({row['scope']}): {row['rule'][:100]}")
        for row in candidates[:10]:
            b_cases = _extract_ab_cases(row.get("eval_baseline"))
            c_cases = _extract_ab_cases(row.get("eval_candidate"))
            if b_cases and c_cases:
                overlap = set(b_cases) & set(c_cases)
                ab_tag = f"ab-ready {sum(1 for k in overlap if b_cases[k])}->{sum(1 for k in overlap if c_cases[k])}/{len(overlap)}"
            else:
                ab_tag = "needs-ab"
            lines.append(f"- [candidate/{ab_tag}] `{row['id']}` ({row['scope']}): {row['rule'][:100]}")
        return _ephemeral("\n".join(lines))

    if action == "ab":
        if not lesson_id:
            return _ephemeral("provide a lesson `id` to A/B test (run `/lesson action:list` to see candidates).")
        row = store.get_lesson(lesson_id)
        if row is None:
            return _ephemeral(f"lesson `{lesson_id}` not found.")
        if row["status"] != "candidate":
            return _ephemeral(f"lesson `{lesson_id}` is `{row['status']}`, expected `candidate`.")
        subset = list(ab_cases) if ab_cases is not None else fetch_pinned_ab_subset(
            config,
            scope=str(row.get("scope") or "review"),
            path_glob=str(row.get("path_glob") or ""),
        )
        if not subset:
            return _ephemeral(f"no pinned eval cases available to A/B test `{lesson_id}`.")
        decision, report = run_ab(
            store,
            lesson_id,
            cases=subset,
            grader=ab_grader,
            config=config,
            eval_fn=ab_eval_fn,
        )
        table = format_ab_table(
            lesson_id=lesson_id,
            baseline_cases=report.get("baseline_results") or {},
            candidate_cases=report.get("candidate_results") or {},
        )
        if decision.eligible:
            return _ephemeral(
                f"{table}\nEligible for promotion (0 regressions). Run `/lesson action:approve id:{lesson_id}` to activate."
            )
        return _ephemeral(f"{table}\nNot eligible for promotion: {decision.reason}.")

    if action == "approve":
        if not lesson_id:
            return _ephemeral("provide a lesson `id` to approve (run `/lesson list` to see candidates).")
        pre_row = store.get_lesson(lesson_id)
        b_cases = _extract_ab_cases((pre_row or {}).get("eval_baseline"))
        c_cases = _extract_ab_cases((pre_row or {}).get("eval_candidate"))
        decision, _updated = approve_lesson_promotion(store, lesson_id, approver=approver)
        table = (
            "\n" + format_ab_table(lesson_id=lesson_id, baseline_cases=b_cases, candidate_cases=c_cases)
            if (b_cases and c_cases)
            else ""
        )
        if decision.promoted:
            return _ephemeral(
                f"promoted `{lesson_id}` to active ({decision.candidate_passed}/{decision.candidate_total} vs "
                f"{decision.baseline_passed}/{decision.baseline_total} baseline; {decision.reason}).{table}"
            )
        return _ephemeral(f"did not promote `{lesson_id}`: {decision.reason}.{table}")

    if action == "retire":
        if not lesson_id:
            return _ephemeral("provide a lesson `id` to retire.")
        updated = store.retire_lesson(lesson_id, reason=f"retired via /lesson by {approver}")
        if updated is None:
            return _ephemeral(f"lesson `{lesson_id}` not found.")
        return _ephemeral(f"retired `{lesson_id}`.")

    return _ephemeral("usage: `/lesson action:list`, `/lesson action:ab id:<lesson_id>`, `/lesson action:approve id:<lesson_id>`, or `/lesson action:retire id:<lesson_id>`.")
