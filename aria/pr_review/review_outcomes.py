"""Outcome-based self-improvement: label Aria's past reviews with what really happened.

For every PR Aria reviewed, this watches the real outcome on GitHub (read-only):

* merged and not reverted or hot-fixed for ``OUTCOME_LEARNING_MIN_AGE_DAYS`` -> ``merged_clean``
* a later merged ``Revert "..."`` PR that references it                       -> ``reverted``
* a later merged follow-up fix PR that references it                          -> ``fixed_after_review``
* closed without merging                                                      -> ``closed_unmerged`` (weak)

and compares that with Aria's verdict and findings to produce one labelled case per PR and
outcome in the Lens dataset ``aria-pr-review-cases``:

* ``correct_approval`` - looks good, and the PR stayed clean
* ``correct_catch``    - needs work, and the author fixed the cited lines or it was reverted/hot-fixed
* ``false_positive``   - needs work, but it merged clean without touching the cited lines
* ``missed_issue``     - looks good (or nothing concrete raised), but it was reverted/hot-fixed

Cases carry ``[source: outcome-auto ...]`` and are retrieved by ``review_examples`` like any other
reference example (lessons from mistakes are weighted higher). Nobody has to confirm anything: no
maintainer gating, no Discord reaction, no slash command. Delivery reuses the durable SQLite
``feedback_queue`` + ``flush_feedback_queue`` path, so Lens outages never lose a case.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta

from aria.core.api import GITHUB_API, fetch_commit_compare, fetch_pull_files_detail, fetch_pull_request, github_get_json
from aria.core.config import Config
from aria.core.schedule import UTC, iso, parse_time
from aria.core.store import Store
from aria.pr_review.review_examples import (
    KIND_PR_REVIEW,
    LABEL_CORRECT_APPROVAL,
    LABEL_CORRECT_CATCH,
    LABEL_FALSE_POSITIVE,
    LABEL_MISSED_ISSUE,
    LABEL_WEAK_SIGNAL,
    OUTCOME_SOURCE_PREFIX,
)
from aria.pr_review.review_feedback import (
    build_case_input,
    case_dedupe_key,
    flush_feedback_queue,
    is_lens_feedback_configured,
    sanitize_feedback_text,
)
from aria.pr_review.reviews import (
    VERDICT_BELOW_STANDARDS,
    VERDICT_LOOKS_GOOD,
    VERDICT_NEEDS_WORK,
    parse_raised_issues,
)

log = logging.getLogger(__name__)

OUTCOME_MERGED_CLEAN = "merged_clean"
OUTCOME_REVERTED = "reverted"
OUTCOME_FIXED_AFTER_REVIEW = "fixed_after_review"
OUTCOME_CLOSED_UNMERGED = "closed_unmerged"

DEFAULT_POLL_SECONDS = 3600
DEFAULT_MIN_AGE_DAYS = 7
DEFAULT_WATCH_DAYS = 30
DEFAULT_MAX_PRS_PER_POLL = 8
PENDING_RECHECK_HOURS = 6
WATCH_RECHECK_HOURS = 24
ERROR_RECHECK_HOURS = 1
HUNK_LINE_SLACK = 3
MAX_EXPECTED_CHARS = 1400
MAX_INPUT_HUNK_CHARS = 3500

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", re.MULTILINE)
_REVERT_TITLE_RE = re.compile(r"^\s*revert\b", re.IGNORECASE)
_FIX_WORDS_RE = re.compile(
    r"\b(?:fix(?:es|ed)?|hotfix|regression|follow[- ]?up|restore[sd]?|repair(?:s|ed)?|patch)\b", re.IGNORECASE
)
_RELATION_WORDS = (
    r"(?:follow[- ]?up|regress\w*|introduced|caused|broke|broken|hotfix|fix(?:es|ed)?|restor\w*|repair\w*)"
)
_RATE_LIMIT_MARKERS = ("HTTP 403", "HTTP 429")


def outcome_learning_enabled() -> bool:
    return os.environ.get("OUTCOME_LEARNING_ENABLED", "true").strip().lower() not in {"0", "false", "no", "off"}


def _env_int(name: str, default: int, low: int, high: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(low, min(high, int(raw)))
    except ValueError:
        return default


def poll_interval_seconds() -> float:
    return float(_env_int("OUTCOME_LEARNING_POLL_SECONDS", DEFAULT_POLL_SECONDS, 300, 86400))


# --- data ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ReviewRecord:
    """What Aria said about a PR: the verdict, the concrete findings, and the head it reviewed."""

    verdict: str
    issues: tuple[dict, ...]
    head_sha: str = ""
    reviewed_at: str = ""
    legacy: bool = False

    @property
    def verdict_class(self) -> str:
        low = (self.verdict or "").strip().lower()
        if low == VERDICT_LOOKS_GOOD:
            return "approve"
        if low in (VERDICT_NEEDS_WORK, VERDICT_BELOW_STANDARDS):
            return "reject"
        return ""


@dataclass(frozen=True)
class RelatedPR:
    number: int
    title: str
    url: str
    merged_at: str


@dataclass(frozen=True)
class OutcomeDecision:
    """The real-world outcome of a reviewed PR; ``outcome == ""`` means still undecided."""

    outcome: str = ""
    related: RelatedPR | None = None
    merged_at: str = ""
    final: bool = False
    next_check: datetime | None = None
    age_days: float = 0.0
    detail: str = ""
    landed_via: RelatedPR | None = None  # closed unmerged, but the change landed through this merged PR


@dataclass(frozen=True)
class Evaluation:
    decision: OutcomeDecision
    label: str = ""
    skip_reason: str = ""
    case: dict | None = None
    addressed: tuple[bool, ...] | None = None


@dataclass
class OutcomeFetchers:
    """Read-only GitHub accessors, injectable for offline tests and dry runs."""

    pull: Callable[[str, int], dict]
    timeline: Callable[[str, int], list[dict]]
    files: Callable[[str, int], list[dict]]
    compare: Callable[[str, str, str], dict]


def default_fetchers(token: str | None) -> OutcomeFetchers:
    return OutcomeFetchers(
        pull=lambda repo, number: fetch_pull_request(repo, number, token),
        timeline=lambda repo, number: fetch_issue_timeline(repo, number, token),
        files=lambda repo, number: fetch_pull_files_detail(repo, number, token),
        compare=lambda repo, base, head: fetch_commit_compare(repo, base, head, token),
    )


def fetch_issue_timeline(repository: str, number: int, token: str | None, *, max_pages: int = 5) -> list[dict]:
    """Timeline events for a PR (cross-references from other PRs show reverts and fixes)."""
    events: list[dict] = []
    for page in range(1, max_pages + 1):
        payload = github_get_json(
            f"{GITHUB_API}/repos/{repository}/issues/{number}/timeline?per_page=100&page={page}",
            token,
            pace=True,
        )
        if not isinstance(payload, list):
            raise RuntimeError("GitHub returned an unexpected timeline response")
        events.extend(item for item in payload if isinstance(item, dict))
        if len(payload) < 100:
            break
    return events


# --- outcome detection ----------------------------------------------------------------------------


def _mentions_pr(text: str, number: int) -> bool:
    return re.search(rf"(?<![\w#])(?:[\w.-]+/[\w.-]+)?#{number}(?!\d)", text or "") is not None


def _related_merged_prs(timeline: Sequence[dict], repository: str, number: int) -> list[tuple[RelatedPR, str, str]]:
    """Merged PRs in ``repository`` that cross-reference ``number``: ``(pr, title, body)``."""
    found: dict[int, tuple[RelatedPR, str, str]] = {}
    repo_suffix = f"/repos/{repository}".lower()
    for event in timeline:
        if event.get("event") != "cross-referenced":
            continue
        source = event.get("source")
        issue = source.get("issue") if isinstance(source, dict) else None
        if not isinstance(issue, dict) or not isinstance(issue.get("pull_request"), dict):
            continue
        related_number = issue.get("number")
        if not isinstance(related_number, int) or isinstance(related_number, bool) or related_number == number:
            continue
        if not str(issue.get("repository_url") or "").lower().endswith(repo_suffix):
            continue
        merged_at = str(issue["pull_request"].get("merged_at") or "")
        if not merged_at:
            continue
        pr = RelatedPR(
            number=related_number,
            title=str(issue.get("title") or ""),
            url=str(issue.get("html_url") or f"https://github.com/{repository}/pull/{related_number}"),
            merged_at=merged_at,
        )
        found[related_number] = (pr, pr.title, str(issue.get("body") or ""))
    return sorted(found.values(), key=lambda item: item[0].merged_at)


def is_revert_of(title: str, body: str, number: int, merge_sha: str = "") -> bool:
    """True when a merged PR is a revert of PR ``number`` (GitHub's revert button or by hand)."""
    if not _REVERT_TITLE_RE.match(title or ""):
        return False
    if _mentions_pr(title, number):
        return True
    if re.search(rf"(?i)\breverts?\b[^\n]{{0,120}}(?<![\w#])(?:[\w.-]+/[\w.-]+)?#{number}(?!\d)", body or ""):
        return True
    short = (merge_sha or "")[:7]
    return bool(short) and re.search(rf"(?i)reverts? commit {re.escape(short)}", body or "") is not None


def is_followup_fix_of(title: str, body: str, number: int) -> bool:
    """True when a merged PR reads as a follow-up fix/hotfix for PR ``number``."""
    if _REVERT_TITLE_RE.match(title or ""):
        return False
    if not _FIX_WORDS_RE.search(title or ""):
        return False
    pattern = rf"(?i){_RELATION_WORDS}[^\n]{{0,80}}(?<![\w#])(?:[\w.-]+/[\w.-]+)?#{number}(?!\d)"
    return re.search(pattern, f"{title}\n{body}") is not None


_LANDING_WORDS = (
    r"(?:supersed\w*|replac\w*|re-?land\w*|re-?open\w*|re-?submit\w*|cherry[- ]?pick\w*|builds? on|built on|"
    r"based on|carr(?:y|ies|ied) over|tak(?:es|ing|en) over|continu\w+|credited? (?:to|in)|co-?authored)"
)


def is_landing_of(title: str, body: str, number: int) -> bool:
    """True when a merged PR re-lands (supersedes, builds on, cherry-picks) closed PR ``number``."""
    if _REVERT_TITLE_RE.match(title or ""):
        return False
    pattern = rf"(?i){_LANDING_WORDS}[^\n]{{0,80}}(?<![\w#])(?:[\w.-]+/[\w.-]+)?#{number}(?!\d)"
    return re.search(pattern, f"{title}\n{body}") is not None


def assess_outcome(
    pull: dict,
    timeline: Sequence[dict],
    *,
    repository: str,
    now: datetime,
    min_age_days: int = DEFAULT_MIN_AGE_DAYS,
    watch_days: int = DEFAULT_WATCH_DAYS,
) -> OutcomeDecision:
    """Decide the outcome of a PR from its GitHub state and cross-references (pure, no network)."""
    number = int(pull.get("number") or 0)
    if not pull.get("merged"):
        if str(pull.get("state") or "") == "closed":
            landed = next(
                (pr for pr, title, body in _related_merged_prs(timeline, repository, number) if is_landing_of(title, body, number)),
                None,
            )
            return OutcomeDecision(
                outcome=OUTCOME_CLOSED_UNMERGED,
                final=landed is None,
                landed_via=landed,
                detail=f"closed without merging at {pull.get('closed_at') or 'unknown time'}"
                + (f"; the change landed via #{landed.number}" if landed else ""),
            )
        return OutcomeDecision(next_check=now + timedelta(hours=PENDING_RECHECK_HOURS), detail="still open")

    merged_at_raw = str(pull.get("merged_at") or "")
    merged_at = parse_time(merged_at_raw) if merged_at_raw else now
    age_days = max(0.0, (now - merged_at).total_seconds() / 86400.0)
    merge_sha = str(pull.get("merge_commit_sha") or "")
    related = _related_merged_prs(timeline, repository, number)
    window_end = merged_at + timedelta(days=watch_days)

    for pr, title, body in related:
        if parse_time(pr.merged_at) >= merged_at and is_revert_of(title, body, number, merge_sha):
            return OutcomeDecision(
                outcome=OUTCOME_REVERTED,
                related=pr,
                merged_at=merged_at_raw,
                final=True,
                age_days=age_days,
                detail=f"reverted by #{pr.number}",
            )
    for pr, title, body in related:
        when = parse_time(pr.merged_at)
        if merged_at <= when <= window_end and is_followup_fix_of(title, body, number):
            return OutcomeDecision(
                outcome=OUTCOME_FIXED_AFTER_REVIEW,
                related=pr,
                merged_at=merged_at_raw,
                final=True,
                age_days=age_days,
                detail=f"follow-up fix #{pr.number}",
            )

    if age_days >= min_age_days:
        final = age_days >= watch_days
        return OutcomeDecision(
            outcome=OUTCOME_MERGED_CLEAN,
            merged_at=merged_at_raw,
            final=final,
            next_check=None if final else now + timedelta(hours=WATCH_RECHECK_HOURS),
            age_days=age_days,
            detail=f"merged {age_days:.0f}d ago, no revert or follow-up fix found",
        )
    wake = min(merged_at + timedelta(days=min_age_days, minutes=1), now + timedelta(hours=PENDING_RECHECK_HOURS))
    return OutcomeDecision(
        merged_at=merged_at_raw,
        next_check=max(wake, now + timedelta(minutes=5)),
        age_days=age_days,
        detail=f"merged {age_days:.1f}d ago; waiting for {min_age_days}d",
    )


def resolve_decision(
    pull: dict,
    fetchers: OutcomeFetchers,
    *,
    repository: str,
    now: datetime,
    min_age_days: int = DEFAULT_MIN_AGE_DAYS,
    watch_days: int = DEFAULT_WATCH_DAYS,
) -> OutcomeDecision:
    """``assess_outcome`` plus the lookups it needs; follows a closed PR to the PR that re-landed it.

    Maintainers often close a contributor PR and merge a staff PR that supersedes it. The outcome
    of the PR that actually shipped (reverted, hot-fixed, clean) is then the outcome of the change.
    """
    number = int(pull.get("number") or 0)
    timeline = fetchers.timeline(repository, number) if (pull.get("merged") or pull.get("state") == "closed") else []
    kwargs = {"repository": repository, "now": now, "min_age_days": min_age_days, "watch_days": watch_days}
    decision = assess_outcome(pull, timeline, **kwargs)
    if decision.outcome != OUTCOME_CLOSED_UNMERGED or decision.landed_via is None:
        return decision
    landed = decision.landed_via
    landing_pull = fetchers.pull(repository, landed.number)
    effective = assess_outcome(landing_pull, fetchers.timeline(repository, landed.number), **kwargs)
    return replace(effective, landed_via=landed, detail=f"landed via #{landed.number}; {effective.detail}")


# --- did the author address Aria's findings? -------------------------------------------------------


def _norm_path(path: object) -> str:
    return str(path or "").strip().lstrip("./")


def _paths_match(a: str, b: str) -> bool:
    a, b = _norm_path(a), _norm_path(b)
    return bool(a and b) and (a == b or a.endswith("/" + b) or b.endswith("/" + a))


def issues_addressed(issues: Sequence[dict], compare_files: Sequence[dict]) -> tuple[bool, ...]:
    """Per issue: did commits after the review change the cited path (and the cited lines)?

    ``compare_files`` come from ``compare/<reviewed>...<merged head>``, so the old side of every
    hunk uses the line numbers of the version Aria reviewed.
    """
    result: list[bool] = []
    for issue in issues:
        path = _norm_path(issue.get("path"))
        line = issue.get("line") if isinstance(issue.get("line"), int) else None
        hit = False
        for entry in compare_files:
            if not isinstance(entry, dict) or not _paths_match(path, entry.get("filename") or ""):
                continue
            if str(entry.get("status") or "") in {"removed", "renamed"} or not line:
                hit = True
                break
            for match in _HUNK_RE.finditer(str(entry.get("patch") or "")):
                start = int(match.group(1))
                length = int(match.group(2)) if match.group(2) is not None else 1
                if start - HUNK_LINE_SLACK <= line <= start + max(length, 1) - 1 + HUNK_LINE_SLACK:
                    hit = True
                    break
            if hit:
                break
        result.append(hit)
    return tuple(result)


# --- labelling ---------------------------------------------------------------------------------------


def assign_label(
    record: ReviewRecord,
    outcome: str,
    addressed: Sequence[bool] | None,
) -> tuple[str, str]:
    """Map ``(Aria's verdict, real outcome)`` to ``(label, "")`` or ``("", why it was skipped)``."""
    vclass = record.verdict_class
    has_issues = bool(record.issues)
    if not vclass:
        return "", f"unrecognised verdict {record.verdict!r}"
    bad = outcome in (OUTCOME_REVERTED, OUTCOME_FIXED_AFTER_REVIEW)
    if bad:
        if vclass == "approve" or not has_issues:
            return LABEL_MISSED_ISSUE, ""
        return LABEL_CORRECT_CATCH, ""
    if outcome == OUTCOME_MERGED_CLEAN:
        if vclass == "approve":
            return LABEL_CORRECT_APPROVAL, ""
        if not has_issues:
            return "", "needs-work gate with no concrete findings; nothing to learn from a clean merge"
        if record.legacy:
            return "", "legacy review record (first verdict and reviewed sha not recorded)"
        if addressed is None:
            return "", "could not compare the reviewed commit with the merged head"
        return (LABEL_CORRECT_CATCH, "") if any(addressed) else (LABEL_FALSE_POSITIVE, "")
    if outcome == OUTCOME_CLOSED_UNMERGED:
        if vclass == "reject" and has_issues:
            return LABEL_WEAK_SIGNAL, ""
        return "", "closed without merging after an approval or gate-only review: no signal"
    return "", f"unhandled outcome {outcome!r}"


def select_review_record(history: Sequence[dict], thread_row: dict | None) -> ReviewRecord | None:
    """The review to judge: first review that raised findings or approved, else the first one.

    Falls back to the (overwritten) review_threads row for PRs reviewed before findings were logged.
    """
    rows = [row for row in history if str(row.get("verdict") or "").strip()]
    if rows:
        def _issues(row: dict) -> tuple[dict, ...]:
            return tuple(parse_raised_issues({"raised_issues_json": row.get("issues_json")}))

        chosen = next(
            (row for row in rows if _issues(row) or str(row["verdict"]).strip().lower() == VERDICT_LOOKS_GOOD),
            rows[0],
        )
        return ReviewRecord(
            verdict=str(chosen["verdict"]).strip(),
            issues=_issues(chosen),
            head_sha=str(chosen.get("head_sha") or ""),
            reviewed_at=str(chosen.get("reviewed_at") or ""),
        )
    if thread_row and str(thread_row.get("last_verdict") or "").strip():
        return ReviewRecord(
            verdict=str(thread_row["last_verdict"]).strip(),
            issues=tuple(parse_raised_issues(thread_row)),
            head_sha=str(thread_row.get("head_sha") or ""),
            reviewed_at=str(thread_row.get("last_reviewed_at") or ""),
            legacy=True,
        )
    return None


# --- case construction -------------------------------------------------------------------------------


def _clip(text: str, limit: int) -> str:
    cleaned = re.sub(r"\s+", " ", sanitize_feedback_text(text or "")).strip()
    return cleaned if len(cleaned) <= limit else cleaned[: max(0, limit - 1)].rstrip() + "…"


def _issue_bullets(issues: Sequence[dict], *, limit: int = 4) -> str:
    lines: list[str] = []
    for issue in list(issues)[:limit]:
        path = _norm_path(issue.get("path"))
        line = issue.get("line") if isinstance(issue.get("line"), int) else None
        where = f"{path}:{line}" if path and line else path
        summary = _clip(str(issue.get("summary") or ""), 220)
        lines.append(f"- {where + ' - ' if where else ''}{summary}".rstrip(" -"))
    return "\n".join(lines)


def _fix_excerpt(files: Sequence[dict], *, limit_files: int = 3, limit_chars: int = 420) -> str:
    parts: list[str] = []
    for entry in list(files)[:limit_files]:
        name = _norm_path(entry.get("filename"))
        if not name:
            continue
        adds, dels = int(entry.get("additions") or 0), int(entry.get("deletions") or 0)
        patch = str(entry.get("patch") or "")
        body = _clip("\n".join(ln for ln in patch.splitlines() if ln[:1] in "+-" and ln[:3] not in ("+++", "---")), 140)
        parts.append(f"{name} (+{adds}/-{dels})" + (f": {body}" if body else ""))
    return _clip("; ".join(parts), limit_chars)


def build_lesson(
    *,
    repository: str,
    number: int,
    title: str,
    label: str,
    outcome: str,
    record: ReviewRecord,
    decision: OutcomeDecision,
    addressed: Sequence[bool] | None,
    fix_excerpt: str = "",
    focus_paths: Sequence[str] = (),
) -> str:
    """The "expected review" text shown to future reviews: the outcome first, then what to do about it."""
    pr_url = f"https://github.com/{repository}/pull/{number}"
    verdict = record.verdict.strip().lower()
    head = f"PR #{number} ({_clip(title, 100)}) {pr_url}."
    related = decision.related
    rel = ""
    if related is not None:
        verb = "reverted by" if outcome == OUTCOME_REVERTED else "followed by a fix in"
        rel = f"{verb} #{related.number} ({_clip(related.title, 100)}) {related.url}"
    bullets = _issue_bullets(record.issues)
    age = f"{decision.age_days:.0f} days"
    if decision.landed_via is not None:
        head += f" The PR was closed and re-landed as #{decision.landed_via.number} ({decision.landed_via.url})."
    if label == LABEL_CORRECT_APPROVAL:
        text = (
            f"Correct approval. Aria said '{verdict}' on {head} It merged and was not reverted or hot-fixed "
            f"in the {age} since. Approve small, well-tested changes like this without inventing nits."
        )
    elif label == LABEL_CORRECT_CATCH and rel:
        text = (
            f"Correct catch. Aria said '{verdict}' on {head} The PR was later {rel}. Issues Aria raised:\n"
            f"{bullets or '- (no line-level findings recorded)'}\n"
            "Raise concerns like these before merge and keep this severity."
        )
    elif label == LABEL_CORRECT_CATCH:
        fixed = [i for i, ok in zip(record.issues, addressed or (), strict=False) if ok]
        text = (
            f"Correct catch. Aria said '{verdict}' on {head} The author changed the cited code before merge "
            f"({_clip(_issue_bullets(fixed, limit=3).replace(chr(10), ' '), 260)}) and it stayed clean. "
            f"Issues Aria raised:\n{bullets}\nKeep flagging this kind of problem."
        )
    elif label == LABEL_FALSE_POSITIVE:
        text = (
            f"False positive. Aria said '{verdict}' on {head} It cited:\n{bullets}\n"
            f"but the author merged without touching those lines and the PR was not reverted or hot-fixed in "
            f"{age}. Do not block on findings like these; approve unless you can show concrete breakage."
        )
    elif label == LABEL_MISSED_ISSUE:
        said = f"Aria said '{verdict}'" + ("" if record.issues else " without a concrete finding")
        focus = ", ".join(_norm_path(p) for p in list(focus_paths)[:3] if _norm_path(p))
        text = (
            f"Missed issue. {said} on {head} It was later {rel or 'reverted or hot-fixed'}."
            + (f" The follow-up changed: {fix_excerpt}." if fix_excerpt else "")
            + (f" A good review would have said needs work and looked hard at {focus}." if focus else "")
        )
    else:
        text = (
            f"Weak signal only. Aria said '{verdict}' on {head} The PR was closed without merging "
            f"({decision.detail}); do not treat this as proof the findings were right."
        )
    return text if len(text) <= MAX_EXPECTED_CHARS else text[: MAX_EXPECTED_CHARS - 1].rstrip() + "…"


def outcome_case_id(number: int, outcome: str) -> str:
    return f"oc-{number}-{outcome}"


def build_outcome_case(
    *,
    repository: str,
    number: int,
    title: str,
    label: str,
    outcome: str,
    record: ReviewRecord,
    decision: OutcomeDecision,
    addressed: Sequence[bool] | None,
    pr_files: Sequence[dict],
    fix_excerpt: str = "",
    date_str: str,
) -> dict:
    """A Lens-native dataset case (same shape as the seed cases) for one reviewed PR outcome."""
    flagged = [_norm_path(i.get("path")) for i in record.issues if i.get("path")]
    ordered = sorted(
        (f for f in pr_files if isinstance(f, dict) and f.get("filename")),
        key=lambda f: (0 if any(_paths_match(str(f["filename"]), p) for p in flagged) else 1),
    )
    hunks = "\n".join(f"{_norm_path(f['filename'])}\n{f.get('patch') or ''}" for f in ordered[:6])[:MAX_INPUT_HUNK_CHARS]
    input_text = build_case_input(
        KIND_PR_REVIEW,
        pr_number=number,
        repository=repository,
        title=title,
        file_paths=[str(f["filename"]) for f in ordered[:16]],
        diff_hunks=hunks,
    )
    focus = flagged or [str(f["filename"]) for f in ordered[:3]]
    if outcome == OUTCOME_FIXED_AFTER_REVIEW and fix_excerpt:
        focus = [part.split(" (+", 1)[0] for part in fix_excerpt.split("; ")][:3] or focus
    lesson = build_lesson(
        repository=repository,
        number=number,
        title=title,
        label=label,
        outcome=outcome,
        record=record,
        decision=decision,
        addressed=addressed,
        fix_excerpt=fix_excerpt,
        focus_paths=focus,
    )
    header = f"[source: {OUTCOME_SOURCE_PREFIX} {date_str} label={label} outcome={outcome}]"
    reply = f"Aria verdict: {record.verdict}\n{_issue_bullets(record.issues, limit=6)}".strip()
    return {
        "id": outcome_case_id(number, outcome),
        "messages": [{"role": "user", "content": input_text, "name": "", "tool_calls": []}],
        "reply": reply,
        "tool_calls": [],
        "expected": f"{header}\n\n{lesson}",
        "included": label != LABEL_WEAK_SIGNAL,
        "source": {"trace_id": "", "trace_ref": "", "span_id": "", "finding_id": "", "lens_id": ""},
        "agent_version": "",
    }


# --- evaluation of one reviewed PR ---------------------------------------------------------------------


def evaluate_review(
    repository: str,
    number: int,
    record: ReviewRecord,
    fetchers: OutcomeFetchers,
    *,
    now: datetime,
    min_age_days: int = DEFAULT_MIN_AGE_DAYS,
    watch_days: int = DEFAULT_WATCH_DAYS,
    decision: OutcomeDecision | None = None,
    pull: dict | None = None,
) -> Evaluation:
    """Fetch the outcome (read-only), label Aria's verdict against it, and build the case if any."""
    pull = pull or fetchers.pull(repository, number)
    if decision is None:
        decision = resolve_decision(
            pull, fetchers, repository=repository, now=now, min_age_days=min_age_days, watch_days=watch_days
        )
    if not decision.outcome:
        return Evaluation(decision=decision, skip_reason=decision.detail)

    addressed: tuple[bool, ...] | None = None
    if (
        decision.outcome == OUTCOME_MERGED_CLEAN
        and record.verdict_class == "reject"
        and record.issues
        and not record.legacy
        and decision.landed_via is None  # the merged code is another PR's: cited lines are not comparable
    ):
        merged_head = str((pull.get("head") or {}).get("sha") or "")
        reviewed = record.head_sha
        if len(reviewed) == 40 and len(merged_head) == 40:
            if reviewed == merged_head:
                addressed = tuple(False for _ in record.issues)
            else:
                try:
                    compared = fetchers.compare(repository, reviewed, merged_head)
                    addressed = issues_addressed(record.issues, list(compared.get("files") or []))
                except Exception as err:  # force-pushed away, or GitHub error: unverifiable, not guessable
                    log.info("Outcome learning: compare failed for #%s (%s)", number, err)

    label, reason = assign_label(record, decision.outcome, addressed)
    if not label:
        return Evaluation(decision=decision, skip_reason=reason, addressed=addressed)

    pr_files = fetchers.files(repository, number)
    fix_excerpt = ""
    if decision.outcome == OUTCOME_FIXED_AFTER_REVIEW and decision.related is not None:
        try:
            fix_excerpt = _fix_excerpt(fetchers.files(repository, decision.related.number))
        except Exception as err:
            log.info("Outcome learning: could not read follow-up fix #%s (%s)", decision.related.number, err)
    case = build_outcome_case(
        repository=repository,
        number=number,
        title=str(pull.get("title") or ""),
        label=label,
        outcome=decision.outcome,
        record=record,
        decision=decision,
        addressed=addressed,
        pr_files=pr_files,
        fix_excerpt=fix_excerpt,
        date_str=now.strftime("%Y-%m-%d"),
    )
    return Evaluation(decision=decision, label=label, case=case, addressed=addressed)


# --- the periodic job ------------------------------------------------------------------------------------


def _is_rate_limited(err: Exception) -> bool:
    return any(marker in str(err) for marker in _RATE_LIMIT_MARKERS)


def poll_review_outcomes(
    config: Config,
    store: Store,
    *,
    now: datetime | None = None,
    fetchers: OutcomeFetchers | None = None,
    flush: bool = True,
    max_prs: int | None = None,
    min_age_days: int | None = None,
    watch_days: int | None = None,
) -> dict:
    """Check PRs Aria reviewed, queue a labelled case per real outcome, and flush them to Lens.

    Read-only toward GitHub, idempotent (one case per PR and outcome), bounded per call, and it
    stops early when GitHub rate limits. No maintainer involvement anywhere.
    """
    summary: dict = {"checked": 0, "labelled": 0, "skipped": 0, "pending": 0, "errors": 0, "cases": []}
    if not outcome_learning_enabled() or not config.pr_review_enabled:
        summary["disabled"] = True
        return summary

    moment = now or datetime.now(UTC)
    repository = config.github_repository
    limit = max_prs if max_prs is not None else _env_int("OUTCOME_LEARNING_MAX_PRS_PER_POLL", DEFAULT_MAX_PRS_PER_POLL, 1, 50)
    min_age = min_age_days if min_age_days is not None else _env_int("OUTCOME_LEARNING_MIN_AGE_DAYS", DEFAULT_MIN_AGE_DAYS, 1, 90)
    watch = watch_days if watch_days is not None else _env_int("OUTCOME_LEARNING_WATCH_DAYS", DEFAULT_WATCH_DAYS, min_age, 180)
    gh = fetchers or default_fetchers(config.effective_github_token)

    tracked = store.review_outcomes_map(repository)
    for thread in store.reviewed_threads_for_outcomes(repository):
        if summary["checked"] >= limit:
            break
        number = int(thread["number"])
        row = tracked.get(number)
        if row and row.get("state") == "final":
            continue
        if row and row.get("next_check_at"):
            try:
                if parse_time(row["next_check_at"]) > moment:
                    continue
            except ValueError:
                pass
        record = select_review_record(store.review_findings_history(repository, number), thread)
        if record is None:
            continue
        summary["checked"] += 1
        try:
            pull = gh.pull(repository, number)
            decision = resolve_decision(
                pull, gh, repository=repository, now=moment, min_age_days=min_age, watch_days=watch
            )
            same_outcome = bool(row and decision.outcome and row.get("outcome") == decision.outcome)
            evaluation = (
                Evaluation(decision=decision, skip_reason=decision.detail)
                if same_outcome
                else evaluate_review(
                    repository, number, record, gh, now=moment, min_age_days=min_age, watch_days=watch,
                    decision=decision, pull=pull,
                )
            )
        except Exception as err:
            summary["errors"] += 1
            log.warning("Outcome learning: could not evaluate PR #%s (%s)", number, err)
            store.save_review_outcome(
                repository, number,
                outcome=str((row or {}).get("outcome") or ""),
                state="watching",
                next_check_at=iso(moment + timedelta(hours=ERROR_RECHECK_HOURS)),
                checked_at=iso(moment),
                error=str(err),
            )
            if _is_rate_limited(err):
                log.warning("Outcome learning: GitHub rate limit reached; stopping this poll early")
                break
            continue

        decision = evaluation.decision
        next_check = iso(decision.next_check) if decision.next_check else ""
        if not decision.outcome:
            summary["pending"] += 1
            store.save_review_outcome(
                repository, number, state="watching", next_check_at=next_check,
                checked_at=iso(moment), detail=decision.detail,
            )
            continue
        state = "final" if decision.final else "watching"
        if evaluation.case is not None:
            case = evaluation.case
            store.enqueue_feedback_case(
                case_dedupe_key(case),
                pr_number=number,
                kind=KIND_PR_REVIEW,
                case_json=json.dumps(case, ensure_ascii=False),
                source=OUTCOME_SOURCE_PREFIX,
                created_at=iso(moment),
            )
            store.save_review_outcome(
                repository, number, outcome=decision.outcome, label=evaluation.label, case_id=case["id"],
                state=state, next_check_at=next_check, checked_at=iso(moment), labelled_at=iso(moment),
                detail=decision.detail,
            )
            summary["labelled"] += 1
            summary["cases"].append({"pr": number, "outcome": decision.outcome, "label": evaluation.label})
            log.info(
                "Outcome learning: PR #%d outcome=%s label=%s verdict=%r issues=%d -> queued case %s for Lens",
                number, decision.outcome, evaluation.label, record.verdict, len(record.issues), case["id"],
            )
        else:
            summary["skipped"] += 1
            store.save_review_outcome(
                repository, number, outcome=decision.outcome, state=state, next_check_at=next_check,
                checked_at=iso(moment), detail=evaluation.skip_reason or decision.detail,
            )
            if not same_outcome:
                log.info(
                    "Outcome learning: PR #%d outcome=%s not labelled (%s)",
                    number, decision.outcome, evaluation.skip_reason,
                )

    if flush and is_lens_feedback_configured():
        result = flush_feedback_queue(store)
        summary["flush"] = {k: result.get(k) for k in ("ok", "flushed", "added", "revision", "remaining", "reason")}
    summary["counts"] = store.review_outcome_counts(repository)
    if summary["checked"] or summary.get("flush", {}).get("flushed"):
        log.info(
            "Outcome learning poll: checked=%d labelled=%d skipped=%d pending=%d errors=%d totals=%s flush=%s",
            summary["checked"], summary["labelled"], summary["skipped"], summary["pending"], summary["errors"],
            summary["counts"], summary.get("flush"),
        )
    return summary
