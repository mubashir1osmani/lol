"""Outcome-based self-improvement: label Aria's past reviews from human PR comments and follow-up.

Merge/close state is intentionally NOT a labeling signal (OSS PRs may remain unmerged for long
stretches regardless of review quality). Instead, for every PR Aria reviewed, this watches
read-only GitHub PR activity:

* Aria posted ``needs work`` / ``doesn't meet our standards`` with no code-grounded findings
  -> ``empty_review`` (defect label ``empty_review`` regardless of comments)
* A human reviewer raises an issue Aria missed -> ``human_missed_issue`` (``missed_issue``)
* A human agrees with or repeats Aria's finding (including inline threads on the same file/lines),
  or the contributor fixes the flagged lines (via comment or follow-up commits) -> ``human_confirmed``
  (``correct_catch`` when Aria flagged issues, ``correct_approval`` when Aria approved and a human
  confirmed)
* A maintainer or contributor disputes Aria's finding with no fix -> ``human_disputed`` (``false_positive``)
* No human comments or contributor follow-up yet -> ``pending`` (not labelled)

Bot comments (including Aria's own and other review/CI bots) are ignored. Cases carry
``[source: outcome-auto ...]`` and reuse ``oc-<pr>-<outcome>`` IDs in the separate Lens training dataset
``aria-train`` (never mutating the pinned eval dataset ``aria-pr-review-cases``). Delivery reuses the durable SQLite ``feedback_queue`` +
``flush_feedback_queue`` path, so Lens outages never lose a case.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from aria.core.api import (
    GITHUB_API,
    fetch_commit_compare,
    fetch_pull_files_detail,
    fetch_pull_request,
    fetch_pull_reviews,
    github_get_json,
)
from aria.core.config import Config
from aria.core.schedule import UTC, iso, parse_time
from aria.core.store import Store
from aria.pr_review.citations import is_gate_status
from aria.pr_review.review_examples import (
    KIND_PR_REVIEW,
    LABEL_CORRECT_APPROVAL,
    LABEL_CORRECT_CATCH,
    LABEL_EMPTY_REVIEW,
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

OUTCOME_HUMAN_MISSED_ISSUE = "human_missed_issue"
OUTCOME_HUMAN_CONFIRMED = "human_confirmed"
OUTCOME_HUMAN_DISPUTED = "human_disputed"
OUTCOME_EMPTY_REVIEW = "empty_review"

DEFAULT_POLL_SECONDS = 3600
DEFAULT_WATCH_DAYS = 30
DEFAULT_MAX_PRS_PER_POLL = 8
PENDING_RECHECK_HOURS = 6
WATCH_RECHECK_HOURS = 24
ERROR_RECHECK_HOURS = 1
HUNK_LINE_SLACK = 3
INLINE_LINE_SLACK = 6
MAX_EXPECTED_CHARS = 1400
MAX_INPUT_HUNK_CHARS = 3500

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", re.MULTILINE)
_FILE_PATH_RE = re.compile(r"\b[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+\.[A-Za-z0-9_+-]{1,12}\b")
_RATE_LIMIT_MARKERS = ("HTTP 403", "HTTP 429")

_KNOWN_BOT_LOGINS = frozenset({
    "aria",
    "aria-bot",
    "litellm-bot",
    "litellm-aria",
    "litellm-contributor-bot",
    "greptile",
    "greptile-apps",
    "veria",
    "coderabbitai",
    "copilot",
    "copilot-pull-request-reviewer",
    "cursor",
    "bugbot",
    "ellipsis",
    "ellipsis-dev",
    "sourcery-ai",
    "codecov",
    "github-actions",
    "dependabot",
    "renovate",
    "vercel",
    "netlify",
    "claude",
    "devin-ai-integration",
    "linear",
    "mergify",
    "pre-commit-ci",
})

_DISPUTE_RE = re.compile(
    r"(?i)\b(?:"
    r"false\s+positive"
    r"|not\s+(?:a\s+)?(?:bug|issue|problem|defect)"
    r"|disagree(?:\s+with)?"
    r"|incorrect(?:ly)?(?:\s+flagged)?"
    r"|wrong\s+about"
    r"|misread(?:s|ing)?"
    r"|intentional(?:ly)?|intended\s+behavio(?:u)?r|working\s+as\s+intended|by\s+design"
    r"|already\s+(?:handled|guarded|covered|checked|tested)"
    r"|no\s+need\s+to\s+change|not\s+needed|doesn'?t\s+apply|not\s+applicable"
    r"|won'?t\s+change|keeping\s+(?:this|it)\s+as\s+is|actually\s+safe"
    r"|aria\s+(?:is\s+wrong|got\s+this\s+wrong|misunderstood)"
    r"|that'?s\s+fine\s+as\s+is|this\s+is\s+fine\s+as\s+is"
    r")\b"
)

_AGREE_RE = re.compile(
    r"(?i)(?:"
    r"\bgood\s+catch\b|\bgreat\s+catch\b|\bnice\s+catch\b"
    r"|\bagree(?:d|ing)?\b|\bsecond(?:ing)?\s+(?:this|aria)\b|\becho(?:ing)?\b"
    r"|\bsame\s+(?:issue|concern|bug|finding)\b"
    r"|\baria\s+(?:is\s+right|caught|flagged|nailed)\b"
    r"|\bvalid\s+point\b|\bspot\s+on\b|\balso\s+noticed\b"
    r"|\bconfirm(?:ed|ing)?\s+(?:this|the)\b"
    r"|(?:^|\s)\+1(?:\s|$|[.!])"
    r")"
)

_FIX_ACK_RE = re.compile(
    r"(?i)\b(?:"
    r"fixed(?:\s+(?:in|this|it|both|all|the))?"
    r"|addressed(?:\s+(?:in|this|it|all|the))?"
    r"|resolved(?:\s+(?:in|this|it))?"
    r"|pushed\s+(?:a\s+)?fix"
    r"|updated\s+(?:to\s+fix|per\s+review|the\s+code|it|this)"
    r"|good\s+catch"
    r"|thanks[,!]?\s+(?:fixed|updated|addressed|done)"
    r"|done[,!.]?\s*(?:pushed|updated|fixed)?"
    r")\b"
)

_APPROVE_COMMENT_RE = re.compile(
    r"(?i)\b(?:"
    r"lgtm|looks\s+good(?:\s+to\s+me)?|ship\s+it|approved|clean\s+pr|no\s+issues\s+found"
    r")\b"
)

_ISSUE_RAISING_RE = re.compile(
    r"(?i)\b(?:"
    r"bug|broken|breaks|crash(?:es|ing)?|leak(?:s|ing)?|security|vulnerab\w+|race\s+condition"
    r"|missing\s+tests?|needs?\s+(?:work|a\s+fix|fixing|to\s+be\s+fixed)"
    r"|please\s+(?:fix|remove|change|update|handle|guard|add\s+a?\s*test)"
    r"|should\s+(?:not|never|raise|return|handle|check|validate)"
    r"|doesn'?t\s+(?:handle|work|check|validate)|will\s+(?:fail|break|crash|overwrite|drop)"
    r"|regression|injection|unsafe|unhandled|deadlock|memory\s+leak|blocking|blocker"
    r"|wrong\s+(?:type|key|path|status|value|behavior|behaviour)"
    r"|bypass(?:es|ing)?|unauthenticated|overwrit(?:es|ing)"
    r")\b"
)

_STOP_TOKENS = frozenset({
    "the", "and", "for", "with", "this", "that", "from", "into", "your", "have", "has",
    "are", "was", "were", "will", "would", "should", "could", "not", "but", "can", "you",
    "they", "them", "their", "our", "its", "all", "any", "when", "where", "what", "which",
    "also", "just", "only", "more", "some", "than", "then", "there", "here", "does", "did",
    "done", "make", "made", "been", "being", "about", "after", "before", "between", "line",
    "file", "code", "change", "changes", "issue", "please", "thanks", "thank", "review",
})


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
class CommentEvidence:
    """One sanitized human comment/review excerpt that drove an outcome decision."""

    author: str
    source: str  # "review" | "inline_comment" | "issue_comment" | "contributor_commit"
    body: str
    path: str = ""
    line: int | None = None
    state: str = ""
    author_association: str = ""


@dataclass(frozen=True)
class OutcomeDecision:
    """The comment- or defect-derived outcome of a reviewed PR; ``outcome == ""`` means pending."""

    outcome: str = ""
    final: bool = False
    next_check: datetime | None = None
    detail: str = ""
    evidence: tuple[CommentEvidence, ...] = ()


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
    files: Callable[[str, int], list[dict]]
    compare: Callable[[str, str, str], dict]
    reviews: Callable[[str, int], list[dict]] = lambda _r, _n: []
    review_comments: Callable[[str, int], list[dict]] = lambda _r, _n: []
    issue_comments: Callable[[str, int], list[dict]] = lambda _r, _n: []


def fetch_pull_review_comments(
    repository: str, number: int, token: str | None, *, max_pages: int = 5
) -> list[dict]:
    """Inline review thread comments on a PR (read-only)."""
    comments: list[dict] = []
    for page in range(1, max_pages + 1):
        payload = github_get_json(
            f"{GITHUB_API}/repos/{repository}/pulls/{number}/comments?per_page=100&page={page}",
            token,
            pace=True,
        )
        if not isinstance(payload, list):
            raise RuntimeError("GitHub returned an unexpected pull review comments response")
        comments.extend(item for item in payload if isinstance(item, dict))
        if len(payload) < 100:
            break
    return comments


def fetch_issue_comments(
    repository: str, number: int, token: str | None, *, max_pages: int = 5
) -> list[dict]:
    """Conversation comments on a PR (read-only)."""
    comments: list[dict] = []
    for page in range(1, max_pages + 1):
        payload = github_get_json(
            f"{GITHUB_API}/repos/{repository}/issues/{number}/comments?per_page=100&page={page}",
            token,
            pace=True,
        )
        if not isinstance(payload, list):
            raise RuntimeError("GitHub returned an unexpected issue comments response")
        comments.extend(item for item in payload if isinstance(item, dict))
        if len(payload) < 100:
            break
    return comments


def default_fetchers(token: str | None) -> OutcomeFetchers:
    return OutcomeFetchers(
        pull=lambda repo, number: fetch_pull_request(repo, number, token),
        files=lambda repo, number: fetch_pull_files_detail(repo, number, token),
        compare=lambda repo, base, head: fetch_commit_compare(repo, base, head, token),
        reviews=lambda repo, number: fetch_pull_reviews(repo, number, token),
        review_comments=lambda repo, number: fetch_pull_review_comments(repo, number, token),
        issue_comments=lambda repo, number: fetch_issue_comments(repo, number, token),
    )


# --- bot filtering & code-grounding checks -------------------------------------------------------


def is_bot_user(user: object) -> bool:
    """True when a GitHub user object belongs to a bot (including Aria and review/CI bots)."""
    if not isinstance(user, dict):
        return True
    user_type = str(user.get("type") or "").strip().lower()
    if user_type == "bot":
        return True
    login = str(user.get("login") or "").strip().lower()
    if not login:
        return True
    if login.endswith("[bot]") or login.endswith("-bot") or login.endswith("_bot"):
        return True
    if login in _KNOWN_BOT_LOGINS:
        return True
    return False


def is_bot_comment(item: object) -> bool:
    """True when a GitHub review or comment should be ignored as bot-authored."""
    if not isinstance(item, dict):
        return True
    if is_bot_user(item.get("user")):
        return True
    app = item.get("performed_via_github_app")
    if isinstance(app, dict) and app.get("slug"):
        slug = str(app.get("slug") or "").strip().lower()
        if any(bot in slug for bot in ("bot", "aria", "greptile", "coderabbit", "copilot", "veria", "cursor")):
            return True
    return False


def _norm_path(path: object) -> str:
    return str(path or "").strip().lstrip("./")


def _paths_match(a: str, b: str) -> bool:
    a, b = _norm_path(a), _norm_path(b)
    return bool(a and b) and (a == b or a.endswith("/" + b) or b.endswith("/" + a))


def has_code_grounded_findings(issues: Sequence[dict]) -> bool:
    """True when ``issues`` contains at least one concrete code/file finding (not gate status only)."""
    for issue in issues or ():
        if not isinstance(issue, dict):
            continue
        path = _norm_path(issue.get("path"))
        summary = str(issue.get("summary") or issue.get("text") or "").strip()
        if summary and is_gate_status(summary) and not path:
            continue
        if path and not is_gate_status(path):
            return True
        if summary and not is_gate_status(summary) and _FILE_PATH_RE.search(summary):
            return True
    return False


# --- did the author address Aria's findings? -------------------------------------------------------


def issues_addressed(issues: Sequence[dict], compare_files: Sequence[dict]) -> tuple[bool, ...]:
    """Per issue: did commits after the review change the cited path (and the cited lines)?"""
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


# --- comment signal classification ---------------------------------------------------------------


def _parse_optional_time(raw: object) -> datetime | None:
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        return parse_time(text)
    except ValueError:
        return None


def _tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9_]{3,}", (text or "").lower())
        if tok not in _STOP_TOKENS
    }


def _comment_line(item: dict) -> int | None:
    for key in ("line", "original_line", "position"):
        val = item.get(key)
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            return val
    return None


def _comment_overlaps_issues(
    *,
    body: str,
    issues: Sequence[dict],
    path: str = "",
    line: int | None = None,
) -> bool:
    """True when an inline or general comment targets the same file/lines or topic Aria flagged."""
    if not issues:
        return False
    norm_comment_path = _norm_path(path)
    if norm_comment_path:
        for issue in issues:
            issue_path = _norm_path(issue.get("path"))
            if not _paths_match(norm_comment_path, issue_path):
                continue
            issue_line = issue.get("line") if isinstance(issue.get("line"), int) else None
            if line is None or issue_line is None:
                return True
            if abs(line - issue_line) <= INLINE_LINE_SLACK:
                return True
        return False

    lowered = (body or "").lower()
    body_tokens = _tokens(lowered)
    for issue in issues:
        issue_path = _norm_path(issue.get("path"))
        basename = issue_path.rsplit("/", 1)[-1].lower() if issue_path else ""
        if issue_path and issue_path.lower() in lowered:
            return True
        if basename and len(basename) >= 5 and basename in lowered:
            return True
        summary = str(issue.get("summary") or issue.get("text") or "")
        issue_tokens = _tokens(summary)
        if len(issue_tokens & body_tokens) >= 3:
            return True
    return False


def _is_dispute_comment(body: str) -> bool:
    return bool(_DISPUTE_RE.search(body or ""))


def _is_agreement_comment(body: str) -> bool:
    return bool(_AGREE_RE.search(body or ""))


def _is_fix_comment(body: str) -> bool:
    return bool(_FIX_ACK_RE.search(body or ""))


def _is_issue_raising_text(body: str) -> bool:
    return bool(_ISSUE_RAISING_RE.search(body or ""))


def _is_approve_text(body: str) -> bool:
    return bool(_APPROVE_COMMENT_RE.search(body or "")) and not _is_issue_raising_text(body)


def assess_outcome(
    record: ReviewRecord,
    *,
    pull: dict,
    reviews: Sequence[dict] = (),
    review_comments: Sequence[dict] = (),
    issue_comments: Sequence[dict] = (),
    addressed: Sequence[bool] | None = None,
    now: datetime,
    watch_days: int = DEFAULT_WATCH_DAYS,
) -> OutcomeDecision:
    """Decide the outcome of Aria's review from PR comments, follow-up commits, and review defects.

    Never uses PR merged or closed state as a labeling condition.
    """
    vclass = record.verdict_class
    if not vclass:
        return OutcomeDecision(
            next_check=now + timedelta(hours=PENDING_RECHECK_HOURS),
            detail=f"unrecognised verdict {record.verdict!r}",
        )

    # Defect check: a reject verdict with zero code-grounded findings is always a defect,
    # regardless of whether any human has commented yet.
    if vclass == "reject" and not has_code_grounded_findings(record.issues):
        return OutcomeDecision(
            outcome=OUTCOME_EMPTY_REVIEW,
            final=True,
            detail="needs-work review had no code-grounded findings",
        )

    reviewed_dt = _parse_optional_time(record.reviewed_at)
    review_age_days = max(0.0, (now - reviewed_dt).total_seconds() / 86400.0) if reviewed_dt else 0.0
    final_if_labelled = review_age_days >= watch_days
    watch_next = None if final_if_labelled else now + timedelta(hours=WATCH_RECHECK_HOURS)

    pr_author = str((pull.get("user") or {}).get("login") or "").strip().lower()

    human_agreements: list[CommentEvidence] = []
    human_disputes: list[CommentEvidence] = []
    human_missed: list[CommentEvidence] = []
    human_approvals: list[CommentEvidence] = []
    contributor_fixes: list[CommentEvidence] = []
    contributor_disputes: list[CommentEvidence] = []
    saw_human_activity = False

    def _after_review(ts_raw: object) -> bool:
        if reviewed_dt is None:
            return True
        ts = _parse_optional_time(ts_raw)
        return ts is None or ts >= reviewed_dt

    # 1. PR reviews (/pulls/{n}/reviews)
    for rev in reviews or ():
        if is_bot_comment(rev):
            continue
        user = rev.get("user") if isinstance(rev.get("user"), dict) else {}
        login = str(user.get("login") or "").strip()
        state = str(rev.get("state") or "").strip().upper()
        body = str(rev.get("body") or "").strip()
        assoc = str(rev.get("author_association") or "").strip().upper()
        if state == "PENDING" or (not body and state not in {"APPROVED", "CHANGES_REQUESTED"}):
            continue
        is_author = login.lower() == pr_author and bool(pr_author)
        if is_author:
            if not _after_review(rev.get("submitted_at")):
                continue
            saw_human_activity = True
            ev = CommentEvidence(author=login, source="review", body=body, state=state, author_association=assoc)
            if _is_dispute_comment(body):
                contributor_disputes.append(ev)
            elif _is_fix_comment(body):
                contributor_fixes.append(ev)
            continue

        saw_human_activity = True
        ev = CommentEvidence(author=login, source="review", body=body or state, state=state, author_association=assoc)
        overlaps = _comment_overlaps_issues(body=body, issues=record.issues)
        if _is_dispute_comment(body):
            human_disputes.append(ev)
        elif state == "CHANGES_REQUESTED":
            if vclass == "reject" and (overlaps or _is_agreement_comment(body)):
                human_agreements.append(ev)
            else:
                human_missed.append(ev)
        elif state == "APPROVED":
            human_approvals.append(ev)
        elif body:
            if vclass == "reject" and (_is_agreement_comment(body) or (overlaps and _is_issue_raising_text(body))):
                human_agreements.append(ev)
            elif _is_issue_raising_text(body):
                human_missed.append(ev)
            elif _is_approve_text(body):
                human_approvals.append(ev)

    # 2. Inline review thread comments (/pulls/{n}/comments)
    for comment in review_comments or ():
        if is_bot_comment(comment):
            continue
        user = comment.get("user") if isinstance(comment.get("user"), dict) else {}
        login = str(user.get("login") or "").strip()
        body = str(comment.get("body") or "").strip()
        if not body:
            continue
        path = _norm_path(comment.get("path"))
        line = _comment_line(comment)
        assoc = str(comment.get("author_association") or "").strip().upper()
        overlaps = _comment_overlaps_issues(body=body, issues=record.issues, path=path, line=line)
        is_author = login.lower() == pr_author and bool(pr_author)
        ev = CommentEvidence(author=login, source="inline_comment", body=body, path=path, line=line, author_association=assoc)

        if is_author:
            if not _after_review(comment.get("created_at")):
                continue
            saw_human_activity = True
            if _is_dispute_comment(body):
                contributor_disputes.append(ev)
            elif _is_fix_comment(body):
                contributor_fixes.append(ev)
            continue

        saw_human_activity = True
        if _is_dispute_comment(body):
            human_disputes.append(ev)
        elif vclass == "reject" and (overlaps or _is_agreement_comment(body)):
            # Inline human review comment on the same file/lines Aria flagged (and not a dispute)
            # or explicitly agreeing with Aria confirms the finding.
            human_agreements.append(ev)
        elif _is_issue_raising_text(body) or (path and not _is_approve_text(body)):
            # Non-bot inline review thread pointing at code Aria did not flag.
            human_missed.append(ev)

    # 3. PR conversation comments (/issues/{n}/comments)
    for comment in issue_comments or ():
        if is_bot_comment(comment):
            continue
        user = comment.get("user") if isinstance(comment.get("user"), dict) else {}
        login = str(user.get("login") or "").strip()
        body = str(comment.get("body") or "").strip()
        if not body:
            continue
        is_author = login.lower() == pr_author and bool(pr_author)
        assoc = str(comment.get("author_association") or "").strip().upper()
        ev = CommentEvidence(author=login, source="issue_comment", body=body, author_association=assoc)

        if is_author:
            if not _after_review(comment.get("created_at")):
                continue
            saw_human_activity = True
            if _is_dispute_comment(body):
                contributor_disputes.append(ev)
            elif _is_fix_comment(body):
                contributor_fixes.append(ev)
            continue

        saw_human_activity = True
        overlaps = _comment_overlaps_issues(body=body, issues=record.issues)
        if _is_dispute_comment(body):
            human_disputes.append(ev)
        elif vclass == "reject" and (_is_agreement_comment(body) or (overlaps and _is_issue_raising_text(body))):
            human_agreements.append(ev)
        elif _is_issue_raising_text(body):
            human_missed.append(ev)
        elif _is_approve_text(body):
            human_approvals.append(ev)

    commits_touched_flagged = bool(addressed and any(addressed))

    if vclass == "approve":
        if human_missed:
            return OutcomeDecision(
                outcome=OUTCOME_HUMAN_MISSED_ISSUE,
                final=final_if_labelled,
                next_check=watch_next,
                detail=f"human reviewer raised {len(human_missed)} issue(s) after Aria approved",
                evidence=tuple(human_missed[:4]),
            )
        if human_approvals:
            return OutcomeDecision(
                outcome=OUTCOME_HUMAN_CONFIRMED,
                final=final_if_labelled,
                next_check=watch_next,
                detail=f"human reviewer confirmed approval ({human_approvals[0].author})",
                evidence=tuple(human_approvals[:3]),
            )
        return OutcomeDecision(
            next_check=now + timedelta(hours=PENDING_RECHECK_HOURS),
            detail="no actionable human review comments yet" if saw_human_activity else "no human comments yet",
        )

    # vclass == "reject" with code-grounded findings
    if human_agreements or commits_touched_flagged or contributor_fixes:
        evidence_list: list[CommentEvidence] = list(human_agreements[:3]) + list(contributor_fixes[:2])
        reasons: list[str] = []
        if human_agreements:
            reasons.append(f"human agreed/repeated finding ({human_agreements[0].author})")
        if commits_touched_flagged:
            reasons.append("contributor pushed commits touching flagged lines")
            evidence_list.append(
                CommentEvidence(
                    author=pr_author or "contributor",
                    source="contributor_commit",
                    body="follow-up commits modified the lines Aria flagged",
                )
            )
        if contributor_fixes:
            reasons.append(f"contributor confirmed fix ({contributor_fixes[0].author})")
        return OutcomeDecision(
            outcome=OUTCOME_HUMAN_CONFIRMED,
            final=final_if_labelled,
            next_check=watch_next,
            detail="; ".join(reasons),
            evidence=tuple(evidence_list[:4]),
        )

    if human_disputes or contributor_disputes or human_approvals:
        evidence_list = list(human_disputes[:3]) + list(contributor_disputes[:2]) + list(human_approvals[:2])
        if human_disputes:
            detail = f"human reviewer disputed Aria's finding ({human_disputes[0].author}) with no fix"
        elif contributor_disputes:
            detail = f"contributor disputed Aria's finding ({contributor_disputes[0].author}) with no fix"
        else:
            detail = f"human reviewer approved ({human_approvals[0].author}) without any fix to Aria's flagged lines"
        return OutcomeDecision(
            outcome=OUTCOME_HUMAN_DISPUTED,
            final=final_if_labelled,
            next_check=watch_next,
            detail=detail,
            evidence=tuple(evidence_list[:4]),
        )

    if human_missed:
        return OutcomeDecision(
            outcome=OUTCOME_HUMAN_MISSED_ISSUE,
            final=final_if_labelled,
            next_check=watch_next,
            detail=f"human reviewer raised {len(human_missed)} unflagged issue(s) ({human_missed[0].author})",
            evidence=tuple(human_missed[:4]),
        )

    return OutcomeDecision(
        next_check=now + timedelta(hours=PENDING_RECHECK_HOURS),
        detail="no actionable human review comments yet" if saw_human_activity else "no human comments yet",
    )


def _compute_addressed(
    repository: str,
    number: int,
    record: ReviewRecord,
    pull: dict,
    fetchers: OutcomeFetchers,
) -> tuple[bool, ...] | None:
    """Check whether follow-up commits on the PR touched Aria's flagged lines (works on open PRs)."""
    if record.verdict_class != "reject" or not record.issues:
        return None
    head_sha = str((pull.get("head") or {}).get("sha") or "")
    reviewed = record.head_sha
    if len(reviewed) != 40 or len(head_sha) != 40:
        return None
    if reviewed == head_sha:
        return tuple(False for _ in record.issues)
    try:
        compared = fetchers.compare(repository, reviewed, head_sha)
        return issues_addressed(record.issues, list(compared.get("files") or []))
    except Exception as err:
        log.info("Outcome learning: compare failed for #%s (%s)", number, err)
        return None


def resolve_decision(
    pull: dict,
    record: ReviewRecord,
    fetchers: OutcomeFetchers,
    *,
    repository: str,
    now: datetime,
    watch_days: int = DEFAULT_WATCH_DAYS,
) -> tuple[OutcomeDecision, tuple[bool, ...] | None]:
    """Fetch PR comments/reviews and follow-up commit diffs (read-only) and classify the outcome."""
    # Fast path: an empty/non-code-grounded reject review is immediately flagged as a defect
    # without needing comments or merge status.
    if record.verdict_class == "reject" and not has_code_grounded_findings(record.issues):
        return (
            OutcomeDecision(
                outcome=OUTCOME_EMPTY_REVIEW,
                final=True,
                detail="needs-work review had no code-grounded findings",
            ),
            None,
        )

    number = int(pull.get("number") or 0)
    reviews = fetchers.reviews(repository, number)
    review_comments = fetchers.review_comments(repository, number)
    issue_comments = fetchers.issue_comments(repository, number)
    addressed = _compute_addressed(repository, number, record, pull, fetchers)
    decision = assess_outcome(
        record,
        pull=pull,
        reviews=reviews,
        review_comments=review_comments,
        issue_comments=issue_comments,
        addressed=addressed,
        now=now,
        watch_days=watch_days,
    )
    return decision, addressed


# --- labelling ---------------------------------------------------------------------------------------


def assign_label(
    record: ReviewRecord,
    outcome: str,
    addressed: Sequence[bool] | None = None,
) -> tuple[str, str]:
    """Map ``(Aria's verdict, comment/defect outcome)`` to ``(label, "")`` or ``("", skip_reason)``."""
    vclass = record.verdict_class
    if not vclass:
        return "", f"unrecognised verdict {record.verdict!r}"
    if outcome == OUTCOME_EMPTY_REVIEW:
        return LABEL_EMPTY_REVIEW, ""
    if outcome == OUTCOME_HUMAN_MISSED_ISSUE:
        return LABEL_MISSED_ISSUE, ""
    if outcome == OUTCOME_HUMAN_CONFIRMED:
        if vclass == "approve":
            return LABEL_CORRECT_APPROVAL, ""
        if has_code_grounded_findings(record.issues):
            return LABEL_CORRECT_CATCH, ""
        return LABEL_EMPTY_REVIEW, ""
    if outcome == OUTCOME_HUMAN_DISPUTED:
        if vclass == "reject" and has_code_grounded_findings(record.issues):
            if addressed and any(addressed):
                return LABEL_CORRECT_CATCH, ""
            return LABEL_FALSE_POSITIVE, ""
        return "", "dispute signal without concrete findings to refute"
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


def _evidence_bullets(evidence: Sequence[CommentEvidence], *, limit: int = 3) -> str:
    lines: list[str] = []
    for ev in list(evidence)[:limit]:
        loc = f"{ev.path}:{ev.line}" if ev.path and ev.line else ev.path
        prefix = f"{ev.author}" + (f" ({loc})" if loc else "")
        lines.append(f"- {prefix}: {_clip(ev.body, 220)}")
    return "\n".join(lines)


def build_lesson(
    *,
    repository: str,
    number: int,
    title: str,
    label: str,
    outcome: str,
    record: ReviewRecord,
    decision: OutcomeDecision,
    addressed: Sequence[bool] | None = None,
    focus_paths: Sequence[str] = (),
) -> str:
    """The "expected review" text shown to future reviews: the outcome first, then what to do about it."""
    pr_url = f"https://github.com/{repository}/pull/{number}"
    verdict = record.verdict.strip().lower()
    head = f"PR #{number} ({_clip(title, 100)}) {pr_url}."
    bullets = _issue_bullets(record.issues)
    ev_text = _evidence_bullets(decision.evidence)

    if label == LABEL_EMPTY_REVIEW:
        text = (
            f"Empty review defect. Aria said '{verdict}' on {head} with no code-grounded findings "
            f"(only gate status or empty bullets). Always read the diff and cite concrete changed lines "
            f"for any needs-work review, or submit looks good when the code itself is clean."
        )
    elif label == LABEL_CORRECT_APPROVAL:
        text = (
            f"Correct approval. Aria said '{verdict}' on {head} A human reviewer confirmed the approval "
            f"({decision.detail}). Approve small, clean changes like this without inventing nits."
        )
    elif label == LABEL_CORRECT_CATCH:
        fixed = [i for i, ok in zip(record.issues, addressed or (), strict=False) if ok]
        fixed_note = (
            f" Follow-up commits touched: {_clip(_issue_bullets(fixed, limit=3).replace(chr(10), ' '), 220)}."
            if fixed
            else ""
        )
        text = (
            f"Correct catch. Aria said '{verdict}' on {head} Confirmed via PR activity ({decision.detail})."
            f"{fixed_note}\nIssues Aria raised:\n{bullets or '- (no line-level findings recorded)'}"
            + (f"\nPR comments:\n{ev_text}" if ev_text else "")
            + "\nKeep flagging this kind of problem."
        )
    elif label == LABEL_FALSE_POSITIVE:
        text = (
            f"False positive. Aria said '{verdict}' on {head} It cited:\n{bullets}\n"
            f"but human/contributor feedback disputed the finding with no fix ({decision.detail})."
            + (f"\nPR comments:\n{ev_text}" if ev_text else "")
            + "\nDo not block on findings like these unless you can show concrete breakage."
        )
    elif label == LABEL_MISSED_ISSUE:
        said = f"Aria said '{verdict}'" + ("" if record.issues else " without a concrete finding")
        focus = ", ".join(_norm_path(p) for p in list(focus_paths)[:3] if _norm_path(p))
        text = (
            f"Missed issue. {said} on {head} A human reviewer raised an issue Aria missed ({decision.detail})."
            + (f"\nHuman review comments:\n{ev_text}" if ev_text else "")
            + (f"\nA good review would have said needs work and looked hard at {focus}." if focus else "")
        )
    else:
        text = f"Outcome note for {head} ({decision.detail})."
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
    date_str: str,
) -> dict:
    """A Lens-native dataset case (same shape as the seed cases) for one reviewed PR outcome."""
    evidence_paths = [_norm_path(ev.path) for ev in decision.evidence if ev.path]
    flagged = [_norm_path(i.get("path")) for i in record.issues if i.get("path")]
    priority_paths = evidence_paths + flagged
    ordered = sorted(
        (f for f in pr_files if isinstance(f, dict) and f.get("filename")),
        key=lambda f: (0 if any(_paths_match(str(f["filename"]), p) for p in priority_paths) else 1),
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
    focus = evidence_paths or flagged or [str(f["filename"]) for f in ordered[:3]]
    lesson = build_lesson(
        repository=repository,
        number=number,
        title=title,
        label=label,
        outcome=outcome,
        record=record,
        decision=decision,
        addressed=addressed,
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
    watch_days: int = DEFAULT_WATCH_DAYS,
    decision: OutcomeDecision | None = None,
    addressed: tuple[bool, ...] | None = None,
    pull: dict | None = None,
) -> Evaluation:
    """Fetch comments/reviews (read-only), label Aria's verdict against them, and build the case if any."""
    pull = pull or fetchers.pull(repository, number)
    if decision is None:
        decision, addressed = resolve_decision(
            pull, record, fetchers, repository=repository, now=now, watch_days=watch_days
        )
    if not decision.outcome:
        return Evaluation(decision=decision, skip_reason=decision.detail, addressed=addressed)

    label, reason = assign_label(record, decision.outcome, addressed)
    if not label:
        return Evaluation(decision=decision, skip_reason=reason, addressed=addressed)

    pr_files = fetchers.files(repository, number)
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
    watch_days: int | None = None,
) -> dict:
    """Check PRs Aria reviewed, queue a labelled case per comment/defect outcome, and flush them to Lens.

    Read-only toward GitHub, ignores merge/close state, ignores bot comments, idempotent (one case
    per PR and outcome), bounded per call, and stops early when GitHub rate limits.
    """
    summary: dict = {"checked": 0, "labelled": 0, "skipped": 0, "pending": 0, "errors": 0, "cases": []}
    if not outcome_learning_enabled() or not config.pr_review_enabled:
        summary["disabled"] = True
        return summary

    moment = now or datetime.now(UTC)
    repository = config.github_repository
    limit = max_prs if max_prs is not None else _env_int("OUTCOME_LEARNING_MAX_PRS_PER_POLL", DEFAULT_MAX_PRS_PER_POLL, 1, 50)
    watch = watch_days if watch_days is not None else _env_int("OUTCOME_LEARNING_WATCH_DAYS", DEFAULT_WATCH_DAYS, 1, 180)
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
            decision, addressed = resolve_decision(
                pull, record, gh, repository=repository, now=moment, watch_days=watch
            )
            same_outcome = bool(row and decision.outcome and row.get("outcome") == decision.outcome)
            evaluation = (
                Evaluation(decision=decision, skip_reason=decision.detail, addressed=addressed)
                if same_outcome
                else evaluate_review(
                    repository,
                    number,
                    record,
                    gh,
                    now=moment,
                    watch_days=watch,
                    decision=decision,
                    addressed=addressed,
                    pull=pull,
                )
            )
        except Exception as err:
            summary["errors"] += 1
            log.warning("Outcome learning: could not evaluate PR #%s (%s)", number, err)
            store.save_review_outcome(
                repository,
                number,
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
                repository,
                number,
                state="watching",
                next_check_at=next_check,
                checked_at=iso(moment),
                detail=decision.detail,
            )
            continue
        state = "final" if decision.final else "watching"
        if evaluation.case is not None and str(evaluation.case.get("expected") or "").strip():
            case = dict(evaluation.case)
            confirming_human = ""
            confirming_assoc = ""
            pr_author = str(((pull.get("user") or {}) if isinstance(pull, dict) else {}).get("login") or "").strip()
            if decision.outcome in {OUTCOME_HUMAN_CONFIRMED, OUTCOME_HUMAN_MISSED_ISSUE, OUTCOME_HUMAN_DISPUTED}:
                from aria.pr_review.lesson_distiller import (
                    is_maintainer_login,
                    record_active_lesson_regression_evidence,
                )

                for ev in decision.evidence or ():
                    if (
                        ev.source != "contributor_commit"
                        and ev.author
                        and not is_bot_user({"login": ev.author})
                        and is_maintainer_login(
                            ev.author,
                            config=config,
                            pr_author=pr_author,
                            author_association=ev.author_association,
                        )
                    ):
                        confirming_human = ev.author
                        confirming_assoc = str(ev.author_association or "").strip().upper()
                        break

                if confirming_human:
                    raw_exp = str(case.get("expected") or "")
                    first_nl = raw_exp.find("\n")
                    header_line = raw_exp if first_nl == -1 else raw_exp[:first_nl]
                    rest = "" if first_nl == -1 else raw_exp[first_nl:]
                    if header_line.rstrip().endswith("]") and "maintainer=" not in header_line:
                        extra = f" maintainer={confirming_human}"
                        if confirming_assoc in {"OWNER", "MEMBER"}:
                            extra += f" assoc={confirming_assoc}"
                        case["expected"] = header_line.rstrip()[:-1] + extra + "]" + rest

                if confirming_human and decision.outcome in {OUTCOME_HUMAN_DISPUTED, OUTCOME_HUMAN_MISSED_ISSUE}:
                    ev_paths = [ev.path for ev in (decision.evidence or ()) if ev.path]
                    issue_paths = [
                        str(i.get("path") or "")
                        for i in record.issues
                        if isinstance(i, dict) and i.get("path")
                    ]
                    verified_maintainer_comments = [
                        f"{ev.author}: {ev.body}"
                        for ev in (decision.evidence or ())
                        if (
                            ev.body
                            and ev.source != "contributor_commit"
                            and ev.author
                            and not is_bot_user({"login": ev.author})
                            and is_maintainer_login(
                                ev.author,
                                config=config,
                                pr_author=pr_author,
                                author_association=ev.author_association,
                            )
                        )
                    ]
                    fb_text = "\n".join(verified_maintainer_comments)
                    try:
                        record_active_lesson_regression_evidence(
                            store,
                            repository=repository,
                            pr_number=number,
                            outcome=decision.outcome,
                            label=evaluation.label,
                            author=confirming_human,
                            feedback_text=fb_text,
                            file_paths=[*ev_paths, *issue_paths],
                            reviewed_at=record.reviewed_at,
                            now=moment,
                        )
                    except Exception as err:
                        log.warning("Active lesson regression check failed for PR #%s: %s", number, err)

            store.enqueue_feedback_case(
                case_dedupe_key(case),
                pr_number=number,
                kind=KIND_PR_REVIEW,
                case_json=json.dumps(case, ensure_ascii=False),
                source=OUTCOME_SOURCE_PREFIX,
                maintainer=confirming_human,
                created_at=iso(moment),
            )
            store.save_review_outcome(
                repository,
                number,
                outcome=decision.outcome,
                label=evaluation.label,
                case_id=case["id"],
                state=state,
                next_check_at=next_check,
                checked_at=iso(moment),
                labelled_at=iso(moment),
                detail=decision.detail,
            )
            summary["labelled"] += 1
            summary["cases"].append({"pr": number, "outcome": decision.outcome, "label": evaluation.label})
            log.info(
                "Outcome learning: PR #%d outcome=%s label=%s verdict=%r issues=%d -> queued case %s for Lens",
                number,
                decision.outcome,
                evaluation.label,
                record.verdict,
                len(record.issues),
                case["id"],
            )
        else:
            summary["skipped"] += 1
            store.save_review_outcome(
                repository,
                number,
                outcome=decision.outcome,
                state=state,
                next_check_at=next_check,
                checked_at=iso(moment),
                detail=evaluation.skip_reason or decision.detail,
            )
            if not same_outcome:
                log.info(
                    "Outcome learning: PR #%d outcome=%s not labelled (%s)",
                    number,
                    decision.outcome,
                    evaluation.skip_reason,
                )

    if flush and is_lens_feedback_configured():
        result = flush_feedback_queue(store, config=config)
        summary["flush"] = {k: result.get(k) for k in ("ok", "flushed", "added", "revision", "remaining", "reason")}
    summary["counts"] = store.review_outcome_counts(repository)
    if summary["checked"] or summary.get("flush", {}).get("flushed"):
        log.info(
            "Outcome learning poll: checked=%d labelled=%d skipped=%d pending=%d errors=%d totals=%s flush=%s",
            summary["checked"],
            summary["labelled"],
            summary["skipped"],
            summary["pending"],
            summary["errors"],
            summary["counts"],
            summary.get("flush"),
        )
    return summary
