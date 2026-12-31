"""Formatting and single-comment editing for E2E Render Sandbox results.

Pure logic (table rendering, summary counting, untrusted output sanitization,
and 2000-char Discord length compaction) stays free of SDK imports so offline
tests stay fast and deterministic.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import logging
import re
import threading

from aria.core.api import edit_message, fetch_message
from aria.pr_review.e2e_judge import E2EDecision, sanitize_one_line
from aria.pr_review.review_llm import estimate_sandbox_cost_usd
from aria.pr_review.reviews import DISCORD_MESSAGE_LIMIT, discord_length

_SECTION_HEADER_RE = re.compile(r"(?m)^\*\*E2E Sandbox \(#(\d+)\)\*\*")

_EDIT_LOCKS_GUARD = threading.Lock()
_EDIT_LOCKS: dict[tuple[str, str], threading.Lock] = {}


def _message_edit_lock(channel_id: str, message_id: str) -> threading.Lock:
    key = (str(channel_id), str(message_id))
    with _EDIT_LOCKS_GUARD:
        lock = _EDIT_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _EDIT_LOCKS[key] = lock
        return lock


@dataclass(frozen=True)
class E2ECheckResult:
    """Outcome of one E2E check row."""

    name: str
    status: str  # "pass" | "fail" | "skipped"
    seconds: float | None = None
    reason: str = ""

    def normalized_status(self) -> str:
        low = str(self.status or "").strip().lower()
        if low in {"pass", "passed", "ok"}:
            return "pass"
        if low in {"skip", "skipped"}:
            return "skipped"
        return "fail"


@dataclass(frozen=True)
class E2EControlResult:
    """Before/after comparison from reverse-applying the PR diff."""

    status: str  # "verified_fix" | "no_regression" | "regression" | "still_failing" | "skipped"
    check_name: str = ""
    before_status: str = ""
    after_status: str = ""
    detail: str = ""


@dataclass(frozen=True)
class E2ERunReport:
    """Complete outcome of an E2E decision and (optional) sandbox execution."""

    pr_number: int
    decision: E2EDecision
    checks: tuple[E2ECheckResult, ...] = ()
    control: E2EControlResult | None = None
    used_snapshot: bool = False
    rebuilt_from_scratch: bool = False
    duration_seconds: float = 0.0
    estimated_cost_usd: float = 0.0
    sandbox_id: str = ""
    plan: str = "4c-8g"
    error: str = ""


@dataclass(frozen=True)
class E2ETestEvidence:
    """Targeted unit-test sandbox results fed into PR review as concrete evidence."""

    status: str  # "passed" | "failed" | "skipped" | "timeout" | "unavailable" | "disabled"
    touched_tests: tuple[str, ...] = ()
    module_tests: tuple[str, ...] = ()
    selected_tests: tuple[str, ...] = ()
    failed_tests: tuple[str, ...] = ()
    failed_touched_tests: tuple[str, ...] = ()
    summary: str = ""
    failure_output: str = ""
    duration_seconds: float = 0.0
    estimated_cost_usd: float = 0.0
    error: str = ""

    @property
    def has_failures(self) -> bool:
        return self.status == "failed" and bool(self.failed_tests or self.summary or self.failure_output)

    @property
    def has_new_test_failures(self) -> bool:
        return self.status == "failed" and bool(self.failed_touched_tests)

    def to_prompt_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "status": self.status,
            "touched_tests": list(self.touched_tests),
            "module_tests": list(self.module_tests),
            "selected_tests": list(self.selected_tests),
            "summary": self.summary,
            "duration_seconds": self.duration_seconds,
        }
        if self.failed_tests:
            out["failed_tests"] = list(self.failed_tests[:10])
        if self.failed_touched_tests:
            out["failed_touched_tests"] = list(self.failed_touched_tests[:10])
        if self.failure_output:
            out["failure_output"] = self.failure_output[:1500]
        return out


def sanitize_sandbox_text(text: object, *, max_len: int = 100) -> str:
    """Sanitize untrusted sandbox output before placing it in Discord or logs."""
    return sanitize_one_line(text, max_len=max_len)


def _format_timing(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    val = max(0.0, float(seconds))
    if val < 10.0:
        return f"{val:.2f}s"
    return f"{val:.1f}s"


def _clean_skip_tag(reason: str) -> str:
    cleaned = sanitize_sandbox_text(reason, max_len=48)
    low = cleaned.lower()
    if low.startswith("skipped:"):
        cleaned = cleaned[len("skipped:") :].strip()
    elif low.startswith("skip:"):
        cleaned = cleaned[len("skip:") :].strip()
    return cleaned


def summarize_checks(checks: Sequence[E2ECheckResult]) -> str:
    """Format summary line such as ``6 passed · 0 failed · 2 skipped (needs real key)``."""
    passed = 0
    failed = 0
    skipped = 0
    skip_reasons: list[str] = []
    for item in checks:
        st = item.normalized_status()
        if st == "pass":
            passed += 1
        elif st == "skipped":
            skipped += 1
            tag = _clean_skip_tag(item.reason)
            if tag and tag not in skip_reasons:
                skip_reasons.append(tag)
        else:
            failed += 1
    skip_suffix = f" ({', '.join(skip_reasons[:2])})" if skipped and skip_reasons else ""
    return f"{passed} passed · {failed} failed · {skipped} skipped{skip_suffix}"


def format_before_after(control: E2EControlResult | None) -> str:
    """Format the before/after comparison line."""
    if control is None:
        return "before/after: skipped (no PR-specific control check)"
    check_label = sanitize_sandbox_text(control.check_name, max_len=40)
    prefix = f"before/after ({check_label}): " if check_label else "before/after: "
    detail = sanitize_sandbox_text(control.detail, max_len=80)
    if control.status == "skipped":
        return f"{prefix}skipped ({detail or 'not applicable'})"
    before = sanitize_sandbox_text(control.before_status or "unknown", max_len=20)
    after = sanitize_sandbox_text(control.after_status or "unknown", max_len=20)
    if control.status == "verified_fix":
        return f"{prefix}without PR {before} -> with PR {after} (fix verified)"
    if control.status == "no_regression":
        return f"{prefix}without PR {before} -> with PR {after} (no regression)"
    if control.status == "regression":
        return f"{prefix}without PR {before} -> with PR {after} (regression)"
    return f"{prefix}without PR {before} -> with PR {after}"


def format_e2e_section(report: E2ERunReport, *, compact: bool = False) -> str:
    """Render the E2E section to embed inside Aria's existing review comment."""
    pr_num = int(report.pr_number)
    reason = sanitize_sandbox_text(report.decision.reason, max_len=90) or "no reason provided"
    header = f"**E2E Sandbox (#{pr_num})**"

    if not report.decision.should_run:
        return f"{header}: skipped ({reason})"

    if report.error and not report.checks:
        err = sanitize_sandbox_text(report.error, max_len=110)
        return f"{header} (run: {reason})\nrun failed: {err}"

    reason_limit = 34 if compact else 72
    lines = [
        f"{header} (run: {reason})",
        "| Check | Status | Time | Reason |",
        "| --- | --- | --- | --- |",
    ]
    for check in report.checks:
        cname = sanitize_sandbox_text(check.name, max_len=40) or "check"
        cstatus = check.normalized_status()
        ctime = _format_timing(check.seconds if cstatus != "skipped" else None)
        creason = sanitize_sandbox_text(check.reason, max_len=reason_limit) or "-"
        lines.append(f"| {cname} | {cstatus} | {ctime} | {creason} |")

    lines.append(summarize_checks(report.checks))
    lines.append(format_before_after(report.control))
    if report.error:
        lines.append(f"note: {sanitize_sandbox_text(report.error, max_len=90)}")
    return "\n".join(lines)


def _format_ultra_compact_section(report: E2ERunReport) -> str:
    """Minimal fallback section when the existing review body leaves very little room."""
    pr_num = int(report.pr_number)
    reason = sanitize_sandbox_text(report.decision.reason, max_len=60) or "runtime change"
    header = f"**E2E Sandbox (#{pr_num})**"
    if not report.decision.should_run:
        return f"{header}: skipped ({reason})"
    if report.error and not report.checks:
        return f"{header}: failed ({sanitize_sandbox_text(report.error, max_len=70)})"
    parts = [
        f"{header} (run: {reason})",
        summarize_checks(report.checks),
        format_before_after(report.control),
    ]
    return "\n".join(parts)


def _replace_or_append_section(existing_content: str, section: str, pr_number: int) -> str:
    base = (existing_content or "").rstrip()
    target_prefix = f"**E2E Sandbox (#{int(pr_number)})**"
    if not base:
        return section

    # Find an existing section for this PR and replace through the next PR's E2E section (or EOF).
    matches = list(_SECTION_HEADER_RE.finditer(base))
    for idx, match in enumerate(matches):
        if int(match.group(1)) == int(pr_number):
            start = match.start()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(base)
            before = base[:start].rstrip()
            after = base[end:].lstrip()
            pieces = [p for p in (before, section, after) if p]
            return "\n\n".join(pieces)

    if target_prefix in base:
        pos = base.find(target_prefix)
        before = base[:pos].rstrip()
        return f"{before}\n\n{section}" if before else section

    return f"{base}\n\n{section}"


def merge_e2e_section(
    existing_content: str,
    report: E2ERunReport,
    *,
    max_chars: int = DISCORD_MESSAGE_LIMIT,
) -> str:
    """Merge the E2E report into an existing review comment while staying within ``max_chars``."""
    full_section = format_e2e_section(report, compact=False)
    merged = _replace_or_append_section(existing_content, full_section, report.pr_number)
    if discord_length(merged) <= max_chars:
        return merged

    compact_section = format_e2e_section(report, compact=True)
    merged = _replace_or_append_section(existing_content, compact_section, report.pr_number)
    if discord_length(merged) <= max_chars:
        return merged

    ultra_section = _format_ultra_compact_section(report)
    merged = _replace_or_append_section(existing_content, ultra_section, report.pr_number)
    if discord_length(merged) <= max_chars:
        return merged

    # Preserve the existing review body and trim only the appended E2E note if near 2000 chars.
    base = _replace_or_append_section(existing_content, "", report.pr_number).rstrip()
    room = max_chars - discord_length(base) - 2
    if room >= 24:
        trimmed = ultra_section[: max(1, room - 3)].rstrip() + "..."
        candidate = f"{base}\n\n{trimmed}" if base else trimmed
        while discord_length(candidate) > max_chars and len(trimmed) > 4:
            trimmed = trimmed[:-4].rstrip() + "..."
            candidate = f"{base}\n\n{trimmed}" if base else trimmed
        return candidate
    return base[:max_chars]


def update_review_comment_with_e2e(
    thread_id: str,
    message_id: str,
    token: str,
    report: E2ERunReport,
    *,
    existing_content: str | None = None,
    fetch_fn: Callable[[str, str, str], dict] | None = None,
    edit_fn: Callable[..., dict] | None = None,
) -> str:
    """Edit Aria's existing review message in place to include the E2E section.

    Never posts a second Discord message. Serialized per ``(thread_id, message_id)``
    so concurrent E2E runs on a multi-PR consolidated review cannot overwrite each other.
    """
    fetcher = fetch_fn or fetch_message
    editor = edit_fn or edit_message
    lock = _message_edit_lock(thread_id, message_id)
    with lock:
        base_content = existing_content
        if base_content is None:
            try:
                fetched = fetcher(thread_id, message_id, token)
                base_content = str(fetched.get("content") or "") if isinstance(fetched, dict) else ""
            except Exception as error:
                logging.warning(
                    "Could not fetch existing review message %s in thread %s before E2E edit: %s",
                    message_id,
                    thread_id,
                    error,
                )
                return ""
        merged = merge_e2e_section(base_content, report)
        editor(thread_id, message_id, token, merged)
        return merged


__all__ = [
    "E2ECheckResult",
    "E2EControlResult",
    "E2ERunReport",
    "estimate_sandbox_cost_usd",
    "format_before_after",
    "format_e2e_section",
    "merge_e2e_section",
    "sanitize_sandbox_text",
    "summarize_checks",
    "update_review_comment_with_e2e",
]
