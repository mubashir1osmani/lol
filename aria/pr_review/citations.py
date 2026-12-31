"""Code citations for PR review findings, and the verdict-aware contributor reply.

Every contributor-facing finding points at a changed line through a GitHub PR diff
link: ``https://github.com/{repo}/pull/{n}/changes#diff-{sha256(path)}R{line}``
(``L{line}`` for a deleted line). Citations are validated against the PR's own
patch hunks so a broken link is never posted.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field

_HUNK_RE = re.compile(r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@")
SIDE_RIGHT = "RIGHT"
SIDE_LEFT = "LEFT"

_INCOMPLETE_NOTE_RE = re.compile(
    r"(?i)(?:\b(?:cut\s+short|not\s+a\s+full\s+review|ran\s+out\s+of\s+(?:steps|budget|time)|"
    r"step\s+and\s+cost\s+limit|cost\s+limit|budget\s+(?:limit|cap)|incomplete\s+review|did\s+not\s+read\s+the\s+diffs?)\b|"
    r"\bunread_hunks:)"
)
_FIRST_PERSON_TRACE_RE = re.compile(
    r"(?i)\bI\s+(?:traced|checked|read|inspected|verified)\s+`?([A-Za-z0-9_./-]+\.(?:py|ts|tsx|js|jsx|json|ya?ml|toml|sql|prisma|sh|go|rs))`?"
)
_FILE_IN_TEXT_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_./-]*\.(?:py|ts|tsx|js|jsx|json|ya?ml|toml|sql|prisma|sh|go|rs)\b")
_BOT_STATUS_RE = re.compile(r"(?i)^([^\s:]+)\[bot\]\s+has\s+not\s+(?:reviewed|re-reviewed)")
_CI_APPROVAL_RE = re.compile(
    r"(?i)github\s+actions\s+awaiting\s+maintainer\s+approval|\baction_required\b|workflows?\s+(?:require|awaiting)"
)
_GATE_STATUS_RE = re.compile(
    r"(?i)^(?:github\s+actions|ci\b|checks?\b|[^\s:]+\[bot\]\s+has\s+not|mergeab|merge\s+conflict|draft\b|"
    r"pr\s+is\s+(?:a\s+)?draft|couldn['’]t\s+read|no\s+github\s+actions)"
)

APPROVAL_PHRASES_RE = re.compile(
    r"(?i)\b(?:looks\s+good|lgtm|everything\s+looks|good\s+to\s+(?:go|merge)|ready\s+(?:to\s+merge|for\s+(?:a\s+)?maintainer)|"
    r"happy\s+to\s+pass\s+(?:this|it)\s+along|ship\s+it|approve[ds]?|"
    r"didn['’]t\s+spot\s+any\s+code\s+issues|no\s+code\s+issues|"
    r"(?:the\s+)?code(?:\s+change)?\s+looks\s+(?:good|correct|clean|fine))\b"
)


def diff_anchor(path: str) -> str:
    """GitHub's file anchor in the PR "Files changed" view: sha256 of the file path."""
    return hashlib.sha256((path or "").encode("utf-8")).hexdigest()


def pr_diff_link(repository: str, number: int, path: str, line: int, side: str = SIDE_RIGHT) -> str:
    marker = "L" if str(side).upper() == SIDE_LEFT else "R"
    return f"https://github.com/{repository}/pull/{int(number)}/changes#diff-{diff_anchor(path)}{marker}{int(line)}"


def hunk_line_sets(patch: str) -> tuple[set[int], set[int]]:
    """Return (right, left) line numbers covered by the patch's hunks.

    RIGHT is new-file lines (added + context), LEFT is old-file lines (deleted + context).
    """
    right: set[int] = set()
    left: set[int] = set()
    old_ln = new_ln = 0
    in_hunk = False
    for raw in (patch or "").splitlines():
        m = _HUNK_RE.match(raw)
        if m:
            old_ln, new_ln = int(m.group(1)), int(m.group(3))
            in_hunk = True
            continue
        if not in_hunk or raw.startswith(("+++", "---", "\\")):
            continue
        if raw.startswith("+"):
            right.add(new_ln)
            new_ln += 1
        elif raw.startswith("-"):
            left.add(old_ln)
            old_ln += 1
        else:
            right.add(new_ln)
            left.add(old_ln)
            new_ln += 1
            old_ln += 1
    return right, left


def compress_ranges(lines: set[int], *, limit: int = 40) -> str:
    """``{1,2,3,7}`` -> ``"1-3, 7"`` so the model can cite valid lines."""
    out: list[str] = []
    start = prev = None
    for n in sorted(lines):
        if start is None:
            start = prev = n
        elif n == prev + 1:
            prev = n
        else:
            out.append(f"{start}-{prev}" if prev != start else f"{start}")
            start = prev = n
    if start is not None:
        out.append(f"{start}-{prev}" if prev != start else f"{start}")
    shown = out[:limit]
    return ", ".join(shown) + (f", ... (+{len(out) - limit} more ranges)" if len(out) > limit else "")


def citable_lines(patch: str) -> dict[str, str]:
    right, left = hunk_line_sets(patch)
    return {"right": compress_ranges(right), "left": compress_ranges(left)}


def _diff_index(diff_files) -> dict[str, tuple[set[int], set[int]]]:
    index: dict[str, tuple[set[int], set[int]]] = {}
    for entry in diff_files or ():
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("filename") or entry.get("path") or "").strip()
        if not name:
            continue
        patch = entry.get("patch") if isinstance(entry.get("patch"), str) else ""
        index[name] = hunk_line_sets(patch)
    return index


def _as_line(raw) -> int | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw if raw > 0 else None
    if isinstance(raw, str) and raw.strip().isdigit():
        value = int(raw.strip())
        return value if value > 0 else None
    return None


def finding_text(item: dict) -> str:
    from aria.pr_review.reviews import _combine_reason_and_suggestion, _strip_severity_tag, clean_review_text

    text = str(item.get("text") or "").strip()
    if not text:
        reason = str(item.get("reason") or item.get("message") or item.get("issue") or "").strip()
        suggestion = str(item.get("suggestion") or item.get("fix") or "").strip()
        text = _combine_reason_and_suggestion(reason, suggestion)
    return _strip_severity_tag(clean_review_text(text, limit=360))


@dataclass
class CitationResult:
    cited: list[dict] = field(default_factory=list)
    uncited: list[dict] = field(default_factory=list)
    problems: list[dict] = field(default_factory=list)


def cite_findings(findings, *, repository: str, number: int, diff_files, strict: bool = True) -> CitationResult:
    """Attach a validated PR diff link to each finding.

    A finding is cited when its ``path`` is in the PR and ``line`` sits inside a hunk
    on the requested side (RIGHT by default, LEFT for deletions; RIGHT falls back
    to LEFT when only the old side matches). Maintainer judgment calls
    (``maintainer_call``) may cite a path or folder without a line. Everything else
    lands in ``problems`` and, unless the path is in the PR, is dropped.
    """
    index = _diff_index(diff_files)
    have_diff = bool(index)
    result = CitationResult()
    for idx, item in enumerate(findings or ()):
        if not isinstance(item, dict):
            continue
        text = finding_text(item)
        if not text:
            result.problems.append({"index": idx, "reason": "finding has no explanation text"})
            continue
        path = str(item.get("path") or item.get("file") or "").strip()
        line = _as_line(item.get("line"))
        side = SIDE_LEFT if str(item.get("side") or "").strip().upper() in {"LEFT", "L", "OLD", "BASE"} else SIDE_RIGHT
        maintainer_call = bool(item.get("maintainer_call"))
        base = {
            "index": idx,
            "path": path,
            "line": line,
            "side": side,
            "text": text,
            "maintainer_call": maintainer_call,
            "severity": item.get("severity"),
            "kind": item.get("kind"),
            "failure_mode": item.get("failure_mode"),
        }
        if path and line is not None and path in index:
            right, left = index[path]
            chosen = None
            if side == SIDE_RIGHT and line in right:
                chosen = SIDE_RIGHT
            elif side == SIDE_LEFT and line in left:
                chosen = SIDE_LEFT
            elif side == SIDE_RIGHT and line in left and line not in right:
                chosen = SIDE_LEFT
            if chosen:
                result.cited.append({**base, "side": chosen, "link": pr_diff_link(repository, number, path, line, chosen)})
                continue
            problem = f"{path}:{line} ({side}) is not inside a changed hunk; valid RIGHT lines: {compress_ranges(right, limit=12)}"
            result.problems.append({"index": idx, "path": path, "line": line, "reason": problem})
            logging.warning("Review citation downgraded to an unlinked file note for #%s: %s", number, problem)
            result.uncited.append({**base, "line": None, "downgraded": True})
            continue
        if path and path not in index and have_diff:
            in_pr_folder = any(name.startswith(path.rstrip("/") + "/") for name in index)
            if maintainer_call and in_pr_folder:
                result.uncited.append({**base, "line": None})
                continue
            reason = f"{path} is not a file in this PR"
            result.problems.append({"index": idx, "path": path, "line": line, "reason": reason})
            logging.warning("Review citation dropped for #%s: %s", number, reason)
            continue
        if maintainer_call:
            result.uncited.append({**base, "line": None})
            continue
        reason = "finding needs path and a changed line number" if have_diff else "no diff data to verify the citation"
        result.problems.append({"index": idx, "path": path, "line": line, "reason": reason})
        if not strict or not have_diff:
            result.uncited.append({**base, "line": None})
    return result


def is_gate_status(text: str) -> bool:
    cleaned = (text or "").strip()
    return bool(cleaned) and bool(_GATE_STATUS_RE.search(cleaned) or _CI_APPROVAL_RE.search(cleaned))


def review_incomplete_from(notes, *, forced_final_turn: bool = False, budget_exceeded: bool = False) -> bool:
    if budget_exceeded:
        return True
    return any(_INCOMPLETE_NOTE_RE.search(str(n or "")) for n in notes or ())


def _is_code_path(path: str) -> bool:
    p = str(path or "")
    return bool(p) and not p.startswith(("tests/", "docs/")) and "/tests/" not in p and not p.endswith((".md", ".mdx"))


def reviewed_files_from(diff_files, *, read_paths=()) -> list[str]:
    """Code files the review actually read, in PR order, for a neutral "I focused on" line."""
    read = [str(p) for p in read_paths or () if str(p or "").strip()]
    if not read:
        return []
    pr_files = [
        str(e.get("filename") or e.get("path") or "")
        for e in diff_files or ()
        if isinstance(e, dict) and (e.get("filename") or e.get("path"))
    ]
    read_set = set(read)
    ordered = [p for p in pr_files if p in read_set] + [p for p in read if p not in pr_files]
    code = [p for p in ordered if _is_code_path(p)]
    return (code or ordered)[:6]


# Contributor replies never talk about the review's own limits or hand work to a maintainer.
_REVIEW_LIMIT_LANGUAGE_RE = re.compile(
    r"(?i)\b(?:review\s+budget|ran\s+out\s+of|out\s+of\s+(?:review\s+)?(?:budget|steps|time)|cut\s+short|by\s+hand|"
    r"step\s+limit|turn\s+limit|cost\s+limit|budget\s+(?:limit|cap)|full\s+pass|didn['’]t\s+get\s+through|"
    r"(?:a\s+)?maintainer\s+should\s+(?:also\s+)?read)\b"
)


def mentions_review_limits(text: str) -> bool:
    return bool(_REVIEW_LIMIT_LANGUAGE_RE.search(text or ""))


def _waiting_on(gate_reasons) -> str:
    """Internal CI/workflow/merge-conflict/bot gates stay out of contributor replies."""
    del gate_reasons
    return ""


def _code_list(paths) -> str:
    shown = [f"`{p}`" for p in list(paths)[:4]]
    if not shown:
        return ""
    if len(shown) == 1:
        return shown[0]
    return ", ".join(shown[:-1]) + " and " + shown[-1]


def render_finding_bullet(item: dict) -> str:
    text = str(item.get("text") or "").strip().rstrip()
    if item.get("maintainer_call") and "maintainer" not in text.lower():
        text = f"{text.rstrip('.')}, but I'd let a maintainer make the call."
    path = str(item.get("path") or "").strip()
    line = item.get("line")
    link = item.get("link")
    if link:
        if path and isinstance(line, int) and line > 0:
            return f"- [{path}:{line}]({link}) {text}"
        if path:
            return f"- [{path}]({link}) {text}"
        return f"- {link} {text}"
    if path and isinstance(line, int) and line > 0:
        # Only reachable when there was no diff to validate against (no link possible).
        return f"- {path}:{line}: {text}"
    if path and path not in text:
        return f"- {path}: {text}"
    return f"- {text}"


def _actionable_other(items) -> list[str]:
    """Non-code bullets a contributor can act on (e.g. stray .md files).

    CI, workflow-approval, merge-conflict, and bot-status items stay out of contributor replies
    when they are uncited status notes; cited ``path:line`` findings are always preserved.
    """
    from aria.pr_review.reviews import (
        _has_path_line_citation,
        _is_actions_approval_bullet,
        _is_internal_status_bullet,
        _is_non_code_gate_status_note,
        is_reviewer_note_text,
    )

    out: list[str] = []
    for raw in items or ():
        text = str(raw or "").strip()
        if not text or is_reviewer_note_text(text):
            continue
        if not _has_path_line_citation(text):
            if (
                _is_actions_approval_bullet(text)
                or _is_internal_status_bullet(text)
                or _is_non_code_gate_status_note(text)
                or _BOT_STATUS_RE.search(text)
            ):
                continue
        if text not in out:
            out.append(text)
    return out


_FULL_APPROVAL_RE = re.compile(
    r"(?i)\b(?:"
    r"everything\s+looks\s+(?:good|great|clean|fine)"
    r"|all\s+looks\s+(?:good|great|clean)"
    r"|happy\s+to\s+pass\s+this\s+along"
    r"|ready\s+for\s+(?:a\s+)?maintainer"
    r"|good\s+to\s+merge|ship\s+it|lgtm"
    r")\b"
)


def _has_code_grounded_findings(reply: dict) -> bool:
    """True when ``reply`` carries at least one code- or file-grounded finding (not gate status only)."""
    for item in reply.get("findings") or ():
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or item.get("reason") or "").strip()
        if text and not is_gate_status(text):
            return True
    for bullet in reply.get("other_bullets") or ():
        text = str(bullet or "").strip()
        if text and not is_gate_status(text):
            return True
    return False


def _checked_files_prefix(checked_files: list[str]) -> str:
    """Short clause naming files actually read by the reviewer for looks-good replies."""
    from aria.pr_review.reviews import _is_test_path

    clean = list(dict.fromkeys(str(p).strip() for p in (checked_files or ()) if str(p).strip()))
    if not clean:
        return ""
    non_test = [p for p in clean if not _is_test_path(p)]
    chosen = (non_test or clean)[:3]
    names = list(dict.fromkeys(f"`{p.rsplit('/', 1)[-1]}`" for p in chosen))
    if len(names) == 1:
        return f"I checked {names[0]} and "
    if len(names) == 2:
        return f"I checked {names[0]} and {names[1]} and "
    return f"I checked {', '.join(names[:-1])}, and {names[-1]} and "


def ensure_finding_links(text: str, findings: list[dict] | tuple[dict, ...]) -> str:
    """Upgrade plain ``path:line`` mentions to markdown diff links when a verified link exists."""
    updated = text or ""
    for item in findings or ():
        if not isinstance(item, dict):
            continue
        link = str(item.get("link") or "").strip()
        path = str(item.get("path") or "").strip()
        line = item.get("line")
        if not (link and path and isinstance(line, int) and line > 0):
            continue
        if link in updated:
            continue
        target = f"{path}:{line}"
        pattern = re.compile(
            rf"(?<!\[)`?{re.escape(target)}`?(?!\]\()",
        )
        if pattern.search(updated):
            updated = pattern.sub(f"[{target}]({link})", updated, count=1)
    return updated


def _line_has_concrete_fix(line: str, *, link: str = "", path: str = "") -> bool:
    """True when a line citing a finding also carries concrete explanation/fix prose."""
    stripped = re.sub(r"\[[^\]]*\]\([^)]+\)", " ", line or "")
    if link:
        stripped = stripped.replace(link, " ")
    if path:
        stripped = re.sub(rf"`?{re.escape(path)}(?::\d+)?`?", " ", stripped)
    stripped = re.sub(r"^\s*[-*•]+\s*", "", stripped)
    stripped = re.sub(r"[^A-Za-z0-9]+", " ", stripped).strip()
    return len(stripped) >= 8


def _finding_present_with_fix(text: str, item: dict) -> bool:
    """True when ``item``'s link or file:line (and concrete fix prose) survives in ``text``."""
    body = text or ""
    link = str(item.get("link") or "").strip()
    path = str(item.get("path") or "").strip()
    line = item.get("line")
    if link:
        if link not in body:
            return False
        for ln in body.splitlines():
            if link in ln and _line_has_concrete_fix(ln, link=link, path=path):
                return True
        return False
    if path and isinstance(line, int) and line > 0:
        token = f"{path}:{line}"
        if token in body:
            for ln in body.splitlines():
                if token in ln and _line_has_concrete_fix(ln, path=path):
                    return True
            return False
    if path:
        bare = path.rstrip("/")
        if path in body or (bare and bare in body):
            for ln in body.splitlines():
                if (path in ln or (bare and bare in ln)) and _line_has_concrete_fix(ln, path=path):
                    return True
            return False
        return False
    snippet = str(item.get("text") or "").strip()[:32].lower()
    return bool(snippet and snippet in body.lower())


def append_missing_findings(text: str, reply: dict) -> str:
    """Preserve a model-drafted reply while appending any finding or .md item the draft dropped."""
    from aria.pr_review.reviews import (
        MAX_BULLET_CHARS,
        _extract_md_path_from_bullet,
        clean_review_text,
    )

    findings = [f for f in reply.get("findings") or () if isinstance(f, dict) and finding_text(f)]
    updated = ensure_finding_links(text or "", findings)
    missing: list[str] = []

    for item in findings[:6]:
        if not _finding_present_with_fix(updated, item):
            missing.append(render_finding_bullet(item))

    if not reply.get("is_staff_author"):
        for other_bullet in reply.get("other_bullets") or ():
            raw_other = str(other_bullet or "").strip()
            if not raw_other:
                continue
            md_path = _extract_md_path_from_bullet(raw_other)
            if md_path and md_path != ".md":
                filename = md_path.rsplit("/", 1)[-1]
                if md_path not in updated and filename not in updated:
                    cleaned = clean_review_text(raw_other, limit=MAX_BULLET_CHARS).replace("**", "").strip()
                    missing.append(f"- {cleaned}" if cleaned else f"- Please remove `{md_path}` from the PR.")

    if not missing:
        return updated

    lines = updated.splitlines()
    last_bullet = -1
    for idx, line in enumerate(lines):
        if re.match(r"^\s*-\s+\S", line):
            last_bullet = idx
    if last_bullet >= 0:
        combined = lines[: last_bullet + 1] + missing + lines[last_bullet + 1 :]
        return "\n".join(combined).strip()
    return f"{updated.rstrip()}\n\n" + "\n".join(missing)


def _has_verdict_driving_findings(reply: dict) -> bool:
    """True when ``reply`` carries at least one verdict-driving finding (bug/blocker) or actionable other bullet."""
    from aria.pr_review.reviews import is_verdict_driving_finding

    for item in reply.get("findings") or ():
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or item.get("reason") or "").strip()
        if text and not is_gate_status(text) and is_verdict_driving_finding(item):
            return True
    for bullet in reply.get("other_bullets") or ():
        text = str(bullet or "").strip()
        if text and not is_gate_status(text):
            return True
    return False


def _reply_pr_lifecycle(reply: dict, combined_notes: list[str]) -> tuple[bool, bool, bool]:
    """Return ``(merged, closed_unmerged, is_draft)`` from structured fields first, then status notes."""
    pr_state = str(reply.get("pr_state") or "").strip().lower()
    merged = (
        bool(reply.get("merged"))
        or pr_state == "merged"
        or any("already merged" in n.lower() for n in combined_notes)
    )
    closed = (not merged) and (
        pr_state == "closed_unmerged"
        or any("pr is closed" in n.lower() or "already closed" in n.lower() for n in combined_notes)
    )
    is_draft = any("draft" in n.lower() for n in combined_notes)
    return merged, closed, is_draft


def render_minimal_neutral_reply(reply: dict) -> str:
    """Minimal neutral last-resort fallback when no usable model draft is available.

    Never emits any old canned phrasing. Preserves verdict agreement, natural
    status notes (merged, closed, draft, pending checks), and every finding bullet.
    """
    from aria.pr_review.reviews import (
        VERDICT_LOOKS_GOOD,
        _format_looks_good_status_reply,
        normalize_verdict,
        render_review,
    )

    raw_verdict = str(reply.get("verdict") or "").strip().lower()
    verdict = "incomplete" if raw_verdict == "incomplete" else (normalize_verdict(raw_verdict) or "")
    code_verdict = normalize_verdict(reply.get("code_verdict")) or ""
    findings = [f for f in reply.get("findings") or () if isinstance(f, dict) and f.get("text")]
    gate_reasons = [str(r) for r in reply.get("gate_reasons") or () if str(r).strip()]
    status_notes = [str(n) for n in reply.get("status_notes") or () if str(n).strip()]
    incomplete = bool(reply.get("review_incomplete")) or verdict == "incomplete"
    reviewed_files = [str(p) for p in reply.get("reviewed_files") or () if str(p).strip()]
    checked_files = [str(p) for p in reply.get("checked") or () if str(p).strip()]
    other = [str(b) for b in reply.get("other_bullets") or () if str(b).strip()]
    all_notes = status_notes or gate_reasons
    combined_notes = status_notes + gate_reasons
    merged, closed, is_draft = _reply_pr_lifecycle(reply, combined_notes)
    has_blocking = _has_verdict_driving_findings(reply)

    gate_actionable = [
        b for b in _actionable_other(gate_reasons)
        if "still a draft" not in b.lower()
    ]
    if findings:
        bullet_lines = [render_finding_bullet(f) for f in findings[:6]]
        extra_bullets = [f"- {b}" for b in _actionable_other(other + gate_actionable) if b not in "\n".join(bullet_lines)][:4]
        all_bullets = bullet_lines + extra_bullets
        if verdict == VERDICT_LOOKS_GOOD and not incomplete and not has_blocking and not extra_bullets:
            if merged or closed or all_notes:
                header = _format_looks_good_status_reply(all_notes, checked_prefix=_checked_files_prefix(checked_files))
            else:
                header = "Thanks for the PR. The changes look good."
            return "\n".join([header, "", *all_bullets])
        if merged:
            header = "Thanks for the PR. Since this PR is already merged, please consider these in a follow-up PR:"
        elif closed:
            header = "Thanks for the PR. Since this PR is closed, here are notes if you reopen it or open a new PR:"
        else:
            header = "Thanks for the PR. Please take a look at the following:"
        return "\n".join([header, "", *all_bullets])

    if incomplete:
        files = _code_list(reviewed_files or checked_files)
        unread_list = [str(f) for f in (reply.get("unread_files") or ()) if str(f).strip()]
        unread = _code_list(unread_list)
        need_verb = "still needs" if len(unread_list) == 1 else "still need"
        waiting = _waiting_on(all_notes)
        if files and unread and waiting:
            return (
                f"Thanks for the PR. I reviewed {files}, and {unread} {need_verb} a closer look "
                f"before sign-off (still waiting on {waiting})."
            )
        if files and unread:
            return f"Thanks for the PR. I reviewed {files}, and {unread} {need_verb} a closer look before sign-off."
        if unread and waiting:
            return f"Thanks for the PR. {unread} {need_verb} a closer look before sign-off (still waiting on {waiting})."
        if unread:
            return f"Thanks for the PR. {unread} {need_verb} a closer look before sign-off."
        if files and waiting:
            return f"Thanks for the PR. I reviewed {files}, and this needs a follow-up pass (still waiting on {waiting})."
        if files:
            return f"Thanks for the PR. I reviewed {files}, and this needs a follow-up pass."
        if waiting:
            return f"Thanks for the PR. This needs a follow-up pass (still waiting on {waiting})."
        return "Thanks for the PR. This needs a follow-up pass."

    if other:
        praise_for_render = str(reply.get("praise") or "") if verdict == VERDICT_LOOKS_GOOD else ""
        rendered = render_review(
            verdict or "needs work",
            other + gate_actionable,
            praise=praise_for_render,
            status_notes=all_notes,
            is_staff_author=bool(reply.get("is_staff_author")),
        )
        if verdict == VERDICT_LOOKS_GOOD or not APPROVAL_PHRASES_RE.search(rendered):
            return rendered

    checked_prefix = _checked_files_prefix(checked_files)
    if verdict == VERDICT_LOOKS_GOOD and not gate_reasons and not status_notes:
        if checked_prefix:
            return f"Thanks for the PR. {checked_prefix}the changes look good."
        return "Thanks for the PR. The changes look good."

    if verdict == VERDICT_LOOKS_GOOD:
        return _format_looks_good_status_reply(all_notes, checked_prefix=checked_prefix)

    if code_verdict == VERDICT_LOOKS_GOOD:
        if merged or closed:
            return _format_looks_good_status_reply(all_notes, checked_prefix=checked_prefix)
        if gate_actionable:
            bullets = "\n".join(f"- {b}" for b in gate_actionable[:4])
            text = "Thanks for the PR. The code looks fine, though these checks still need attention:\n\n" + bullets
            waiting = _waiting_on([r for r in gate_reasons if r not in gate_actionable])
            if waiting:
                text += f"\n\nStill waiting on {waiting}."
            return text
        waiting = _waiting_on(all_notes)
        if is_draft and waiting:
            return f"Thanks for the PR. The code looks fine; noting it is still a draft and waiting on {waiting}."
        if is_draft:
            return "Thanks for the PR. The code looks fine; noting it is still a draft."
        if waiting:
            return f"Thanks for the PR. The code looks fine; still waiting on {waiting}."
        return "Thanks for the PR. The code looks fine."

    if is_draft:
        return "Thanks for the PR. Noting this PR is still a draft; tag me when it is ready for review."
    if merged:
        return "Thanks for the PR. Noting this PR is already merged."
    if closed:
        return "Thanks for the PR. Noting this PR is closed."
    return "Thanks for the PR. This needs a follow-up pass."


def _try_use_model_draft(draft: str, reply: dict) -> tuple[str | None, str]:
    """Sanitize a model draft, append any dropped findings, and validate against reply rules."""
    from aria.pr_review.reviews import (
        _BOLD_VERDICT_LABEL_RE,
        _extract_matched_phrases,
        _format_problem_with_phrases,
        sanitize_contributor_reply,
    )

    bold_labels = _extract_matched_phrases(_BOLD_VERDICT_LABEL_RE, draft)
    if bold_labels:
        return None, _format_problem_with_phrases("contains verdict label or severity tag", bold_labels)
    cleaned = sanitize_contributor_reply(draft, multi_pr=False)
    if not cleaned:
        return None, "empty draft"
    repaired = append_missing_findings(cleaned, reply)
    ok, problem = reply_matches_verdict(repaired, reply)
    if ok:
        return repaired, ""
    return None, problem


def _try_repair_model_draft(draft: str, reply: dict, initial_problem: str) -> str | None:
    """Deterministically drop only sentence(s) containing flagged phrases and re-validate."""
    from aria.pr_review.reviews import (
        _has_substantive_draft_content,
        drop_sentences_with_phrases,
        extract_flagged_phrases,
        sanitize_contributor_reply,
    )

    raw_current = draft
    current = sanitize_contributor_reply(draft, multi_pr=False)
    problem = initial_problem
    for _ in range(3):
        phrases = extract_flagged_phrases(problem)
        if not phrases:
            return None
        if any("**" in p for p in phrases):
            repaired_raw = drop_sentences_with_phrases(raw_current, phrases)
            repaired_prose = sanitize_contributor_reply(repaired_raw, multi_pr=False)
            raw_current = repaired_raw
        else:
            repaired_prose = drop_sentences_with_phrases(current, phrases)
        if repaired_prose == current or not _has_substantive_draft_content(repaired_prose):
            return None
        current = repaired_prose
        usable, problem = _try_use_model_draft(current, reply)
        if usable is not None:
            return usable
    return None


def render_verdict_reply(reply: dict, *, legacy_bullets=None, draft_fn=None) -> str:
    """Contributor-facing reply sourced from the model's own draft.

    - Uses ``reply['reply_text']`` / ``reply['draft']`` when valid (appending any
      dropped finding rather than discarding the model's reply).
    - If missing or unusable and ``draft_fn`` is provided, drafts and retries once.
    - Before falling back to the minimal neutral reply, attempts a deterministic
      repair that drops only the sentence(s) containing the flagged phrase(s) and
      re-validates.
    - Only if drafting is unavailable or both attempts and repair fail does it return
      the minimal neutral fallback (never any old canned wording).
    """
    raw_draft = str(reply.get("reply_text") or reply.get("draft") or "").strip()
    last_problem = ""
    failed_candidates: list[tuple[str, str]] = []
    if raw_draft:
        usable, last_problem = _try_use_model_draft(raw_draft, reply)
        if usable is not None:
            return usable
        failed_candidates.append((raw_draft, last_problem))

    if draft_fn is not None:
        attempts = 1 if raw_draft else 2
        for attempt in range(attempts):
            try:
                generated = draft_fn(reply, last_problem if (raw_draft or attempt > 0) else "")
            except Exception:
                generated = ""
            if isinstance(generated, str) and generated.strip():
                usable, last_problem = _try_use_model_draft(generated, reply)
                if usable is not None:
                    return usable
                failed_candidates.append((generated, last_problem))
            else:
                last_problem = "empty draft"

    for failed_draft, failed_problem in reversed(failed_candidates):
        repaired = _try_repair_model_draft(failed_draft, reply, failed_problem)
        if repaired is not None:
            logging.info(
                "Repaired model draft for #%s by dropping flagged sentence(s) (%s)",
                reply.get("number") or "?",
                failed_problem,
            )
            return repaired

    if failed_candidates:
        logging.warning(
            "Replacing model draft (%d chars, verdict=%s, pr=#%s) with minimal neutral fallback (%s)",
            len(failed_candidates[-1][0]),
            str(reply.get("verdict") or ""),
            reply.get("number") or "?",
            last_problem,
        )

    return render_minimal_neutral_reply(reply)


def reply_matches_verdict(
    text: str,
    reply: dict,
    *,
    multi_pr: bool = False,
    check_thank_you: bool = True,
) -> tuple[bool, str]:
    """Self-check for a contributor reply: verdict tone, prose rules, and no dropped findings."""
    from aria.pr_review.reviews import (
        VERDICT_BELOW_STANDARDS,
        VERDICT_LOOKS_GOOD,
        VERDICT_NEEDS_WORK,
        _HARSH_MD_RE,
        _MERGE_CONFLICT_CLAIM_RE,
        _MERGED_CLOSED_MISSTATE_RE,
        _NEEDS_WORK_PRAISE_RE,
        _extract_matched_phrases,
        _extract_md_path_from_bullet,
        _format_problem_with_phrases,
        check_contributor_prose_rules,
        normalize_verdict,
    )

    body = text or ""
    limit_matches = _extract_matched_phrases(_REVIEW_LIMIT_LANGUAGE_RE, body)
    if limit_matches:
        return False, _format_problem_with_phrases(
            "talks about review limits or hands files to a maintainer", limit_matches,
        )
    verdict = normalize_verdict(reply.get("verdict")) or ""
    code_verdict = normalize_verdict(reply.get("code_verdict")) or ""
    incomplete = bool(reply.get("review_incomplete")) or str(reply.get("verdict") or "").strip().lower() == "incomplete"
    has_code_findings = _has_code_grounded_findings(reply)
    has_blocking_findings = _has_verdict_driving_findings(reply)
    combined_notes = [str(n) for n in (list(reply.get("status_notes") or ()) + list(reply.get("gate_reasons") or ())) if str(n).strip()]
    has_status_notes = bool(combined_notes)
    merged, closed, _is_draft = _reply_pr_lifecycle(reply, combined_notes)
    approved = verdict == VERDICT_LOOKS_GOOD and not incomplete and not has_blocking_findings and not has_status_notes
    looks_good_with_status = (
        verdict == VERDICT_LOOKS_GOOD
        and not incomplete
        and not has_blocking_findings
        and has_status_notes
    )
    code_clean_gate_only = (
        code_verdict == VERDICT_LOOKS_GOOD
        and not incomplete
        and not has_blocking_findings
        and has_status_notes
    )
    if approved:
        pass
    elif looks_good_with_status or code_clean_gate_only:
        full_approval_matches = _extract_matched_phrases(_FULL_APPROVAL_RE, body)
        if full_approval_matches:
            return False, _format_problem_with_phrases(
                "full approval tone when CI/bot gates are still blocking", full_approval_matches,
            )
    else:
        approval_matches = _extract_matched_phrases(APPROVAL_PHRASES_RE, body)
        if approval_matches:
            return False, _format_problem_with_phrases(
                "approval tone on a non-approved verdict", approval_matches,
            )
        praise_matches = _extract_matched_phrases(_NEEDS_WORK_PRAISE_RE, body)
        if praise_matches:
            return False, _format_problem_with_phrases(
                "includes praise next to a needs-work verdict", praise_matches,
            )
        if (
            verdict in {VERDICT_NEEDS_WORK, VERDICT_BELOW_STANDARDS}
            and not incomplete
            and not has_code_findings
        ):
            return False, "needs-work reply has no code-grounded findings"

    prose_ok, prose_problem = check_contributor_prose_rules(
        body,
        multi_pr=multi_pr,
        check_thank_you=check_thank_you,
        allow_partial_disclosure=incomplete,
    )
    if not prose_ok:
        return False, prose_problem

    if merged and not re.search(r"(?i)\b(?:merged|follow[- ]?up)\b", body):
        return False, "dropped merged status note"
    if merged:
        misstate_matches = _extract_matched_phrases(_MERGED_CLOSED_MISSTATE_RE, body)
        if misstate_matches:
            return False, _format_problem_with_phrases(
                "describes an already-merged PR as closed", misstate_matches,
            )
        conflict_matches = _extract_matched_phrases(_MERGE_CONFLICT_CLAIM_RE, body)
        if conflict_matches:
            return False, _format_problem_with_phrases(
                "claims merge conflicts on an already-merged PR", conflict_matches,
            )
    if closed and not merged:
        conflict_matches = _extract_matched_phrases(_MERGE_CONFLICT_CLAIM_RE, body)
        if conflict_matches:
            return False, _format_problem_with_phrases(
                "claims merge conflicts on a closed PR", conflict_matches,
            )
    if closed and not re.search(r"(?i)\bclosed\b", body):
        return False, "dropped closed status note"

    from aria.pr_review.reviews import check_clean_reply_conciseness, mentions_non_code_status_commentary

    if (
        (verdict == VERDICT_LOOKS_GOOD or code_verdict == VERDICT_LOOKS_GOOD)
        and not incomplete
        and not reply.get("findings")
        and not reply.get("other_bullets")
    ):
        concise_ok, concise_reason = check_clean_reply_conciseness(body)
        if not concise_ok:
            return False, concise_reason

    has_non_code_status, status_reason = mentions_non_code_status_commentary(body, reply=reply)
    if has_non_code_status:
        return False, status_reason

    known_read = {
        str(p).strip()
        for p in (list(reply.get("checked") or ()) + list(reply.get("reviewed_files") or ()))
        if str(p).strip()
    }
    if known_read:
        allowed_paths = set(known_read)
        for item in reply.get("findings") or ():
            if isinstance(item, dict) and item.get("path"):
                allowed_paths.add(str(item["path"]).strip())
        allowed_basenames = {p.rsplit("/", 1)[-1] for p in allowed_paths}
        for match in _FIRST_PERSON_TRACE_RE.finditer(body):
            claimed = match.group(1).strip()
            claimed_base = claimed.rsplit("/", 1)[-1]
            if claimed not in allowed_paths and claimed_base not in allowed_basenames:
                return False, f"claims to have checked unread file {claimed}"

    for item in reply.get("findings") or ():
        if not isinstance(item, dict):
            continue
        link = item.get("link")
        if link and link not in body:
            return False, f"dropped finding link for {item.get('path')}:{item.get('line')}"
        if not link and item.get("path") and str(item.get("path")) not in body:
            return False, f"dropped finding for {item.get('path')}"
        if finding_text(item) and not _finding_present_with_fix(body, item):
            return False, f"dropped concrete fix for {item.get('path')}:{item.get('line')}"
    for other_bullet in reply.get("other_bullets") or ():
        if reply.get("is_staff_author"):
            continue
        md_path = _extract_md_path_from_bullet(str(other_bullet or ""))
        if md_path and md_path != ".md":
            harsh_matches = _extract_matched_phrases(_HARSH_MD_RE, body)
            if harsh_matches:
                return False, _format_problem_with_phrases(
                    f"harsh wording on .md house rule for {md_path}", harsh_matches,
                )
            filename = md_path.rsplit("/", 1)[-1]
            if md_path not in body and filename not in body:
                return False, f"dropped .md house-rule finding for {md_path}"
    return True, ""
