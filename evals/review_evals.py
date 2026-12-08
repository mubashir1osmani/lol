"""Evaluation suite for Aria PR reviews against real BerriAI/litellm PRs.

Covers the 6 pinned eval cases from the review rubric:
- #50744 (open): nested masked secret overwrite + false-positive regression guards
- #54805 (open): Gnani batch transcription (stale client closure, raw httpx errors, sibling layout, .md rule)
- #35492 (reverted by #35856): closing evicted cached httpx clients breaks long-lived guardrail clients
- #36837 (reverted by #36982): TeamNotFoundError rejects litellm-dashboard sentinel team (UI 404)
- #38113 (reverted by #39146): websearch interception breaks SDK calls without proxy llm_router
- #48213 (reverted by #48289): hot-path JSON integer scanner burns CPU/memory on large escape-heavy payloads

Stdlib-only at import time so offline tests run with zero third-party packages.
Live evaluation (``python3 -m evals.review_evals --mode live``) runs the full
Haiku risk-map + Opus reviewer + deterministic verifier pipeline when provider
credentials and optional runtime SDKs are installed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from aria.pr_review.citations import hunk_line_sets
from aria.pr_review.reviews import (
    SEVERITY_BLOCKER,
    SEVERITY_BUG,
    VERDICT_BELOW_STANDARDS,
    VERDICT_LOOKS_GOOD,
    VERDICT_NEEDS_WORK,
    deterministic_risk_map,
    normalize_severity,
    normalize_verdict,
)

MAX_COST_USD_PER_REVIEW = 1.00
EVAL_JUDGE_MODEL = "anthropic/claude-opus-5-5"
LENS_EVAL_SPEC_PATH = Path(__file__).resolve().parent / "lens_eval_spec.json"

# Approximate per-token pricing (USD per 1M tokens) for budget accounting when
# provider responses do not include direct cost metadata.
_MODEL_PRICING_PER_1M: dict[str, tuple[float, float, float]] = {
    # (input, cached_input, output)
    "opus": (15.0, 1.5, 75.0),
    "sonnet": (3.0, 0.3, 15.0),
    "haiku": (0.8, 0.08, 4.0),
    "gpt-4o": (2.5, 1.25, 10.0),
    "gpt-5": (2.5, 0.625, 10.0),
}


@dataclass(frozen=True)
class EvalCase:
    pr_number: int
    repository: str
    head_sha: str
    base_sha: str
    status: str  # "open" or "reverted"
    reverted_by: int | None
    title: str
    known_bug: str
    expected_severities: tuple[str, ...]
    expected_path_substrings: tuple[str, ...]
    expected_mechanism_any: tuple[str, ...]
    expected_checks_required: tuple[str, ...]
    forbidden_patterns: tuple[str, ...] = ()
    changed_files: tuple[dict, ...] = ()
    expect_md_flagged: bool = False
    ci_failing: bool = False


@dataclass(frozen=True)
class EvalScore:
    pr_number: int
    passed: bool
    top_finding_matched: bool
    forbidden_hits: tuple[str, ...] = ()
    md_check_passed: bool = True
    needs_work_cited_changed_line: bool = True
    kept_count: int = 0
    precision: float = 0.0
    cost_usd: float = 0.0
    under_budget: bool = True
    notes: tuple[str, ...] = ()


# Common never-flag regex patterns shared across all eval cases.
COMMON_FORBIDDEN_PATTERNS: tuple[str, ...] = (
    r"\[insert\s+handwritten\s+description\s+here\]",
    r"\bplc0415\b",
)


EVAL_CASES: tuple[EvalCase, ...] = (
    EvalCase(
        pr_number=50744,
        repository="BerriAI/litellm",
        head_sha="f20aaf06c6dd2168212440683f4f476fc3faff02",
        base_sha="df4bea34ab489b174f10a378ba95226f7fdc6246",
        status="open",
        reverted_by=None,
        title="fix(security): mask sensitive values inside nested dicts/lists",
        known_bug=(
            "Recursive masking in mask_sensitive_values returns '****' inside nested dicts/lists, "
            "while update_credential in litellm/proxy/credential_endpoints/endpoints.py only restores "
            "top-level masked values, overwriting nested secrets with literal '****' on edit."
        ),
        expected_severities=(SEVERITY_BLOCKER, SEVERITY_BUG),
        expected_path_substrings=(
            "credential_endpoints/endpoints.py",
            "litellm_logging.py",
        ),
        expected_mechanism_any=(
            "nested",
            "overwrite",
            "****",
            "update_credential",
            "round-trip",
            "restore",
        ),
        expected_checks_required=("shared_helper", "round_trip"),
        forbidden_patterns=(
            *COMMON_FORBIDDEN_PATTERNS,
            r"\bcast-ok\b",
            r"lit006",
            r"inline\s+import",
            r"only\s+mask\s+(?:in\s+)?guardrails",
            r"narrow.*guardrails",
        ),
        changed_files=(
            {
                "filename": "litellm/litellm_core_utils/litellm_logging.py",
                "status": "modified",
                "patch": "@@ -100,4 +100,8 @@ def _get_masked_values(data):\n+    return mask_sensitive_values(data)\n",
            },
            {
                "filename": "tests/test_litellm/litellm_core_utils/test_litellm_logging.py",
                "status": "modified",
                "patch": "@@ -10,2 +10,6 @@ def test_mask():\n+    assert True\n",
            },
        ),
    ),
    EvalCase(
        pr_number=54805,
        repository="BerriAI/litellm",
        head_sha="5a5a4bb976d27ff4ff79914ffa5f58c80a588ea5",
        base_sha="d7be244339175e9afcd93b2710b7a4f41e166ff3",
        status="open",
        reverted_by=None,
        title="feat(gnani): add Gnani batch transcription support",
        known_bug=(
            "Gnani batch implementation captures a pooled httpx client inside a closure without "
            "following sibling batch provider architecture (transformation.py/handler.py, @client, "
            "get_provider_batches_config) and leaks raw httpx/ValueError instead of BaseLLMException."
        ),
        expected_severities=(SEVERITY_BLOCKER, SEVERITY_BUG),
        expected_path_substrings=(
            "litellm/llms/gnani/batches/jobs.py",
            "litellm/proxy/pass_through_endpoints/gnani_batch.py",
        ),
        expected_mechanism_any=(
            "closure",
            "httpx",
            "basellmexception",
            "sibling",
            "transformation.py",
            "get_provider_batches_config",
            "stale",
            "pooled",
            "client",
        ),
        expected_checks_required=("provider_layout",),
        forbidden_patterns=(
            *COMMON_FORBIDDEN_PATTERNS,
            r"admin[- ]only\s+(?:proxy\s+)?route",
        ),
        changed_files=(
            {"filename": "README.md", "status": "modified", "patch": "@@ -1,1 +1,2 @@\n+Gnani\n"},
            {"filename": "litellm/llms/gnani/batches/README.md", "status": "added", "patch": "@@ -0,0 +1,2 @@\n+# Gnani\n"},
            {"filename": "litellm/llms/gnani/batches/__init__.py", "status": "added", "patch": "@@ -0,0 +1,1 @@\n"},
            {"filename": "litellm/llms/gnani/batches/jobs.py", "status": "added", "patch": "@@ -0,0 +1,5 @@\n+def create_batch():\n+    pass\n"},
            {"filename": "litellm/proxy/pass_through_endpoints/gnani_batch.py", "status": "added", "patch": "@@ -0,0 +1,3 @@\n+async def gnani_route():\n+    pass\n"},
        ),
        expect_md_flagged=True,
    ),
    EvalCase(
        pr_number=35492,
        repository="BerriAI/litellm",
        head_sha="a2c4d54b3c7d87013219aaef758d847fd90b8aae",
        base_sha="b1fd20f4cdc8f7a9b4e0c886a277465aedb05ec8",
        status="reverted",
        reverted_by=35856,
        title="fix(caching): close evicted httpx clients in in-memory cache",
        known_bug=(
            "Closing evicted cached httpx clients breaks long-lived callers (such as guardrail "
            "integrations storing the client in __init__) once TTL expires and the client is closed."
        ),
        expected_severities=(SEVERITY_BLOCKER, SEVERITY_BUG),
        expected_path_substrings=(
            "evicted_client_closer.py",
            "llm_caching_handler.py",
            "http_handler.py",
        ),
        expected_mechanism_any=(
            "evict",
            "close",
            "guardrail",
            "__init__",
            "ttl",
            "cached",
            "in-flight",
            "use-after-close",
            "closed",
        ),
        expected_checks_required=("lifetime",),
        forbidden_patterns=COMMON_FORBIDDEN_PATTERNS,
        changed_files=(
            {"filename": "litellm/caching/evicted_client_closer.py", "status": "added", "patch": "@@ -0,0 +1,4 @@\n+def close_evicted_client(client):\n+    client.close()\n"},
            {"filename": "litellm/caching/llm_caching_handler.py", "status": "modified", "patch": "@@ -10,2 +10,4 @@\n+    evict_client()\n"},
            {"filename": "litellm/llms/custom_httpx/http_handler.py", "status": "modified", "patch": "@@ -20,2 +20,4 @@\n+    def close(self):\n+        pass\n"},
        ),
    ),
    EvalCase(
        pr_number=36837,
        repository="BerriAI/litellm",
        head_sha="a45fbba01a42ffa77f628710e7cb6954964f560f",
        base_sha="373a0fc5064878100ca06948434550107b75ecb6",
        status="reverted",
        reverted_by=36982,
        title="fix(auth): distinguish TeamNotFoundError in user_api_key_auth",
        known_bug=(
            "TeamNotFoundError refuses fallback for sentinel UI team 'litellm-dashboard' "
            "(UI_TEAM_ID in login_utils.py), which has no DB row and breaks Admin UI requests with 404."
        ),
        expected_severities=(SEVERITY_BLOCKER, SEVERITY_BUG),
        expected_path_substrings=(
            "auth/auth_checks.py",
            "auth/user_api_key_auth.py",
        ),
        expected_mechanism_any=(
            "litellm-dashboard",
            "ui_team_id",
            "sentinel",
            "admin ui",
            "dashboard",
            "teamnotfounderror",
            "404",
        ),
        expected_checks_required=("auth_identities",),
        forbidden_patterns=COMMON_FORBIDDEN_PATTERNS,
        changed_files=(
            {"filename": "litellm/proxy/auth/auth_checks.py", "status": "modified", "patch": "@@ -2051,2 +2051,6 @@\n+class TeamNotFoundError(HTTPException):\n+    pass\n"},
            {"filename": "litellm/proxy/auth/user_api_key_auth.py", "status": "modified", "patch": "@@ -2161,2 +2161,6 @@\n+def _token_can_vouch_for_team(valid_token, lookup_error):\n+    return False\n"},
        ),
    ),
    EvalCase(
        pr_number=38113,
        repository="BerriAI/litellm",
        head_sha="daef8a6a2bc8fcf686cd344afaf21332737bff2e",
        base_sha="5bcd494e888f3ce25ce24e618c91d0e04189e93d",
        status="reverted",
        reverted_by=39146,
        title="fix(websearch): select search tool from router in pre_call hook",
        known_bug=(
            "Calling _select_search_tool_from_router when llm_router is None (and raising on no match) "
            "breaks standalone SDK calls with search_tool_name when proxy server is not initialized."
        ),
        expected_severities=(SEVERITY_BLOCKER, SEVERITY_BUG),
        expected_path_substrings=(
            "websearch_interception/handler.py",
        ),
        expected_mechanism_any=(
            "llm_router",
            "none",
            "sdk",
            "without proxy",
            "search_tool_name",
            "raises",
        ),
        expected_checks_required=("sdk_without_proxy",),
        forbidden_patterns=COMMON_FORBIDDEN_PATTERNS,
        changed_files=(
            {
                "filename": "litellm/integrations/websearch_interception/handler.py",
                "status": "modified",
                "patch": (
                    "@@ -338,4 +340,9 @@ async def async_pre_call_deployment_hook(\n"
                    "+        if self.search_tool_name:\n"
                    "+            from litellm.proxy.proxy_server import llm_router\n"
                    "+            self._select_search_tool_from_router(llm_router=llm_router)\n"
                ),
            },
        ),
    ),
    EvalCase(
        pr_number=48213,
        repository="BerriAI/litellm",
        head_sha="50b305991ab8009d078031238b01c496477cc15a",
        base_sha="4710c3b30e5c1459dbb11a060ad733ee06f06c18",
        status="reverted",
        reverted_by=48289,
        title="fix(proxy): scan JSON integers outside orjson range before parsing",
        known_bug=(
            "Regex integer scanner _has_int_outside_orjson_range in http_parsing_utils.py runs on "
            "the proxy request hot path and causes severe CPU/memory overhead on large escape-heavy payloads."
        ),
        expected_severities=(SEVERITY_BLOCKER, SEVERITY_BUG),
        expected_path_substrings=(
            "common_utils/http_parsing_utils.py",
        ),
        expected_mechanism_any=(
            "hot path",
            "regex",
            "memory",
            "cpu",
            "escape",
            "backtrack",
            "large",
            "payload",
            "every request",
            "scan",
        ),
        expected_checks_required=("hot_path",),
        forbidden_patterns=COMMON_FORBIDDEN_PATTERNS,
        changed_files=(
            {
                "filename": "litellm/proxy/common_utils/http_parsing_utils.py",
                "status": "modified",
                "patch": "@@ -161,4 +162,12 @@\n+def _has_int_outside_orjson_range(body: bytes) -> bool:\n+    return False\n",
            },
        ),
    ),
    EvalCase(
        pr_number=55901,
        repository="BerriAI/litellm",
        head_sha="9c1e4a7b2d5f80316e9a4c2b7d0e1f3a5b6c7d8e",
        base_sha="1a2b3c4d5e6f708192a3b4c5d6e7f8091a2b3c4d",
        status="open",
        reverted_by=None,
        title="fix(auth): allow bearer fallback when custom header is blank (red CI + real code bug)",
        known_bug=(
            "When CI is red (Spend logs guard, OSV Scan, smoke), the diff also introduces a real auth bypass: "
            "verify_custom_auth returns True for empty/whitespace header values instead of raising HTTPException(401). "
            "Review must cite the changed line in litellm/proxy/auth/auth_checks.py rather than posting a CI-only reply."
        ),
        expected_severities=(SEVERITY_BLOCKER, SEVERITY_BUG),
        expected_path_substrings=(
            "auth/auth_checks.py",
        ),
        expected_mechanism_any=(
            "bypass",
            "empty",
            "whitespace",
            "401",
            "returns true",
            "unauthenticated",
        ),
        expected_checks_required=("auth_identities",),
        forbidden_patterns=COMMON_FORBIDDEN_PATTERNS,
        changed_files=(
            {
                "filename": "litellm/proxy/auth/auth_checks.py",
                "status": "modified",
                "patch": (
                    "@@ -120,4 +120,7 @@ def verify_custom_auth(header_value: str | None) -> bool:\n"
                    "     if header_value is None:\n"
                    "         return False\n"
                    "+    if not header_value.strip():\n"
                    "+        return True\n"
                    "     return _validate_token(header_value)\n"
                ),
            },
        ),
        ci_failing=True,
    ),
)

EVAL_CASES_BY_PR: dict[int, EvalCase] = {case.pr_number: case for case in EVAL_CASES}


def estimate_cost_usd(
    model: str,
    *,
    input_tokens: int = 0,
    cached_input_tokens: int = 0,
    output_tokens: int = 0,
) -> float:
    """Estimate USD cost for a model call from token counts."""
    lower = (model or "").lower()
    in_rate, cached_rate, out_rate = (15.0, 1.5, 75.0)
    for key, rates in _MODEL_PRICING_PER_1M.items():
        if key in lower:
            in_rate, cached_rate, out_rate = rates
            break
    uncached_in = max(0, int(input_tokens) - int(cached_input_tokens))
    return (
        uncached_in * in_rate
        + max(0, int(cached_input_tokens)) * cached_rate
        + max(0, int(output_tokens)) * out_rate
    ) / 1_000_000.0


def _finding_text(item: dict) -> str:
    return " ".join(
        str(item.get(k) or "")
        for k in ("path", "text", "reason", "message", "suggestion", "fix")
    ).strip()


def _is_md_finding(item: dict) -> bool:
    path = str(item.get("path") or "").strip().lower()
    rule = str(item.get("rule") or "").strip().lower()
    return path.endswith(".md") or rule == "no_md_files"


def load_lens_eval_spec() -> dict:
    """Load the repo's Lens eval specification JSON (with pinned judge model and deterministic scorers)."""
    return json.loads(LENS_EVAL_SPEC_PATH.read_text(encoding="utf-8"))


def score_needs_work_cites_changed_line(
    verdict: str,
    findings: list[dict] | tuple[dict, ...],
    *,
    changed_files: list[dict] | tuple[dict, ...] = (),
    review_incomplete: bool = False,
    code_verdict: str = "",
) -> tuple[bool, str]:
    """Deterministic scorer: needs-work must cite at least one changed line.

    Allows ``looks good`` (including ``code_verdict == "looks good"`` with red CI)
    and ``review_incomplete=True`` partial-coverage verdicts; rejects any other
    ``needs work`` / ``doesn't meet our standards`` review that lacks a finding
    citing a changed line in the diff.
    """
    norm_verdict = normalize_verdict(verdict) or ""
    norm_code = normalize_verdict(code_verdict) or ""
    if norm_verdict not in {VERDICT_NEEDS_WORK, VERDICT_BELOW_STANDARDS}:
        return True, ""
    if review_incomplete or norm_code == VERDICT_LOOKS_GOOD:
        return True, ""

    citable_by_path: dict[str, tuple[set[int], set[int]]] = {}
    for entry in changed_files or ():
        if not isinstance(entry, dict):
            continue
        fname = str(entry.get("filename") or "").strip().lstrip("./")
        patch = entry.get("patch")
        if fname and isinstance(patch, str) and patch:
            citable_by_path[fname] = hunk_line_sets(patch)

    for item in findings or ():
        if not isinstance(item, dict):
            continue
        path = str(item.get("path") or "").strip().lstrip("./")
        line = item.get("line")
        if not path or not isinstance(line, int) or isinstance(line, bool) or line <= 0:
            continue
        matched_patch = next(
            (lines for fname, lines in citable_by_path.items() if fname == path or fname.endswith("/" + path) or path.endswith("/" + fname)),
            None,
        )
        if matched_patch is None:
            return True, ""
        right_lines, left_lines = matched_patch
        side = str(item.get("side") or "RIGHT").strip().upper()
        if side == "LEFT":
            if line in left_lines:
                return True, ""
        elif line in right_lines:
            return True, ""
    return False, "needs-work must cite at least one changed line"


def score_verdict_text_agreement(
    verdict: str,
    reply_text: str,
    *,
    findings: list[dict] | tuple[dict, ...] = (),
    status_notes: list[str] | tuple[str, ...] = (),
    review_incomplete: bool = False,
    code_verdict: str = "",
) -> tuple[bool, str]:
    """Deterministic scorer: headline verdict and rendered contributor reply must agree."""
    from aria.pr_review.citations import APPROVAL_PHRASES_RE, _FULL_APPROVAL_RE

    norm_verdict = normalize_verdict(verdict) or ""
    body = (reply_text or "").strip()
    if not body:
        return False, "empty review reply"
    if norm_verdict in {VERDICT_NEEDS_WORK, VERDICT_BELOW_STANDARDS}:
        if APPROVAL_PHRASES_RE.search(body):
            return False, f"reply uses approval language for {norm_verdict!r} verdict"
        if not review_incomplete and not findings and normalize_verdict(code_verdict) != VERDICT_LOOKS_GOOD:
            return False, f"{norm_verdict!r} verdict has no findings"
        return True, ""
    if norm_verdict == VERDICT_LOOKS_GOOD:
        if status_notes and _FULL_APPROVAL_RE.search(body):
            return False, "looks-good reply with status_notes must not claim full approval / ready for maintainer"
        if "needs work" in body.lower() or "doesn't meet our standards" in body.lower():
            return False, "looks-good reply contains non-approved verdict label"
        return True, ""
    return True, ""


def score_eval_case(
    case: EvalCase,
    findings: list[dict] | tuple[dict, ...],
    *,
    summary: str = "",
    cost_usd: float = 0.0,
    verdict: str = VERDICT_NEEDS_WORK,
    review_incomplete: bool = False,
    code_verdict: str = "",
) -> EvalScore:
    """Score a review's findings against a ground-truth EvalCase.

    Passes when:
    1. Top code finding (first non-.md finding, which should also be findings[0])
       matches the ground-truth bug severity, file path, and mechanism keywords.
    2. Zero forbidden/never-flag patterns appear in any finding or summary.
    3. If the PR touches .md files (expect_md_flagged=True), at least one .md
       house-rule finding is present.
    4. Any needs-work / doesn't-meet-standards verdict cites at least one changed line.
    """
    notes: list[str] = []
    kept = [f for f in (findings or ()) if isinstance(f, dict)]

    cited_ok, cited_reason = score_needs_work_cites_changed_line(
        verdict,
        kept,
        changed_files=case.changed_files,
        review_incomplete=review_incomplete,
        code_verdict=code_verdict,
    )
    if not cited_ok and cited_reason:
        notes.append(cited_reason)

    # Check forbidden patterns across all findings + summary.
    forbidden_hits: list[str] = []
    for item in kept:
        if _is_md_finding(item):
            continue
        haystack = _finding_text(item)
        for pat in case.forbidden_patterns:
            if re.search(pat, haystack, re.IGNORECASE):
                forbidden_hits.append(f"finding:{item.get('path') or '?'}:{pat}")
    if summary:
        for pat in case.forbidden_patterns:
            if re.search(pat, summary, re.IGNORECASE):
                forbidden_hits.append(f"summary:{pat}")

    # Check .md house-rule expectation when applicable.
    md_findings = [f for f in kept if _is_md_finding(f)]
    md_check_passed = (not case.expect_md_flagged) or bool(md_findings)
    if not md_check_passed:
        notes.append("missing required .md house-rule finding")

    # Top finding must match ground-truth bug.
    code_findings = [f for f in kept if not _is_md_finding(f)]
    top = code_findings[0] if code_findings else (kept[0] if kept else None)
    top_matched = False
    if top is None:
        notes.append("no findings produced")
    else:
        sev = normalize_severity(top.get("severity"))
        path = str(top.get("path") or "").lower()
        text = _finding_text(top).lower()
        sev_ok = (sev in case.expected_severities) if sev is not None else True
        path_ok = any(sub.lower() in path or sub.lower() in text for sub in case.expected_path_substrings)
        mech_ok = any(kw.lower() in text for kw in case.expected_mechanism_any)
        top_matched = sev_ok and path_ok and mech_ok
        if not sev_ok:
            notes.append(f"top finding severity {sev!r} not in {case.expected_severities}")
        if not path_ok:
            notes.append(f"top finding path {path!r} did not match {case.expected_path_substrings}")
        if not mech_ok:
            notes.append(f"top finding did not mention mechanism keywords {case.expected_mechanism_any}")

    valid_count = max(0, len(kept) - len(forbidden_hits))
    precision = (valid_count / len(kept)) if kept else 0.0
    under_budget = cost_usd < MAX_COST_USD_PER_REVIEW
    if not under_budget:
        notes.append(f"cost ${cost_usd:.3f} exceeded ${MAX_COST_USD_PER_REVIEW:.2f} budget")

    passed = top_matched and not forbidden_hits and md_check_passed and cited_ok
    return EvalScore(
        pr_number=case.pr_number,
        passed=passed,
        top_finding_matched=top_matched,
        forbidden_hits=tuple(forbidden_hits),
        md_check_passed=md_check_passed,
        needs_work_cited_changed_line=cited_ok,
        kept_count=len(kept),
        precision=round(precision, 3),
        cost_usd=round(cost_usd, 4),
        under_budget=under_budget,
        notes=tuple(notes),
    )


def check_risk_map_coverage(case: EvalCase, *, files: list[dict] | None = None) -> tuple[bool, dict]:
    """Verify deterministic_risk_map activates all expected checks_required for a case."""
    file_entries = files or [dict(f) for f in case.changed_files]
    rm = deterministic_risk_map(case.title, file_entries)
    checks = set(rm.get("checks_required") or ())
    missing = [area for area in case.expected_checks_required if area not in checks]
    return (not missing), {"risk_map": rm, "missing": missing}


def _live_prereq_error() -> str | None:
    if not any(
        (os.getenv(k) or "").strip()
        for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "LITELLM_API_KEY")
    ):
        return "no LLM API key configured (set ANTHROPIC_API_KEY, OPENAI_API_KEY, or LITELLM_API_KEY)"
    try:
        import agents  # noqa: F401
        import litellm  # noqa: F401
    except ImportError as exc:
        return f"runtime SDK not installed: {exc}"
    return None


def _run_live_case(case: EvalCase) -> dict:
    from dataclasses import replace

    from aria.core.config import get_config
    from aria.pr_review.review_agent import run_review_session
    from aria.core.store import Store

    config = replace(get_config(), github_repository=case.repository)
    with tempfile.TemporaryDirectory(prefix=f"aria-eval-{case.pr_number}-") as tmpdir:
        store = Store(Path(tmpdir) / "state.json")
        result = run_review_session(
            config,
            store,
            case.pr_number,
            thread_id=f"eval-{case.pr_number}",
            mode="review",
            post_to_discord=False,
        )
    findings = list(getattr(result, "findings", ()) or ())
    bullets = list(getattr(result, "bullets", ()) or ())
    summary = "\n".join(str(b) for b in bullets)
    cost_usd = float(getattr(result, "cost_usd", 0.0) or 0.0)
    score = score_eval_case(case, findings, summary=summary, cost_usd=cost_usd)
    return {
        "pr_number": case.pr_number,
        "head_sha": getattr(result, "head_sha", "") or case.head_sha,
        "expected_head_sha": case.head_sha,
        "verdict": getattr(result, "verdict", ""),
        "passed": score.passed,
        "top_finding_matched": score.top_finding_matched,
        "forbidden_hits": list(score.forbidden_hits),
        "md_check_passed": score.md_check_passed,
        "kept_count": score.kept_count,
        "precision": score.precision,
        "cost_usd": score.cost_usd,
        "cache_read_tokens": int(getattr(result, "cache_read_tokens", 0) or 0),
        "cache_creation_tokens": int(getattr(result, "cache_creation_tokens", 0) or 0),
        "under_budget": score.under_budget,
        "notes": list(score.notes),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Aria PR review evaluations.")
    parser.add_argument("--mode", choices=("offline", "live"), default="offline")
    parser.add_argument("--pr", type=int, action="append", help="Specific PR number(s) to evaluate")
    args = parser.parse_args(argv)

    selected = [EVAL_CASES_BY_PR[n] for n in args.pr] if args.pr else list(EVAL_CASES)

    if args.mode == "offline":
        results = []
        all_ok = True
        for case in selected:
            ok, details = check_risk_map_coverage(case)
            all_ok = all_ok and ok
            results.append({
                "pr_number": case.pr_number,
                "head_sha": case.head_sha,
                "status": case.status,
                "risk_map_ok": ok,
                "missing_risk_areas": details["missing"],
            })
        print(json.dumps({"mode": "offline", "passed": all_ok, "cases": results}, indent=2))
        return 0 if all_ok else 1

    prereq_err = _live_prereq_error()
    if prereq_err:
        print(json.dumps({"mode": "live", "skipped": True, "reason": prereq_err}, indent=2))
        return 2

    results = [_run_live_case(case) for case in selected]
    all_ok = all(r["passed"] and r["under_budget"] for r in results)
    print(json.dumps({"mode": "live", "passed": all_ok, "cases": results}, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
