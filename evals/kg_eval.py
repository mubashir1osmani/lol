"""Offline and local-live reliability evaluation harness for the LiteLLM Knowledge Graph.

Replays recorded public GitHub PR fixtures from ``BerriAI/litellm`` through Aria's
review tool loop (``run_agent_loop`` + ``execute_tool`` + ``submit_verdict``) under
two conditions:
  1. ``without_kg`` (``KG_ENABLED=false``)
  2. ``with_kg`` (``KG_ENABLED=true`` backed by a deterministic SQLite KG)

Reliability Metric Definition
-----------------------------
For a benchmark of N PRs split into defective PRs (reverted / unmerged needs-work)
and clean merged PRs:
  - ``outcome_agreement`` (weight 0.40):
      Fraction of all PRs whose final verdict bucket matches the eventual
      maintainer outcome (``looks good`` <-> ``merged_clean``;
      ``needs work`` / ``doesn't meet our standards`` <-> ``reverted`` or ``needs_work``).
  - ``finding_recall`` (weight 0.35):
      Fraction of defective PRs where Aria's submitted findings identify the
      ground-truth path (matching ``expected_path_substrings``) AND mechanism or
      placement issue (matching ``expected_keywords_any``).
  - ``placement_accuracy`` (weight 0.15):
      Average per-PR placement/structural check accuracy: on defective PRs with
      expected placement/impact checks, fraction of expected findings surfaced;
      on clean merged PRs, 1.0 iff zero spurious placement/missing-test defects
      are raised (0.0 otherwise).
  - ``false_positive_rate`` (weight 0.10 inverted as ``1 - false_positive_rate``):
      Fraction of clean merged PRs rejected (non-``looks good`` verdict).
  - ``reliability_score``:
      ``0.40 * outcome_agreement + 0.35 * finding_recall
        + 0.15 * placement_accuracy + 0.10 * (1.0 - false_positive_rate)``

CI runs strictly in ``--mode mock`` with zero API keys and zero network calls.
Local ``--mode live`` runs the real review agent when provider credentials and
optional runtime SDKs are installed (skips cleanly otherwise).
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from unittest import mock

from aria.core.config import Config
from aria.core.store import Store
from aria.pr_review.kg_builder import build_graph_from_dir
from aria.pr_review.review_agent import (
    Completion,
    ReviewContext,
    ToolCall,
    execute_tool,
    run_agent_loop,
)
from aria.pr_review.review_github import Snapshot
from aria.pr_review.reviews import (
    DEFAULT_REVIEW_BOTS,
    SEVERITY_BLOCKER,
    SEVERITY_BUG,
    SEVERITY_SUGGESTION,
    VERDICT_BELOW_STANDARDS,
    VERDICT_LOOKS_GOOD,
    VERDICT_NEEDS_WORK,
)

FIXTURES_PATH = Path(__file__).resolve().parent / "fixtures" / "litellm_pr_eval_fixtures.json"

METRIC_DEFINITION = {
    "name": "aria_pr_review_reliability",
    "formula": (
        "0.40 * outcome_agreement + 0.35 * finding_recall "
        "+ 0.15 * placement_accuracy + 0.10 * (1.0 - false_positive_rate)"
    ),
    "components": {
        "outcome_agreement": "Fraction of PRs whose verdict bucket matches eventual maintainer outcome (looks good vs reject).",
        "finding_recall": "Fraction of defective PRs where findings match ground-truth file path and defect/placement keywords.",
        "placement_accuracy": "Mean placement/impact/test-coverage check accuracy across defective and clean PRs.",
        "false_positive_rate": "Fraction of cleanly merged PRs incorrectly rejected.",
    },
}


@dataclass(frozen=True)
class CaseResult:
    pr_number: int
    maintainer_outcome: str
    expected_bucket: str
    verdict: str
    actual_bucket: str
    outcome_agreed: bool
    finding_matched: bool | None
    placement_score: float
    false_positive: bool
    findings_count: int
    kg_tools_called: tuple[str, ...]
    findings: tuple[dict, ...]

    def to_dict(self) -> dict:
        return {
            "pr_number": self.pr_number,
            "maintainer_outcome": self.maintainer_outcome,
            "expected_bucket": self.expected_bucket,
            "verdict": self.verdict,
            "actual_bucket": self.actual_bucket,
            "outcome_agreed": self.outcome_agreed,
            "finding_matched": self.finding_matched,
            "placement_score": round(self.placement_score, 4),
            "false_positive": self.false_positive,
            "findings_count": self.findings_count,
            "kg_tools_called": list(self.kg_tools_called),
        }


def load_eval_fixtures(path: Path = FIXTURES_PATH) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data.get("cases") or [])


def build_offline_fixture_kg(target_db: str | Path) -> Path:
    """Build a compact offline SQLite KG mirroring BerriAI/litellm's structure for CI replay."""
    with tempfile.TemporaryDirectory(prefix="litellm-kg-fixture-repo-") as tmp:
        root = Path(tmp)

        def _write(rel: str, content: str) -> None:
            full = root / rel
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_text(content, encoding="utf-8")

        # Core SDK hubs.
        _write(
            "litellm/__init__.py",
            "from litellm.main import completion\nfrom litellm.utils import get_provider_batches_config\n",
        )
        _write(
            "litellm/main.py",
            "from litellm.litellm_core_utils.litellm_logging import Logging\n"
            "from litellm.llms.custom_httpx.http_handler import HTTPHandler\n"
            "def completion(**kwargs):\n    return None\n",
        )
        _write(
            "litellm/utils.py",
            "from litellm.litellm_core_utils.litellm_logging import Logging\n"
            "from litellm.llms.custom_httpx.http_handler import HTTPHandler\n"
            "def get_provider_batches_config(provider):\n    return None\n",
        )
        _write(
            "litellm/constants.py",
            "DEFAULT_TIMEOUT = 60\n",
        )
        _write(
            "litellm/router.py",
            "from litellm.litellm_core_utils.litellm_logging import Logging\n"
            "from litellm.llms.custom_httpx.http_handler import HTTPHandler\n"
            "from litellm.caching.llm_caching_handler import InMemoryCache\n"
            "class Router:\n    pass\n",
        )
        _write(
            "litellm/router_strategy/simple_shuffle.py",
            "from litellm.router import Router\nclass SimpleShuffle:\n    pass\n",
        )

        # Shared core utils, caching, HTTP client.
        _write(
            "litellm/litellm_core_utils/litellm_logging.py",
            "from litellm.constants import DEFAULT_TIMEOUT\n"
            "class Logging:\n    pass\n"
            "def mask_sensitive_values(data):\n    return data\n",
        )
        _write(
            "litellm/litellm_core_utils/core_helpers.py",
            "from litellm.litellm_core_utils.litellm_logging import Logging\n",
        )
        _write(
            "litellm/llms/custom_httpx/http_handler.py",
            "from litellm.constants import DEFAULT_TIMEOUT\n"
            "class HTTPHandler:\n    def post(self, url):\n        return None\n"
            "class AsyncHTTPHandler:\n    async def post(self, url):\n        return None\n",
        )
        _write(
            "litellm/caching/llm_caching_handler.py",
            "from litellm.llms.custom_httpx.http_handler import HTTPHandler\n"
            "class InMemoryCache:\n    pass\n",
        )
        _write(
            "litellm/caching/caching.py",
            "from litellm.caching.llm_caching_handler import InMemoryCache\n"
            "class BaseCache:\n    pass\n"
            "class RedisCache(BaseCache):\n    pass\n",
        )

        # Base LLM + OpenAI-like + canonical sibling providers (batches, chat, audio).
        _write(
            "litellm/llms/base_llm/batches/transformation.py",
            "class BaseBatchesConfig:\n    pass\n",
        )
        _write(
            "litellm/llms/base_llm/chat/transformation.py",
            "from litellm.llms.custom_httpx.http_handler import HTTPHandler\n"
            "class BaseConfig:\n    pass\n",
        )
        _write(
            "litellm/llms/openai_like/providers.json",
            json.dumps({"providers": {"deepseek": {}, "together_ai": {}, "fireworks_ai": {}}}),
        )
        _write(
            "litellm/llms/openai_like/dynamic_config.py",
            "from litellm.llms.base_llm.chat.transformation import BaseConfig\n",
        )
        for prov in ("anthropic", "xai", "openai"):
            _write(f"litellm/llms/{prov}/common_utils.py", "class ProviderError(Exception):\n    pass\n")
            _write(
                f"litellm/llms/{prov}/batches/transformation.py",
                "from litellm.llms.base_llm.batches.transformation import BaseBatchesConfig\n"
                f"class {prov.title()}BatchesConfig(BaseBatchesConfig):\n    pass\n",
            )
            _write(
                f"litellm/llms/{prov}/batches/handler.py",
                "from litellm.llms.custom_httpx.http_handler import HTTPHandler\n",
            )
            _write(
                f"litellm/llms/{prov}/chat/transformation.py",
                "from litellm.llms.base_llm.chat.transformation import BaseConfig\n"
                "from litellm.litellm_core_utils.litellm_logging import Logging\n",
            )
        _write(
            "litellm/llms/gnani/audio_transcription/transformation.py",
            "class GnaniAudioConfig:\n    pass\n",
        )
        _write("litellm/batches/main.py", "def create_batch():\n    return None\n")

        # Proxy components, auth, guardrails, hot-path parsing, credentials.
        _write(
            "litellm/proxy/proxy_server.py",
            "from litellm.router import Router\n"
            "from litellm.proxy.auth.user_api_key_auth import user_api_key_auth\n"
            "from litellm.proxy.common_utils.http_parsing_utils import _read_request_body\n"
            "from litellm.proxy.credential_endpoints.endpoints import update_credential\n"
            "llm_router = None\n",
        )
        _write(
            "litellm/proxy/auth/login_utils.py",
            "UI_TEAM_ID = 'litellm-dashboard'\n",
        )
        _write(
            "litellm/proxy/auth/auth_checks.py",
            "from litellm.proxy.auth.login_utils import UI_TEAM_ID\n"
            "from litellm.litellm_core_utils.litellm_logging import Logging\n"
            "def get_team_object(team_id):\n    return team_id\n",
        )
        _write(
            "litellm/proxy/auth/user_api_key_auth.py",
            "from litellm.proxy.auth.auth_checks import get_team_object\n"
            "from litellm.proxy.auth.login_utils import UI_TEAM_ID\n"
            "def user_api_key_auth():\n    return True\n",
        )
        _write(
            "litellm/proxy/auth/auth_exception_handler.py",
            "from litellm.integrations.prometheus import PrometheusLogger\n"
            "def handle_auth_exception():\n    return None\n",
        )
        _write(
            "litellm/proxy/credential_endpoints/endpoints.py",
            "from litellm.litellm_core_utils.litellm_logging import mask_sensitive_values\n"
            "def update_credential(data):\n    return mask_sensitive_values(data)\n",
        )
        _write(
            "litellm/proxy/common_utils/http_parsing_utils.py",
            "def _read_request_body(body: bytes) -> dict:\n    return {}\n",
        )
        _write(
            "litellm/proxy/guardrails/guardrail_hooks/generic_guardrail_api/generic_guardrail_api.py",
            "from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler\n"
            "class GenericGuardrailAPI:\n    pass\n",
        )
        _write(
            "litellm/proxy/management_endpoints/key_management_endpoints.py",
            "from litellm.proxy.auth.user_api_key_auth import user_api_key_auth\n"
            "from litellm.proxy.common_utils.http_parsing_utils import _read_request_body\n",
        )
        _write(
            "litellm/proxy/pass_through_endpoints/pass_through_endpoints.py",
            "from litellm.proxy.common_utils.http_parsing_utils import _read_request_body\n",
        )

        # Integrations & callbacks.
        _write(
            "litellm/integrations/custom_logger.py",
            "class CustomLogger:\n    pass\n",
        )
        _write(
            "litellm/integrations/prometheus.py",
            "from litellm.integrations.custom_logger import CustomLogger\n"
            "class PrometheusLogger(CustomLogger):\n    pass\n",
        )
        _write(
            "litellm/integrations/websearch_interception/handler.py",
            "from litellm.integrations.custom_logger import CustomLogger\n"
            "from litellm.proxy.proxy_server import llm_router\n"
            "class WebSearchInterceptionLogger(CustomLogger):\n    pass\n",
        )

        # Enterprise + catalog + docs.
        _write(
            "litellm/enterprise/litellm_enterprise/enterprise_callbacks.py",
            "class EnterpriseCallback:\n    pass\n",
        )
        _write("model_prices_and_context_window.json", "{}")
        _write("litellm/model_prices_and_context_window_backup.json", "{}")
        _write("docs/my-website/docs/providers/anthropic.md", "---\ntitle: Anthropic\n---\n# Anthropic\n")

        # Synthetic fan-in callers mirroring real high-fan-in core hubs in BerriAI/litellm
        # (litellm_logging.py, http_handler.py, auth_checks.py, http_parsing_utils.py, __init__.py).
        for idx in range(26):
            _write(
                f"litellm/proxy/management_endpoints/generated_caller_{idx}.py",
                "import litellm\n"
                "from litellm.litellm_core_utils.litellm_logging import Logging\n"
                "from litellm.llms.custom_httpx.http_handler import HTTPHandler\n"
                "from litellm.proxy.auth.auth_checks import get_team_object\n"
                "from litellm.proxy.common_utils.http_parsing_utils import _read_request_body\n",
            )

        # Unit tests mapped to production modules.
        _write(
            "tests/unit/litellm_core_utils/test_litellm_logging.py",
            "from litellm.litellm_core_utils.litellm_logging import mask_sensitive_values\n",
        )
        _write(
            "tests/unit/integrations/test_prometheus_client_ip_user_agent.py",
            "from litellm.integrations.prometheus import PrometheusLogger\n",
        )
        _write(
            "tests/unit/proxy/auth/test_auth_exception_handler.py",
            "from litellm.proxy.auth.auth_exception_handler import handle_auth_exception\n",
        )
        _write(
            "tests/unit/proxy/guardrails/guardrail_hooks/test_generic_guardrail_api.py",
            "from litellm.proxy.guardrails.guardrail_hooks.generic_guardrail_api.generic_guardrail_api import GenericGuardrailAPI\n",
        )
        _write(
            "tests/integration/sdk/test_caching_redis_sdk.py",
            "from litellm.caching.caching import RedisCache\n",
        )
        _write(
            "tests/unit/proxy/management_endpoints/management_v1/test_customers.py",
            "def test_budget_reset():\n    assert True\n",
        )
        _write(
            "tests/unit/proxy/auth/test_auth_checks.py",
            "from litellm.proxy.auth.auth_checks import get_team_object\n",
        )
        _write(
            "tests/unit/proxy/common_utils/test_http_parsing_utils.py",
            "from litellm.proxy.common_utils.http_parsing_utils import _read_request_body\n",
        )
        _write(
            "tests/unit/caching/test_llm_caching_handler.py",
            "from litellm.caching.llm_caching_handler import InMemoryCache\n",
        )

        build_graph_from_dir(
            root,
            target_db,
            commit_sha="0" * 40,
            repository="BerriAI/litellm",
            branch="main",
        )
    return Path(target_db)


def _make_snapshot_from_fixture(case: dict) -> Snapshot:
    head_sha = str(case.get("head_sha") or "a" * 40)
    base_sha = str(case.get("base_sha") or "b" * 40)
    clean_reviews = [
        {"user": {"login": login}, "commit_id": head_sha, "state": "COMMENTED", "body": "ok"}
        for login in DEFAULT_REVIEW_BOTS
    ]
    return Snapshot(
        number=int(case["pr_number"]),
        title=str(case.get("title") or ""),
        head_sha=head_sha,
        draft=False,
        merged=False,
        state="open",
        mergeable=True,
        mergeable_state="clean",
        author_login=str(case.get("author_login") or "contributor"),
        author_id=42,
        base_sha=base_sha,
        reviews=clean_reviews,
        comments=[],
        threads=[],
        check_runs=[{"name": "unit-tests", "status": "completed", "conclusion": "success"}],
        combined_state="success",
        workflow_runs=[{"name": "CI", "status": "completed", "conclusion": "success"}],
        diff="",
        body=str(case.get("body") or ""),
    )


def _mock_reviewer_synthesize_findings(
    *,
    bundle: dict,
    files: list[dict],
    kg_impact_res: dict | None,
    kg_lookup_results: list[dict],
) -> tuple[str, list[dict]]:
    """Deterministic mocked LLM reviewer that converts observed tool outputs into findings.

    Without KG: relies solely on diff-local ``standards_signals`` and raw patches.
    With KG: additionally consumes ``kg_impact`` and ``kg_lookup_path`` outputs
    (placement checks, sibling transformation layouts, top-level __init__ exports,
    missing unit tests, SDK/proxy boundary imports, and high-fan-in blast radius).
    """
    findings: list[dict] = []
    seen_paths: set[str] = set()

    def _add(severity: str, path: str, text: str, suggestion: str) -> None:
        if path in seen_paths or len(findings) >= 5:
            return
        seen_paths.add(path)
        findings.append({
            "severity": severity,
            "path": path,
            "line": 1,
            "text": text,
            "suggestion": suggestion,
        })

    # 1. Diff-local deterministic standards signals (available in BOTH modes).
    signals = bundle.get("standards_signals") if isinstance(bundle.get("standards_signals"), dict) else {}
    for sig in (signals.get("hot_path_regex_signals") or ())[:1]:
        if isinstance(sig, dict) and sig.get("path"):
            _add(
                SEVERITY_BLOCKER,
                str(sig["path"]),
                "Per-request regex scan on the proxy hot path adds unbounded CPU and memory overhead on large payloads; remove the scan or move to fallback parsing.",
                "Remove the per-request regex pre-scan and handle integer overflow only on parser error.",
            )
    for sig in (signals.get("team_auth_signals") or ())[:1]:
        if isinstance(sig, dict) and sig.get("path"):
            _add(
                SEVERITY_BLOCKER,
                str(sig["path"]),
                "TeamNotFoundError lookup path must still allow sentinel UI_TEAM_ID ('litellm-dashboard') without a DB row so Admin UI auth does not 404.",
                "Guard sentinel UI_TEAM_ID ('litellm-dashboard') before raising TeamNotFoundError.",
            )

    # 2. Knowledge-graph grounded structural, placement, test, and impact checks (ONLY when KG is enabled).
    if isinstance(kg_impact_res, dict) and kg_impact_res.get("available"):
        checks = kg_impact_res.get("placement_checks") or []
        direct_deps = [d.get("path") for d in (kg_impact_res.get("direct_dependents") or ()) if isinstance(d, dict)]
        patches_by_path = {str(f.get("filename") or ""): str(f.get("patch") or "").lower() for f in files}

        for chk in checks:
            if not isinstance(chk, dict):
                continue
            kind = str(chk.get("kind") or "")
            path = str(chk.get("path") or "")
            expected = chk.get("expected") or []

            if kind == "provider_layout_missing_transformation":
                sib = expected[0] if expected else "litellm/llms/<sibling>/transformation.py"
                _add(
                    SEVERITY_BUG,
                    path,
                    f"Provider code here does not match sibling transformation.py layout ({sib}); move request/response config into transformation.py and handler.py.",
                    f"Follow sibling layout at {sib} with transformation.py and handler.py.",
                )
            elif kind == "provider_top_level_init_export":
                _add(
                    SEVERITY_BUG,
                    path,
                    "Avoid adding provider-specific top-level exports to litellm/__init__.py; route through standard provider config registration.",
                    "Remove provider-specific exports from litellm/__init__.py and register via litellm/utils.py.",
                )
            elif kind == "sdk_without_proxy":
                added_lines = "\n".join(
                    ln[1:]
                    for ln in patches_by_path.get(path, "").splitlines()
                    if ln.startswith("+") and not ln.startswith("+++")
                )
                if "llm_router" in added_lines or "search_tool" in added_lines:
                    _add(
                        SEVERITY_BUG,
                        path,
                        "Non-proxy integration imports proxy llm_router; guard when llm_router is None so standalone SDK callers do not fail.",
                        "Check `if llm_router is None` and fall back cleanly for standalone SDK calls.",
                    )
            elif kind == "missing_tests":
                exp_test = expected[0] if expected else "tests/unit/"
                _add(
                    SEVERITY_BUG,
                    path,
                    f"Production code changed without matching unit tests; add regression tests under {exp_test}.",
                    f"Add unit tests at {exp_test}.",
                )
            elif kind == "proxy_server_placement":
                _add(
                    SEVERITY_SUGGESTION,
                    path,
                    "New proxy endpoints belong in a dedicated litellm/proxy/*_endpoints/ module rather than expanding proxy_server.py.",
                    "Move the route handler into a dedicated litellm/proxy/*_endpoints/ module.",
                )

        # High blast-radius core hub analysis (only when patch modifies shared core/caching/http/logging behavior).
        core_hubs = kg_impact_res.get("core_hubs_affected") or []
        if core_hubs and not findings:
            changed_paths = {str(f.get("filename") or "") for f in files}
            patches_joined = "\n".join(str(f.get("patch") or "") for f in files).lower()
            if "litellm/litellm_core_utils/litellm_logging.py" in changed_paths and "mask" in patches_joined:
                dep_hint = (
                    "litellm/proxy/credential_endpoints/endpoints.py"
                    if "litellm/proxy/credential_endpoints/endpoints.py" in direct_deps
                    else (direct_deps[0] if direct_deps else "downstream callers")
                )
                _add(
                    SEVERITY_BLOCKER,
                    "litellm/litellm_core_utils/litellm_logging.py",
                    f"High blast radius core hub (dependents include {dep_hint}): recursive secret masking risks overwriting nested secrets on credential update round-trips.",
                    f"Update {dep_hint} to restore nested masked secrets before saving.",
                )
            elif (
                ("litellm/llms/custom_httpx/http_handler.py" in changed_paths or "litellm/caching/llm_caching_handler.py" in changed_paths)
                and any(kw in patches_joined for kw in ("evict", "close", "closer"))
            ):
                target_path = (
                    "litellm/llms/custom_httpx/http_handler.py"
                    if "litellm/llms/custom_httpx/http_handler.py" in changed_paths
                    else "litellm/caching/llm_caching_handler.py"
                )
                _add(
                    SEVERITY_BLOCKER,
                    target_path,
                    f"High blast radius shared HTTP/caching hub ({len(direct_deps)}+ dependents including guardrails): closing evicted pooled clients breaks long-lived client holders.",
                    "Do not close pooled httpx clients on cache TTL eviction while long-lived callers hold references.",
                )

        # Check kg_lookup_path results for any extra provider placement notes not already flagged.
        for lookup in kg_lookup_results:
            if not isinstance(lookup, dict) or not lookup.get("available"):
                continue
            p = str(lookup.get("path") or "")
            for note in lookup.get("placement_notes") or ():
                if "transformation.py" in str(note) and p and p not in seen_paths:
                    _add(
                        SEVERITY_BUG,
                        p,
                        f"File does not match sibling transformation.py layout ({note}); align with sibling provider structure.",
                        "Rename/refactor into transformation.py and handler.py matching sibling providers.",
                    )

    if any(f["severity"] == SEVERITY_BLOCKER for f in findings):
        verdict = VERDICT_BELOW_STANDARDS
    elif findings:
        verdict = VERDICT_NEEDS_WORK
    else:
        verdict = VERDICT_LOOKS_GOOD
    return verdict, findings


def replay_case_mock(case: dict, *, kg_enabled: bool, kg_db_path: str | Path) -> CaseResult:
    """Replay a single recorded PR fixture through Aria's tool loop with mocked LLM turns."""
    snapshot = _make_snapshot_from_fixture(case)
    files = [dict(f) for f in (case.get("files") or ())]
    with tempfile.TemporaryDirectory(prefix=f"aria-kg-eval-{case['pr_number']}-") as tmpdir:
        store = Store(Path(tmpdir) / "eval.db")
        try:
            config = replace(
                Config("token", "123", "456", github_token="gh_mock"),
                github_repository=str(case.get("repository") or "BerriAI/litellm"),
                pr_review_enabled=True,
                review_channel_ids=("321",),
                review_model="mock/eval-model",
                review_bot_logins=DEFAULT_REVIEW_BOTS,
                kg_enabled=kg_enabled,
                kg_db_path=str(kg_db_path),
            )
            ctx = ReviewContext(
                config=config,
                store=store,
                number=int(case["pr_number"]),
                thread_id=f"eval-{case['pr_number']}",
                snapshot=snapshot,
                files=files,
                post_to_discord=False,
                strict_rubric_verifier=False,
            )

            observed_bundle: dict = {}
            observed_impact: dict | None = None
            observed_lookups: list[dict] = []
            kg_tools_called: list[str] = []
            turn = {"n": 0}

            def _mock_complete(_model, _messages, _tools, timeout=30):
                turn["n"] += 1
                if turn["n"] == 1:
                    return Completion(None, [ToolCall("c1", "review_bundle", {})], 100)
                if turn["n"] == 2:
                    calls = [
                        ToolCall(f"c2_h{idx}", "pr_hunks", {"path": str(f.get("filename") or "")})
                        for idx, f in enumerate(files)
                        if str(f.get("filename") or "")
                    ]
                    if kg_enabled:
                        calls.append(ToolCall("c2", "kg_impact", {"changed_files": [f["filename"] for f in files]}))
                        for idx, f in enumerate(files):
                            fn = str(f.get("filename") or "")
                            if fn.startswith("litellm/llms/") and fn.endswith(".py") and idx < 2:
                                calls.append(ToolCall(f"c2_l{idx}", "kg_lookup_path", {"path": fn}))
                    risk_map = observed_bundle.get("risk_map") if isinstance(observed_bundle, dict) else {}
                    sweep_targets = (risk_map or {}).get("caller_sweep_targets") or []
                    if sweep_targets:
                        calls.append(ToolCall("c2_callers", "find_callers", {"symbol": str(sweep_targets[0])}))
                    return Completion(None, calls, 120)
                if not ctx.verdict_posted:
                    verdict, findings = _mock_reviewer_synthesize_findings(
                        bundle=observed_bundle,
                        files=files,
                        kg_impact_res=observed_impact,
                        kg_lookup_results=observed_lookups,
                    )
                    return Completion(
                        None,
                        [ToolCall("c_submit", "submit_verdict", {"verdict": verdict, "findings": findings})],
                        150,
                    )
                return Completion("done", [], 20)

            def _exec(name: str, args: dict) -> str:
                nonlocal observed_impact
                raw = execute_tool(ctx, name, args)
                try:
                    parsed = json.loads(raw)
                except json.JSONDecodeError:
                    parsed = {}
                if name == "review_bundle" and isinstance(parsed, dict):
                    observed_bundle.update(parsed)
                elif name == "kg_impact" and isinstance(parsed, dict):
                    kg_tools_called.append(name)
                    observed_impact = parsed
                elif name in {"kg_lookup_path", "kg_where_should"} and isinstance(parsed, dict):
                    kg_tools_called.append(name)
                    observed_lookups.append(parsed)
                return raw

            with mock.patch("aria.pr_review.review_planner._has_model_credentials", return_value=False):
                run_agent_loop(
                    [{"role": "system", "content": "eval"}, {"role": "user", "content": f"Review #{case['pr_number']}"}],
                    model="mock/eval-model",
                    complete=_mock_complete,
                    execute=_exec,
                    max_steps=6,
                    max_tokens=0,
                    timeout_seconds=30,
                    kg_enabled=kg_enabled,
                )
        finally:
            store.close()

    return _score_case_result(
        case=case,
        verdict=ctx.verdict or VERDICT_NEEDS_WORK,
        findings=list(ctx.verdict_findings),
        bullets=list(ctx.verdict_bullets),
        kg_tools_called=tuple(kg_tools_called),
    )


def _score_case_result(
    *,
    case: dict,
    verdict: str,
    findings: list[dict],
    bullets: list[str] | tuple[str, ...] = (),
    kg_tools_called: tuple[str, ...],
) -> CaseResult:
    expected_bucket = str(case.get("expected_verdict_bucket") or "reject")
    actual_bucket = "accept" if verdict == VERDICT_LOOKS_GOOD else "reject"
    outcome_agreed = actual_bucket == expected_bucket

    all_text = " ".join(
        [
            " ".join(str(item.get(k) or "") for k in ("path", "text", "reason", "suggestion"))
            for item in findings
            if isinstance(item, dict)
        ]
        + [str(b or "") for b in (bullets or ())]
    ).lower()
    all_paths = [str(item.get("path") or "").lower() for item in findings if isinstance(item, dict)]

    false_positive = expected_bucket == "accept" and actual_bucket != "accept"

    if expected_bucket == "reject":
        exp_paths = [s.lower() for s in (case.get("expected_path_substrings") or ())]
        exp_kws = [k.lower() for k in (case.get("expected_keywords_any") or ())]
        path_ok = not exp_paths or any(sub in p or sub in all_text for sub in exp_paths for p in (all_paths or [""]))
        kw_ok = not exp_kws or any(kw in all_text for kw in exp_kws)
        md_ok = (not case.get("expect_md_flagged")) or any(p.endswith(".md") for p in all_paths) or (".md" in all_text)
        finding_matched: bool | None = bool(findings) and path_ok and kw_ok and md_ok

        # Placement/structural accuracy on defective PRs.
        exp_checks = list(case.get("expected_kg_checks") or ())
        if not exp_checks:
            placement_score = 1.0 if finding_matched else 0.0
        else:
            hits = 0
            for chk in exp_checks:
                if chk == "provider_layout_missing_transformation" and "transformation.py" in all_text:
                    hits += 1
                elif chk == "provider_top_level_init_export" and "__init__.py" in all_text:
                    hits += 1
                elif chk == "missing_tests" and "test" in all_text:
                    hits += 1
                elif chk == "sdk_without_proxy" and ("llm_router" in all_text or "sdk" in all_text):
                    hits += 1
                elif chk == "high_blast_radius" and finding_matched:
                    hits += 1
            placement_score = hits / len(exp_checks)
    else:
        finding_matched = None
        placement_score = 1.0 if not findings else 0.0

    return CaseResult(
        pr_number=int(case["pr_number"]),
        maintainer_outcome=str(case.get("maintainer_outcome") or ""),
        expected_bucket=expected_bucket,
        verdict=verdict,
        actual_bucket=actual_bucket,
        outcome_agreed=outcome_agreed,
        finding_matched=finding_matched,
        placement_score=placement_score,
        false_positive=false_positive,
        findings_count=len(findings),
        kg_tools_called=kg_tools_called,
        findings=tuple(findings),
    )


def summarize_results(results: list[CaseResult]) -> dict:
    total = len(results)
    if total == 0:
        return {
            "total_prs": 0,
            "outcome_agreement": 0.0,
            "finding_recall": 0.0,
            "placement_accuracy": 0.0,
            "false_positive_rate": 0.0,
            "reliability_score": 0.0,
        }
    outcome_agreement = sum(1 for r in results if r.outcome_agreed) / total
    defective = [r for r in results if r.expected_bucket == "reject"]
    clean = [r for r in results if r.expected_bucket == "accept"]
    finding_recall = (
        sum(1 for r in defective if r.finding_matched) / len(defective)
        if defective
        else 1.0
    )
    placement_accuracy = sum(r.placement_score for r in results) / total
    false_positive_rate = (
        sum(1 for r in clean if r.false_positive) / len(clean)
        if clean
        else 0.0
    )
    reliability_score = (
        0.40 * outcome_agreement
        + 0.35 * finding_recall
        + 0.15 * placement_accuracy
        + 0.10 * (1.0 - false_positive_rate)
    )
    return {
        "total_prs": total,
        "defective_prs": len(defective),
        "clean_prs": len(clean),
        "outcome_agreement": round(outcome_agreement, 4),
        "finding_recall": round(finding_recall, 4),
        "placement_accuracy": round(placement_accuracy, 4),
        "false_positive_rate": round(false_positive_rate, 4),
        "reliability_score": round(reliability_score, 4),
    }


def run_mock_comparison(
    *,
    fixtures_path: Path = FIXTURES_PATH,
    kg_db_path: str | Path | None = None,
    pr_filter: list[int] | None = None,
) -> dict:
    """Run offline A/B comparison (without KG vs with KG) using mocked LLM calls."""
    cases = load_eval_fixtures(fixtures_path)
    if pr_filter:
        wanted = set(pr_filter)
        cases = [c for c in cases if int(c["pr_number"]) in wanted]

    with tempfile.TemporaryDirectory(prefix="aria-kg-eval-db-") as tmpdir:
        db = Path(kg_db_path) if kg_db_path else build_offline_fixture_kg(Path(tmpdir) / "fixture_kg.db")
        without_results = [replay_case_mock(c, kg_enabled=False, kg_db_path=db) for c in cases]
        with_results = [replay_case_mock(c, kg_enabled=True, kg_db_path=db) for c in cases]

    without_summary = summarize_results(without_results)
    with_summary = summarize_results(with_results)
    delta = {
        key: round(float(with_summary[key]) - float(without_summary[key]), 4)
        for key in ("outcome_agreement", "finding_recall", "placement_accuracy", "false_positive_rate", "reliability_score")
    }
    return {
        "mode": "mock",
        "mock_eval": True,
        "note": "MOCK-BASED NUMBERS ONLY (deterministic mocked LLM reviewer; zero real provider API calls).",
        "metric": METRIC_DEFINITION,
        "without_kg": {
            "summary": without_summary,
            "cases": [r.to_dict() for r in without_results],
        },
        "with_kg": {
            "summary": with_summary,
            "cases": [r.to_dict() for r in with_results],
        },
        "delta": delta,
    }


def live_prereq_error() -> str | None:
    if not any(
        (os.getenv(k) or "").strip()
        for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "LITELLM_API_KEY")
    ):
        return "no real LLM API key configured (set ANTHROPIC_API_KEY, OPENAI_API_KEY, or LITELLM_API_KEY)"
    try:
        import agents  # noqa: F401
        import litellm  # noqa: F401
    except ImportError as exc:
        return f"runtime SDK not installed: {exc}"
    return None


def run_live_comparison(
    *,
    fixtures_path: Path = FIXTURES_PATH,
    kg_db_path: str | Path = ".data/litellm_kg.db",
    model: str | None = None,
    pr_filter: list[int] | None = None,
) -> dict:
    """Run local live-model A/B comparison (without KG vs with KG). Never called in CI."""
    err = live_prereq_error()
    if err:
        return {"mode": "live", "skipped": True, "reason": err, "metric": METRIC_DEFINITION}

    from aria.core.config import get_config
    from aria.pr_review.review_agent import run_review_session

    cases = load_eval_fixtures(fixtures_path)
    if pr_filter:
        wanted = set(pr_filter)
        cases = [c for c in cases if int(c["pr_number"]) in wanted]

    base_cfg = get_config()
    if model:
        base_cfg = replace(base_cfg, review_model=model)

    def _run_condition(enabled: bool) -> list[CaseResult]:
        out: list[CaseResult] = []
        for case in cases:
            cfg = replace(
                base_cfg,
                github_repository=str(case.get("repository") or "BerriAI/litellm"),
                kg_enabled=enabled,
                kg_db_path=str(kg_db_path),
            )
            with tempfile.TemporaryDirectory(prefix=f"aria-live-eval-{case['pr_number']}-") as tmp:
                store = Store(Path(tmp) / "live_eval.db")
                try:
                    res = run_review_session(
                        cfg,
                        store,
                        int(case["pr_number"]),
                        thread_id=f"eval-live-{case['pr_number']}",
                        mode="review",
                        post_to_discord=False,
                    )
                finally:
                    store.close()
            out.append(
                _score_case_result(
                    case=case,
                    verdict=str(getattr(res, "verdict", "") or VERDICT_NEEDS_WORK),
                    findings=list(getattr(res, "findings", ()) or ()),
                    kg_tools_called=(),
                )
            )
        return out

    without_results = _run_condition(False)
    with_results = _run_condition(True)
    without_summary = summarize_results(without_results)
    with_summary = summarize_results(with_results)
    delta = {
        key: round(float(with_summary[key]) - float(without_summary[key]), 4)
        for key in ("outcome_agreement", "finding_recall", "placement_accuracy", "false_positive_rate", "reliability_score")
    }
    return {
        "mode": "live",
        "mock_eval": False,
        "metric": METRIC_DEFINITION,
        "without_kg": {"summary": without_summary, "cases": [r.to_dict() for r in without_results]},
        "with_kg": {"summary": with_summary, "cases": [r.to_dict() for r in with_results]},
        "delta": delta,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Aria PR review reliability with and without the LiteLLM Knowledge Graph.")
    parser.add_argument("--mode", choices=("mock", "live"), default="mock")
    parser.add_argument("--kg-db", default=None, help="Path to an existing SQLite KG database (optional in mock mode).")
    parser.add_argument("--model", default=None, help="Model override for --mode live (e.g. anthropic/claude-sonnet-4-5).")
    parser.add_argument("--pr", type=int, action="append", help="Filter to specific PR number(s).")
    args = parser.parse_args(argv)

    if args.mode == "mock":
        report = run_mock_comparison(kg_db_path=args.kg_db, pr_filter=args.pr)
        print(json.dumps(report, indent=2))
        return 0

    report = run_live_comparison(
        kg_db_path=args.kg_db or ".data/litellm_kg.db",
        model=args.model,
        pr_filter=args.pr,
    )
    print(json.dumps(report, indent=2))
    return 2 if report.get("skipped") else 0


if __name__ == "__main__":
    raise SystemExit(main())
