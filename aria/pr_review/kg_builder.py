"""Deterministic, memory-bounded builder and background refresher for the LiteLLM Knowledge Graph.

Extracts a compact SQLite graph of BerriAI/litellm (modules, symbols, internal
imports, directories/purposes, providers, proxy/router/caching/integrations/
enterprise areas, docs, test mappings, and architectural conventions) using
Python's ``ast`` module while streaming a tarball or local checkout one file at
a time so peak RSS stays safe on a 512MB Render instance.
"""

from __future__ import annotations

import ast
import gc
import json
import logging
import os
import re
import resource
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import warnings
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from aria.core.schedule import UTC, iso, parse_time

KG_SCHEMA_VERSION = "1"
DEFAULT_KG_DB_PATH = ".data/litellm_kg.db"
DEFAULT_KG_REFRESH_HOURS = 24
DEFAULT_KG_BRANCH = "main"
_MAX_PY_BYTES = 2 * 1024 * 1024
_MAX_TEST_AST_BYTES = 150 * 1024
_MAX_DOC_BYTES = 256 * 1024
_MAX_JSON_BYTES = 8 * 1024 * 1024
_IMPORT_LINE_RE = re.compile(r"^\s*import\s+([A-Za-z0-9_.,\s]+)")
_FROM_IMPORT_LINE_RE = re.compile(r"^\s*from\s+(\.*[A-Za-z0-9_.]*)\s+import\s+([A-Za-z0-9_.*,\s()]+)")
_BATCH_SIZE = 250
_HTTP_TIMEOUT_SECONDS = 120
_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_SAFE_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_SAFE_BRANCH_RE = re.compile(r"^[A-Za-z0-9_./-]{1,120}$")
_SKIP_DIR_NAMES = frozenset({
    ".git",
    "__pycache__",
    "node_modules",
    ".venv",
    "venv",
    "dist",
    "build",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "target",
})

_ENDPOINT_DIRS = frozenset({
    "a2a_protocol",
    "anthropic_interface",
    "assistants",
    "audio_transcription",
    "batch_completion",
    "batches",
    "chat_completions",
    "containers",
    "embeddings",
    "endpoints",
    "files",
    "fine_tuning",
    "google_genai",
    "images",
    "interactions",
    "mcp_client",
    "messages",
    "ocr",
    "passthrough",
    "rag",
    "realtime_api",
    "rerank_api",
    "responses",
    "search",
    "text_completions",
    "vector_store_files",
    "vector_stores",
    "videos",
})

_NON_PROVIDER_LLMS_DIRS = frozenset({
    "base_llm",
    "custom_httpx",
    "openai_like",
    "__pycache__",
})

_CONVENTIONS: tuple[dict, ...] = (
    {
        "id": "openai_like_provider",
        "area": "provider_openai_like",
        "title": "OpenAI-compatible provider registration",
        "summary": (
            "Register OpenAI-compatible providers declaratively in litellm/llms/openai_like/providers.json "
            "and add model metadata/pricing to model_prices_and_context_window.json instead of creating a custom Python provider package."
        ),
        "expected_paths": [
            "litellm/llms/openai_like/providers.json",
            "model_prices_and_context_window.json",
            "litellm/model_prices_and_context_window_backup.json",
        ],
        "test_paths": [
            "tests/unit/llms/openai_like/",
            "tests/unit/test_model_prices_and_context_window.py",
        ],
        "doc_paths": [
            "docs/my-website/docs/providers/",
        ],
        "anti_patterns": [
            "Building a bespoke litellm/llms/<provider>/ Python package when the provider exposes an OpenAI-compatible API",
            "Hardcoding provider base URLs or model allowlists in litellm/main.py or litellm/utils.py",
        ],
        "keywords": [
            "openai-compatible", "openai compatible", "openai_like", "providers.json",
            "new provider", "provider", "api_base", "compatible provider",
        ],
    },
    {
        "id": "standalone_provider",
        "area": "provider",
        "title": "Standalone (non-OpenAI-compatible) provider layout",
        "summary": (
            "Place standalone providers under litellm/llms/<provider>/<endpoint>/transformation.py (subclassing "
            "litellm/llms/base_llm/<endpoint>/transformation.py), optional handler.py using HTTPHandler/AsyncHTTPHandler "
            "and BaseLLMException, shared helpers in litellm/llms/<provider>/common_utils.py, and register via "
            "get_provider_*_config in litellm/utils.py plus @client entrypoints in litellm/<endpoint>/main.py."
        ),
        "expected_paths": [
            "litellm/llms/<provider>/<endpoint>/transformation.py",
            "litellm/llms/<provider>/<endpoint>/handler.py",
            "litellm/llms/<provider>/common_utils.py",
            "litellm/utils.py",
            "model_prices_and_context_window.json",
        ],
        "test_paths": [
            "tests/unit/llms/<provider>/",
            ".github/workflows/test-unit.yml",
        ],
        "doc_paths": [
            "docs/my-website/docs/providers/<provider>.md",
        ],
        "anti_patterns": [
            "Adding provider-specific top-level SDK functions in litellm/__init__.py",
            "Dumping provider if-branches into litellm/main.py or litellm/utils.py",
            "Raising raw httpx.HTTPStatusError or ValueError instead of BaseLLMException",
            "Capturing a pooled httpx client inside a long-lived closure or __init__",
        ],
        "keywords": [
            "provider", "standalone provider", "transformation", "handler", "batches", "batch",
            "transcription", "audio", "embedding", "chat", "responses", "rerank", "image", "video", "ocr",
        ],
    },
    {
        "id": "proxy_route",
        "area": "proxy",
        "title": "Proxy endpoints and routes",
        "summary": (
            "Put new FastAPI proxy endpoints in dedicated modules under litellm/proxy/<domain>_endpoints/ with typed "
            "Pydantic models and mount the router from proxy_server.py rather than adding route bodies directly to proxy_server.py. "
            "Dispatch LLM calls through llm_router (never top-level litellm.completion directly)."
        ),
        "expected_paths": [
            "litellm/proxy/<domain>_endpoints/",
            "litellm/types/proxy/",
            "litellm/proxy/proxy_server.py",
        ],
        "test_paths": [
            "tests/unit/proxy/",
        ],
        "doc_paths": [
            "docs/my-website/docs/proxy/",
        ],
        "anti_patterns": [
            "Bloating litellm/proxy/proxy_server.py with large inline route handlers",
            "Catch-all /{endpoint:path} regex dispatchers returning untyped dict[str, object]",
            "Calling litellm.completion/acompletion directly from proxy routes instead of llm_router",
            "Modifying shared litellm/proxy/pass_through_endpoints/pass_through_endpoints.py for one niche provider",
        ],
        "keywords": [
            "proxy", "endpoint", "route", "fastapi", "pass_through", "passthrough",
            "management", "virtual key", "credential", "spend", "budget", "proxy_server",
        ],
    },
    {
        "id": "proxy_auth",
        "area": "proxy_auth",
        "title": "Proxy authentication and team/key identities",
        "summary": (
            "Proxy auth logic lives under litellm/proxy/auth/ (and litellm/proxy_auth/). Always verify special identities "
            "including UI_TEAM_ID ('litellm-dashboard'), master key, JWT, proxy-admin, and no-team users."
        ),
        "expected_paths": [
            "litellm/proxy/auth/",
            "litellm/proxy_auth/",
        ],
        "test_paths": [
            "tests/unit/proxy/auth/",
            "tests/unit/test_proxy_auth.py",
        ],
        "doc_paths": [
            "docs/my-website/docs/proxy/virtual_keys.md",
            "docs/my-website/docs/proxy/user_keys.md",
        ],
        "anti_patterns": [
            "Raising TeamNotFoundError (404) for sentinel UI_TEAM_ID ('litellm-dashboard') without DB row",
            "Widening model or team access on auth fallback paths",
        ],
        "keywords": [
            "auth", "team", "key", "jwt", "rbac", "user_api_key_auth", "auth_checks", "litellm-dashboard",
        ],
    },
    {
        "id": "router_component",
        "area": "router",
        "title": "Router strategies, retries, and fallbacks",
        "summary": (
            "Put load-balancing and routing strategies in litellm/router_strategy/, shared helpers in litellm/router_utils/, "
            "and core orchestration in litellm/router.py. Non-proxy code referencing llm_router must handle llm_router is None."
        ),
        "expected_paths": [
            "litellm/router_strategy/",
            "litellm/router_utils/",
            "litellm/router.py",
        ],
        "test_paths": [
            "tests/unit/router_strategy/",
            "tests/unit/router_utils/",
            "tests/unit/test_router/",
        ],
        "doc_paths": [
            "docs/my-website/docs/routing.md",
            "docs/my-website/docs/proxy/reliability.md",
        ],
        "anti_patterns": [
            "Assuming llm_router is non-None inside standalone SDK or integration code",
            "Bypassing llm_router from proxy-managed execution paths",
        ],
        "keywords": [
            "router", "routing", "fallback", "retry", "cooldown", "load balance", "latency", "deployment", "strategy",
        ],
    },
    {
        "id": "caching_component",
        "area": "caching",
        "title": "Caching backends and client cache lifetimes",
        "summary": (
            "Implement cache backends under litellm/caching/ (extending BaseCache) and Redis stores under litellm/redis/. "
            "Never close evicted cached httpx clients while long-lived holders (such as guardrails) may still use them."
        ),
        "expected_paths": [
            "litellm/caching/",
            "litellm/redis/",
        ],
        "test_paths": [
            "tests/unit/caching/",
            "tests/unit/redis/",
        ],
        "doc_paths": [
            "docs/my-website/docs/caching/all_caches.md",
        ],
        "anti_patterns": [
            "Closing evicted pooled httpx clients in cache eviction hooks while long-lived callers hold references",
            "Per-request unbounded scans on the cache hot path",
        ],
        "keywords": [
            "cache", "caching", "redis", "in-memory", "s3 cache", "ttl", "evict", "dual cache",
        ],
    },
    {
        "id": "logging_integration_callback",
        "area": "integrations",
        "title": "Logging, observability, and interception callbacks",
        "summary": (
            "Implement logging/observability callbacks and interception handlers under litellm/integrations/<name>/ "
            "subclassing CustomLogger, wired through litellm/litellm_core_utils/litellm_logging.py. Keep standalone SDK "
            "compatibility (never assume proxy llm_router is initialized) and keep hot-path hooks fast."
        ),
        "expected_paths": [
            "litellm/integrations/<name>/",
            "litellm/litellm_core_utils/litellm_logging.py",
        ],
        "test_paths": [
            "tests/unit/integrations/",
            "tests/unit/litellm_core_utils/",
        ],
        "doc_paths": [
            "docs/my-website/docs/observability/",
        ],
        "anti_patterns": [
            "Importing proxy globals (llm_router) unconditionally in SDK callbacks",
            "Doing expensive per-chunk regex or full-body JSON scans inside logging callbacks",
        ],
        "keywords": [
            "callback", "logging", "logger", "observability", "integration", "otel", "opentelemetry",
            "langfuse", "prometheus", "datadog", "lens", "alert", "webhook", "interception", "customlogger",
        ],
    },
    {
        "id": "guardrail_hook",
        "area": "proxy_guardrails",
        "title": "Guardrail hooks",
        "summary": (
            "Place guardrail integrations under litellm/proxy/guardrails/guardrail_hooks/<name>/ with types under "
            "litellm/types/proxy/guardrails/guardrail_hooks/. Keep secret masking round-trip safe with credential updates "
            "and avoid holding evicted httpx clients."
        ),
        "expected_paths": [
            "litellm/proxy/guardrails/guardrail_hooks/<name>/",
            "litellm/types/proxy/guardrails/guardrail_hooks/",
        ],
        "test_paths": [
            "tests/unit/proxy/guardrails/",
        ],
        "doc_paths": [
            "docs/my-website/docs/proxy/guardrails/",
        ],
        "anti_patterns": [
            "Masking nested secrets without matching restore logic in credential_endpoints/endpoints.py",
            "Storing a cached httpx client on self in __init__ that can be closed on TTL eviction",
        ],
        "keywords": [
            "guardrail", "guardrails", "moderation", "pii", "masking", "content filter", "presidio", "bedrock guardrail",
        ],
    },
    {
        "id": "model_pricing_catalog",
        "area": "model_catalog",
        "title": "Model pricing, context windows, and capabilities",
        "summary": (
            "Record model context windows, supported endpoints, and per-token pricing in model_prices_and_context_window.json "
            "(and litellm/model_prices_and_context_window_backup.json when synced) and query via model_cost_table.py or "
            "litellm.get_model_info instead of hardcoding model-name checks in Python."
        ),
        "expected_paths": [
            "model_prices_and_context_window.json",
            "litellm/model_prices_and_context_window_backup.json",
            "provider_endpoints_support.json",
            "litellm/litellm_core_utils/model_cost_table.py",
        ],
        "test_paths": [
            "tests/unit/test_model_prices_and_context_window.py",
            "tests/unit/test_cost_calculator.py",
        ],
        "doc_paths": [
            "docs/my-website/docs/completion/token_usage.md",
        ],
        "anti_patterns": [
            "Hardcoding model allowlists or prefix checks in Python code instead of model_prices_and_context_window.json",
        ],
        "keywords": [
            "pricing", "price", "cost", "context window", "model_prices", "model metadata", "max_tokens", "capabilities",
        ],
    },
    {
        "id": "enterprise_vs_oss",
        "area": "enterprise",
        "title": "Enterprise vs OSS boundary",
        "summary": (
            "Enterprise-licensed features belong strictly under litellm/enterprise/ (or enterprise/) with enterprise license "
            "gating. OSS modules under litellm/ must not hard-depend on litellm/enterprise/ without guarded optional imports."
        ),
        "expected_paths": [
            "litellm/enterprise/litellm_enterprise/",
            "litellm/enterprise/enterprise_hooks/",
        ],
        "test_paths": [
            "tests/unit/enterprise/",
        ],
        "doc_paths": [
            "docs/my-website/docs/proxy/enterprise.md",
        ],
        "anti_patterns": [
            "Unconditional top-level imports of litellm.enterprise or litellm_enterprise from OSS modules",
            "Putting enterprise-only features directly into OSS litellm/proxy/ without license separation",
        ],
        "keywords": [
            "enterprise", "license", "oss", "commercial", "rbac", "sso", "audit log", "litellm_enterprise",
        ],
    },
    {
        "id": "tests_and_docs_layout",
        "area": "tests_unit",
        "title": "Unit test mirroring and CI registration",
        "summary": (
            "Mirror production modules in tests/unit/<path> (for example litellm/foo/bar.py -> tests/unit/foo/test_bar.py). "
            "Mock at the HTTP boundary (httpx.MockTransport/respx), never make live network calls, and register new test "
            "directories in .github/workflows/test-unit.yml. Note: contributor PRs should not add or edit .md files."
        ),
        "expected_paths": [
            "tests/unit/<mirror_path>",
            ".github/workflows/test-unit.yml",
        ],
        "test_paths": [
            "tests/unit/",
        ],
        "doc_paths": [
            "docs/my-website/docs/",
        ],
        "anti_patterns": [
            "Shipping production code changes without matching unit/regression tests",
            "Mocking internal LiteLLM helpers instead of HTTP boundary transport",
            "Adding or modifying .md files in contributor PRs",
        ],
        "keywords": [
            "test", "tests", "unit test", "pytest", "regression", "docs", "documentation",
        ],
    },
)

_SCHEMA_SQL = """
CREATE TABLE meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE modules (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL UNIQUE,
    module_name TEXT,
    area TEXT NOT NULL,
    dir_path TEXT NOT NULL,
    provider TEXT,
    endpoint TEXT,
    is_test INTEGER NOT NULL DEFAULT 0,
    is_enterprise INTEGER NOT NULL DEFAULT 0,
    loc INTEGER NOT NULL DEFAULT 0,
    fan_in INTEGER NOT NULL DEFAULT 0,
    docstring TEXT NOT NULL DEFAULT '',
    flags_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX idx_modules_module_name ON modules(module_name);
CREATE INDEX idx_modules_area ON modules(area);
CREATE INDEX idx_modules_dir_path ON modules(dir_path);
CREATE INDEX idx_modules_provider ON modules(provider);
CREATE INDEX idx_modules_is_test ON modules(is_test);

CREATE TABLE symbols (
    id INTEGER PRIMARY KEY,
    module_id INTEGER NOT NULL,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,
    bases TEXT NOT NULL DEFAULT '',
    decorators TEXT NOT NULL DEFAULT '',
    lineno INTEGER NOT NULL DEFAULT 0,
    is_async INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX idx_symbols_module_id ON symbols(module_id);
CREATE INDEX idx_symbols_name ON symbols(name);

CREATE TABLE raw_imports (
    src_module_id INTEGER NOT NULL,
    target_module TEXT NOT NULL,
    imported_name TEXT NOT NULL DEFAULT ''
);

CREATE TABLE module_edges (
    src_module_id INTEGER NOT NULL,
    dst_module_id INTEGER NOT NULL,
    kind TEXT NOT NULL DEFAULT 'import',
    PRIMARY KEY (src_module_id, dst_module_id)
);
CREATE INDEX idx_module_edges_dst ON module_edges(dst_module_id);

CREATE TABLE directories (
    dir_path TEXT PRIMARY KEY,
    area TEXT NOT NULL,
    purpose TEXT NOT NULL,
    file_count INTEGER NOT NULL DEFAULT 0,
    py_count INTEGER NOT NULL DEFAULT 0,
    provider TEXT,
    endpoint TEXT
);
CREATE INDEX idx_directories_area ON directories(area);

CREATE TABLE providers (
    provider_name TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    endpoints_json TEXT NOT NULL DEFAULT '[]',
    files_json TEXT NOT NULL DEFAULT '[]',
    has_transformation INTEGER NOT NULL DEFAULT 0,
    has_handler INTEGER NOT NULL DEFAULT 0,
    has_common_utils INTEGER NOT NULL DEFAULT 0,
    test_paths_json TEXT NOT NULL DEFAULT '[]',
    doc_paths_json TEXT NOT NULL DEFAULT '[]'
);

CREATE TABLE test_mappings (
    module_path TEXT NOT NULL,
    test_path TEXT NOT NULL,
    match_type TEXT NOT NULL,
    PRIMARY KEY (module_path, test_path)
);
CREATE INDEX idx_test_mappings_module ON test_mappings(module_path);
CREATE INDEX idx_test_mappings_test ON test_mappings(test_path);

CREATE TABLE docs (
    path TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    area TEXT NOT NULL,
    provider TEXT,
    topic TEXT NOT NULL DEFAULT ''
);
CREATE INDEX idx_docs_area ON docs(area);
CREATE INDEX idx_docs_provider ON docs(provider);

CREATE TABLE conventions (
    id TEXT PRIMARY KEY,
    area TEXT NOT NULL,
    title TEXT NOT NULL,
    summary TEXT NOT NULL,
    expected_paths_json TEXT NOT NULL,
    test_paths_json TEXT NOT NULL,
    doc_paths_json TEXT NOT NULL,
    anti_patterns_json TEXT NOT NULL,
    keywords_json TEXT NOT NULL
);
"""


@dataclass(frozen=True)
class KGBuildStats:
    db_path: str
    commit_sha: str
    repository: str
    branch: str
    built_at: str
    build_seconds: float
    db_size_bytes: int
    peak_rss_mb: float
    modules: int
    symbols: int
    edges: int
    directories: int
    providers: int
    test_mappings: int
    docs: int
    conventions: int

    def to_dict(self) -> dict:
        return {
            "db_path": self.db_path,
            "commit_sha": self.commit_sha,
            "repository": self.repository,
            "branch": self.branch,
            "built_at": self.built_at,
            "build_seconds": round(self.build_seconds, 3),
            "db_size_bytes": self.db_size_bytes,
            "db_size_mb": round(self.db_size_bytes / (1024 * 1024), 3),
            "peak_rss_mb": round(self.peak_rss_mb, 2),
            "modules": self.modules,
            "symbols": self.symbols,
            "edges": self.edges,
            "directories": self.directories,
            "providers": self.providers,
            "test_mappings": self.test_mappings,
            "docs": self.docs,
            "conventions": self.conventions,
        }


def current_peak_rss_mb() -> float:
    """Return process peak resident set size in MiB."""
    try:
        status = Path("/proc/self/status").read_text(encoding="utf-8", errors="ignore")
        for line in status.splitlines():
            if line.startswith("VmHWM:"):
                kb = int(line.split()[1])
                return kb / 1024.0
    except OSError:
        pass
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return usage / (1024.0 * 1024.0)
    return usage / 1024.0


def normalize_repo_path(raw: str) -> str:
    """Normalize a repository-relative POSIX path, rejecting traversal."""
    cleaned = (raw or "").replace("\\", "/").strip()
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    cleaned = cleaned.lstrip("/")
    if not cleaned or "\x00" in cleaned:
        return ""
    parts = [p for p in cleaned.split("/") if p]
    if any(p in {".", ".."} for p in parts):
        return ""
    return "/".join(parts)


def path_to_module_name(rel_path: str) -> str | None:
    """Convert a Python repo-relative path to its importable dotted module name."""
    if not rel_path.endswith(".py"):
        return None
    stripped = rel_path[:-3]
    if stripped.endswith("/__init__"):
        stripped = stripped[: -len("/__init__")]
    elif stripped == "__init__":
        return None
    parts = [p for p in stripped.split("/") if p]
    if not parts:
        return None
    # Enterprise package may live at litellm/enterprise/litellm_enterprise/...
    if len(parts) >= 3 and parts[0] == "litellm" and parts[1] == "enterprise" and parts[2] == "litellm_enterprise":
        return ".".join(parts[2:])
    if len(parts) >= 2 and parts[0] == "enterprise" and parts[1] == "litellm_enterprise":
        return ".".join(parts[1:])
    return ".".join(parts)


def classify_path(rel_path: str) -> dict[str, object]:
    """Deterministically classify a LiteLLM file path into area, purpose, provider, endpoint, and flags."""
    parts = rel_path.split("/")
    top = parts[0] if parts else ""
    is_test = top == "tests" or (len(parts) > 1 and parts[-1].startswith("test_") and rel_path.endswith(".py"))
    is_enterprise = (
        top == "enterprise"
        or (len(parts) >= 2 and parts[0] == "litellm" and parts[1] == "enterprise")
        or (len(parts) >= 2 and parts[0] == "litellm" and parts[1] == "proxy" and parts[2:3] == ["enterprise_billing"])
    )
    provider: str | None = None
    endpoint: str | None = None
    area = "other"
    purpose = "Repository module or asset"

    if rel_path in {
        "model_prices_and_context_window.json",
        "litellm/model_prices_and_context_window_backup.json",
        "provider_endpoints_support.json",
    }:
        area = "model_catalog"
        purpose = "Model pricing, context windows, and provider endpoint capabilities catalog"
    elif top == "docs":
        area = "docs"
        purpose = "LiteLLM documentation site (Docusaurus)"
        for idx, seg in enumerate(parts):
            if seg == "providers" and idx + 1 < len(parts):
                stem = parts[idx + 1].rsplit(".", 1)[0]
                if stem not in {"index", "readme"}:
                    provider = stem
                break
    elif top == "tests":
        sub = parts[1] if len(parts) > 1 else ""
        if sub == "unit":
            area = "tests_unit"
            purpose = "Offline unit tests mirroring litellm/ layout"
            if len(parts) >= 4 and parts[2] == "llms":
                cand = parts[3].rsplit(".", 1)[0]
                if cand not in _NON_PROVIDER_LLMS_DIRS and not cand.startswith(("test_", "_")):
                    provider = cand
        elif sub in {"test_litellm", "proxy_unit_tests", "base_sdk_tests"}:
            area = "tests_unit"
            purpose = f"Unit tests ({sub})"
            if len(parts) >= 4 and parts[2] == "llms":
                cand = parts[3].rsplit(".", 1)[0]
                if cand not in _NON_PROVIDER_LLMS_DIRS and not cand.startswith(("test_", "_")):
                    provider = cand
        elif sub in {"e2e", "e2e_harness", "harness_e2e", "integration"}:
            area = "tests_integration"
            purpose = f"Integration and end-to-end tests ({sub})"
        else:
            area = "tests"
            purpose = f"Test suite ({sub or 'root'})"
    elif is_enterprise:
        area = "enterprise"
        purpose = "LiteLLM Enterprise-licensed features, hooks, and UI (isolated from OSS)"
    elif top == "litellm":
        sub = parts[1] if len(parts) > 1 else ""
        if sub == "llms":
            third = parts[2] if len(parts) > 2 else ""
            if third == "base_llm":
                area = "base_llm"
                endpoint = parts[3] if len(parts) > 3 and not parts[3].endswith(".py") else None
                purpose = "Base provider transformation, config, and handler interfaces"
            elif third == "openai_like":
                area = "provider_openai_like"
                purpose = "OpenAI-compatible provider registry (providers.json, dynamic_config)"
            elif third == "custom_httpx":
                area = "http_client"
                purpose = "Shared HTTPHandler and AsyncHTTPHandler pooling and client cache"
            elif third and not third.endswith(".py") and third not in _NON_PROVIDER_LLMS_DIRS:
                area = "provider"
                provider = third
                if len(parts) > 3 and not parts[3].endswith(".py"):
                    endpoint = parts[3]
                    purpose = f"Standalone {provider} provider integration ({endpoint})"
                else:
                    purpose = f"Standalone {provider} provider integration"
            else:
                area = "provider"
                purpose = "LLM provider integrations root"
        elif sub == "proxy":
            third = parts[2] if len(parts) > 2 else ""
            if third == "auth":
                area = "proxy_auth"
                purpose = "Proxy authentication, virtual keys, teams, and RBAC checks"
            elif third == "guardrails":
                area = "proxy_guardrails"
                purpose = "Proxy guardrail hooks and content safety integrations"
            elif third == "pass_through_endpoints":
                area = "proxy_passthrough"
                purpose = "Proxy pass-through endpoint routing"
            elif third == "spend_tracking":
                area = "proxy_spend"
                purpose = "Proxy spend logging, budgets, and DB billing writes"
            elif third == "common_utils":
                area = "proxy_utils"
                purpose = "Shared proxy HTTP parsing, request/response, and middleware utilities"
            elif third and not third.endswith(".py"):
                area = "proxy"
                purpose = f"LiteLLM Proxy component ({third})"
            else:
                area = "proxy"
                purpose = "LiteLLM Proxy FastAPI server and core handlers"
        elif sub == "proxy_auth":
            area = "proxy_auth"
            purpose = "Proxy authentication helpers"
        elif sub == "proxy-extras":
            area = "proxy_extras"
            purpose = "Proxy Prisma schema migrations and database extras"
        elif sub in {"router_strategy", "router_utils", "router_rust"} or sub.startswith("router"):
            area = "router"
            purpose = "LiteLLM Router load balancing, retries, fallbacks, and deployment routing"
        elif sub in {"caching", "redis"}:
            area = "caching"
            purpose = "Response and client caching backends (in-memory, Redis, S3, disk)"
        elif sub == "integrations":
            area = "integrations"
            sub_name = parts[2] if len(parts) > 2 and not parts[2].endswith(".py") else ""
            purpose = (
                f"Logging, observability, or interception callback ({sub_name})"
                if sub_name
                else "Observability, logging callbacks, alerting, and interception integrations"
            )
        elif sub == "litellm_core_utils":
            area = "core_utils"
            purpose = "Core SDK utilities: logging, cost tables, token counting, prompt templates, and helpers"
        elif sub in _ENDPOINT_DIRS:
            area = "endpoints"
            endpoint = sub
            purpose = f"Unified SDK endpoint dispatch for {sub}"
        elif sub in {"repositories", "rust_bridge", "rust"}:
            area = "rust_bridge"
            purpose = "Python repositories and Rust bridge bindings"
        elif sub == "types":
            area = "types"
            purpose = "Shared Pydantic models, TypedDicts, and API types"
        elif sub == "secret_managers":
            area = "secret_managers"
            purpose = "External secret manager integrations"
        elif sub == "telemetry":
            area = "telemetry"
            purpose = "Telemetry and usage metrics"
        elif sub == "scripts":
            area = "scripts"
            purpose = "Repository lint, type-discipline, test-quality, and build scripts"
        elif len(parts) == 2 and parts[1].endswith(".py"):
            area = "core_sdk"
            purpose = "Core top-level LiteLLM SDK dispatch, config registration, and public API"
        else:
            area = "core_sdk"
            purpose = f"LiteLLM package component ({sub or 'root'})"
    elif top == ".github":
        area = "ci_config"
        purpose = "GitHub Actions workflows, linter configs, and repo templates"

    return {
        "area": area,
        "purpose": purpose,
        "provider": provider,
        "endpoint": endpoint,
        "is_test": is_test,
        "is_enterprise": is_enterprise,
    }


def _short_doc(text: str | None, limit: int = 160) -> str:
    if not text:
        return ""
    first = ""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            first = stripped
            break
    cleaned = re.sub(r"\s+", " ", first).strip()
    if len(cleaned) > limit:
        cleaned = cleaned[: limit - 3].rstrip() + "..."
    return cleaned


def _decorator_name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Call):
        return _decorator_name(node.func)
    return ""


def _base_name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parts: list[str] = []
        cur: ast.expr = node
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
        return ".".join(reversed(parts))
    if isinstance(node, ast.Subscript):
        return _base_name(node.value)
    return ""


def _resolve_relative_import(
    module_name: str | None,
    is_package_init: bool,
    level: int,
    target: str | None,
) -> str | None:
    if not module_name:
        return target or None
    pkg_parts = module_name.split(".") if is_package_init else module_name.split(".")[:-1]
    up = max(0, level - 1)
    if up > len(pkg_parts):
        return None
    base = pkg_parts[: len(pkg_parts) - up] if up else pkg_parts
    if target:
        return ".".join([*base, target]) if base else target
    return ".".join(base) if base else None


def _is_internal_target(mod: str) -> bool:
    return mod in {"litellm", "enterprise", "litellm_enterprise"} or mod.startswith(
        ("litellm.", "enterprise.", "litellm_enterprise.")
    )


def _scan_imports_fast(rel_path: str, source: str) -> dict:
    """Memory-bounded import scanner for oversized test files (>150KB) to avoid huge AST allocations."""
    module_name = path_to_module_name(rel_path)
    is_init = rel_path.endswith("/__init__.py") or rel_path == "__init__.py"
    loc = source.count("\n") + (1 if source and not source.endswith("\n") else 0)
    imports_set: set[tuple[str, str]] = set()
    for line in source.splitlines():
        if "import" not in line:
            continue
        m_from = _FROM_IMPORT_LINE_RE.match(line)
        if m_from:
            raw_mod = m_from.group(1).strip()
            level = len(raw_mod) - len(raw_mod.lstrip("."))
            mod_part = raw_mod.lstrip(".") or None
            resolved = (
                _resolve_relative_import(module_name, is_init, level, mod_part)
                if level > 0
                else mod_part
            )
            if resolved and _is_internal_target(resolved):
                names_part = m_from.group(2).replace("(", "").replace(")", "")
                for item in names_part.split(","):
                    sym = item.strip().split(" as ")[0].strip()
                    if sym and sym != "*":
                        imports_set.add((resolved, sym))
                    elif sym == "*":
                        imports_set.add((resolved, ""))
            continue
        m_imp = _IMPORT_LINE_RE.match(line)
        if m_imp:
            for item in m_imp.group(1).split(","):
                mod = item.strip().split(" as ")[0].strip()
                if _is_internal_target(mod):
                    imports_set.add((mod, ""))
    return {
        "module_name": module_name,
        "loc": loc,
        "docstring": "",
        "symbols": [],
        "imports": sorted(imports_set),
        "flags": {},
    }


def parse_python_source(rel_path: str, source: str, *, include_symbols: bool = True) -> dict:
    """Parse one Python source file with ``ast`` and return compact structural metadata."""
    module_name = path_to_module_name(rel_path)
    is_init = rel_path.endswith("/__init__.py") or rel_path == "__init__.py"
    loc = source.count("\n") + (1 if source and not source.endswith("\n") else 0)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(source)
    except SyntaxError:
        return {
            "module_name": module_name,
            "loc": loc,
            "docstring": "",
            "symbols": [],
            "imports": [],
            "flags": {"syntax_error": True},
        }

    docstring = _short_doc(ast.get_docstring(tree)) if include_symbols else ""
    symbols: list[tuple[str, str, str, str, int, int]] = []
    imports_set: set[tuple[str, str]] = set()
    flags: dict[str, bool] = {}

    if include_symbols:
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                bases = [b for b in (_base_name(base) for base in node.bases) if b]
                decs = [d for d in (_decorator_name(dec) for dec in node.decorator_list) if d]
                symbols.append((
                    node.name,
                    "class",
                    ",".join(bases[:6]),
                    ",".join(decs[:4]),
                    int(getattr(node, "lineno", 0) or 0),
                    0,
                ))
                joined_bases = " ".join(bases).lower()
                if "config" in joined_bases or "transformation" in joined_bases or "baseconfig" in joined_bases:
                    flags["has_config_class"] = True
                if "customlogger" in joined_bases:
                    flags["has_custom_logger"] = True
                if "basecache" in joined_bases:
                    flags["has_cache_class"] = True
                if "basellmexception" in joined_bases:
                    flags["has_llm_exception"] = True
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                decs = [d for d in (_decorator_name(dec) for dec in node.decorator_list) if d]
                is_async = 1 if isinstance(node, ast.AsyncFunctionDef) else 0
                symbols.append((
                    node.name,
                    "function",
                    "",
                    ",".join(decs[:4]),
                    int(getattr(node, "lineno", 0) or 0),
                    is_async,
                ))
                if "client" in decs:
                    flags["has_client_decorator"] = True
                if any(d in {"get", "post", "put", "delete", "patch", "api_route"} for d in decs):
                    flags["has_fastapi_route"] = True

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = (alias.name or "").strip()
                if _is_internal_target(name):
                    imports_set.add((name, ""))
        elif isinstance(node, ast.ImportFrom):
            level = int(getattr(node, "level", 0) or 0)
            if level > 0:
                resolved = _resolve_relative_import(module_name, is_init, level, node.module)
            else:
                resolved = (node.module or "").strip() or None
            if not resolved or not _is_internal_target(resolved):
                continue
            if not node.names:
                imports_set.add((resolved, ""))
            else:
                for alias in node.names:
                    imported = (alias.name or "").strip()
                    if imported == "*":
                        imports_set.add((resolved, ""))
                    else:
                        imports_set.add((resolved, imported))
                        if imported == "llm_router":
                            flags["imports_llm_router"] = True
                        if resolved.startswith(("litellm.enterprise", "enterprise", "litellm_enterprise")):
                            flags["imports_enterprise"] = True

    if rel_path.endswith("/transformation.py"):
        flags["is_transformation"] = True
    elif rel_path.endswith("/handler.py"):
        flags["is_handler"] = True
    elif rel_path.endswith("/common_utils.py"):
        flags["is_common_utils"] = True

    return {
        "module_name": module_name,
        "loc": loc,
        "docstring": docstring,
        "symbols": symbols,
        "imports": sorted(imports_set),
        "flags": flags,
    }


def _extract_doc_title(rel_path: str, content: str) -> str:
    in_frontmatter = False
    for idx, raw_line in enumerate(content.splitlines()[:40]):
        line = raw_line.strip()
        if idx == 0 and line == "---":
            in_frontmatter = True
            continue
        if in_frontmatter:
            if line == "---":
                in_frontmatter = False
                continue
            if line.lower().startswith("title:"):
                title = line.split(":", 1)[1].strip().strip("\"'")
                if title:
                    return title[:120]
        elif line.startswith("# "):
            return line[2:].strip()[:120]
    stem = rel_path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    return stem.replace("_", " ").replace("-", " ").strip().title()[:120]


def _extract_openai_like_providers(raw_bytes: bytes) -> list[str]:
    try:
        parsed = json.loads(raw_bytes.decode("utf-8", errors="replace"))
    except json.JSONDecodeError:
        return []
    names: list[str] = []
    if isinstance(parsed, dict):
        if "providers" in parsed and isinstance(parsed["providers"], dict):
            parsed = parsed["providers"]
        for key in parsed:
            if isinstance(key, str) and key.strip() and not key.startswith("$"):
                names.append(key.strip())
    elif isinstance(parsed, list):
        for item in parsed:
            if isinstance(item, dict):
                name = item.get("name") or item.get("provider") or item.get("id")
                if isinstance(name, str) and name.strip():
                    names.append(name.strip())
    return sorted(set(names))


class _StreamingGraphWriter:
    """Streams file-by-file AST extracts directly into a temp SQLite database."""

    def __init__(self, tmp_db_path: Path) -> None:
        self.tmp_db_path = tmp_db_path
        self.conn = sqlite3.connect(str(tmp_db_path))
        self.conn.execute("PRAGMA auto_vacuum=FULL")
        self.conn.execute("PRAGMA journal_mode=OFF")
        self.conn.execute("PRAGMA synchronous=OFF")
        self.conn.execute("PRAGMA temp_store=FILE")
        self.conn.execute("PRAGMA cache_size=-4000")
        self.conn.executescript(_SCHEMA_SQL)
        self._dir_counts: dict[str, list] = {}
        self._openai_like_providers: list[str] = []
        self._pending_count = 0
        self._total_ingested = 0

    def _bump_dir(self, rel_path: str, info: dict, is_py: bool) -> str:
        dir_path = rel_path.rsplit("/", 1)[0] if "/" in rel_path else "."
        entry = self._dir_counts.get(dir_path)
        if entry is None:
            entry = [
                str(info["area"]),
                str(info["purpose"]),
                0,
                0,
                info.get("provider"),
                info.get("endpoint"),
            ]
            self._dir_counts[dir_path] = entry
        entry[2] += 1
        if is_py:
            entry[3] += 1
        return dir_path

    def ingest_file(self, rel_path: str, read_bytes_fn, size: int) -> None:
        norm = normalize_repo_path(rel_path)
        if not norm:
            return
        parts = norm.split("/")
        if any(seg in _SKIP_DIR_NAMES for seg in parts[:-1]):
            return

        info = classify_path(norm)
        is_py = norm.endswith(".py")
        dir_path = self._bump_dir(norm, info, is_py)

        if norm == "litellm/llms/openai_like/providers.json" and size <= _MAX_JSON_BYTES:
            raw = read_bytes_fn()
            if raw:
                self._openai_like_providers = _extract_openai_like_providers(raw)
            return

        if norm in {
            "model_prices_and_context_window.json",
            "litellm/model_prices_and_context_window_backup.json",
            "provider_endpoints_support.json",
        }:
            self.conn.execute(
                """
                INSERT OR IGNORE INTO modules
                    (path, module_name, area, dir_path, provider, endpoint, is_test, is_enterprise, loc, docstring, flags_json)
                VALUES (?, NULL, ?, ?, NULL, NULL, 0, 0, 0, ?, ?)
                """,
                (
                    norm,
                    str(info["area"]),
                    dir_path,
                    str(info["purpose"]),
                    json.dumps({"size_bytes": int(size)}),
                ),
            )
            self._tick()
            return

        if info["area"] == "docs" and norm.endswith((".md", ".mdx")) and size <= _MAX_DOC_BYTES:
            raw = read_bytes_fn()
            if raw:
                text = raw.decode("utf-8", errors="replace")
                title = _extract_doc_title(norm, text)
                topic = parts[-2] if len(parts) >= 2 else ""
                self.conn.execute(
                    "INSERT OR REPLACE INTO docs (path, title, area, provider, topic) VALUES (?, ?, ?, ?, ?)",
                    (norm, title, "docs", info.get("provider"), topic),
                )
                self._tick()
            return

        if not is_py or size > _MAX_PY_BYTES:
            return

        raw = read_bytes_fn()
        if raw is None:
            return
        source = raw.decode("utf-8", errors="replace")
        if info["is_test"] and size > _MAX_TEST_AST_BYTES:
            parsed = _scan_imports_fast(norm, source)
        else:
            parsed = parse_python_source(norm, source, include_symbols=not bool(info["is_test"]))
        del raw, source

        cur = self.conn.execute(
            """
            INSERT OR IGNORE INTO modules
                (path, module_name, area, dir_path, provider, endpoint, is_test, is_enterprise, loc, docstring, flags_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                norm,
                parsed["module_name"],
                str(info["area"]),
                dir_path,
                info.get("provider"),
                info.get("endpoint"),
                1 if info["is_test"] else 0,
                1 if info["is_enterprise"] else 0,
                int(parsed["loc"]),
                str(parsed["docstring"]),
                json.dumps(parsed["flags"], separators=(",", ":")),
            ),
        )
        module_id = cur.lastrowid
        if module_id and parsed["symbols"]:
            self.conn.executemany(
                """
                INSERT INTO symbols (module_id, name, kind, bases, decorators, lineno, is_async)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [(module_id, *sym) for sym in parsed["symbols"]],
            )
        if module_id and parsed["imports"]:
            self.conn.executemany(
                "INSERT INTO raw_imports (src_module_id, target_module, imported_name) VALUES (?, ?, ?)",
                [(module_id, target, imported) for target, imported in parsed["imports"]],
            )
        del parsed
        if size > 100_000:
            gc.collect()
        self._tick()

    def _tick(self) -> None:
        self._pending_count += 1
        self._total_ingested += 1
        if self._pending_count >= _BATCH_SIZE:
            self.conn.commit()
            self._pending_count = 0
        if self._total_ingested % 500 == 0:
            gc.collect()

    def finalize(
        self,
        *,
        repository: str,
        branch: str,
        commit_sha: str,
        started_monotonic: float,
    ) -> dict[str, int | float | str]:
        self.conn.commit()

        # 1. Directories table.
        self.conn.executemany(
            """
            INSERT OR REPLACE INTO directories (dir_path, area, purpose, file_count, py_count, provider, endpoint)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (dpath, vals[0], vals[1], vals[2], vals[3], vals[4], vals[5])
                for dpath, vals in self._dir_counts.items()
            ],
        )
        self._dir_counts.clear()

        # 2. Resolve raw_imports -> module_edges inside SQLite.
        self.conn.execute(
            """
            INSERT OR IGNORE INTO module_edges (src_module_id, dst_module_id, kind)
            SELECT DISTINCT r.src_module_id, m.id, 'import'
            FROM raw_imports r
            JOIN modules m ON m.module_name = r.target_module
            WHERE r.src_module_id != m.id
            """
        )
        self.conn.execute(
            """
            INSERT OR IGNORE INTO module_edges (src_module_id, dst_module_id, kind)
            SELECT DISTINCT r.src_module_id, m.id, 'import'
            FROM raw_imports r
            JOIN modules m ON r.imported_name != '' AND m.module_name = (r.target_module || '.' || r.imported_name)
            WHERE r.src_module_id != m.id
            """
        )
        self.conn.execute("DROP TABLE raw_imports")

        # 2b. Precompute production fan_in on modules for O(1) blast-radius queries.
        self.conn.execute(
            """
            UPDATE modules
            SET fan_in = COALESCE((
                SELECT COUNT(*)
                FROM module_edges e
                JOIN modules src ON src.id = e.src_module_id
                WHERE e.dst_module_id = modules.id AND src.is_test = 0
            ), 0)
            """
        )

        # 3. Populate test_mappings from import edges + mirrored unit test paths.
        self.conn.execute(
            """
            INSERT OR IGNORE INTO test_mappings (module_path, test_path, match_type)
            SELECT dst.path, src.path, 'import'
            FROM module_edges e
            JOIN modules src ON src.id = e.src_module_id AND src.is_test = 1
            JOIN modules dst ON dst.id = e.dst_module_id AND dst.is_test = 0
            """
        )
        test_paths = {
            row[0]
            for row in self.conn.execute("SELECT path FROM modules WHERE is_test = 1")
        }
        mirror_rows: list[tuple[str, str, str]] = []
        for (mod_path,) in self.conn.execute("SELECT path FROM modules WHERE is_test = 0 AND path LIKE 'litellm/%.py'"):
            rel = mod_path[len("litellm/") :]
            stem_dir, filename = rel.rsplit("/", 1) if "/" in rel else ("", rel)
            stem = filename[:-3]
            if stem == "__init__":
                continue
            candidates = []
            if stem_dir:
                candidates.extend([
                    f"tests/unit/{stem_dir}/test_{stem}.py",
                    f"tests/test_litellm/{stem_dir}/test_{stem}.py",
                    f"tests/unit/{stem_dir}/{stem}_test.py",
                ])
            else:
                candidates.extend([
                    f"tests/unit/test_{stem}.py",
                    f"tests/test_litellm/test_{stem}.py",
                ])
            for cand in candidates:
                if cand in test_paths:
                    mirror_rows.append((mod_path, cand, "mirror_path"))
        if mirror_rows:
            self.conn.executemany(
                "INSERT OR IGNORE INTO test_mappings (module_path, test_path, match_type) VALUES (?, ?, ?)",
                mirror_rows,
            )

        # 4. Populate providers table (standalone from litellm/llms/<provider> + openai_like from providers.json).
        provider_data: dict[str, dict] = {}
        for path, provider, endpoint, is_test in self.conn.execute(
            "SELECT path, provider, endpoint, is_test FROM modules WHERE provider IS NOT NULL"
        ):
            rec = provider_data.setdefault(
                provider,
                {
                    "kind": "standalone",
                    "endpoints": set(),
                    "files": [],
                    "has_transformation": 0,
                    "has_handler": 0,
                    "has_common_utils": 0,
                    "tests": set(),
                    "docs": set(),
                },
            )
            if is_test:
                rec["tests"].add(path)
            else:
                if endpoint:
                    rec["endpoints"].add(endpoint)
                if len(rec["files"]) < 40:
                    rec["files"].append(path)
                if path.endswith("/transformation.py"):
                    rec["has_transformation"] = 1
                elif path.endswith("/handler.py"):
                    rec["has_handler"] = 1
                elif path.endswith("/common_utils.py"):
                    rec["has_common_utils"] = 1

        for doc_path, provider in self.conn.execute("SELECT path, provider FROM docs WHERE provider IS NOT NULL"):
            rec = provider_data.get(provider)
            if rec is not None:
                rec["docs"].add(doc_path)

        for name in self._openai_like_providers:
            if name not in provider_data:
                provider_data[name] = {
                    "kind": "openai_like",
                    "endpoints": {"chat"},
                    "files": ["litellm/llms/openai_like/providers.json"],
                    "has_transformation": 0,
                    "has_handler": 0,
                    "has_common_utils": 0,
                    "tests": set(),
                    "docs": set(),
                }
            else:
                provider_data[name]["kind"] = "standalone+openai_like"

        self.conn.executemany(
            """
            INSERT OR REPLACE INTO providers
                (provider_name, kind, endpoints_json, files_json, has_transformation, has_handler, has_common_utils, test_paths_json, doc_paths_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    pname,
                    rec["kind"],
                    json.dumps(sorted(rec["endpoints"])),
                    json.dumps(sorted(rec["files"])[:40]),
                    rec["has_transformation"],
                    rec["has_handler"],
                    rec["has_common_utils"],
                    json.dumps(sorted(rec["tests"])[:25]),
                    json.dumps(sorted(rec["docs"])[:10]),
                )
                for pname, rec in sorted(provider_data.items())
            ],
        )

        # 5. Populate conventions table.
        self.conn.executemany(
            """
            INSERT OR REPLACE INTO conventions
                (id, area, title, summary, expected_paths_json, test_paths_json, doc_paths_json, anti_patterns_json, keywords_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    c["id"],
                    c["area"],
                    c["title"],
                    c["summary"],
                    json.dumps(c["expected_paths"]),
                    json.dumps(c["test_paths"]),
                    json.dumps(c["doc_paths"]),
                    json.dumps(c["anti_patterns"]),
                    json.dumps(c["keywords"]),
                )
                for c in _CONVENTIONS
            ],
        )

        # 6. Collect stats and write metadata.
        counts = {
            "modules": int(self.conn.execute("SELECT COUNT(*) FROM modules").fetchone()[0]),
            "symbols": int(self.conn.execute("SELECT COUNT(*) FROM symbols").fetchone()[0]),
            "edges": int(self.conn.execute("SELECT COUNT(*) FROM module_edges").fetchone()[0]),
            "directories": int(self.conn.execute("SELECT COUNT(*) FROM directories").fetchone()[0]),
            "providers": int(self.conn.execute("SELECT COUNT(*) FROM providers").fetchone()[0]),
            "test_mappings": int(self.conn.execute("SELECT COUNT(*) FROM test_mappings").fetchone()[0]),
            "docs": int(self.conn.execute("SELECT COUNT(*) FROM docs").fetchone()[0]),
            "conventions": int(self.conn.execute("SELECT COUNT(*) FROM conventions").fetchone()[0]),
        }
        elapsed = max(0.0, time.monotonic() - started_monotonic)
        peak_rss = current_peak_rss_mb()
        built_at = iso(datetime.now(UTC))
        meta_rows = [
            ("schema_version", KG_SCHEMA_VERSION),
            ("repository", repository),
            ("branch", branch),
            ("commit_sha", commit_sha),
            ("built_at", built_at),
            ("build_seconds", f"{elapsed:.3f}"),
            ("peak_rss_mb", f"{peak_rss:.2f}"),
            ("stats_json", json.dumps(counts, separators=(",", ":"))),
        ]
        self.conn.executemany("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", meta_rows)
        self.conn.commit()
        self.conn.execute("PRAGMA journal_mode=DELETE")
        self.conn.close()
        return {
            **counts,
            "built_at": built_at,
            "build_seconds": elapsed,
            "peak_rss_mb": peak_rss,
        }


def resolve_remote_head_sha(
    repository: str = "BerriAI/litellm",
    branch: str = DEFAULT_KG_BRANCH,
    *,
    github_token: str | None = None,
    timeout: float = 20.0,
) -> str:
    """Resolve the 40-char HEAD commit SHA for ``repository`` ``branch`` without requiring auth."""
    if not _SAFE_REPO_RE.fullmatch(repository):
        raise ValueError(f"Invalid repository name: {repository!r}")
    if not _SAFE_BRANCH_RE.fullmatch(branch):
        raise ValueError(f"Invalid branch name: {branch!r}")

    # Prefer `git ls-remote` (public, no GitHub REST API 60/hr rate limit).
    try:
        proc = subprocess.run(
            ["git", "ls-remote", f"https://github.com/{repository}.git", f"refs/heads/{branch}"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            sha = proc.stdout.strip().split()[0].lower()
            if _COMMIT_SHA_RE.fullmatch(sha):
                return sha
    except (OSError, subprocess.SubprocessError) as error:
        logging.debug("git ls-remote failed for %s@%s: %s", repository, branch, error)

    # Fallback: GitHub REST API commit SHA lookup.
    url = f"https://api.github.com/repos/{repository}/commits/{quote(branch, safe='')}"
    headers = {
        "Accept": "application/vnd.github.sha",
        "User-Agent": "aria-litellm-kg-builder",
    }
    if github_token:
        headers["Authorization"] = f"Bearer {github_token}"
    req = Request(url, headers=headers)
    with urlopen(req, timeout=timeout) as resp:
        body = resp.read(128).decode("utf-8", errors="replace").strip().lower()
    if not _COMMIT_SHA_RE.fullmatch(body):
        raise RuntimeError(f"Could not resolve valid commit SHA for {repository}@{branch}")
    return body


def build_graph_from_dir(
    root_dir: str | Path,
    db_path: str | Path,
    *,
    commit_sha: str = "local",
    repository: str = "BerriAI/litellm",
    branch: str = DEFAULT_KG_BRANCH,
) -> KGBuildStats:
    """Build the SQLite knowledge graph by streaming files from a local checkout directory."""
    root = Path(root_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Source directory does not exist: {root}")
    target = Path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    fd, tmp_name = tempfile.mkstemp(prefix=".litellm_kg_", suffix=".tmp", dir=str(target.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    writer = _StreamingGraphWriter(tmp_path)
    try:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIR_NAMES)
            rel_dir = Path(dirpath).relative_to(root).as_posix()
            for fname in sorted(filenames):
                full_path = Path(dirpath) / fname
                if full_path.is_symlink():
                    continue
                rel_path = fname if rel_dir == "." else f"{rel_dir}/{fname}"
                try:
                    size = full_path.stat().st_size
                except OSError:
                    continue

                def _reader(p: Path = full_path) -> bytes | None:
                    try:
                        return p.read_bytes()
                    except OSError:
                        return None

                writer.ingest_file(rel_path, _reader, size)

        summary = writer.finalize(
            repository=repository,
            branch=branch,
            commit_sha=commit_sha,
            started_monotonic=started,
        )
        os.replace(tmp_path, target)
    except Exception:
        try:
            writer.conn.close()
        except sqlite3.Error:
            pass
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    db_size = target.stat().st_size
    return KGBuildStats(
        db_path=str(target),
        commit_sha=commit_sha,
        repository=repository,
        branch=branch,
        built_at=str(summary["built_at"]),
        build_seconds=float(summary["build_seconds"]),
        db_size_bytes=db_size,
        peak_rss_mb=float(summary["peak_rss_mb"]),
        modules=int(summary["modules"]),
        symbols=int(summary["symbols"]),
        edges=int(summary["edges"]),
        directories=int(summary["directories"]),
        providers=int(summary["providers"]),
        test_mappings=int(summary["test_mappings"]),
        docs=int(summary["docs"]),
        conventions=int(summary["conventions"]),
    )


def build_graph_from_tar_stream(
    stream,
    db_path: str | Path,
    *,
    commit_sha: str,
    repository: str = "BerriAI/litellm",
    branch: str = DEFAULT_KG_BRANCH,
) -> KGBuildStats:
    """Build the SQLite knowledge graph from a streaming ``.tar.gz`` byte stream.

    Processes one archive member at a time in forward-only streaming mode (``r|gz``)
    so neither the archive nor the unpacked repository is held in RAM or on disk.
    """
    target = Path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    fd, tmp_name = tempfile.mkstemp(prefix=".litellm_kg_", suffix=".tmp", dir=str(target.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    writer = _StreamingGraphWriter(tmp_path)
    try:
        with tarfile.open(fileobj=stream, mode="r|gz") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                raw_name = member.name.lstrip("./")
                # GitHub tarballs wrap files in a single top-level "<repo>-<sha>/" directory.
                rel_path = raw_name.split("/", 1)[1] if "/" in raw_name else raw_name
                if not rel_path:
                    continue

                def _read_member(t: tarfile.TarFile = tar, m: tarfile.TarInfo = member) -> bytes | None:
                    extracted = t.extractfile(m)
                    if extracted is None:
                        return None
                    try:
                        return extracted.read()
                    finally:
                        extracted.close()

                writer.ingest_file(rel_path, _read_member, int(member.size))

        summary = writer.finalize(
            repository=repository,
            branch=branch,
            commit_sha=commit_sha,
            started_monotonic=started,
        )
        os.replace(tmp_path, target)
    except Exception:
        try:
            writer.conn.close()
        except sqlite3.Error:
            pass
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    db_size = target.stat().st_size
    return KGBuildStats(
        db_path=str(target),
        commit_sha=commit_sha,
        repository=repository,
        branch=branch,
        built_at=str(summary["built_at"]),
        build_seconds=float(summary["build_seconds"]),
        db_size_bytes=db_size,
        peak_rss_mb=float(summary["peak_rss_mb"]),
        modules=int(summary["modules"]),
        symbols=int(summary["symbols"]),
        edges=int(summary["edges"]),
        directories=int(summary["directories"]),
        providers=int(summary["providers"]),
        test_mappings=int(summary["test_mappings"]),
        docs=int(summary["docs"]),
        conventions=int(summary["conventions"]),
    )


def build_graph_from_github(
    db_path: str | Path,
    *,
    repository: str = "BerriAI/litellm",
    branch: str = DEFAULT_KG_BRANCH,
    commit_sha: str | None = None,
    github_token: str | None = None,
    timeout: float = _HTTP_TIMEOUT_SECONDS,
) -> KGBuildStats:
    """Download and stream-parse a public GitHub tarball of ``repository`` into SQLite."""
    if not _SAFE_REPO_RE.fullmatch(repository):
        raise ValueError(f"Invalid repository name: {repository!r}")
    if not _SAFE_BRANCH_RE.fullmatch(branch):
        raise ValueError(f"Invalid branch name: {branch!r}")

    sha = commit_sha or resolve_remote_head_sha(
        repository,
        branch,
        github_token=github_token,
        timeout=min(30.0, timeout),
    )
    tar_url = f"https://codeload.github.com/{repository}/tar.gz/{quote(sha, safe='')}"
    headers = {"User-Agent": "aria-litellm-kg-builder"}
    req = Request(tar_url, headers=headers)
    with urlopen(req, timeout=timeout) as resp:
        return build_graph_from_tar_stream(
            resp,
            db_path,
            commit_sha=sha,
            repository=repository,
            branch=branch,
        )


def read_kg_meta(db_path: str | Path) -> dict[str, str] | None:
    """Read the ``meta`` key/value table from an existing KG SQLite database, or None."""
    path = Path(db_path)
    if not path.is_file():
        return None
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=2.0)
        try:
            rows = conn.execute("SELECT key, value FROM meta").fetchall()
        finally:
            conn.close()
    except sqlite3.Error:
        return None
    return {str(k): str(v) for k, v in rows}


def is_kg_stale(
    db_path: str | Path,
    *,
    refresh_hours: int = DEFAULT_KG_REFRESH_HOURS,
    now: datetime | None = None,
) -> bool:
    """Return True if the KG database is missing, unreadable, wrong schema, or older than ``refresh_hours``."""
    meta = read_kg_meta(db_path)
    if not meta:
        return True
    if meta.get("schema_version") != KG_SCHEMA_VERSION:
        return True
    built_raw = meta.get("built_at", "")
    if not built_raw:
        return True
    try:
        built_dt = parse_time(built_raw)
    except ValueError:
        return True
    moment = now or datetime.now(UTC)
    return (moment - built_dt) >= timedelta(hours=max(1, int(refresh_hours)))


_kg_refresh_lock = threading.Lock()
_kg_refresh_inflight = False


def refresh_knowledge_graph(
    config,
    *,
    background: bool = True,
    force: bool = False,
    now: datetime | None = None,
    builder_fn=None,
    opener=None,
) -> bool:
    """Refresh the LiteLLM knowledge graph on boot and on schedule.

    Defaults to ``KG_BUILD_MODE=download`` (fetches the public manifest and
    stream-downloads the prebuilt gzipped SQLite artifact). In-process building
    is only used when ``KG_BUILD_MODE=local`` (or ``builder_fn`` is provided).

    Returns True if a refresh was started (or completed synchronously when
    ``background=False``), False if disabled, fresh (in local mode), or already
    in progress.
    """
    global _kg_refresh_inflight

    kg_enabled = getattr(config, "kg_enabled", None)
    if kg_enabled is False:
        return False

    db_path = Path(getattr(config, "kg_db_path", DEFAULT_KG_DB_PATH) or DEFAULT_KG_DB_PATH)
    build_mode = str(getattr(config, "kg_build_mode", "download") or "download").strip().lower()
    use_local_builder = builder_fn is not None or build_mode == "local"

    if use_local_builder:
        refresh_hours = int(getattr(config, "kg_refresh_hours", DEFAULT_KG_REFRESH_HOURS) or DEFAULT_KG_REFRESH_HOURS)
        if not force and not is_kg_stale(db_path, refresh_hours=refresh_hours, now=now):
            return False

    with _kg_refresh_lock:
        if _kg_refresh_inflight:
            return False
        _kg_refresh_inflight = True

    def _run() -> None:
        global _kg_refresh_inflight
        try:
            if not use_local_builder:
                from aria.pr_review.kg_downloader import (
                    DEFAULT_KG_ARTIFACT_URL,
                    DEFAULT_KG_MANIFEST_URL,
                    download_knowledge_graph,
                )

                manifest_url = str(
                    getattr(config, "kg_manifest_url", DEFAULT_KG_MANIFEST_URL) or DEFAULT_KG_MANIFEST_URL
                )
                artifact_url = str(
                    getattr(config, "kg_artifact_url", DEFAULT_KG_ARTIFACT_URL) or DEFAULT_KG_ARTIFACT_URL
                )
                dl_kwargs: dict = {
                    "manifest_url": manifest_url,
                    "artifact_url": artifact_url,
                    "force": force,
                }
                if opener is not None:
                    dl_kwargs["opener"] = opener
                download_knowledge_graph(db_path, **dl_kwargs)
                return

            repo = str(getattr(config, "github_repository", "BerriAI/litellm") or "BerriAI/litellm")
            branch = str(getattr(config, "kg_branch", DEFAULT_KG_BRANCH) or DEFAULT_KG_BRANCH)
            mirror_path = str(getattr(config, "litellm_mirror_path", "") or "").strip()
            token = getattr(config, "effective_github_token", None)

            if builder_fn is not None:
                stats = builder_fn(db_path, repo, branch)
            elif mirror_path and Path(mirror_path).is_dir() and (Path(mirror_path) / "litellm").is_dir():
                sha = "local"
                try:
                    proc = subprocess.run(
                        ["git", "-C", mirror_path, "rev-parse", "HEAD"],
                        capture_output=True,
                        text=True,
                        timeout=10,
                        check=False,
                    )
                    if proc.returncode == 0 and _COMMIT_SHA_RE.fullmatch(proc.stdout.strip().lower()):
                        sha = proc.stdout.strip().lower()
                except (OSError, subprocess.SubprocessError):
                    pass
                stats = build_graph_from_dir(
                    mirror_path,
                    db_path,
                    commit_sha=sha,
                    repository=repo,
                    branch=branch,
                )
            else:
                # Skip full rebuild if remote HEAD SHA already matches existing DB (when not forced).
                existing = read_kg_meta(db_path)
                sha = resolve_remote_head_sha(repo, branch, github_token=token)
                if (
                    not force
                    and existing
                    and existing.get("schema_version") == KG_SCHEMA_VERSION
                    and existing.get("commit_sha") == sha
                ):
                    _touch_kg_built_at(db_path)
                    logging.info("LiteLLM KG already at latest commit %s; refreshed timestamp.", sha[:10])
                    return
                stats = build_graph_from_github(
                    db_path,
                    repository=repo,
                    branch=branch,
                    commit_sha=sha,
                    github_token=token,
                )
            if isinstance(stats, KGBuildStats):
                logging.info(
                    "Built LiteLLM KG %s@%s in %.2fs (%.2f MB SQLite, %.1f MB peak RSS, %d modules, %d edges, %d providers)",
                    stats.repository,
                    stats.commit_sha[:10],
                    stats.build_seconds,
                    stats.db_size_bytes / (1024 * 1024),
                    stats.peak_rss_mb,
                    stats.modules,
                    stats.edges,
                    stats.providers,
                )
        except (URLError, OSError, sqlite3.Error, ValueError, RuntimeError) as error:
            logging.warning("LiteLLM knowledge graph refresh failed: %s", error)
        except Exception:
            logging.exception("Unexpected error refreshing LiteLLM knowledge graph")
        finally:
            with _kg_refresh_lock:
                _kg_refresh_inflight = False

    if background:
        threading.Thread(target=_run, name="litellm-kg-refresh", daemon=True).start()
        return True
    _run()
    return True


def _touch_kg_built_at(db_path: Path) -> None:
    try:
        conn = sqlite3.connect(str(db_path), timeout=5.0)
        try:
            conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES ('built_at', ?)",
                (iso(datetime.now(UTC)),),
            )
            conn.commit()
        finally:
            conn.close()
    except sqlite3.Error as error:
        logging.debug("Could not touch KG built_at timestamp: %s", error)
